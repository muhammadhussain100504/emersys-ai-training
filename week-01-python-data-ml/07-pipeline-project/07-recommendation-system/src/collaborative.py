# %%
"""Item-based collaborative filtering: 'people who liked X also liked Y'."""
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.preprocessing import normalize

from src.base import BaseRecommender


class ItemBasedCF(BaseRecommender):
    """How it works
    1. Centre each rating by the user's own average (removes 'harsh vs generous raters').
    2. Build a sparse item x user matrix and L2-normalise each item row.
       The dot product of two rows is then the (adjusted) cosine similarity of two movies,
       based purely on how users rated them -- no genres involved.
    3. For a user: score(item) = sum(sim(item, rated_j) * centred_rating_j) / (sum|sim| + shrinkage)
    """

    name = "item_cf"

    def __init__(self, shrinkage: float = 1.0):
        self.shrinkage = shrinkage

    def _fit(self, ratings: pd.DataFrame) -> None:
        r = ratings[ratings["movieId"].isin(self.movie_pos)].copy()
        user_means = r.groupby("userId")["rating"].mean()
        r["centered"] = r["rating"] - r["userId"].map(user_means)

        user_ids = r["userId"].unique()
        user_pos = {u: i for i, u in enumerate(user_ids)}
        rows = r["movieId"].map(self.movie_pos).to_numpy()
        cols = r["userId"].map(user_pos).to_numpy()

        matrix = csr_matrix(
            (r["centered"].to_numpy(), (rows, cols)),
            shape=(len(self.movie_ids), len(user_ids)),
        )
        self.item_user_ = normalize(matrix)          # each movie row -> unit length
        self.user_hist_ = {
            user: (g["movieId"].map(self.movie_pos).to_numpy(dtype=int),
                   g["centered"].to_numpy(dtype=float))
            for user, g in r.groupby("userId")
        }

    def score_all(self, user_id: int) -> np.ndarray:
        pos, centered = self.user_hist_[user_id]
        # similarity of EVERY movie to the movies this user rated: (n_movies, n_rated)
        sims = (self.item_user_ @ self.item_user_[pos].T).toarray()
        numerator = sims @ centered
        denominator = np.abs(sims).sum(axis=1) + self.shrinkage
        return numerator / denominator

# %%
