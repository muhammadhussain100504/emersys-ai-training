# %%
"""Base class that every recommender inherits from (OOP + shared logic)."""
from abc import ABC, abstractmethod

import numpy as np
import pandas as pd


class BaseRecommender(ABC):
    """Common interface: fit() on training ratings, then recommend() for a user.

    Subclasses only need to implement `_fit` and `score_all`.
    """

    name = "base"

    def fit(self, ratings: pd.DataFrame, movies: pd.DataFrame) -> "BaseRecommender":
        self.movies = movies.reset_index(drop=True)
        self.movie_ids = self.movies["movieId"].to_numpy()
        self.movie_pos = {mid: i for i, mid in enumerate(self.movie_ids)}
        # movies each user has already rated (we never recommend these again)
        self.seen = ratings.groupby("userId")["movieId"].apply(set).to_dict()
        self._fit(ratings)
        return self

    @abstractmethod
    def _fit(self, ratings: pd.DataFrame) -> None:
        """Learn whatever the model needs from the training ratings."""

    @abstractmethod
    def score_all(self, user_id: int) -> np.ndarray:
        """Return one relevance score per movie (aligned with self.movie_ids)."""

    def has_user(self, user_id: int) -> bool:
        return user_id in self.seen

    def recommend(self, user_id: int, k: int = 10, exclude_seen: bool = True) -> pd.DataFrame:
        """Top-k movies for a user, as a DataFrame (movieId, title, genres, score)."""
        scores = np.asarray(self.score_all(user_id), dtype=float).copy()
        if exclude_seen:
            for movie_id in self.seen.get(user_id, ()):
                pos = self.movie_pos.get(movie_id)
                if pos is not None:
                    scores[pos] = -np.inf
        k = min(k, len(scores))
        top = np.argpartition(-scores, k - 1)[:k]       # k best, unsorted (fast)
        top = top[np.argsort(-scores[top])]              # sort just those k
        out = self.movies.iloc[top][["movieId", "title", "genres"]].copy()
        out["score"] = scores[top]
        return out.reset_index(drop=True)

    def find_movie(self, text: str) -> int | None:
        """Return the movieId of the first title containing `text` (case-insensitive)."""
        mask = self.movies["title"].str.contains(text, case=False, regex=False)
        return int(self.movies.loc[mask, "movieId"].iloc[0]) if mask.any() else None

# %%
