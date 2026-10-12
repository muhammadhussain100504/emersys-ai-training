"""Content-based filtering: recommend movies whose GENRES match what the user liked."""
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

from src.base import BaseRecommender


def clean_genres(genres: pd.Series) -> pd.Series:
    """'Sci-Fi|Children's' -> 'Sci_Fi Childrens' so TF-IDF sees one token per genre."""
    return (
        genres.fillna("")
        .str.replace("(no genres listed)", "", regex=False)
        .str.replace("|", " ", regex=False)
        .str.replace("-", "_", regex=False)
        .str.replace("'", "", regex=False)
    )


class ContentBasedRecommender(BaseRecommender):
    """How it works
    1. Turn every movie into a TF-IDF vector over its genres.
    2. Build a *user profile* = rating-weighted average of the vectors of movies they liked.
    3. Score every movie by cosine similarity to that profile.
    """

    name = "content_based"

    def __init__(self, like_threshold: float = 4.0):
        self.like_threshold = like_threshold

    def _fit(self, ratings: pd.DataFrame) -> None:
        self.vectorizer_ = TfidfVectorizer()
        # rows are L2-normalised, so a dot product between rows IS cosine similarity
        self.tfidf_ = self.vectorizer_.fit_transform(clean_genres(self.movies["genres"]))

        r = ratings.assign(pos=ratings["movieId"].map(self.movie_pos)).dropna(subset=["pos"])
        self.user_hist_ = {
            user: (g["pos"].to_numpy(dtype=int), g["rating"].to_numpy(dtype=float))
            for user, g in r.groupby("userId")
        }

    def _cosine_to(self, profile: np.ndarray) -> np.ndarray:
        norm = np.linalg.norm(profile)
        if norm == 0:
            return np.zeros(len(self.movie_ids))
        return np.asarray(self.tfidf_ @ (profile / norm)).ravel()

    def score_all(self, user_id: int) -> np.ndarray:
        pos, ratings = self.user_hist_[user_id]
        liked = ratings >= self.like_threshold
        if not liked.any():              # user liked nothing -> use everything they rated
            liked = np.ones_like(liked, dtype=bool)
        weights = ratings[liked]
        profile = self.tfidf_[pos[liked]].T @ weights   # (n_features,)
        return self._cosine_to(np.asarray(profile).ravel())

    def score_from_genres(self, genres: list[str]) -> np.ndarray:
        """Cold-start: a brand-new user just tells us which genres they like."""
        text = " ".join(g.strip().replace("-", "_") for g in genres)
        vec = self.vectorizer_.transform([text])
        return self._cosine_to(vec.toarray().ravel())

    def similar_items(self, movie_id: int, k: int = 10) -> pd.DataFrame:
        """'Because you watched X': movies with the most similar genres."""
        pos = self.movie_pos[movie_id]
        sims = (self.tfidf_ @ self.tfidf_[pos].T).toarray().ravel()
        sims[pos] = -np.inf
        top = np.argsort(-sims)[:k]
        out = self.movies.iloc[top][["movieId", "title", "genres"]].copy()
        out["similarity"] = sims[top]
        return out.reset_index(drop=True)
