# %%
"""Baseline recommenders: random (sanity check) and popularity (cold-start fallback)."""
import numpy as np
import pandas as pd

from src.base import BaseRecommender


class RandomRecommender(BaseRecommender):
    """Recommends random movies. Any real model must beat this."""

    name = "random"

    def __init__(self, seed: int = 42):
        self.seed = seed

    def _fit(self, ratings: pd.DataFrame) -> None:
        self.rng_ = np.random.default_rng(self.seed)

    def has_user(self, user_id: int) -> bool:
        return True

    def score_all(self, user_id: int) -> np.ndarray:
        return self.rng_.random(len(self.movie_ids))


class PopularityRecommender(BaseRecommender):
    """Ranks movies by a *weighted* rating (IMDB-style Bayesian average).

        score = v/(v+m) * R  +  m/(v+m) * C

    R = movie's mean rating, v = its number of ratings,
    C = global mean rating,  m = minimum votes needed to be taken seriously.
    A movie with one 5-star rating no longer beats a movie with 500 ratings
    averaging 4.5, because few votes pull the score toward the global mean.
    """

    name = "popularity"

    def __init__(self, min_vote_quantile: float = 0.6):
        self.min_vote_quantile = min_vote_quantile

    def _fit(self, ratings: pd.DataFrame) -> None:
        stats = ratings.groupby("movieId")["rating"].agg(["count", "mean"])
        global_mean = ratings["rating"].mean()
        m = stats["count"].quantile(self.min_vote_quantile)
        v, r = stats["count"], stats["mean"]
        weighted = v / (v + m) * r + m / (v + m) * global_mean
        self.scores_ = weighted.reindex(self.movie_ids).fillna(0.0).to_numpy()

    def has_user(self, user_id: int) -> bool:
        return True  # same list for everybody, so cold-start users are fine

    def score_all(self, user_id: int) -> np.ndarray:
        return self.scores_

# %%
