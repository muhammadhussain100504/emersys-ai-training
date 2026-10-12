"""Hybrid recommender: blend popularity, content-based and collaborative scores."""
import numpy as np
import pandas as pd

from src.base import BaseRecommender
from src.baselines import PopularityRecommender
from src.collaborative import ItemBasedCF
from src.content_based import ContentBasedRecommender


def minmax(x: np.ndarray) -> np.ndarray:
    """Rescale scores to 0..1 so different models can be added together fairly."""
    span = x.max() - x.min()
    return (x - x.min()) / span if span > 0 else np.zeros_like(x, dtype=float)


class HybridRecommender(BaseRecommender):
    """final = w_cf * CF + w_content * content + w_pop * popularity

    Cold start: a user with no history simply gets the popularity ranking.
    """

    name = "hybrid"

    def __init__(self, w_cf: float = 0.5, w_content: float = 0.3, w_pop: float = 0.2):
        self.w_cf, self.w_content, self.w_pop = w_cf, w_content, w_pop

    def _fit(self, ratings: pd.DataFrame) -> None:
        self.popularity = PopularityRecommender().fit(ratings, self.movies)
        self.content = ContentBasedRecommender().fit(ratings, self.movies)
        self.cf = ItemBasedCF().fit(ratings, self.movies)

    def score_all(self, user_id: int) -> np.ndarray:
        pop = minmax(self.popularity.score_all(user_id))
        if not self.has_user(user_id):
            return pop
        content = minmax(self.content.score_all(user_id))
        cf = minmax(self.cf.score_all(user_id))
        return self.w_cf * cf + self.w_content * content + self.w_pop * pop

    def score_new_user(self, genres: list[str]) -> np.ndarray:
        """Cold start with a few favourite genres."""
        content = minmax(self.content.score_from_genres(genres))
        pop = minmax(self.popularity.scores_)
        return 0.7 * content + 0.3 * pop
