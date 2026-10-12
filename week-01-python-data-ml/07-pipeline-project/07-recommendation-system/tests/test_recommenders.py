"""Run with:  pytest -q"""
import numpy as np
import pytest

from src.baselines import PopularityRecommender
from src.collaborative import ItemBasedCF
from src.content_based import ContentBasedRecommender
from src.data_loader import clean, filter_active_users, load_raw, split_per_user
from src.hybrid import HybridRecommender


@pytest.fixture(scope="module")
def data():
    ratings, movies = clean(*load_raw())
    ratings = filter_active_users(ratings, 5)
    train, test = split_per_user(ratings, 0.2, 42)
    return train, test, movies


@pytest.mark.parametrize("cls", [PopularityRecommender, ContentBasedRecommender,
                                 ItemBasedCF, HybridRecommender])
def test_recommend_shape_and_no_seen_items(cls, data):
    train, _, movies = data
    model = cls().fit(train, movies)
    user = int(train["userId"].iloc[0])
    recs = model.recommend(user, k=10)
    assert len(recs) == 10
    assert recs["movieId"].is_unique
    assert not set(recs["movieId"]) & model.seen[user]       # never re-recommend
    assert (np.diff(recs["score"].to_numpy()) <= 1e-12).all()  # sorted best -> worst


def test_split_has_no_overlap(data):
    train, test, _ = data
    pairs_train = set(zip(train.userId, train.movieId))
    pairs_test = set(zip(test.userId, test.movieId))
    assert not pairs_train & pairs_test


def test_cold_start_user_gets_popular_list(data):
    train, _, movies = data
    model = HybridRecommender().fit(train, movies)
    assert not model.has_user(10**9)
    pop = PopularityRecommender().fit(train, movies).recommend(10**9, k=5)
    assert list(model.recommend(10**9, k=5)["movieId"]) == list(pop["movieId"])
