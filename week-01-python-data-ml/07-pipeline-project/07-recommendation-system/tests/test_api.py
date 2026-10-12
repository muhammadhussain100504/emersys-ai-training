"""API tests. Run with:  python -m pytest -q"""
import pytest
from fastapi.testclient import TestClient

from src import api
from src.data_loader import clean, filter_active_users, load_raw
from src.hybrid import HybridRecommender


@pytest.fixture(scope="module")
def client():
    ratings, movies = clean(*load_raw())
    ratings = filter_active_users(ratings, 5)
    api.state["model"] = HybridRecommender().fit(ratings, movies)   # no joblib file needed
    yield TestClient(api.app)       # no `with` => startup (file loading) is skipped
    api.state.clear()


def test_health(client):
    assert client.get("/health").json() == {"status": "ok", "model_loaded": True}


def test_recommend_existing_user(client):
    r = client.get("/recommend/1", params={"k": 5})
    body = r.json()
    assert r.status_code == 200
    assert body["personalised"] is True and len(body["recommendations"]) == 5
    assert {"movieId", "title", "genres", "score"} <= body["recommendations"][0].keys()


def test_recommend_unknown_user_gets_popular_list(client):
    body = client.get("/recommend/999999").json()
    assert body["personalised"] is False and len(body["recommendations"]) == 10


def test_k_is_validated(client):
    assert client.get("/recommend/1", params={"k": 0}).status_code == 422
    assert client.get("/recommend/1", params={"k": 500}).status_code == 422


def test_similar_found_and_not_found(client):
    assert client.get("/similar", params={"title": "Movie 0042", "k": 3}).status_code == 200
    assert client.get("/similar", params={"title": "zzzz-no-such"}).status_code == 404


def test_new_user_genres(client):
    r = client.post("/recommend/new-user", json={"genres": ["Action", "Sci-Fi"], "k": 3})
    assert r.status_code == 200 and len(r.json()) == 3


def test_new_user_unknown_genre_rejected(client):
    r = client.post("/recommend/new-user", json={"genres": ["Nonsense"]})
    assert r.status_code == 422


def test_model_not_loaded_returns_503():
    saved = api.state.copy()
    api.state.clear()
    try:
        assert TestClient(api.app).get("/recommend/1").status_code == 503
    finally:
        api.state.update(saved)