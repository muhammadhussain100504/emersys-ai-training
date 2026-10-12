"""FastAPI service that serves recommendations from the saved model.

Run (from the project root, after `python -m src.train`):

    python -m uvicorn src.api:app --reload

Then open http://127.0.0.1:8000/docs for the interactive Swagger UI.
"""
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, HTTPException, Query
from pydantic import BaseModel, Field

from src.config import MODELS_DIR
from src.predict import load_model, top_k_from_scores

MODEL_PATH = MODELS_DIR / "hybrid_recommender.joblib"
state: dict = {}          # holds the loaded model for the lifetime of the app


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load the model ONCE at startup (loading per request would be very slow)."""
    if MODEL_PATH.exists():
        state["model"] = load_model(MODEL_PATH)
    yield
    state.clear()


app = FastAPI(title="Movie Recommender API", version="0.1.0", lifespan=lifespan)


# ---------- response / request schemas (validated + shown in /docs) ----------
class Movie(BaseModel):
    movieId: int
    title: str
    genres: str
    score: float


class SimilarMovie(BaseModel):
    movieId: int
    title: str
    genres: str
    similarity: float


class RecommendationResponse(BaseModel):
    user_id: int
    personalised: bool            # False => new user, we returned the popular list
    recommendations: list[Movie]


class NewUserRequest(BaseModel):
    genres: list[str] = Field(min_length=1, examples=[["Action", "Sci-Fi"]])
    k: int = Field(10, ge=1, le=50)


def get_model():
    model = state.get("model")
    if model is None:
        raise HTTPException(503, "Model not loaded. Run `python -m src.train` first.")
    return model


# ---------- endpoints ----------
@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": "model" in state}


@app.get("/recommend/{user_id}", response_model=RecommendationResponse)
def recommend(user_id: int, k: int = Query(10, ge=1, le=50), model=Depends(get_model)):
    """Top-k movies for an existing user; unknown users get the popular list."""
    recs = model.recommend(user_id, k=k)
    return {
        "user_id": user_id,
        "personalised": model.has_user(user_id),
        "recommendations": recs.to_dict(orient="records"),
    }


@app.get("/similar", response_model=list[SimilarMovie])
def similar(title: str = Query(min_length=2), k: int = Query(10, ge=1, le=50),
            model=Depends(get_model)):
    """Movies similar to the first title containing `title` (case-insensitive)."""
    movie_id = model.find_movie(title)
    if movie_id is None:
        raise HTTPException(404, f"No movie title contains '{title}'")
    return model.content.similar_items(movie_id, k=k).to_dict(orient="records")


@app.post("/recommend/new-user", response_model=list[Movie])
def recommend_new_user(body: NewUserRequest, model=Depends(get_model)):
    """Cold start: a brand-new user tells us which genres they like."""
    vocab = model.content.vectorizer_.vocabulary_
    known = [g for g in body.genres if g.strip().replace("-", "_").lower() in vocab]
    if not known:
        raise HTTPException(422, f"None of those genres are known. Known genres: {sorted(vocab)}")
    scores = model.score_new_user(known)
    return top_k_from_scores(model, scores, body.k).to_dict(orient="records")