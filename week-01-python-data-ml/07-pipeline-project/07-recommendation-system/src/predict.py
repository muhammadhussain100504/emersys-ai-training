"""Inference: get recommendations from the saved model.

    python -m src.predict --user 7 --k 10
    python -m src.predict --similar "Movie 0042" --k 5
    python -m src.predict --genres "Action,Sci-Fi" --k 10     # brand-new user
"""
import argparse

import joblib
import numpy as np
import pandas as pd

from src.config import MODELS_DIR


def load_model(path=MODELS_DIR / "hybrid_recommender.joblib"):
    return joblib.load(path)


def top_k_from_scores(model, scores: np.ndarray, k: int) -> pd.DataFrame:
    top = np.argsort(-scores)[:k]
    out = model.movies.iloc[top][["movieId", "title", "genres"]].copy()
    out["score"] = scores[top]
    return out.reset_index(drop=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Movie recommender")
    parser.add_argument("--user", type=int, help="existing user id")
    parser.add_argument("--similar", type=str, help="part of a movie title")
    parser.add_argument("--genres", type=str, help="comma-separated favourite genres (new user)")
    parser.add_argument("--k", type=int, default=10)
    args = parser.parse_args()

    model = load_model()
    pd.set_option("display.width", 120, "display.max_colwidth", 60)

    if args.user is not None:
        kind = "personalised" if model.has_user(args.user) else "popular (new user fallback)"
        print(f"Top {args.k} for user {args.user} [{kind}]")
        print(model.recommend(args.user, k=args.k).to_string(index=False))
    elif args.similar:
        movie_id = model.find_movie(args.similar)
        if movie_id is None:
            raise SystemExit(f"No movie found matching '{args.similar}'")
        title = model.movies.loc[model.movies.movieId == movie_id, "title"].iloc[0]
        print(f"Because you liked {title}:")
        print(model.content.similar_items(movie_id, k=args.k).to_string(index=False))
    elif args.genres:
        genres = [g for g in args.genres.split(",") if g.strip()]
        scores = model.score_new_user(genres)
        print(f"Top {args.k} for a new user who likes {genres}")
        print(top_k_from_scores(model, scores, args.k).to_string(index=False))
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
