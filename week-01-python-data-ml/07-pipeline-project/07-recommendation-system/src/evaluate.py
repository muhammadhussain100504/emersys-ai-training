"""Ranking metrics for recommenders: Precision@K, Recall@K, HitRate@K, Coverage."""
import numpy as np
import pandas as pd

from src.base import BaseRecommender


def evaluate_model(
    model: BaseRecommender,
    test: pd.DataFrame,
    k: int = 10,
    like_threshold: float = 4.0,
    max_users: int | None = 300,
    seed: int = 42,
) -> dict:
    """Score one model on held-out ratings.

    For each user: relevant = test movies rated >= like_threshold.
    We recommend k movies (excluding train ones) and count how many are relevant.
    """
    relevant = test[test["rating"] >= like_threshold].groupby("userId")["movieId"].apply(set)
    users = [u for u in relevant.index if model.has_user(u)]
    if max_users and len(users) > max_users:
        users = list(np.random.default_rng(seed).choice(users, size=max_users, replace=False))

    precisions, recalls, hits, recommended = [], [], [], set()
    for user in users:
        recs = set(model.recommend(user, k=k)["movieId"])
        n_hit = len(recs & relevant[user])
        precisions.append(n_hit / k)
        recalls.append(n_hit / len(relevant[user]))
        hits.append(float(n_hit > 0))
        recommended |= recs

    return {
        "model": model.name,
        f"precision@{k}": float(np.mean(precisions)),
        f"recall@{k}": float(np.mean(recalls)),
        f"hit_rate@{k}": float(np.mean(hits)),
        "coverage": len(recommended) / len(model.movie_ids),
        "users_evaluated": len(users),
    }


def compare_models(models: list[BaseRecommender], test: pd.DataFrame, **kwargs) -> pd.DataFrame:
    rows = [evaluate_model(m, test, **kwargs) for m in models]
    return pd.DataFrame(rows).set_index("model")
