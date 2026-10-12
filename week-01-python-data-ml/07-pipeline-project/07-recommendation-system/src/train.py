"""Train, evaluate and save the recommender.

    python -m src.train
"""
import joblib
import pandas as pd

from src.baselines import PopularityRecommender, RandomRecommender
from src.collaborative import ItemBasedCF
from src.config import (LIKE_THRESHOLD, MIN_USER_RATINGS, MODELS_DIR, RANDOM_STATE,
                        REPORTS_DIR, TEST_FRACTION, TOP_K)
from src.content_based import ContentBasedRecommender
from src.data_loader import clean, filter_active_users, load_raw, split_per_user
from src.evaluate import compare_models
from src.hybrid import HybridRecommender
from src.tuning import tune_hybrid_weights


def main() -> None:
    # 1. load + clean + split
    ratings, movies = clean(*load_raw())
    ratings = filter_active_users(ratings, MIN_USER_RATINGS)
    train, test = split_per_user(ratings, TEST_FRACTION, RANDOM_STATE)
    print(f"Train: {len(train):,} ratings | Test: {len(test):,} ratings")

    # 2. choose hybrid blend weights on a validation split carved out of TRAIN
    weights, tuning_table = tune_hybrid_weights(train, movies, TOP_K, LIKE_THRESHOLD, RANDOM_STATE)
    print("\n=== Hybrid weight tuning (validation set) ===")
    print(tuning_table.round(3).to_string(index=False))
    print(f"Chosen weights: {weights}\n")

    # 3. fit every candidate on TRAIN only
    models = [
        RandomRecommender(RANDOM_STATE),
        PopularityRecommender(),
        ContentBasedRecommender(LIKE_THRESHOLD),
        ItemBasedCF(),
        HybridRecommender(**weights),
    ]
    for model in models:
        print(f"Fitting {model.name} ...")
        model.fit(train, movies)

    # 4. evaluate on TEST (touched once, at the very end)
    results = compare_models(models, test, k=TOP_K, like_threshold=LIKE_THRESHOLD)
    print("\n=== Model comparison ===")
    print(results.round(3).to_string())
    REPORTS_DIR.mkdir(exist_ok=True)
    results.round(4).to_csv(REPORTS_DIR / "model_comparison.csv")
    tuning_table.round(4).to_csv(REPORTS_DIR / "hybrid_weight_tuning.csv", index=False)

    # 5. refit the chosen model on ALL ratings and save it for inference
    final = HybridRecommender(**weights).fit(ratings, movies)
    MODELS_DIR.mkdir(exist_ok=True)
    joblib.dump(final, MODELS_DIR / "hybrid_recommender.joblib")
    print(f"\nSaved final model -> {MODELS_DIR / 'hybrid_recommender.joblib'}")


if __name__ == "__main__":
    main()
