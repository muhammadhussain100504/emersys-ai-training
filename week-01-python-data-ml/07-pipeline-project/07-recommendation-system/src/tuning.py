"""Pick the hybrid blend weights using a VALIDATION split (never the test set)."""
import pandas as pd

from src.data_loader import split_per_user
from src.evaluate import evaluate_model
from src.hybrid import HybridRecommender

# (w_cf, w_content, w_pop) combinations to try
WEIGHT_GRID = [
    (1.0, 0.0, 0.0), (0.8, 0.1, 0.1), (0.8, 0.0, 0.2), (0.8, 0.2, 0.0),
    (0.7, 0.2, 0.1), (0.7, 0.0, 0.3), (0.6, 0.2, 0.2), (0.6, 0.0, 0.4),
    (0.5, 0.3, 0.2), (0.5, 0.1, 0.4), (0.4, 0.2, 0.4),
]


def tune_hybrid_weights(train: pd.DataFrame, movies: pd.DataFrame, k: int,
                        like_threshold: float, seed: int):
    """Carve a validation set out of `train`, fit once, then try every weight combo.

    The component models (popularity / content / CF) are fitted a single time;
    only the blend weights change between trials, so this is cheap.
    """
    sub_train, validation = split_per_user(train, test_fraction=0.2, seed=seed)
    model = HybridRecommender().fit(sub_train, movies)

    rows = []
    for w_cf, w_content, w_pop in WEIGHT_GRID:
        model.w_cf, model.w_content, model.w_pop = w_cf, w_content, w_pop
        res = evaluate_model(model, validation, k=k, like_threshold=like_threshold,
                             max_users=200, seed=seed)
        rows.append({"w_cf": w_cf, "w_content": w_content, "w_pop": w_pop,
                     f"recall@{k}": res[f"recall@{k}"], f"precision@{k}": res[f"precision@{k}"]})
    table = pd.DataFrame(rows).sort_values(f"recall@{k}", ascending=False).reset_index(drop=True)
    best = table.iloc[0]
    weights = {"w_cf": float(best.w_cf), "w_content": float(best.w_content), "w_pop": float(best.w_pop)}
    return weights, table
