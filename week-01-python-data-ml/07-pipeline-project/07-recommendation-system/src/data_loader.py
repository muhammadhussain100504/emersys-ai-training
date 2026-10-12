"""Loading, cleaning and splitting the ratings data."""
from pathlib import Path

import pandas as pd

from src.config import DATA_DIR


def load_raw(data_dir: Path = DATA_DIR) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Read ratings.csv and movies.csv from `data_dir`."""
    ratings_path = data_dir / "ratings.csv"
    movies_path = data_dir / "movies.csv"
    if not ratings_path.exists() or not movies_path.exists():
        raise FileNotFoundError(
            f"Expected ratings.csv and movies.csv in {data_dir}. "
            "Download MovieLens (ml-latest-small) or run: python scripts/make_sample_data.py"
        )
    ratings = pd.read_csv(ratings_path)
    movies = pd.read_csv(movies_path)
    return ratings, movies


def clean(ratings: pd.DataFrame, movies: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Remove bad rows: missing values, duplicates, invalid ratings, unknown movies."""
    movies = movies.drop_duplicates(subset="movieId").copy()
    movies["genres"] = movies["genres"].fillna("")

    ratings = ratings.dropna(subset=["userId", "movieId", "rating"])
    ratings = ratings.drop_duplicates(subset=["userId", "movieId"], keep="last")
    ratings = ratings[ratings["rating"].between(0.5, 5.0)]
    ratings = ratings[ratings["movieId"].isin(movies["movieId"])]
    return ratings.reset_index(drop=True), movies.reset_index(drop=True)


def filter_active_users(ratings: pd.DataFrame, min_ratings: int) -> pd.DataFrame:
    """Keep only users with enough ratings to be split into train/test."""
    counts = ratings.groupby("userId")["movieId"].transform("count")
    return ratings[counts >= min_ratings].reset_index(drop=True)


def split_per_user(
    ratings: pd.DataFrame, test_fraction: float, seed: int
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Hold out a random share of EACH user's ratings as the test set.

    A normal train_test_split could put all of one user's ratings in train
    and none in test. Splitting per user guarantees every user is represented
    in both sets, which is what a recommender evaluation needs.
    """
    test = ratings.groupby("userId").sample(frac=test_fraction, random_state=seed)
    train = ratings.drop(index=test.index)
    return train.reset_index(drop=True), test.reset_index(drop=True)
