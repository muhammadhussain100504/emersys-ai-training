"""Exploratory data analysis: understand the data before modelling.

    python -m src.eda
"""
import matplotlib
matplotlib.use("Agg")                      # draw to files, no window needed
import matplotlib.pyplot as plt
import pandas as pd

from src.config import REPORTS_DIR
from src.data_loader import clean, load_raw


def main() -> None:
    ratings, movies = clean(*load_raw())
    REPORTS_DIR.mkdir(exist_ok=True)

    n_users, n_movies = ratings["userId"].nunique(), ratings["movieId"].nunique()
    sparsity = 1 - len(ratings) / (n_users * n_movies)
    print(f"Ratings: {len(ratings):,} | users: {n_users:,} | movies: {n_movies:,}")
    print(f"Matrix sparsity: {sparsity:.1%} of user-movie pairs have NO rating")
    print(ratings["rating"].describe().round(2))

    fig, axes = plt.subplots(2, 2, figsize=(11, 8))

    ratings["rating"].value_counts().sort_index().plot(kind="bar", ax=axes[0, 0])
    axes[0, 0].set_title("Rating distribution")
    axes[0, 0].set_xlabel("Stars"); axes[0, 0].set_ylabel("Count")

    ratings.groupby("userId").size().plot(kind="hist", bins=40, ax=axes[0, 1])
    axes[0, 1].set_title("Ratings per user")
    axes[0, 1].set_xlabel("Number of ratings")

    ratings.groupby("movieId").size().plot(kind="hist", bins=40, ax=axes[1, 0], log=True)
    axes[1, 0].set_title("Ratings per movie (log scale) - the long tail")
    axes[1, 0].set_xlabel("Number of ratings")

    genre_counts = movies["genres"].str.split("|").explode().value_counts().head(12)
    genre_counts.sort_values().plot(kind="barh", ax=axes[1, 1])
    axes[1, 1].set_title("Movies per genre")

    plt.tight_layout()
    out = REPORTS_DIR / "eda_overview.png"
    plt.savefig(out, dpi=140)
    plt.close()
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
