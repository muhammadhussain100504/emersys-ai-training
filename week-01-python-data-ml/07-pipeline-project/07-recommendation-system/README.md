# Movie Recommendation System

Week 1 deliverable — EMERSYS Trainee AI Engineer training.

A recommendation system built with Python, Pandas, NumPy and scikit-learn. It combines
three approaches (popularity, content-based, collaborative filtering) into a **hybrid** model,
evaluates them against a random baseline with ranking metrics, saves the final model with
Joblib, and serves recommendations through a small inference script.

## Goal

Given a user's rating history, recommend movies they have not seen yet and show that the
recommendations are better than random guessing.

## Project Structure

```text
07-recommendation-system/
├── data/                      # ratings.csv, movies.csv (MovieLens format)
├── models/                    # saved model (hybrid_recommender.joblib)
├── reports/                   # EDA plot, model comparison, tuning results
├── scripts/make_sample_data.py   # synthetic dataset generator
├── src/
│   ├── config.py              # paths and constants
│   ├── data_loader.py         # load, clean, per-user train/test split
│   ├── base.py                # BaseRecommender (shared interface)
│   ├── baselines.py           # Random + Popularity recommenders
│   ├── content_based.py       # TF-IDF on genres + user profile
│   ├── collaborative.py       # item-based collaborative filtering
│   ├── hybrid.py              # weighted blend of the three
│   ├── tuning.py              # chooses blend weights on a validation split
│   ├── evaluate.py            # Precision@K, Recall@K, HitRate@K, Coverage
│   ├── eda.py                 # exploratory data analysis plots
│   ├── train.py               # full training + evaluation pipeline
│   └── predict.py             # inference CLI
└── tests/test_recommenders.py
```

## Setup

```bash
pip install -r requirements.txt
```

### Data

**Option A — real data (recommended for submission):** download *MovieLens Latest Small*
from https://grouplens.org/datasets/movielens/latest/ , unzip, and copy `ratings.csv` and
`movies.csv` into `data/`.

**Option B — synthetic data (runs immediately):**

```bash
python scripts/make_sample_data.py
```

## How to Run

Run all commands from the project root (the folder containing `src/`).

```bash
python -m src.eda            # explore the data, saves reports/eda_overview.png
python -m src.train          # tune, train, evaluate, save model
python -m pytest -q          # run tests

python -m src.predict --user 7 --k 10                  # existing user
python -m src.predict --similar "Toy Story" --k 5      # similar movies
python -m src.predict --genres "Action,Sci-Fi" --k 10  # brand-new user
```

## Workflow

```text
ratings.csv + movies.csv
        ↓ clean (duplicates, missing values, invalid ratings)
        ↓ keep users with >= 5 ratings
        ↓ per-user split: 80% train / 20% test
        ↓ tune hybrid weights on validation split (from train only)
        ↓ fit Random, Popularity, Content, Item-CF, Hybrid on train
        ↓ evaluate on test (Precision/Recall/HitRate@10, Coverage)
        ↓ refit hybrid on all data, save with Joblib
        ↓ predict.py loads the model and recommends
```

## Models

| Model | Idea | Handles new users? |
|---|---|---|
| Random | random movies (sanity baseline) | yes |
| Popularity | weighted (Bayesian) average rating | yes |
| Content-based | TF-IDF genre vectors, user profile, cosine similarity | only via `--genres` |
| Item-based CF | similar movies by how users rated them | no |
| Hybrid | `w_cf*CF + w_content*content + w_pop*popularity` | falls back to popularity |

## Results

Fill this table from `reports/model_comparison.csv` after running on your final dataset.

| Model | Precision@10 | Recall@10 | HitRate@10 | Coverage |
|---|---|---|---|---|
| Random | | | | |
| Popularity | | | | |
| Content-based | | | | |
| Item-based CF | | | | |
| Hybrid | | | | |

Example from the synthetic sample dataset (400 users, 600 movies): Hybrid reached
Precision@10 ≈ 0.07 and HitRate@10 ≈ 0.47 versus ≈ 0.01 and ≈ 0.09 for Random.

## Observations & Issues

- (Write your own: which model won, why, what surprised you.)

## What I Learned

- (Write your own: sparsity, cold start, leakage-free splitting, validation vs test.)

## Limitations & Next Steps

- Content features use genres only; adding year, tags or text descriptions would help.
- Item-CF computes similarities on demand, which is fine for small data but needs
  precomputed neighbours or approximate search at scale.
- Matrix factorization (SVD / ALS) is a natural next model.
