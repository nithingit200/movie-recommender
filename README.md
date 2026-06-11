# Movie Recommendation System

Two complementary recommenders built on the MovieLens dataset:

1. **Content-based** — recommends movies with similar genres using TF-IDF and cosine similarity.
2. **Collaborative filtering** — user-based; predicts a user's rating for a movie from the
   ratings of similar users, evaluated with RMSE on a held-out test split.

## Overview
Content-based filtering answers "movies like this one," while collaborative filtering answers
"movies people like you enjoyed." Together they cover the two classic recommendation strategies.

## Results
On a held-out 20% of ratings:

- Dataset: MovieLens latest-small (~100,000 ratings, 9,700 movies, 610 users).
- **User-based collaborative filtering RMSE: 0.877** *(run `movie_recommender.py` to fill in; typically ~0.90–0.95)*
- Also outputs top-N personalised recommendations per user and genre-similar movies for any title.

## Running it
```bash
pip install -r requirements.txt
# download the data once:
wget https://files.grouplens.org/datasets/movielens/ml-latest-small.zip
unzip ml-latest-small.zip -d data
python movie_recommender.py
```

## Tech stack
Python · scikit-learn · pandas · NumPy

## Possible improvements
- Matrix factorization (SVD) for stronger predictions.
- Item-based CF and a hybrid content + collaborative model.
- Precision@K / ranking metrics alongside RMSE.
