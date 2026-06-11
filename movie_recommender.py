"""
movie_recommender.py — Movie Recommendation System
--------------------------------------------------
Two recommenders on the MovieLens dataset:
  1. Content-based — find movies with similar genres (TF-IDF + cosine similarity).
  2. Collaborative filtering — user-based; predicts ratings from similar users
     and is evaluated with RMSE on a held-out test split.

DATASET: MovieLens "latest-small" (~100k ratings, 9,700 movies, 610 users).
  In Colab / locally, download once:
    wget https://files.grouplens.org/datasets/movielens/ml-latest-small.zip
    unzip ml-latest-small.zip -d data
  (gives data/ml-latest-small/movies.csv and ratings.csv)
  Alternative: Kaggle dataset "MovieLens Small".

RUN:
  pip install -r requirements.txt
  python movie_recommender.py
"""
import os
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel, cosine_similarity
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error

DATA_DIR = os.path.join("data", "ml-latest-small")


def load_data():
    movies = pd.read_csv(os.path.join(DATA_DIR, "movies.csv"))
    ratings = pd.read_csv(os.path.join(DATA_DIR, "ratings.csv"))
    print(f"Loaded {len(movies)} movies, {len(ratings)} ratings, "
          f"{ratings.userId.nunique()} users")
    return movies, ratings


# ---------- 1. CONTENT-BASED (genre similarity) ----------
def content_based(movies, query, topn=10):
    tfidf = TfidfVectorizer(token_pattern=r"[^|]+")          # genres are pipe-separated
    X = tfidf.fit_transform(movies["genres"].fillna("(none)"))
    hits = movies[movies["title"].str.contains(query, case=False, regex=False)]
    if hits.empty:
        print(f"\n(content) no movie matching '{query}'")
        return
    i = hits.index[0]
    sims = linear_kernel(X[i], X).ravel()
    order = [j for j in sims.argsort()[::-1] if j != i][:topn]
    print(f"\nContent-based — movies similar to '{movies.loc[i, 'title']}':")
    for j in order:
        print(f"   {movies.loc[j, 'title']}  [{movies.loc[j, 'genres']}]")


# ---------- 2. COLLABORATIVE FILTERING (user-based) + RMSE ----------
def collaborative_filtering(ratings):
    train, test = train_test_split(ratings, test_size=0.2, random_state=42)
    R = train.pivot_table(index="userId", columns="movieId", values="rating")
    users, cols = list(R.index), list(R.columns)
    mask = R.notna().values.astype(float)
    means = np.nan_to_num(R.mean(axis=1).values)             # each user's average rating
    Rd = (R.fillna(0).values - means[:, None]) * mask        # mean-centred ratings

    S = cosine_similarity(Rd)                                # user-user similarity
    np.fill_diagonal(S, 0)
    num = S @ Rd                                             # weighted neighbour ratings
    den = np.abs(S) @ mask                                   # normaliser
    den[den == 0] = 1e-9
    P = means[:, None] + num / den                           # predicted rating matrix

    uidx = {u: k for k, u in enumerate(users)}
    midx = {m: k for k, m in enumerate(cols)}
    preds, actual = [], []
    for u, m, rt in zip(test.userId, test.movieId, test.rating):
        if u in uidx and m in midx:
            preds.append(np.clip(P[uidx[u], midx[m]], 0.5, 5.0))
            actual.append(rt)
    rmse = mean_squared_error(actual, preds) ** 0.5
    print(f"\nCollaborative filtering — RMSE on {len(preds):,} held-out ratings: {rmse:.3f}")
    return rmse, P, users, cols


def top_for_user(P, users, cols, movies, ratings, user_id, topn=10):
    if user_id not in users:
        return
    u = users.index(user_id)
    seen = set(ratings[ratings.userId == user_id].movieId)
    scores = [(cols[j], P[u, j]) for j in range(len(cols)) if cols[j] not in seen]
    scores.sort(key=lambda x: x[1], reverse=True)
    title = dict(zip(movies.movieId, movies.title))
    print(f"\nTop {topn} recommendations for user {user_id}:")
    for mid, sc in scores[:topn]:
        print(f"   {title.get(mid, mid)}  (predicted {sc:.2f})")


def main():
    movies, ratings = load_data()
    rmse, P, users, cols = collaborative_filtering(ratings)
    top_for_user(P, users, cols, movies, ratings, user_id=1)
    content_based(movies, "Toy Story")
    print(f"\nDONE. Collaborative-filtering RMSE = {rmse:.3f}")


if __name__ == "__main__":
    main()
