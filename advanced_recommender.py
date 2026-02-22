import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

print("Loading dataset...")

movies = pd.read_csv("ml-latest-small/movies.csv")
ratings = pd.read_csv("ml-latest-small/ratings.csv")

# ---------------------------------------
# STEP 1 — PREPARE CONTENT DATA
# ---------------------------------------

movies["genres"] = movies["genres"].str.replace("|", " ")

tfidf = TfidfVectorizer(stop_words="english")
tfidf_matrix = tfidf.fit_transform(movies["genres"])

cosine_sim = cosine_similarity(tfidf_matrix, tfidf_matrix)

print("Content similarity ready.")


# ---------------------------------------
# STEP 2 — LET USER RATE MOVIES
# ---------------------------------------

user_ratings = {}

print("\nRate some movies (0.5 to 5). Type 'done' to finish.\n")

sample_movies = movies.sample(20, random_state=42)

for _, row in sample_movies.iterrows():

    title = row["title"]

    rating = input(f"Rate '{title}': ")

    if rating.lower() == "done":
        break

    try:
        rating = float(rating)
        if 0.5 <= rating <= 5:
            user_ratings[row["movieId"]] = rating
    except:
        print("Invalid rating.")


if len(user_ratings) == 0:
    print("No ratings provided.")
    exit()


# ---------------------------------------
# STEP 3 — BUILD USER PROFILE
# ---------------------------------------

movie_indices = movies.set_index("movieId")

user_profile = np.zeros(tfidf_matrix.shape[1])

for movie_id, rating in user_ratings.items():

    idx = movie_indices.index.get_loc(movie_id)

    user_profile += tfidf_matrix[idx].toarray().flatten() * rating


# ---------------------------------------
# STEP 4 — SCORE ALL MOVIES
# ---------------------------------------

scores = cosine_similarity(
    [user_profile],
    tfidf_matrix
).flatten()

# Remove already rated movies
rated_indices = [
    movie_indices.index.get_loc(mid)
    for mid in user_ratings.keys()
]

scores[rated_indices] = -1


# ---------------------------------------
# STEP 5 — TOP RECOMMENDATIONS
# ---------------------------------------

top_indices = scores.argsort()[::-1][:10]

print("\n🔥 YOUR PERSONAL RECOMMENDATIONS:\n")

for idx in top_indices:
    print(movies.iloc[idx]["title"])