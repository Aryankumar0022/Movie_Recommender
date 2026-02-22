import pandas as pd
import numpy as np
from scipy.sparse import csr_matrix
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

print("Loading datasets...")

movies = pd.read_csv("ml-latest-small/movies.csv")
ratings = pd.read_csv("ml-latest-small/ratings.csv")

# ======================================================
# PART 1 — COLLABORATIVE FILTERING (SVD)
# ======================================================

print("Training collaborative filtering model...")

user_item = ratings.pivot(
    index="userId",
    columns="movieId",
    values="rating"
).fillna(0)

sparse_matrix = csr_matrix(user_item.values)

svd = TruncatedSVD(n_components=50, random_state=42)

user_features = svd.fit_transform(sparse_matrix)
item_features = svd.components_

user_mapper = {user: i for i, user in enumerate(user_item.index)}
movie_mapper = {movie: i for i, movie in enumerate(user_item.columns)}

# ======================================================
# PART 2 — CONTENT-BASED FILTERING
# ======================================================

print("Preparing content model...")

movies["genres"] = movies["genres"].str.replace("|", " ")

tfidf = TfidfVectorizer(stop_words="english")
tfidf_matrix = tfidf.fit_transform(movies["genres"])

content_sim = cosine_similarity(tfidf_matrix, tfidf_matrix)

movie_id_to_index = movies.set_index("movieId").index

# ======================================================
# PART 3 — GET PERSONAL RATINGS
# ======================================================

print("\nRate some movies to build your profile.")
print("Type 'done' when finished.\n")

sample = movies.sample(25, random_state=1)

user_ratings = {}

for _, row in sample.iterrows():

    title = row["title"]

    rating = input(f"Rate '{title}' (0.5–5): ")

    if rating.lower() == "done":
        break

    try:
        r = float(rating)
        if 0.5 <= r <= 5:
            user_ratings[row["movieId"]] = r
    except:
        print("Invalid input.")

if len(user_ratings) == 0:
    print("No ratings provided.")
    exit()

# ======================================================
# PART 4 — BUILD PERSONAL CONTENT PROFILE
# ======================================================

user_profile = np.zeros(tfidf_matrix.shape[1])

for movie_id, rating in user_ratings.items():

    idx = movie_id_to_index.get_loc(movie_id)

    user_profile += tfidf_matrix[idx].toarray().flatten() * rating

content_scores = cosine_similarity(
    [user_profile],
    tfidf_matrix
).flatten()

# ======================================================
# PART 5 — COLLABORATIVE PREDICTIONS
# ======================================================

def collaborative_score(movie_id):

    if movie_id not in movie_mapper:
        return 0

    movie_idx = movie_mapper[movie_id]

    # average predicted score across users
    score = np.mean(item_features[:, movie_idx])

    return score

collab_scores = np.array([
    collaborative_score(mid)
    for mid in movies["movieId"]
])

# ======================================================
# PART 6 — HYBRID SCORING
# ======================================================

# Combine both models
alpha = 0.6  # weight for collaborative
beta = 0.4   # weight for content

hybrid_scores = alpha * collab_scores + beta * content_scores

# Remove already rated movies
rated_indices = [
    movie_id_to_index.get_loc(mid)
    for mid in user_ratings.keys()
]

hybrid_scores[rated_indices] = -1

# ======================================================
# PART 7 — FINAL RECOMMENDATIONS
# ======================================================

top_n = 10
top_indices = hybrid_scores.argsort()[::-1][:top_n]

print("\n🔥 NETFLIX-STYLE RECOMMENDATIONS FOR YOU:\n")

for idx in top_indices:
    print(movies.iloc[idx]["title"])