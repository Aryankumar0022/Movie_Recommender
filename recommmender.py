# ------------------------------
# MOVIE RECOMMENDATION SYSTEM
# Beginner Friendly Version
# ------------------------------

# Import libraries (tools we need)

import pandas as pd          # for reading data
import numpy as np           # for math operations
from scipy.sparse import csr_matrix  # memory-efficient matrix
from sklearn.decomposition import TruncatedSVD  # machine learning model
from sklearn.model_selection import train_test_split  # split data
from sklearn.metrics import mean_squared_error  # evaluation metric


# ------------------------------
# STEP 1 — LOAD DATA
# ------------------------------

print("Loading dataset...")

ratings = pd.read_csv("ml-latest-small/ratings.csv")
movies = pd.read_csv("ml-latest-small/movies.csv")

print("Ratings shape:", ratings.shape)
print("Movies shape:", movies.shape)


# ------------------------------
# STEP 2 — SPLIT INTO TRAIN & TEST
# ------------------------------

train, test = train_test_split(ratings, test_size=0.2, random_state=42)

print("Training data:", train.shape)
print("Testing data:", test.shape)


# ------------------------------
# STEP 3 — CREATE USER-ITEM MATRIX
# ------------------------------

# Get unique users and movies from training data
user_ids = train["userId"].unique()
movie_ids = train["movieId"].unique()

# Create mapping (ID → index)
user_mapper = {user: idx for idx, user in enumerate(user_ids)}
movie_mapper = {movie: idx for idx, movie in enumerate(movie_ids)}

# Total numbers
num_users = len(user_mapper)
num_movies = len(movie_mapper)

# Convert userId/movieId into row/column indices
rows = train["userId"].map(user_mapper)
cols = train["movieId"].map(movie_mapper)

# Create sparse matrix
user_item_matrix = csr_matrix(
    (train["rating"], (rows, cols)),
    shape=(num_users, num_movies)
)

print("User-Item Matrix shape:", user_item_matrix.shape)


# ------------------------------
# STEP 4 — TRAIN MODEL (SVD)
# ------------------------------

print("Training model...")

svd = TruncatedSVD(n_components=20, random_state=42)

# Learn user features
user_features = svd.fit_transform(user_item_matrix)

# Learn movie features
item_features = svd.components_

print("Model training complete.")


# ------------------------------
# STEP 5 — PREDICTION FUNCTION
# ------------------------------

def predict_rating(user_id, movie_id):

    # If user or movie not in training data
    if user_id not in user_mapper or movie_id not in movie_mapper:
        return 3.5  # default average rating

    user_idx = user_mapper[user_id]
    movie_idx = movie_mapper[movie_id]

    # Dot product = predicted rating
    prediction = np.dot(
        user_features[user_idx],
        item_features[:, movie_idx]
    )

    # Keep rating within valid range
    prediction = np.clip(prediction, 0.5, 5.0)

    return prediction


# ------------------------------
# STEP 6 — EVALUATE MODEL (RMSE)
# ------------------------------

predictions = []
actuals = []

for _, row in test.iterrows():

    pred = predict_rating(row["userId"], row["movieId"])

    predictions.append(pred)
    actuals.append(row["rating"])

rmse = np.sqrt(mean_squared_error(actuals, predictions))

print("Model RMSE:", round(rmse, 4))


# ------------------------------
# STEP 7 — RECOMMEND MOVIES
# ------------------------------

reverse_movie_mapper = {v: k for k, v in movie_mapper.items()}


def recommend_movies(user_id, top_n=5):

    if user_id not in user_mapper:
        print("User not found.")
        return

    user_idx = user_mapper[user_id]

    # Predicted scores for all movies
    scores = np.dot(user_features[user_idx], item_features)

    # Movies already watched
    watched = ratings[ratings["userId"] == user_id]["movieId"].values

    recommendations = []

    for idx in np.argsort(scores)[::-1]:

        movie_id = reverse_movie_mapper.get(idx)

        if movie_id not in watched:

            title = movies[movies["movieId"] == movie_id]["title"].values[0]

            recommendations.append(title)

        if len(recommendations) >= top_n:
            break

    print("\nTop Recommendations:")
    for movie in recommendations:
        print(movie)


# ------------------------------
# STEP 8 — INTERACTIVE MODE
# ------------------------------

while True:

    user_input = input("\nEnter userId (1-610) or 'exit': ")

    if user_input.lower() == "exit":
        break

    try:
        user_id = int(user_input)
        recommend_movies(user_id)

    except:
        print("Invalid input.")