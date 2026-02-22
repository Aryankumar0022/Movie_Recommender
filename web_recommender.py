import streamlit as st
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# ---------------------------------------------------
# PAGE SETTINGS
# ---------------------------------------------------

st.set_page_config(
    page_title="Netflix-Style Recommender",
    layout="wide"
)

st.title("🎬 Netflix-Style Movie Recommender")

# ---------------------------------------------------
# LOAD DATA
# ---------------------------------------------------

@st.cache_data
def load_data():
    movies = pd.read_csv("ml-latest-small/movies.csv")
    ratings = pd.read_csv("ml-latest-small/ratings.csv")
    return movies, ratings

movies, ratings = load_data()

# ---------------------------------------------------
# CONTENT MODEL
# ---------------------------------------------------

movies["genres"] = movies["genres"].str.replace("|", " ")

tfidf = TfidfVectorizer(stop_words="english")
tfidf_matrix = tfidf.fit_transform(movies["genres"])

# ---------------------------------------------------
# USER RATING SECTION
# ---------------------------------------------------

st.header("⭐ Rate Some Movies")

sample_movies = movies.sample(20, random_state=42)

user_ratings = {}

for _, row in sample_movies.iterrows():
    rating = st.slider(
        row["title"],
        0.0,
        5.0,
        0.0,
        0.5
    )
    
    if rating > 0:
        user_ratings[row["movieId"]] = rating

# ---------------------------------------------------
# RECOMMEND BUTTON
# ---------------------------------------------------

if st.button("🔥 Get Recommendations"):

    if len(user_ratings) == 0:
        st.warning("Please rate at least one movie.")
    else:

        # Build user profile
        movie_indices = movies.set_index("movieId")
        user_profile = np.zeros(tfidf_matrix.shape[1])

        for movie_id, rating in user_ratings.items():
            idx = movie_indices.index.get_loc(movie_id)
            user_profile += tfidf_matrix[idx].toarray().flatten() * rating

        # Similarity scores
        scores = cosine_similarity(
            [user_profile],
            tfidf_matrix
        ).flatten()

        # Remove watched movies
        rated_indices = [
            movie_indices.index.get_loc(mid)
            for mid in user_ratings.keys()
        ]

        scores[rated_indices] = -1

        # Top recommendations
        top_indices = scores.argsort()[::-1][:10]

        st.header("🎯 Recommended For You")

        for idx in top_indices:
            st.write("👉", movies.iloc[idx]["title"])