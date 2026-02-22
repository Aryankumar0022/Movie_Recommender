import streamlit as st
import pandas as pd
import numpy as np
import requests
import re
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# ==========================================================
# 🔴 INSERT YOUR OMDb API KEY HERE
# ==========================================================
OMDB_API_KEY = "68843150"

# ==========================================================
# PAGE CONFIG
# ==========================================================
st.set_page_config(
    page_title="Netflix Recommender",
    layout="wide"
)

st.title("🎬 Netflix-Style Movie Recommender")

# ==========================================================
# LOAD DATA
# ==========================================================
@st.cache_data
def load_data():
    return pd.read_csv("ml-latest-small/movies.csv")

movies = load_data()

# ==========================================================
# CLEAN TITLE (Remove year)
# ==========================================================
def clean_title(title):
    return re.sub(r"\(\d{4}\)", "", title).strip()

# ==========================================================
# POSTER FUNCTION (FIXED)
# ==========================================================
@st.cache_data
def get_poster(title):

    clean = clean_title(title)

    url = f"https://www.omdbapi.com/?t={clean}&apikey={OMDB_API_KEY}"

    try:
        r = requests.get(
            url,
            headers={"User-Agent": "Mozilla/5.0"},
            timeout=5
        )
        data = r.json()

        if data.get("Response") == "True":
            return data.get("Poster")

    except:
        pass

    # Fallback image
    return "https://via.placeholder.com/300x445?text=No+Poster"

# ==========================================================
# CONTENT MODEL
# ==========================================================
movies["genres"] = movies["genres"].str.replace("|", " ")

tfidf = TfidfVectorizer(stop_words="english")
tfidf_matrix = tfidf.fit_transform(movies["genres"])

# ==========================================================
# ⭐ RATE MOVIES
# ==========================================================
st.header("⭐ Rate Movies")

sample = movies.sample(12, random_state=42)
cols = st.columns(4)

user_ratings = {}

for i, (_, row) in enumerate(sample.iterrows()):

    with cols[i % 4]:

        poster = get_poster(row["title"])
        st.image(poster, use_container_width=True)

        st.write(row["title"])

        rating = st.slider(
            "Rating",
            0.0, 5.0, 0.0, 0.5,
            key=int(row["movieId"])
        )

        if rating > 0:
            user_ratings[row["movieId"]] = rating

# ==========================================================
# 🔥 RECOMMEND BUTTON
# ==========================================================
if st.button("🔥 Recommend Movies"):

    if len(user_ratings) == 0:
        st.warning("Rate at least one movie.")
    else:

        movie_indices = movies.set_index("movieId")

        user_profile = np.zeros(tfidf_matrix.shape[1])

        for movie_id, rating in user_ratings.items():
            idx = movie_indices.index.get_loc(movie_id)
            user_profile += tfidf_matrix[idx].toarray().flatten() * rating

        scores = cosine_similarity([user_profile], tfidf_matrix).flatten()

        # Remove already rated movies
        rated_indices = [
            movie_indices.index.get_loc(mid)
            for mid in user_ratings.keys()
        ]
        scores[rated_indices] = -1

        top_indices = scores.argsort()[::-1][:12]

        st.header("🎯 Recommended For You")

        rec_cols = st.columns(4)

        for i, idx in enumerate(top_indices):

            with rec_cols[i % 4]:

                title = movies.iloc[idx]["title"]

                poster = get_poster(title)
                st.image(poster, use_container_width=True)

                st.write(title)