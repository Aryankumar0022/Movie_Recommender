import streamlit as st
import pandas as pd
import numpy as np
import requests
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# =========================
# 🔑 YOUR OMDb API KEY
# =========================
API_KEY = "68843150"

# =========================
# PAGE CONFIG
# =========================
st.set_page_config(layout="wide")

# =========================
# 🎨 NETFLIX CSS
# =========================
st.markdown("""
<style>

body {
    background-color: #141414;
    color: white;
}

.title {
    font-size: 48px;
    font-weight: bold;
    color: #e50914;
    text-align: center;
    margin-bottom: 30px;
}

.section {
    font-size: 28px;
    margin-top: 40px;
    margin-bottom: 10px;
}

.movie-card {
    transition: transform 0.3s;
}

.movie-card:hover {
    transform: scale(1.08);
}

</style>
""", unsafe_allow_html=True)

st.markdown('<div class="title">NETFLIX RECOMMENDER</div>', unsafe_allow_html=True)

# =========================
# LOAD DATA
# =========================
@st.cache_data
def load_data():
    return pd.read_csv("ml-latest-small/movies.csv")

movies = load_data()

# =========================
# POSTER FUNCTION
# =========================
def get_poster(title):
    url = f"http://www.omdbapi.com/?t={title}&apikey={API_KEY}"
    data = requests.get(url).json()
    return data.get("Poster", "")

# =========================
# CONTENT MODEL
# =========================
movies["genres"] = movies["genres"].str.replace("|", " ")

tfidf = TfidfVectorizer(stop_words="english")
tfidf_matrix = tfidf.fit_transform(movies["genres"])

# =========================
# ⭐ SELECT FAVORITE MOVIES
# =========================
st.markdown('<div class="section">⭐ Pick Movies You Like</div>', unsafe_allow_html=True)

sample = movies.sample(8, random_state=1)

user_likes = []

cols = st.columns(8)

for i, (_, row) in enumerate(sample.iterrows()):

    with cols[i]:

        poster = get_poster(row["title"])

        if poster and poster != "N/A":
            st.image(poster, use_container_width=True)

        if st.button("👍", key=row["movieId"]):
            user_likes.append(row["movieId"])

# =========================
# 🔥 RECOMMENDATIONS
# =========================
if st.button("🔥 Generate Recommendations"):

    if len(user_likes) == 0:
        st.warning("Select at least one movie.")
    else:

        movie_indices = movies.set_index("movieId")

        user_profile = np.zeros(tfidf_matrix.shape[1])

        for mid in user_likes:
            idx = movie_indices.index.get_loc(mid)
            user_profile += tfidf_matrix[idx].toarray().flatten()

        scores = cosine_similarity([user_profile], tfidf_matrix).flatten()

        rated_indices = [
            movie_indices.index.get_loc(mid)
            for mid in user_likes
        ]

        scores[rated_indices] = -1

        top_indices = scores.argsort()[::-1][:16]

        st.markdown('<div class="section">🎯 Recommended For You</div>', unsafe_allow_html=True)

        rec_cols = st.columns(8)

        for i, idx in enumerate(top_indices):

            with rec_cols[i % 8]:

                title = movies.iloc[idx]["title"]

                poster = get_poster(title)

                if poster and poster != "N/A":
                    st.image(poster, use_container_width=True)

                st.caption(title)