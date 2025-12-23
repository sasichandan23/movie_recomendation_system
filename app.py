import pandas as pd
import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# ---------------- LOAD DATA ----------------
movies = pd.read_csv("movies.csv")

# ---------------- STREAMLIT UI ----------------
st.set_page_config(page_title="AI Movie Recommendation System", layout="wide")

st.title("🎬 AI Movie Recommendation System")
st.write("Industry & Genre based recommendations using TMDB dataset (no fallbacks)")

# Industry selection (with ALL option)
industry = st.selectbox(
    "Select Movie Industry",
    ["All"] + sorted(movies['industry'].unique())
)

# Genre selection (with ALL option)
genre = st.selectbox(
    "Select Movie Genre",
    [
        "All",
        "Action", "Drama", "Comedy", "Thriller",
        "Romance", "Science Fiction", "Fantasy",
        "Crime", "Adventure", "Animation", "Horror"
    ]
)

# Number of movies to show
top_n = st.slider("Number of movies to show", 5, 50, 10)

# ---------------- FILTER LOGIC (STRICT) ----------------
def filter_movies(industry, genre):
    filtered = movies.copy()

    if industry != "All":
        filtered = filtered[filtered['industry'] == industry]

    if genre != "All":
        filtered = filtered[
            filtered['genres'].str.contains(genre, case=False, na=False)
        ]

    return filtered

# ---------------- ML RANKING (OPTIONAL BUT CORRECT) ----------------
def rank_movies(filtered_movies):
    if len(filtered_movies) <= 1:
        return filtered_movies

    tfidf = TfidfVectorizer(stop_words='english', max_features=5000)
    vectors = tfidf.fit_transform(filtered_movies['combined_features'])
    similarity = cosine_similarity(vectors)

    # Average similarity score (global relevance)
    avg_scores = similarity.mean(axis=1)

    filtered_movies = filtered_movies.copy()
    filtered_movies['score'] = avg_scores

    return filtered_movies.sort_values(by='score', ascending=False)

# ---------------- RUN RECOMMENDATION ----------------
if st.button("🎯 Show Movies"):
    result = filter_movies(industry, genre)

    if result.empty:
        st.warning("No movies exist in the dataset for this exact selection.")
    else:
        ranked = rank_movies(result).head(top_n)

        st.subheader(f"🎥 Showing {len(ranked)} Movies")
        for _, row in ranked.iterrows():
            st.write(f"👉 **{row['title']}**  |  {row['industry']}  |  {row['genres']}")
