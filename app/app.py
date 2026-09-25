# Audible Insights - simple book recommender
# First run both notebooks (they create the files this app reads), then run:
#     streamlit run app.py

import joblib
import numpy as np
import pandas as pd
import streamlit as st
from pathlib import Path
from sklearn.metrics.pairwise import cosine_similarity

st.title("Audible Insights: Book Recommendations")

DATA_DIR = Path(__file__).resolve().parent.parent / "notebooks"

# ---------- load the data (only once) ----------
@st.cache_data
def load_data():
    return pd.read_csv(DATA_DIR / "Final_Data_With_Clusters.csv")

@st.cache_resource
def load_similarity():
    tfidf_matrix = joblib.load(DATA_DIR / "tfidf_matrix.joblib")
    return cosine_similarity(tfidf_matrix)

df = load_data()
cosine_sim = load_similarity()

genre_sets = []
for g in df["Genre"]:
    genre_sets.append(set(g.split(" | ")) - {"Unknown"})

show_columns = ["Book Name", "Author", "Genre", "Rating", "Number of Reviews"]


# ---------- the recommenders (same idea as in the notebook) ----------
def content_based(idx, n):
    scores = cosine_sim[idx].copy()
    scores[idx] = -1
    return list(np.argsort(scores)[::-1][:n])


def cluster_based(idx, n):
    same_cluster = df.index[(df["Cluster"] == df.loc[idx, "Cluster"]) & (df.index != idx)]
    scores = cosine_sim[idx][same_cluster]
    return list(same_cluster[np.argsort(scores)[::-1][:n]])


def hybrid(idx, n):
    scores = cosine_sim[idx].copy()
    scores[idx] = -1
    similar = np.argsort(scores)[::-1][:30]

    same_genre = [i for i in similar if len(genre_sets[idx] & genre_sets[i]) > 0]
    same_genre = sorted(same_genre, key=lambda i: df.loc[i, "Rating"] if pd.notna(df.loc[i, "Rating"]) else 0,
                        reverse=True)

    result = same_genre[:n]
    for i in similar:
        if len(result) >= n:
            break
        if i not in result:
            result.append(i)
    return result


# ---------- the pages ----------
page = st.sidebar.radio("Go to", ["Find similar books", "Browse by genre", "Hidden gems", "Charts"])

if page == "Find similar books":
    st.header("Find similar books")
    title = st.selectbox("Pick a book you liked", sorted(df["Book Name"].unique()))
    method = st.radio("Method", ["Hybrid", "Content-based", "Cluster-based"], horizontal=True)
    n = st.slider("Number of recommendations", 3, 15, 5)

    idx = df.index[df["Book Name"] == title][0]

    if method == "Hybrid":
        result = hybrid(idx, n)
    elif method == "Content-based":
        result = content_based(idx, n)
    else:
        result = cluster_based(idx, n)

    st.write("Books similar to **" + title + "**:")
    st.dataframe(df.loc[result, show_columns])

elif page == "Browse by genre":
    st.header("Browse by genre")
    known = df[df["Genre"] != "Unknown"]
    genres = known["Genre"].str.split(" | ", regex=False).explode().value_counts().index

    genre = st.selectbox("Genre", list(genres))
    min_rating = st.slider("Minimum rating", 1.0, 5.0, 4.0, 0.1)
    min_reviews = st.slider("Minimum number of reviews", 0, 1000, 10)

    books = df[
        df["Genre"].str.contains(genre, regex=False)
        & (df["Rating"] >= min_rating)
        & (df["Number of Reviews"] >= min_reviews)
    ]
    books = books.sort_values(["Rating", "Number of Reviews"], ascending=False).head(10)

    if len(books) == 0:
        st.write("No books found. Try lowering the minimums.")
    else:
        st.dataframe(books[show_columns])

elif page == "Hidden gems":
    st.header("Hidden gems")
    st.write("Highly rated books that not many people have reviewed yet.")
    median_reviews = int(df["Number of Reviews"].median())

    min_rating = st.slider("Minimum rating", 4.0, 5.0, 4.5, 0.1)
    low, high = st.slider("Number of reviews between", 1, 1000, (10, median_reviews))

    gems = df[(df["Rating"] >= min_rating) & (df["Number of Reviews"] >= low) & (df["Number of Reviews"] <= high)]
    gems = gems.sort_values(["Rating", "Number of Reviews"], ascending=[False, True])

    st.write(str(len(gems)) + " books found")
    st.dataframe(gems[show_columns].head(20))

else:
    st.header("Charts")

    st.subheader("Most common genres")
    known = df[df["Genre"] != "Unknown"]
    st.bar_chart(known["Genre"].str.split(" | ", regex=False).explode().value_counts().head(10))

    st.subheader("Ratings")
    counts, edges = np.histogram(df["Rating"].dropna(), bins=np.arange(1, 5.25, 0.25))
    st.bar_chart(pd.Series(counts, index=[str(round(e, 2)) for e in edges[:-1]]))

    st.subheader("Authors with the most books")
    st.bar_chart(df["Author"].value_counts().head(10))
