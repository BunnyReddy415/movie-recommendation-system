"""
Web Application for Smart Movie Recommendation System
Built using Streamlit
"""

import streamlit as st
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

movies = pd.read_csv("IMDB-Movie-Data.csv")
movies['Genre'] = movies['Genre'].fillna('')
movies['Description'] = movies['Description'].fillna('')

movies['content'] = (movies['Genre'] + ' ' + movies['Description']).str.lower()

tfidf = TfidfVectorizer(stop_words='english')
tfidf_matrix = tfidf.fit_transform(movies['content'])

cosine_sim = cosine_similarity(tfidf_matrix)

def get_recommendations(movie_title, cosine_sim_matrix, movies_df, top_n=10):
    indices = movies_df[movies_df['Title'] == movie_title].index
    if len(indices) == 0:
        return []
    idx = indices[0]
    similarity_scores = list(enumerate(cosine_sim_matrix[idx]))
    similarity_scores = sorted(similarity_scores, key=lambda x: x[1], reverse=True)
    similarity_scores = similarity_scores[1:top_n+1]
    return [movies_df.iloc[i[0]]['Title'] for i in similarity_scores]


st.title("🎬 Smart Movie Recommender")

movie_input = st.text_input("Enter a movie title you like:")

if st.button("Recommend"):
    if movie_input.strip() == "":
        st.warning("Please enter a movie name.")
    else:
        recommendations = get_recommendations(movie_input, cosine_sim, movies)
        if len(recommendations) == 0:
            st.error("Movie not found. Try another title.")
        else:
            st.subheader("Recommended Movies:")
            for movie in recommendations:
                st.write("•", movie)
