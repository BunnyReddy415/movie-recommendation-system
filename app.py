"""
Project Title: Smart Movie Recommendation System
Description:
This script performs data loading, preprocessing, feature engineering,
TF-IDF vectorization, cosine similarity calculation, and movie recommendation logic.
"""

import pandas as pd

movies = pd.read_csv("IMDB-Movie-Data.csv")
print(movies.head())
print("\nColumns in the dataset:")
print(movies.columns)

movies['Genre'] = movies['Genre'].fillna('')
movies['Description'] = movies['Description'].fillna('')

movies['content'] = movies['Genre'] + ' ' + movies['Description']
movies['content'] = movies['content'].str.lower()
from sklearn.feature_extraction.text import TfidfVectorizer

tfidf = TfidfVectorizer(stop_words='english')
tfidf_matrix = tfidf.fit_transform(movies['content'])

print("TF-IDF matrix shape:", tfidf_matrix.shape)
from sklearn.metrics.pairwise import cosine_similarity

cosine_sim = cosine_similarity(tfidf_matrix)

print("Cosine similarity matrix shape:", cosine_sim.shape)
def get_recommendations(movie_title, cosine_sim_matrix, movies_df, top_n=10):
    
    indices = movies_df[movies_df['Title'] == movie_title].index

    if len(indices) == 0:
        return "Movie not found in dataset"

    idx = indices[0]

    similarity_scores = list(enumerate(cosine_sim_matrix[idx]))

    similarity_scores = sorted(similarity_scores, key=lambda x: x[1], reverse=True)

    similarity_scores = similarity_scores[1:top_n+1]

    recommended_movies = [movies_df.iloc[i[0]]['Title'] for i in similarity_scores]

    return recommended_movies

test_movie = "Guardians of the Galaxy"
recommendations = get_recommendations(test_movie, cosine_sim, movies)

print("\nRecommendations for:", test_movie)
for movie in recommendations:
    print(movie)

cleaned_movies = movies[['Title', 'Genre', 'Description', 'content']]

cleaned_movies.to_csv("cleaned_movies.csv", index=False)

print("\nCleaned dataset saved as cleaned_movies.csv")
