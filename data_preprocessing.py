import pandas as pd
import ast

# Load TMDB dataset
movies = pd.read_csv("tmdb_5000_movies.csv")

# Convert genres JSON to text
def extract_genres(text):
    try:
        genres = ast.literal_eval(text)
        return " ".join([g['name'] for g in genres])
    except:
        return ""

movies['genres'] = movies['genres'].apply(extract_genres)

# Assign industry based on language
def assign_industry(lang):
    if lang == 'en':
        return 'Hollywood'
    elif lang == 'hi':
        return 'Bollywood'
    elif lang == 'te':
        return 'Tollywood'
    elif lang == 'ta':
        return 'Kollywood'
    elif lang == 'ml':
        return 'Mollywood'
    else:
        return 'Other'

movies['industry'] = movies['original_language'].apply(assign_industry)

# Fill missing overview
movies['overview'] = movies['overview'].fillna('')

# Combine features for ML
movies['combined_features'] = (
    movies['title'] + " " +
    movies['genres'] + " " +
    movies['overview']
)

# Keep required columns
final_movies = movies[['title', 'industry', 'genres', 'combined_features']]

# Save final dataset
final_movies.to_csv("movies.csv", index=False)

print("✅ Dataset preprocessing completed successfully!")
