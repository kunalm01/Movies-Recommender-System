# Movie Recommender System

A Streamlit app that recommends five movies similar to the one you pick.

Each movie is described by its plot overview, genres, keywords, top three cast members and director. The text is stemmed, turned into word counts (5,000 most common words) and compared using cosine similarity. It is content-based: it does not use user ratings.

## Live app
https://kunalm01-movies-recommender-system-app-v27azm.streamlit.app/

## Run it locally
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Movie posters (optional)
Recommendations work without an API key. To also show posters, get a key from [The Movie Database (TMDB)](https://www.themoviedb.org/settings/api) and provide it either way:

- environment variable: `export TMDB_API_KEY=your_key`
- Streamlit secrets: add `TMDB_API_KEY = "your_key"` to `.streamlit/secrets.toml`, or to the app's Secrets settings on Streamlit Community Cloud. Do not commit that file.

## Files
- `app.py`: the app
- `movies.pkl`: preprocessed titles and tags for 4,806 movies
- `movie-recommender-system.ipynb` / `.py`: how `movies.pkl` was built. Rebuilding needs `nltk` and the two CSV files from the dataset below in this folder.

## Data
[TMDB 5000 Movie Dataset](https://www.kaggle.com/datasets/tmdb/tmdb-movie-metadata) from Kaggle.

This product uses the TMDB API but is not endorsed or certified by TMDB.

## Credits
Created by Kunal Madan.
