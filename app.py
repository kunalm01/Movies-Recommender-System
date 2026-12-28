import os

import pandas as pd
import requests
import streamlit as st
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity

st.set_page_config(page_title='Movie Recommender System', page_icon=':movie_camera:', layout='wide', initial_sidebar_state='auto')

st.markdown(
    """
    <style>
    body {
        background-color: #F5DEB3;
        color: black;
    }
    </style>
    """,
    unsafe_allow_html=True
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))


def get_api_key():
    """TMDB key from the TMDB_API_KEY environment variable or Streamlit secrets."""
    key = os.environ.get('TMDB_API_KEY')
    if key:
        return key
    try:
        return st.secrets['TMDB_API_KEY']
    except Exception:  # no secrets file, or no such entry
        return None


@st.cache_resource
def load_data():
    # read_pickle (not pickle.load) so a file written by older pandas still loads
    movies = pd.read_pickle(os.path.join(BASE_DIR, 'movies.pkl')).reset_index(drop=True)
    vectors = CountVectorizer(max_features=5000, stop_words='english').fit_transform(movies['tags'])
    return movies, vectors


def fetch_poster(movie_id, api_key):
    try:
        response = requests.get(
            'https://api.themoviedb.org/3/movie/{}'.format(movie_id),
            params={'api_key': api_key, 'language': 'en-US'},
            timeout=10,
        )
        response.raise_for_status()
        poster_path = response.json().get('poster_path')
    except (requests.RequestException, ValueError):
        # Do not show the error: its text contains the request URL, including the key.
        return None
    if not poster_path:
        return None
    return 'https://image.tmdb.org/t/p/w500' + poster_path


def recommend(movie):
    index = movies[movies['title'] == movie].index[0]
    distances = cosine_similarity(vectors[index], vectors)[0]
    ranked = sorted(enumerate(distances), reverse=True, key=lambda x: x[1])
    return [movies.iloc[i] for i, _ in ranked if i != index][:5]


st.header('Movie Recommender System')
movies, vectors = load_data()
api_key = get_api_key()
if not api_key:
    st.info('Posters are turned off because no TMDB API key is set. Recommendations still work. '
            'To show posters, set TMDB_API_KEY as an environment variable or a Streamlit secret.')

selected_movie = st.selectbox(
    "Type or select a movie from the dropdown",
    movies['title'].values
)

if st.button('Show Recommendation'):
    failed = False
    for column, row in zip(st.columns(5), recommend(selected_movie)):
        with column:
            st.text(row['title'])
            if api_key:
                poster = fetch_poster(row['id'], api_key)
                if poster:
                    st.image(poster)
                else:
                    failed = True
    if failed:
        st.warning('Some posters could not be loaded. If none appear, check that the TMDB API key is valid.')
