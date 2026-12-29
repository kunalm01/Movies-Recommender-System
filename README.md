# Movie Recommender System

**For anyone choosing what to watch next: pick a film you liked and get five with a similar story, cast and director.**

**[Open the live app](https://kunalm01-movies-recommender-system-app-v27azm.streamlit.app/)** (if it is asleep, press the wake button and give it a minute)

![The app after picking The Dark Knight Rises: five Batman films with their posters](docs/recommendations.jpg)

Picking The Dark Knight Rises gives five other Batman films.

## How it works

```mermaid
flowchart LR
    D["<b>Data</b><br/>TMDB 5000 films"] --> P["<b>Preparation</b><br/>plot, genres, keywords,<br/>cast and director<br/>as one line of words"]
    P --> M["<b>Model</b><br/>count the words,<br/>compare films<br/>(cosine similarity)"]
    M --> R["<b>Result</b><br/>the 5 closest films"]
    T[("TMDB<br/>posters")] -. "optional" .-> R
```

**The one design decision that matters:** the repo stores each film's line of words, not a table of every film scored against every other. The app counts the words when it starts and scores only your pick when you press the button, so there is no huge file to ship.

## What it shows

**Preparation.** Each film becomes one line of words, cut to their stems (from the notebook).

![Notebook output: a table of film ids, titles and tag text](docs/tags.png)

**A good match.** Avatar leads to other films about aliens and space, plus one surprise.

![Recommendations for Avatar](docs/avatar.jpg)

**Where it drifts.** Both Toy Story sequels come first; the other three are much looser.

![Recommendations for Toy Story](docs/toy-story.jpg)

## Limits

- It compares words, not meaning, and knows nothing about ratings, popularity or your taste.
- The data is a fixed snapshot, so newer films are missing.
- The two data files were joined by title. "Batman", "The Host" and "Out of the Blue" each name two films, so their cast and crew got mixed, and picking "Batman" also recommends "Batman".

## Run it

```bash
pip install -r requirements.txt
streamlit run app.py
```

No key is needed for recommendations.

<details>
<summary>Posters, rebuilding the data and files</summary>

**Posters.** Get a key from [The Movie Database (TMDB)](https://www.themoviedb.org/settings/api) and provide it either way:

- environment variable: `export TMDB_API_KEY=your_key`
- Streamlit secrets: add `TMDB_API_KEY = "your_key"` to `.streamlit/secrets.toml`, or to the app's Secrets settings on Streamlit Community Cloud. Do not commit that file.

**Rebuilding `movies.pkl`.** Put the two CSV files from the [TMDB 5000 Movie Dataset](https://www.kaggle.com/datasets/tmdb/tmdb-movie-metadata) in this folder, install `nltk`, and run `movie-recommender-system.ipynb` (or the `.py` copy).

**Files**

| File | What it is |
|---|---|
| `app.py` | the app |
| `movies.pkl` | titles and word lines for 4,800 films |
| `movie-recommender-system.ipynb`, `.py` | how `movies.pkl` was built |

</details>

## Data

[TMDB 5000 Movie Dataset](https://www.kaggle.com/datasets/tmdb/tmdb-movie-metadata) from Kaggle. Posters come from TMDB. This product uses the TMDB API but is not endorsed or certified by TMDB.
