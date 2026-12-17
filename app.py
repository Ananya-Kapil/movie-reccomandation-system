
import re
import json
import time
import requests
import pandas as pd
import streamlit as st
import recommender as rec

from pathlib import Path
from datetime import datetime, timedelta, timezone
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry


# ==================================================
# 1. PAGE CONFIGURATION
# ==================================================

st.set_page_config(
    page_title="CineMatch",
    page_icon="🎬",
    layout="wide"
)


# ==================================================
# 2. TMDB CONFIGURATION
# ==================================================

try:
    TMDB_API_KEY = st.secrets["TMDB_API_KEY"]
except Exception:
    TMDB_API_KEY = ""

TMDB_IMAGE_URL = "https://image.tmdb.org/t/p/w500"

BASE_DIR = Path(__file__).resolve().parent
CACHE_DIR = BASE_DIR / "data"
CACHE_FILE = CACHE_DIR / "tmdb_cache.json"
RATINGS_FILE = CACHE_DIR / "ratings.csv"

CACHE_DIR.mkdir(exist_ok=True)


# ==================================================
# 3. HTTP SESSION WITH RETRIES
# ==================================================

@st.cache_resource
def get_http_session():

    session = requests.Session()

    retry_strategy = Retry(
        total=3,
        connect=3,
        read=3,
        status=3,
        backoff_factor=1,
        status_forcelist=[429, 500, 502, 503, 504],
        allowed_methods=frozenset(["GET"]),
        respect_retry_after_header=True
    )

    adapter = HTTPAdapter(
        max_retries=retry_strategy,
        pool_connections=10,
        pool_maxsize=10
    )

    session.mount("https://", adapter)

    session.headers.update({
        "User-Agent": "CineMatch/1.0"
    })

    return session


# ==================================================
# 4. CACHE MANAGEMENT
# ==================================================

def load_cache():

    if not CACHE_FILE.exists():
        return {}

    try:
        with open(CACHE_FILE, "r", encoding="utf-8") as file:
            return json.load(file)

    except (json.JSONDecodeError, OSError):
        return {}


def save_cache(cache):

    temporary_file = CACHE_FILE.with_suffix(".tmp")

    with open(temporary_file, "w", encoding="utf-8") as file:
        json.dump(cache, file, indent=2, ensure_ascii=False)

    temporary_file.replace(CACHE_FILE)


movie_cache = load_cache()


def cache_result(title, status, movie=None, message=None):

    entry = {
        "status": status,
        "fetched_at": datetime.now(timezone.utc).isoformat()
    }

    if movie is not None:
        entry["movie"] = movie

    if message is not None:
        entry["message"] = message

    movie_cache[title] = entry
    save_cache(movie_cache)


# ==================================================
# 5. IMPROVED TITLE NORMALIZATION
# ==================================================

def normalize_title(title):

    title = str(title).casefold().strip()

    # Handle titles such as:
    # Shawshank Redemption, The
    # Matrix, The
    trailing_article = re.search(
        r",\s*(the|a|an)$",
        title
    )

    if trailing_article:
        article = trailing_article.group(1)

        title = (
            article + " " +
            title[:trailing_article.start()].strip()
        )

    # Ignore leading articles for comparison.
    title = re.sub(
        r"^(the|a|an)\s+",
        "",
        title
    )

    # Ignore punctuation and spaces.
    return re.sub(r"[^a-z0-9]", "", title)


def get_search_titles(clean_title):

    titles = [clean_title]

    # Convert "Shawshank Redemption, The"
    # into "The Shawshank Redemption".
    match = re.search(
        r",\s*(the|a|an)$",
        clean_title,
        flags=re.IGNORECASE
    )

    if match:

        article = match.group(1)

        alternative = (
            article + " " +
            clean_title[:match.start()].strip()
        )

        if alternative not in titles:
            titles.append(alternative)

    return titles


# ==================================================
# 6. TMDB MOVIE SEARCH
# ==================================================

def get_tmdb_movie(title):

    if not TMDB_API_KEY:
        return {"error": "TMDb API key is missing."}

    cached = movie_cache.get(title)

    if cached:

        try:
            saved_date = datetime.fromisoformat(
                cached.get("fetched_at", "")
            )

            age = datetime.now(timezone.utc) - saved_date

            if cached.get("status") == "success":
                return cached["movie"]

            if cached.get("status") == "not_found":
                if age < timedelta(days=7):
                    return None

            if cached.get("status") == "error":
                if age < timedelta(minutes=10):
                    return {
                        "error": cached.get(
                            "message",
                            "Temporary API error"
                        )
                    }

        except (ValueError, TypeError, KeyError):
            pass

    match = re.search(r"\((\d{4})\)\s*$", title)

    expected_year = match.group(1) if match else None

    clean_title = re.sub(
        r"\s*\(\d{4}\)\s*$",
        "",
        title
    ).strip()

    search_titles = get_search_titles(clean_title)

    session = get_http_session()

    def search_tmdb(query, year=None):

        params = {
            "api_key": TMDB_API_KEY,
            "query": query,
            "include_adult": "false"
        }

        if year:
            params["year"] = year

        response = session.get(
            "https://api.themoviedb.org/3/search/movie",
            params=params,
            timeout=(10, 25)
        )

        response.raise_for_status()

        return response.json().get("results", [])

    try:

        all_results = []
        seen_ids = set()

        # Try original title and alternate title.
        for search_title in search_titles:

            results = search_tmdb(
                search_title,
                expected_year
            )

            # Retry without year if no results.
            if not results:
                time.sleep(0.3)
                results = search_tmdb(search_title)

            for movie in results:

                movie_id = movie.get("id")

                if movie_id not in seen_ids:
                    all_results.append(movie)
                    seen_ids.add(movie_id)

        normalized = normalize_title(clean_title)

        # Match titles while ignoring article placement,
        # punctuation and spacing.
        matching_movies = [
            movie for movie in all_results
            if normalize_title(
                movie.get("title", "")
            ) == normalized
        ]

        # Keep the release-year check strict.
        if expected_year:

            matching_movies = [
                movie for movie in matching_movies
                if movie.get(
                    "release_date", ""
                ).startswith(expected_year)
            ]

        if not matching_movies:

            cache_result(title, "not_found")
            return None

        poster_matches = [
            movie for movie in matching_movies
            if movie.get("poster_path")
        ]

        selected = (
            poster_matches[0]
            if poster_matches
            else matching_movies[0]
        )

        poster_path = selected.get("poster_path")
        release_date = selected.get("release_date", "")

        movie_data = {
            "tmdb_id": selected.get("id"),
            "poster": (
                TMDB_IMAGE_URL + poster_path
                if poster_path else None
            ),
            "overview": selected.get("overview") or
                        "Description unavailable.",
            "year": release_date[:4] or "Year unavailable",
            "rating": selected.get("vote_average", 0)
        }

        cache_result(
            title,
            "success",
            movie=movie_data
        )

        return movie_data

    except requests.RequestException as error:

        error_message = str(error)

        if getattr(error, "response", None) is not None:
            error_message += (
                f" | HTTP {error.response.status_code}: "
                f"{error.response.text[:200]}"
            )

        cache_result(
            title,
            "error",
            message=error_message
        )

        return {"error": error_message}

    except (ValueError, KeyError) as error:

        return {"error": str(error)}


# ==================================================
# 7. POPULAR MOVIES
# ==================================================

@st.cache_data
def get_popular_movies():

    movies = rec.get_all_movies().copy()

    if not RATINGS_FILE.exists():
        return movies.head(8)

    try:

        ratings = pd.read_csv(RATINGS_FILE)

        required_columns = {"movieId", "rating"}

        if not required_columns.issubset(ratings.columns):
            return movies.head(8)

        ratings["rating"] = pd.to_numeric(
            ratings["rating"],
            errors="coerce"
        )

        ratings = ratings.dropna(
            subset=["movieId", "rating"]
        )

        stats = ratings.groupby("movieId").agg(
            vote_count=("rating", "count"),
            average_rating=("rating", "mean")
        ).reset_index()

        if stats.empty:
            return movies.head(8)

        global_average = ratings["rating"].mean()
        minimum_votes = stats["vote_count"].quantile(0.70)

        stats["popularity_score"] = (
            (
                stats["vote_count"] /
                (stats["vote_count"] + minimum_votes)
            ) * stats["average_rating"]
            +
            (
                minimum_votes /
                (stats["vote_count"] + minimum_votes)
            ) * global_average
        )

        popular = movies.merge(
            stats,
            on="movieId",
            how="inner"
        )

        popular = popular.sort_values(
            "popularity_score",
            ascending=False
        )

        return popular.head(8).reset_index(drop=True)

    except Exception:
        return movies.head(8)


# ==================================================
# 8. CUSTOM DESIGN
# ==================================================

st.markdown(
    """
    <style>

    .stApp {
        background: #101010;
        color: white;
    }

    section[data-testid="stSidebar"] {
        background: #1b1b1b;
    }

    h1, h2, h3 {
        color: white;
    }

    .hero {
        background: linear-gradient(110deg, #761414, #202020);
        padding: 30px;
        border-radius: 14px;
        margin-bottom: 25px;
    }

    .hero h1 {
        color: white;
        font-size: 42px;
    }

    .hero p {
        color: #dddddd;
        font-size: 17px;
    }

    .poster-placeholder {
        height: 350px;
        display: flex;
        align-items: center;
        justify-content: center;
        background: #292929;
        border-radius: 8px;
        color: #aaa;
        font-size: 18px;
        text-align: center;
    }

    .featured-description {
        color: #cccccc;
        font-size: 16px;
        line-height: 1.6;
    }

    </style>
    """,
    unsafe_allow_html=True
)


# ==================================================
# 9. HEADER
# ==================================================

st.markdown(
    """
    <div class="hero">
        <h1>🎬 CineMatch</h1>
        <p>Discover movies that match your taste.</p>
    </div>
    """,
    unsafe_allow_html=True
)

if not TMDB_API_KEY:
    st.error(
        "TMDb API key missing. Check .streamlit/secrets.toml."
    )


# ==================================================
# 10. MOVIE CARD DISPLAY
# ==================================================

def display_movies(data):

    if data.empty:
        st.info("No movies found.")
        return

    for start in range(0, len(data), 4):

        columns = st.columns(4)
        batch = data.iloc[start:start + 4]

        for column, (_, movie) in zip(columns, batch.iterrows()):

            with column:

                title = str(movie["title"])

                genres_text = str(
                    movie.get("genres", "Genres unavailable")
                )

                details = get_tmdb_movie(title)

                with st.container(border=True):

                    if details and details.get("poster"):

                        st.image(
                            details["poster"],
                            use_container_width=True
                        )

                    else:

                        st.markdown(
                            '<div class="poster-placeholder">'
                            '🎬 Poster unavailable'
                            '</div>',
                            unsafe_allow_html=True
                        )

                    st.markdown(f"**{title}**")

                    if details and not details.get("error"):

                        st.caption(
                            f"📅 {details['year']} | "
                            f"⭐ {details['rating']:.1f}/10"
                        )

                        st.write(details["overview"])

                    elif details and details.get("error"):

                        st.caption("TMDb lookup temporarily failed.")

                    else:

                        st.caption("No matching TMDb movie found.")

                    st.caption(f"🎭 {genres_text}")


# ==================================================
# 11. LOAD MOVIE DATA
# ==================================================

movies = rec.get_all_movies()
genres = rec.get_available_genres()
popular_movies = get_popular_movies()


# ==================================================
# 12. SIDEBAR
# ==================================================

st.sidebar.title("Explore")

user_id = st.sidebar.number_input(
    "User ID",
    min_value=1,
    value=1,
    step=1
)

search = st.sidebar.text_input("Search movies")

genre = st.sidebar.selectbox(
    "Choose genre",
    ["All Genres"] + genres
)


# ==================================================
# 13. FEATURED MOVIE
# ==================================================

st.divider()

st.subheader("⭐ Featured Movie")

if not popular_movies.empty:

    featured = popular_movies.iloc[0]
    featured_title = str(featured["title"])
    featured_details = get_tmdb_movie(featured_title)

    image_col, info_col = st.columns([1, 2])

    with image_col:

        if featured_details and featured_details.get("poster"):

            st.image(
                featured_details["poster"],
                use_container_width=True
            )

        else:

            st.markdown(
                '<div class="poster-placeholder">'
                '🎬 Poster unavailable'
                '</div>',
                unsafe_allow_html=True
            )

    with info_col:

        st.markdown(f"## {featured_title}")

        st.caption(
            f"🎭 {featured.get('genres', 'Genres unavailable')}"
        )

        if featured_details and not featured_details.get("error"):

            st.caption(
                f"📅 {featured_details['year']} | "
                f"⭐ {featured_details['rating']:.1f}/10"
            )

            st.markdown(
                f'<div class="featured-description">'
                f'{featured_details["overview"]}'
                f'</div>',
                unsafe_allow_html=True
            )

        st.caption(
            "A featured pick from the CineMatch movie collection."
        )


# ==================================================
# 14. POPULAR MOVIES
# ==================================================

st.divider()

st.subheader("🔥 Popular on CineMatch")

st.caption(
    "Movies ranked using MovieLens ratings and rating activity."
)

display_movies(popular_movies)


# ==================================================
# 15. FILTER MOVIES
# ==================================================

filtered = movies.copy()

if search.strip():

    filtered = filtered[
        filtered["title"].str.contains(
            search.strip(),
            case=False,
            regex=False,
            na=False
        )
    ]

if genre != "All Genres":

    filtered = filtered[
        filtered["genres"].str.contains(
            genre,
            regex=False,
            na=False
        )
    ]


# ==================================================
# 16. EXPLORE MOVIES
# ==================================================

st.divider()

st.subheader("🍿 Explore Movies")

st.caption(f"{len(filtered):,} movies found")

display_movies(filtered.head(24))


# ==================================================
# 17. PERSONALIZED RECOMMENDATIONS
# ==================================================

st.divider()

st.subheader("✨ Recommended for You")

st.write(
    "Choose a movie you enjoy to discover recommendations "
    "based on your preferences."
)

movie_options = movies["title"].dropna().tolist()

selected_movie = st.selectbox(
    "Select a movie you enjoy",
    movie_options
)

if st.button("Find My Recommendations", type="primary"):

    with st.spinner("Finding your recommendations..."):

        recommendations = rec.get_hybrid_recommendations(
            user_id,
            selected_movie,
            top_n=10
        )

    if recommendations.empty:

        st.warning(
            "No recommendations found. Please check your User ID."
        )

    else:

        st.success("Your recommendations are ready!")

        display_movies(recommendations)


# ==================================================
# 18. CACHE STATISTICS
# ==================================================

st.divider()

successful = sum(
    1 for item in movie_cache.values()
    if item.get("status") == "success"
)

st.caption(
    f"🎬 Movie metadata cached: {successful:,}"
)


# ==================================================
# 19. FOOTER
# ==================================================

st.divider()

st.caption(
    "CineMatch | Personalized Movie Recommendation System"
)

st.caption(
    "This product uses the TMDB API but is not endorsed "
    "or certified by TMDB. Movie metadata provided by TMDB."
)
