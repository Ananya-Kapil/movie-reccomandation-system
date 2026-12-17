
import re
import json
import time
import requests
import pandas as pd
import streamlit as st

from pathlib import Path
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

import recommender as rec
import database as db


# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="CineMatch",
    page_icon="🎬",
    layout="wide"
)

db.initialize_database()

if "logged_in_user" not in st.session_state:
    st.session_state.logged_in_user = None


# ==========================================
# TMDB CONFIGURATION
# ==========================================

try:
    TMDB_API_KEY = st.secrets["TMDB_API_KEY"]
except Exception:
    TMDB_API_KEY = ""

TMDB_IMAGE_URL = "https://image.tmdb.org/t/p/w500"

BASE_DIR = Path(__file__).resolve().parent
CACHE_DIR = BASE_DIR / "data"
CACHE_FILE = CACHE_DIR / "tmdb_cache.json"

CACHE_DIR.mkdir(exist_ok=True)


# ==========================================
# HTTP SESSION
# ==========================================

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
        allowed_methods=["GET"],
        respect_retry_after_header=True
    )

    adapter = HTTPAdapter(max_retries=retry_strategy)

    session.mount("https://", adapter)
    session.mount("http://", adapter)

    return session


http = get_http_session()


# ==========================================
# TMDB CACHE
# ==========================================

def load_cache():

    if CACHE_FILE.exists():

        try:
            with open(CACHE_FILE, "r", encoding="utf-8") as file:
                return json.load(file)

        except (json.JSONDecodeError, OSError):
            return {}

    return {}


def save_cache(cache):

    try:
        with open(CACHE_FILE, "w", encoding="utf-8") as file:
            json.dump(cache, file, indent=2)

    except OSError:
        pass


movie_cache = load_cache()


def cache_result(key, data):

    movie_cache[key] = {
        "data": data,
        "timestamp": time.time()
    }

    save_cache(movie_cache)


# ==========================================
# TITLE NORMALIZATION
# ==========================================

def normalize_title(title):

    title = str(title).lower().strip()
    title = re.sub(r"\s*\(\d{4}\)$", "", title)
    title = re.sub(r"[^a-z0-9\s]", "", title)

    return " ".join(title.split())


def get_search_titles(title):

    original = str(title).strip()
    cleaned = re.sub(r"\s*\(\d{4}\)$", "", original)

    titles = [cleaned]

    match = re.match(r"^(.*),\s*(The|A|An)$", cleaned, re.I)

    if match:
        titles.append(
            f"{match.group(2)} {match.group(1)}"
        )

    return list(dict.fromkeys(titles))


# ==========================================
# TMDB MOVIE LOOKUP
# ==========================================

def get_tmdb_movie(title):

    if not TMDB_API_KEY:
        return None

    cache_key = normalize_title(title)
    cached = movie_cache.get(cache_key)

    if cached:

        age = time.time() - cached.get("timestamp", 0)
        cached_data = cached.get("data")

        if cached_data is not None:
            return cached_data

        if age < 600:
            return None

        if age < 604800:
            return None

    year_match = re.search(r"\((\d{4})\)$", str(title))
    movie_year = int(year_match.group(1)) if year_match else None

    for search_title in get_search_titles(title):

        try:

            response = http.get(
                "https://api.themoviedb.org/3/search/movie",
                params={
                    "api_key": TMDB_API_KEY,
                    "query": search_title,
                    "year": movie_year
                },
                timeout=10
            )

            if response.status_code != 200:
                continue

            results = response.json().get("results", [])

            for result in results:

                tmdb_title = normalize_title(
                    result.get("title", "")
                )

                original_title = normalize_title(
                    result.get("original_title", "")
                )

                expected_title = normalize_title(title)

                if expected_title not in (
                    tmdb_title,
                    original_title
                ):
                    continue

                release_date = result.get("release_date", "")

                if movie_year and release_date:

                    try:
                        result_year = int(release_date[:4])

                        if result_year != movie_year:
                            continue

                    except ValueError:
                        continue

                cache_result(cache_key, result)

                return result

        except requests.RequestException:
            continue

    cache_result(cache_key, None)

    return None


# ==========================================
# POPULAR MOVIES
# ==========================================

def get_popular_movies():

    ratings = pd.read_csv(
        BASE_DIR / "data" / "ratings.csv"
    )

    movies = rec.get_all_movies()

    popularity = (
        ratings.groupby("movieId")
        .agg(
            average_rating=("rating", "mean"),
            rating_count=("rating", "count")
        )
        .reset_index()
    )

    popularity = popularity[
        popularity["rating_count"] >= 50
    ]

    popularity = popularity.sort_values(
        ["average_rating", "rating_count"],
        ascending=False
    )

    popular = popularity.merge(
        movies,
        on="movieId",
        how="inner"
    )

    return popular.head(10)


# ==========================================
# CUSTOM CSS
# ==========================================

st.markdown("""
<style>

.stApp {
    background-color: #141414;
    color: white;
}

section[data-testid="stSidebar"] {
    background-color: #1f1f1f;
}

h1, h2, h3 {
    color: white;
}

.stButton button {
    background-color: #e50914;
    color: white;
    border-radius: 6px;
    border: none;
}

.stButton button:hover {
    background-color: #b20710;
    color: white;
}

</style>
""", unsafe_allow_html=True)


# ==========================================
# LOGIN AND REGISTRATION
# ==========================================

if st.session_state.logged_in_user is None:

    st.title("🎬 CineMatch")
    st.subheader("Your personal movie recommendation platform")

    login_tab, register_tab = st.tabs(
        ["Login", "Create Account"]
    )

    with login_tab:

        st.subheader("Welcome Back")

        login_username = st.text_input(
            "Username",
            key="login_username"
        )

        login_password = st.text_input(
            "Password",
            type="password",
            key="login_password"
        )

        if st.button("Login", use_container_width=True):

            user = db.login_user(
                login_username.strip(),
                login_password
            )

            if user:

                if isinstance(user, dict):

                    current_user = user.copy()

                    current_user.setdefault(
                        "username",
                        login_username.strip()
                    )

                else:

                    current_user = {
                        "user_id": int(user),
                        "username": login_username.strip()
                    }

                st.session_state.logged_in_user = current_user

                st.success("Login successful!")
                st.rerun()

            else:

                st.error("Invalid username or password.")

    with register_tab:

        st.subheader("Create Your Account")

        register_username = st.text_input(
            "Choose a username",
            key="register_username"
        )

        register_password = st.text_input(
            "Choose a password",
            type="password",
            key="register_password"
        )

        confirm_password = st.text_input(
            "Confirm password",
            type="password",
            key="confirm_password"
        )

        if st.button("Create Account", use_container_width=True):

            if register_password != confirm_password:

                st.error("Passwords do not match.")

            else:

                success, message = db.register_user(
                    register_username,
                    register_password
                )

                if success:
                    st.success(message)
                else:
                    st.error(message)

    st.stop()


# ==========================================
# LOGGED-IN USER
# ==========================================

current_user = st.session_state.logged_in_user
user_id = int(current_user["user_id"])

st.sidebar.title("My Account")

st.sidebar.success(
    f"Logged in as: {current_user['username']}"
)

if st.sidebar.button("Logout", use_container_width=True):

    st.session_state.logged_in_user = None
    st.rerun()


# ==========================================
# HEADER
# ==========================================

st.title("🎬 CineMatch")

st.markdown(
    "Discover movies you'll love. "
    "Explore, rate and get personalized recommendations."
)

st.divider()


# ==========================================
# MOVIE DATA
# ==========================================

movies = rec.get_all_movies()
genres = rec.get_available_genres()
popular_movies = get_popular_movies()


# ==========================================
# DISPLAY MOVIE CARDS
# ==========================================

def display_movies(data):

    if data is None or len(data) == 0:

        st.info("No movies found.")
        return

    columns = st.columns(5)

    for index, (_, movie) in enumerate(data.iterrows()):

        with columns[index % 5]:

            title = movie["title"]
            tmdb_data = get_tmdb_movie(title)

            poster_path = (
                tmdb_data.get("poster_path")
                if tmdb_data else None
            )

            if poster_path:

                st.image(
                    TMDB_IMAGE_URL + poster_path,
                    use_container_width=True
                )

            else:

                st.markdown(
                    """
                    <div style="
                        height:260px;
                        background:#292929;
                        display:flex;
                        align-items:center;
                        justify-content:center;
                        border-radius:8px;
                        color:#999;
                    ">
                        🎬 No Poster Available
                    </div>
                    """,
                    unsafe_allow_html=True
                )

            st.markdown(f"**{title}**")

            if tmdb_data:

                overview = tmdb_data.get("overview", "")

                if overview:

                    st.caption(
                        overview[:150] + (
                            "..." if len(overview) > 150 else ""
                        )
                    )

                release_date = tmdb_data.get(
                    "release_date", ""
                )

                if release_date:
                    st.caption(f"Year: {release_date[:4]}")

                vote_average = tmdb_data.get("vote_average")

                if vote_average:
                    st.caption(f"⭐ {vote_average}/10")

            if "genres" in movie.index:

                st.caption(
                    str(movie["genres"]).replace("|", ", ")
                )


# ==========================================
# SIDEBAR SEARCH AND FILTERS
# ==========================================

st.sidebar.divider()
st.sidebar.subheader("Explore Movies")

search_query = st.sidebar.text_input("Search movie")

selected_genres = st.sidebar.multiselect(
    "Filter by genre",
    genres
)

filtered_movies = movies.copy()

if search_query:

    filtered_movies = filtered_movies[
        filtered_movies["title"].str.contains(
            search_query,
            case=False,
            na=False
        )
    ]

if selected_genres:

    genre_pattern = "|".join(
        re.escape(genre)
        for genre in selected_genres
    )

    filtered_movies = filtered_movies[
        filtered_movies["genres"].str.contains(
            genre_pattern,
            case=False,
            na=False
        )
    ]


# ==========================================
# FEATURED MOVIE
# ==========================================

st.header("Featured Movie")

if len(popular_movies) > 0:

    featured = popular_movies.iloc[0]

    featured_data = get_tmdb_movie(
        featured["title"]
    )

    col1, col2 = st.columns([1, 2])

    with col1:

        if featured_data and featured_data.get("poster_path"):

            st.image(
                TMDB_IMAGE_URL + featured_data["poster_path"],
                use_container_width=True
            )

    with col2:

        st.subheader(featured["title"])

        if featured_data:

            st.write(
                featured_data.get(
                    "overview",
                    "Discover this movie on CineMatch."
                )
            )

        st.write(
            f"⭐ MovieLens average rating: "
            f"{featured['average_rating']:.2f}/5"
        )

st.divider()


# ==========================================
# POPULAR MOVIES
# ==========================================

st.header("🔥 Popular on CineMatch")
display_movies(popular_movies)

st.divider()


# ==========================================
# EXPLORE MOVIES
# ==========================================

st.header("🔎 Explore Movies")

st.caption(
    f"{len(filtered_movies)} movies found"
)

display_movies(
    filtered_movies.head(20)
)

st.divider()


# ==========================================
# RATE A MOVIE
# ==========================================

st.header("⭐ Rate a Movie")

st.write(
    "Rate movies you've watched. "
    "Your ratings are saved to your CineMatch account."
)

movie_titles = (
    movies["title"]
    .dropna()
    .drop_duplicates()
    .sort_values()
    .tolist()
)

if movie_titles:

    rate_movie_title = st.selectbox(
        "Choose a movie",
        movie_titles,
        key="rate_movie_title"
    )

    selected_movie_row = movies[
        movies["title"] == rate_movie_title
    ].iloc[0]

    selected_movie_id = int(
        selected_movie_row["movieId"]
    )

    existing_ratings = db.get_user_ratings(user_id)

    existing_rating_map = {
        int(movie_id): float(rating)
        for movie_id, rating in existing_ratings
    }

    previous_rating = existing_rating_map.get(
        selected_movie_id,
        5.0
    )

    rating_value = st.select_slider(
        "Your rating",
        options=[
            0.5, 1.0, 1.5, 2.0, 2.5,
            3.0, 3.5, 4.0, 4.5, 5.0
        ],
        value=previous_rating,
        format_func=lambda value: f"{value:.1f} ⭐",
        key=f"rating_{selected_movie_id}"
    )

    if selected_movie_id in existing_rating_map:

        st.caption(
            f"Your previous rating: {previous_rating:.1f}/5"
        )

    if st.button("Save Rating", use_container_width=True):

        success = db.save_rating(
            user_id,
            selected_movie_id,
            float(rating_value)
        )

        if success:

            st.success("Your rating has been saved!")
            st.rerun()

        else:

            st.error("Could not save your rating.")

else:

    st.info("No movies available to rate.")

st.divider()


# ==========================================
# MY RATINGS
# ==========================================

st.header("📚 My Ratings")

user_ratings = db.get_user_ratings(user_id)

if user_ratings:

    ratings_df = pd.DataFrame(
        user_ratings,
        columns=["movieId", "Your Rating"]
    )

    ratings_df["movieId"] = ratings_df["movieId"].astype(int)

    my_ratings = ratings_df.merge(
        movies[["movieId", "title", "genres"]],
        on="movieId",
        how="left"
    )

    my_ratings["Your Rating"] = my_ratings[
        "Your Rating"
    ].apply(lambda value: f"{value:.1f}/5 ⭐")

    my_ratings = my_ratings[
        ["title", "Your Rating", "genres"]
    ].rename(
        columns={
            "title": "Movie",
            "genres": "Genres"
        }
    )

    my_ratings = my_ratings.sort_values("Movie")

    st.caption(
        f"You have rated {len(my_ratings)} movies."
    )

    st.dataframe(
        my_ratings,
        use_container_width=True,
        hide_index=True
    )

else:

    st.info(
        "You haven't rated any movies yet. "
        "Save your first rating above!"
    )

st.divider()


# ==========================================
# FAVOURITE GENRES
# ==========================================

st.header("❤️ Favourite Genres")

st.write(
    "Choose your favourite movie genres. "
    "CineMatch will save these preferences to your account."
)

saved_genres = db.get_preferences(user_id)

genre_widget_key = f"genre_preferences_{user_id}"

if genre_widget_key not in st.session_state:
    st.session_state[genre_widget_key] = saved_genres

selected_favourite_genres = st.multiselect(
    "Select your favourite genres",
    options=genres,
    key=genre_widget_key,
    placeholder="Choose genres you enjoy..."
)

if st.button(
    "Save Favourite Genres",
    use_container_width=True
):

    success = db.save_preferences(
        user_id,
        selected_favourite_genres
    )

    if success:

        st.success("Your favourite genres have been saved!")
        st.rerun()

    else:

        st.error("Could not save your genre preferences.")

if saved_genres:

    st.caption(
        "Previously saved: " + ", ".join(saved_genres)
    )

else:

    st.info(
        "You haven't selected any favourite genres yet."
    )

st.divider()


# ==========================================
# PERSONALIZED RECOMMENDATIONS
# ==========================================

st.header("🎯 Personalized Recommendations")

st.write(
    "Get recommendations based on your CineMatch ratings "
    "and favourite genres."
)

if not user_ratings and not saved_genres:

    st.info(
        "Start by rating some movies or selecting your "
        "favourite genres. CineMatch will use them to "
        "personalize your recommendations."
    )

if movie_titles:

    selected_movie = st.selectbox(
        "Choose a movie you like",
        movie_titles,
        key="recommendation_movie"
    )

    if st.button(
        "Get Recommendations",
        use_container_width=True
    ):

        with st.spinner("Finding movies you'll love..."):

            try:

                recommendations = rec.get_personalized_recommendations(
                    user_id,
                    selected_movie,
                    top_n=10
                )

                if (
                    recommendations is not None
                    and not recommendations.empty
                ):

                    st.subheader("Recommended For You")

                    display_movies(recommendations)

                else:

                    st.warning(
                        "No recommendations found. "
                        "Try another reference movie or rate more movies."
                    )

            except Exception as error:

                st.error(
                    "Something went wrong while generating "
                    "recommendations."
                )

                st.exception(error)

else:

    st.info("No movies available for recommendations.")


# ==========================================
# FOOTER
# ==========================================

st.divider()

st.caption(
    "CineMatch | Discover. Rate. Recommend. 🎬"
)
