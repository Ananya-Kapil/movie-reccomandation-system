
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from surprise import Dataset, Reader, SVD

import database as db


# ==================================================
# CONFIGURATION
# ==================================================

CONTENT_WEIGHT = 0.05
COLLAB_WEIGHT = 0.20
SVD_WEIGHT = 0.60
GENRE_WEIGHT = 0.15

SVD_FACTORS = 50
SVD_EPOCHS = 20
SVD_LEARNING_RATE = 0.005
SVD_REGULARIZATION = 0.02
SVD_RANDOM_STATE = 42

MAX_SIMILAR_USERS = 50
MIN_COLLAB_SUPPORT = 3

# CineMatch account recommendation weights.
CINEMATCH_CONTENT_WEIGHT = 0.25
CINEMATCH_RATING_WEIGHT = 0.60
CINEMATCH_GENRE_WEIGHT = 0.15


# ==================================================
# LOAD DATA
# ==================================================

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"

movies = pd.read_csv(
    DATA_DIR / "movies.csv"
).reset_index(drop=True)

ratings = pd.read_csv(
    DATA_DIR / "ratings.csv"
)

required_movies = {"movieId", "title", "genres"}
required_ratings = {"userId", "movieId", "rating"}

if not required_movies.issubset(movies.columns):
    raise ValueError(
        "movies.csv must contain movieId, title, genres"
    )

if not required_ratings.issubset(ratings.columns):
    raise ValueError(
        "ratings.csv must contain userId, movieId, rating"
    )

movies["movieId"] = movies["movieId"].astype(int)
ratings["movieId"] = ratings["movieId"].astype(int)

movies["genres"] = movies["genres"].fillna("")
movies["title"] = movies["title"].fillna("Unknown")

ratings = ratings[
    ratings["movieId"].isin(movies["movieId"])
].copy()

if ratings.empty:
    raise ValueError(
        "No matching movie ratings found in the CSV files."
    )


# ==================================================
# CONTENT-BASED MODEL
# ==================================================

tfidf = TfidfVectorizer(
    token_pattern=r"[^|]+"
)

tfidf_matrix = tfidf.fit_transform(
    movies["genres"]
)

movie_similarity = cosine_similarity(
    tfidf_matrix
)


# ==================================================
# COLLABORATIVE FILTERING MODEL
# ==================================================

rating_matrix = ratings.pivot_table(
    index="userId",
    columns="movieId",
    values="rating",
    fill_value=0
)

user_mean_ratings = ratings.groupby(
    "userId"
)["rating"].mean()

centered_matrix = rating_matrix.sub(
    user_mean_ratings,
    axis=0
)

centered_matrix = centered_matrix.where(
    rating_matrix != 0,
    0
)

user_similarity = cosine_similarity(
    centered_matrix.values
)

np.fill_diagonal(
    user_similarity,
    0
)


# ==================================================
# SVD MODEL
# ==================================================

reader = Reader(
    rating_scale=(0.5, 5.0)
)

dataset = Dataset.load_from_df(
    ratings[["userId", "movieId", "rating"]],
    reader
)

trainset = dataset.build_full_trainset()

svd_model = SVD(
    n_factors=SVD_FACTORS,
    n_epochs=SVD_EPOCHS,
    lr_all=SVD_LEARNING_RATE,
    reg_all=SVD_REGULARIZATION,
    random_state=SVD_RANDOM_STATE
)

svd_model.fit(trainset)

print(
    "Movie recommendation models loaded successfully!"
)


# ==================================================
# HELPER FUNCTIONS
# ==================================================

def _find_movie(movie_name):
    """Find a movie using exact or partial title matching."""

    if not isinstance(movie_name, str) or not movie_name.strip():
        print("Please enter a valid movie title.")
        return None

    query = movie_name.strip().lower()

    titles = movies["title"].astype(str)

    exact_matches = movies[
        titles.str.lower() == query
    ]

    if len(exact_matches) == 1:
        return int(exact_matches.index[0])

    if not exact_matches.empty:
        matches = exact_matches

    else:

        matches = movies[
            titles.str.lower().str.startswith(
                query,
                na=False
            )
        ]

        if matches.empty:

            matches = movies[
                titles.str.contains(
                    query,
                    case=False,
                    regex=False,
                    na=False
                )
            ]

    if matches.empty:
        print(f"No movie found matching '{movie_name}'.")
        return None

    matches = matches.copy()

    matches["_length"] = (
        matches["title"].astype(str).str.len()
    )

    matches = matches.sort_values("_length")

    total = len(matches)
    matches = matches.head(10)

    print(f"\nFound {total} matching movies.")
    print(f"Showing up to {len(matches)} results:\n")

    for number, (_, movie) in enumerate(
        matches.iterrows(),
        start=1
    ):
        print(f"{number}. {movie['title']}")

    while True:

        choice = input(
            f"\nChoose a movie number (1-{len(matches)}): "
        ).strip()

        if choice.isdigit():

            choice = int(choice)

            if 1 <= choice <= len(matches):
                return int(matches.index[choice - 1])

        print(
            f"Invalid selection! Enter a number "
            f"from 1 to {len(matches)}."
        )


def _valid_user(user_id):
    """Check whether a MovieLens user exists."""

    try:
        user_id = int(user_id)

    except (ValueError, TypeError):
        print("User ID must be a number.")
        return None

    if user_id not in rating_matrix.index:

        print(
            f"User {user_id} was not found in the ratings data."
        )

        return None

    return user_id


def _movie_details(movie_ids):
    """Return movie details for supplied IDs."""

    return movies[
        movies["movieId"].isin(movie_ids)
    ].copy()


def _print_recommendations(
    results,
    score_name="Score"
):
    """Display recommendation results."""

    if results is None or results.empty:
        print("\nNo recommendations available.")
        return

    print("\nRecommended movies:")

    for number, (_, row) in enumerate(
        results.iterrows(),
        start=1
    ):

        if score_name in row.index:

            print(
                f"{number}. {row['title']} "
                f"({score_name}: {row[score_name]:.2f})"
            )

        else:

            print(f"{number}. {row['title']}")


def _normalize_scores(series):
    """Normalize scores between 0 and 1."""

    minimum = series.min()
    maximum = series.max()

    if maximum > minimum:

        return (
            (series - minimum) / (maximum - minimum)
        )

    return pd.Series(
        0.0,
        index=series.index
    )


def _find_movie_exact(movie_name):
    """Find a movie without requiring terminal input."""

    if not isinstance(movie_name, str):
        return None

    query = movie_name.strip().casefold()

    if not query:
        return None

    matches = movies[
        movies["title"].astype(str).str.casefold() == query
    ]

    if matches.empty:
        return None

    return int(matches.index[0])


# ==================================================
# SVD SCORING
# ==================================================

def _svd_scores(user_id, candidate_ids=None):
    """Predict ratings for candidate movies using SVD."""

    rated_ids = set(
        ratings.loc[
            ratings["userId"] == user_id,
            "movieId"
        ]
    )

    if candidate_ids is None:
        candidate_ids = movies["movieId"].tolist()

    candidate_ids = [
        movie_id
        for movie_id in candidate_ids
        if movie_id not in rated_ids
    ]

    predictions = {}

    for movie_id in candidate_ids:

        predictions[movie_id] = svd_model.predict(
            user_id,
            movie_id
        ).est

    return predictions


# ==================================================
# COLLABORATIVE FILTERING SCORING
# ==================================================

def _collaborative_scores(
    user_id,
    candidate_ids=None
):
    """Predict ratings using similar users."""

    user_position = rating_matrix.index.get_loc(
        user_id
    )

    similarities = user_similarity[user_position]

    similar_positions = np.argsort(
        similarities
    )[::-1]

    similar_users = []

    for position in similar_positions:

        similarity = similarities[position]

        if similarity <= 0:
            continue

        other_user_id = rating_matrix.index[position]

        if other_user_id == user_id:
            continue

        similar_users.append(
            (other_user_id, float(similarity))
        )

        if len(similar_users) >= MAX_SIMILAR_USERS:
            break

    if not similar_users:
        return {}

    rated_ids = set(
        ratings.loc[
            ratings["userId"] == user_id,
            "movieId"
        ]
    )

    if candidate_ids is None:
        candidate_ids = movies["movieId"].tolist()

    candidate_ids = [
        movie_id
        for movie_id in candidate_ids
        if movie_id not in rated_ids
    ]

    target_mean = float(
        user_mean_ratings.loc[user_id]
    )

    scores = {}

    for movie_id in candidate_ids:

        if movie_id not in rating_matrix.columns:
            continue

        weighted_deviation = 0.0
        similarity_sum = 0.0
        support_count = 0

        for other_user_id, similarity in similar_users:

            rating = rating_matrix.at[
                other_user_id,
                movie_id
            ]

            if rating <= 0:
                continue

            other_mean = float(
                user_mean_ratings.loc[other_user_id]
            )

            deviation = float(rating) - other_mean

            weighted_deviation += (
                similarity * deviation
            )

            similarity_sum += similarity
            support_count += 1

        if (
            support_count < MIN_COLLAB_SUPPORT
            or similarity_sum == 0
        ):
            continue

        predicted_rating = (
            target_mean
            + weighted_deviation / similarity_sum
        )

        scores[movie_id] = float(
            np.clip(
                predicted_rating,
                0.5,
                5.0
            )
        )

    return scores


# ==================================================
# MOVIELENS USER GENRE PROFILE
# ==================================================

def _user_genre_profile(user_id):
    """Build a genre profile from MovieLens rating history."""

    user_ratings = ratings[
        ratings["userId"] == user_id
    ].merge(
        movies[["movieId", "genres"]],
        on="movieId",
        how="inner"
    )

    if user_ratings.empty:
        return {}

    genre_rows = []

    for _, row in user_ratings.iterrows():

        movie_genres = [
            genre
            for genre in str(row["genres"]).split("|")
            if genre and genre != "(no genres listed)"
        ]

        for genre in movie_genres:

            genre_rows.append({
                "genre": genre,
                "rating": float(row["rating"])
            })

    if not genre_rows:
        return {}

    genre_ratings = (
        pd.DataFrame(genre_rows)
        .groupby("genre")["rating"]
        .mean()
    )

    profile = (
        (genre_ratings - 2.5) / 2.5
    ).clip(0, 1)

    return profile.sort_values(
        ascending=False
    ).to_dict()


def show_user_profile(user_id, top_n=5):
    """Display a MovieLens user's strongest genre preferences."""

    user_id = _valid_user(user_id)

    if user_id is None:
        return

    profile = _user_genre_profile(user_id)

    if not profile:

        print(
            "Not enough rating history to build a genre profile."
        )

        return

    print(
        f"\nPersonalized profile for User {user_id}"
    )

    print("Favourite genres:")

    positive_genres = [
        (genre, score)
        for genre, score in profile.items()
        if score > 0
    ]

    if not positive_genres:

        print(
            "No strong genre preferences found yet."
        )

        return

    for number, (genre, score) in enumerate(
        positive_genres[:top_n],
        start=1
    ):

        print(
            f"{number}. {genre} "
            f"(Preference: {score:.2f})"
        )


def _genre_preference_scores(
    user_id,
    candidate_ids
):
    """Calculate MovieLens genre preference scores."""

    profile = _user_genre_profile(user_id)

    scores = {}

    candidate_movies = movies[
        movies["movieId"].isin(candidate_ids)
    ]

    for _, movie in candidate_movies.iterrows():

        movie_genres = [
            genre
            for genre in str(movie["genres"]).split("|")
            if genre and genre != "(no genres listed)"
        ]

        if not movie_genres or not profile:

            scores[movie["movieId"]] = 0.0

            continue

        genre_scores = [
            profile.get(genre, 0.0)
            for genre in movie_genres
        ]

        scores[movie["movieId"]] = float(
            np.mean(genre_scores)
        )

    return scores


# ==================================================
# ORIGINAL RECOMMENDATION FUNCTIONS
# ==================================================

def recommend_by_movie(movie_name, top_n=10):

    movie_position = _find_movie(movie_name)

    if movie_position is None:
        return

    scores = movie_similarity[movie_position]

    ranked_positions = np.argsort(scores)[::-1]

    selected_movie_id = movies.iloc[
        movie_position
    ]["movieId"]

    results = []

    for position in ranked_positions:

        row = movies.iloc[position]

        if row["movieId"] == selected_movie_id:
            continue

        results.append({
            "title": row["title"],
            "Similarity": float(scores[position])
        })

        if len(results) >= top_n:
            break

    _print_recommendations(
        pd.DataFrame(results),
        "Similarity"
    )


def recommend_for_user(user_id, top_n=10):

    user_id = _valid_user(user_id)

    if user_id is None:
        return

    scores = _collaborative_scores(user_id)

    if not scores:

        print(
            "Not enough similar-user ratings. "
            "Try SVD recommendations."
        )

        return

    ranked = sorted(
        scores.items(),
        key=lambda item: item[1],
        reverse=True
    )

    top_items = ranked[:top_n]

    score_lookup = dict(top_items)

    results = _movie_details(
        [movie_id for movie_id, _ in top_items]
    )

    results["Score"] = results["movieId"].map(
        score_lookup
    )

    results = results.sort_values(
        "Score",
        ascending=False
    )

    _print_recommendations(
        results,
        "Score"
    )


def recommend_by_svd(user_id, top_n=10):

    user_id = _valid_user(user_id)

    if user_id is None:
        return

    scores = _svd_scores(user_id)

    if not scores:

        print(
            "No unrated movies available to recommend."
        )

        return

    ranked = sorted(
        scores.items(),
        key=lambda item: item[1],
        reverse=True
    )

    top_items = ranked[:top_n]

    score_lookup = dict(top_items)

    results = _movie_details(
        [movie_id for movie_id, _ in top_items]
    )

    results["Predicted Rating"] = results[
        "movieId"
    ].map(score_lookup)

    results = results.sort_values(
        "Predicted Rating",
        ascending=False
    )

    _print_recommendations(
        results,
        "Predicted Rating"
    )


# ==================================================
# ORIGINAL HYBRID RECOMMENDATIONS
# ==================================================

def _calculate_movielens_hybrid(
    user_id,
    movie_position,
    top_n=10
):
    """Calculate original MovieLens hybrid recommendations."""

    selected_movie_id = movies.iloc[
        movie_position
    ]["movieId"]

    rated_ids = set(
        ratings.loc[
            ratings["userId"] == user_id,
            "movieId"
        ]
    )

    candidate_movies = movies[
        (~movies["movieId"].isin(rated_ids))
        & (movies["movieId"] != selected_movie_id)
    ].copy()

    if candidate_movies.empty:
        return pd.DataFrame()

    candidate_ids = candidate_movies["movieId"].tolist()

    content_lookup = {
        movies.iloc[position]["movieId"]: float(
            movie_similarity[movie_position][position]
        )
        for position in range(len(movies))
    }

    collaborative = _collaborative_scores(
        user_id,
        candidate_ids
    )

    svd = _svd_scores(
        user_id,
        candidate_ids
    )

    genre_preferences = _genre_preference_scores(
        user_id,
        candidate_ids
    )

    candidate_movies["Content"] = (
        candidate_movies["movieId"]
        .map(content_lookup)
        .fillna(0)
    )

    candidate_movies["Collaborative"] = (
        candidate_movies["movieId"]
        .map(collaborative)
        .fillna(0)
    )

    candidate_movies["SVD"] = (
        candidate_movies["movieId"]
        .map(svd)
        .fillna(0)
    )

    candidate_movies["Genre Preference"] = (
        candidate_movies["movieId"]
        .map(genre_preferences)
        .fillna(0)
    )

    for column in [
        "Content",
        "Collaborative",
        "SVD"
    ]:

        candidate_movies[column] = _normalize_scores(
            candidate_movies[column]
        )

    candidate_movies["Hybrid Score"] = (
        CONTENT_WEIGHT * candidate_movies["Content"]
        + COLLAB_WEIGHT * candidate_movies["Collaborative"]
        + SVD_WEIGHT * candidate_movies["SVD"]
        + GENRE_WEIGHT * candidate_movies["Genre Preference"]
    )

    return (
        candidate_movies
        .sort_values(
            "Hybrid Score",
            ascending=False
        )
        .head(top_n)
        .reset_index(drop=True)
    )


def recommend_hybrid(
    user_id,
    movie_name,
    top_n=10
):

    user_id = _valid_user(user_id)

    if user_id is None:
        return

    movie_position = _find_movie(movie_name)

    if movie_position is None:
        return

    results = _calculate_movielens_hybrid(
        user_id,
        movie_position,
        top_n
    )

    if results.empty:

        print("No recommendations available.")

        return

    selected_title = movies.iloc[
        movie_position
    ]["title"]

    print(
        f"\nPersonalized movies similar to '{selected_title}'"
    )

    show_user_profile(user_id)

    _print_recommendations(
        results,
        "Hybrid Score"
    )


# ==================================================
# GENERATE CANDIDATES
# ==================================================

def generate_candidates(
    user_id,
    movie_name,
    candidate_limit=100
):

    user_id = _valid_user(user_id)

    if user_id is None:
        return []

    if (
        not isinstance(candidate_limit, int)
        or isinstance(candidate_limit, bool)
        or candidate_limit <= 0
    ):

        print(
            "Candidate limit must be a positive integer."
        )

        return []

    movie_position = _find_movie(movie_name)

    if movie_position is None:
        return []

    selected_movie_id = movies.iloc[
        movie_position
    ]["movieId"]

    rated_ids = set(
        ratings.loc[
            ratings["userId"] == user_id,
            "movieId"
        ]
    )

    excluded_ids = rated_ids | {selected_movie_id}

    content_positions = np.argsort(
        movie_similarity[movie_position]
    )[::-1]

    content_ids = [
        movies.iloc[position]["movieId"]
        for position in content_positions
        if movies.iloc[position]["movieId"] not in excluded_ids
    ]

    svd_scores = _svd_scores(user_id)

    svd_ids = [
        movie_id
        for movie_id, score in sorted(
            svd_scores.items(),
            key=lambda item: item[1],
            reverse=True
        )
        if movie_id not in excluded_ids
    ]

    collaborative_scores = _collaborative_scores(
        user_id
    )

    collaborative_ids = [
        movie_id
        for movie_id, score in sorted(
            collaborative_scores.items(),
            key=lambda item: item[1],
            reverse=True
        )
        if movie_id not in excluded_ids
    ]

    candidate_ids = []
    seen = set()

    sources = [
        content_ids,
        svd_ids,
        collaborative_ids
    ]

    max_length = max(
        (len(source) for source in sources),
        default=0
    )

    for index in range(max_length):

        for source in sources:

            if index < len(source):

                movie_id = source[index]

                if movie_id not in seen:

                    candidate_ids.append(movie_id)

                    seen.add(movie_id)

                    if len(candidate_ids) >= candidate_limit:
                        break

        if len(candidate_ids) >= candidate_limit:
            break

    print(
        f"\nGenerated {len(candidate_ids)} candidates:"
    )

    results = _movie_details(
        candidate_ids[:10]
    )

    for number, title in enumerate(
        results["title"],
        start=1
    ):

        print(f"{number}. {title}")

    if len(candidate_ids) > 10:

        print(
            f"...and {len(candidate_ids) - 10} more."
        )

    return candidate_ids


# ==================================================
# STREAMLIT WEB APP FUNCTIONS
# ==================================================

def get_all_movies():
    """Return a copy of the movie catalogue."""
    return movies.copy()


def get_available_genres():
    """Return the sorted list of available genres."""

    genre_set = set()

    for genre_list in movies["genres"].fillna(""):

        for genre in str(genre_list).split("|"):

            if genre and genre != "(no genres listed)":
                genre_set.add(genre)

    return sorted(genre_set)


def get_hybrid_recommendations(
    user_id,
    movie_name,
    top_n=10
):
    """
    Original MovieLens hybrid recommendation function.
    Preserved for compatibility with the existing Streamlit app.
    """

    try:
        user_id = int(user_id)

    except (ValueError, TypeError):
        return pd.DataFrame()

    if user_id not in rating_matrix.index:
        return pd.DataFrame()

    if (
        not isinstance(top_n, int)
        or isinstance(top_n, bool)
        or top_n <= 0
    ):
        return pd.DataFrame()

    movie_position = _find_movie_exact(movie_name)

    if movie_position is None:
        return pd.DataFrame()

    return _calculate_movielens_hybrid(
        user_id,
        movie_position,
        top_n
    )


# ==================================================
# CINEMATCH ACCOUNT PERSONALIZATION
# ==================================================

def _cinematch_rating_scores(
    user_ratings,
    candidate_ids
):
    """
    Calculate recommendation scores from a CineMatch
    account's saved movie ratings.

    Higher ratings give more positive influence.
    Lower ratings give negative influence.
    """

    if not user_ratings:
        return {}

    rating_map = {
        int(movie_id): float(rating)
        for movie_id, rating in user_ratings
    }

    candidate_scores = {}

    rated_movie_positions = {}

    for movie_id, rating in rating_map.items():

        matches = movies.index[
            movies["movieId"] == movie_id
        ].tolist()

        if matches:
            rated_movie_positions[matches[0]] = rating

    if not rated_movie_positions:
        return {}

    for candidate_id in candidate_ids:

        candidate_matches = movies.index[
            movies["movieId"] == candidate_id
        ].tolist()

        if not candidate_matches:
            continue

        candidate_position = candidate_matches[0]

        weighted_score = 0.0
        weight_sum = 0.0

        for rated_position, rating in rated_movie_positions.items():

            similarity = float(
                movie_similarity[
                    candidate_position,
                    rated_position
                ]
            )

            # Ratings above 3 contribute positively.
            # Ratings below 3 contribute negatively.
            rating_weight = (rating - 3.0) / 2.0

            weighted_score += (
                similarity * rating_weight
            )

            weight_sum += abs(rating_weight)

        if weight_sum > 0:

            candidate_scores[candidate_id] = (
                weighted_score / weight_sum
            )

        else:

            candidate_scores[candidate_id] = 0.0

    return candidate_scores


def _cinematch_genre_scores(
    candidate_ids,
    saved_genres,
    user_ratings
):
    """
    Calculate genre scores using saved preferences.

    If no explicit genre preferences exist, derive
    preferences from the user's saved movie ratings.
    """

    genre_weights = {}

    # Explicit saved genre preferences take priority.
    for genre in saved_genres:

        genre_weights[str(genre)] = 1.0

    # If no preferences were selected, derive them
    # from positively rated movies.
    if not genre_weights and user_ratings:

        rating_map = {
            int(movie_id): float(rating)
            for movie_id, rating in user_ratings
        }

        for movie_id, rating in rating_map.items():

            if rating <= 3.0:
                continue

            movie_rows = movies[
                movies["movieId"] == movie_id
            ]

            if movie_rows.empty:
                continue

            movie_genres = str(
                movie_rows.iloc[0]["genres"]
            ).split("|")

            for genre in movie_genres:

                if (
                    genre
                    and genre != "(no genres listed)"
                ):

                    genre_weights[genre] = (
                        genre_weights.get(genre, 0.0)
                        + (rating - 3.0) / 2.0
                    )

    scores = {}

    for candidate_id in candidate_ids:

        movie_rows = movies[
            movies["movieId"] == candidate_id
        ]

        if movie_rows.empty:
            continue

        candidate_genres = [
            genre
            for genre in str(
                movie_rows.iloc[0]["genres"]
            ).split("|")
            if genre and genre != "(no genres listed)"
        ]

        if not candidate_genres or not genre_weights:

            scores[candidate_id] = 0.0

            continue

        matching_score = sum(
            genre_weights.get(genre, 0.0)
            for genre in candidate_genres
        )

        scores[candidate_id] = (
            matching_score / len(candidate_genres)
        )

    return scores


def get_personalized_recommendations(
    cinematch_user_id,
    movie_name,
    top_n=10
):
    """
    Generate recommendations using the actual logged-in
    CineMatch account's saved ratings and genre preferences.

    This function does not use a MovieLens user ID.
    """

    try:
        cinematch_user_id = int(cinematch_user_id)

    except (ValueError, TypeError):
        return pd.DataFrame()

    if (
        not isinstance(top_n, int)
        or isinstance(top_n, bool)
        or top_n <= 0
    ):
        return pd.DataFrame()

    movie_position = _find_movie_exact(movie_name)

    if movie_position is None:
        return pd.DataFrame()

    selected_movie_id = int(
        movies.iloc[movie_position]["movieId"]
    )

    # Retrieve data belonging to the logged-in account.
    try:

        user_ratings = db.get_user_ratings(
            cinematch_user_id
        )

        saved_genres = db.get_preferences(
            cinematch_user_id
        )

    except Exception:
        return pd.DataFrame()

    rated_ids = {
        int(movie_id)
        for movie_id, rating in user_ratings
    }

    # Exclude previously rated movies and the reference movie.
    candidate_movies = movies[
        (~movies["movieId"].isin(rated_ids))
        & (movies["movieId"] != selected_movie_id)
    ].copy()

    if candidate_movies.empty:
        return pd.DataFrame()

    candidate_ids = candidate_movies[
        "movieId"
    ].astype(int).tolist()

    # 1. Content similarity to the selected reference movie.
    content_scores = {
        int(movies.iloc[position]["movieId"]): float(
            movie_similarity[movie_position][position]
        )
        for position in range(len(movies))
    }

    # 2. Similarity to movies rated by this CineMatch user.
    rating_scores = _cinematch_rating_scores(
        user_ratings,
        candidate_ids
    )

    # 3. Match against saved genre preferences.
    genre_scores = _cinematch_genre_scores(
        candidate_ids,
        saved_genres,
        user_ratings
    )

    candidate_movies["Content Score"] = (
        candidate_movies["movieId"]
        .map(content_scores)
        .fillna(0.0)
    )

    candidate_movies["Rating Profile Score"] = (
        candidate_movies["movieId"]
        .map(rating_scores)
        .fillna(0.0)
    )

    candidate_movies["Genre Preference Score"] = (
        candidate_movies["movieId"]
        .map(genre_scores)
        .fillna(0.0)
    )

    # Normalize content similarity.
    candidate_movies["Content Score"] = (
        _normalize_scores(
            candidate_movies["Content Score"]
        )
    )

    # Normalize the rating-profile scores.
    candidate_movies["Rating Profile Score"] = (
        _normalize_scores(
            candidate_movies["Rating Profile Score"]
        )
    )

    # Normalize genre scores.
    candidate_movies["Genre Preference Score"] = (
        _normalize_scores(
            candidate_movies["Genre Preference Score"]
        )
    )

    # Final CineMatch personalized score.
    candidate_movies["Personalized Score"] = (
        CINEMATCH_CONTENT_WEIGHT
        * candidate_movies["Content Score"]

        + CINEMATCH_RATING_WEIGHT
        * candidate_movies["Rating Profile Score"]

        + CINEMATCH_GENRE_WEIGHT
        * candidate_movies["Genre Preference Score"]
    )

    results = (
        candidate_movies
        .sort_values(
            "Personalized Score",
            ascending=False
        )
        .head(top_n)
        .reset_index(drop=True)
    )

    return results
