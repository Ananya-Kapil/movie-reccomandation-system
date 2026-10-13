
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from surprise import Dataset, Reader, SVD


# --------------------------------------------------
# LOAD DATA
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"

movies = pd.read_csv(DATA_DIR / "movies.csv").reset_index(drop=True)
ratings = pd.read_csv(DATA_DIR / "ratings.csv")

required_movies = {"movieId", "title", "genres"}
required_ratings = {"userId", "movieId", "rating"}

if not required_movies.issubset(movies.columns):
    raise ValueError("movies.csv must contain movieId, title, genres")

if not required_ratings.issubset(ratings.columns):
    raise ValueError("ratings.csv must contain userId, movieId, rating")

movies["genres"] = movies["genres"].fillna("")
movies["title"] = movies["title"].fillna("Unknown")

# Keep only ratings for movies present in movies.csv
ratings = ratings[ratings["movieId"].isin(movies["movieId"])].copy()

if ratings.empty:
    raise ValueError("No matching movie ratings found in the CSV files.")

# --------------------------------------------------
# CONTENT-BASED MODEL
# --------------------------------------------------

tfidf = TfidfVectorizer(token_pattern=r"[^|]+")
tfidf_matrix = tfidf.fit_transform(movies["genres"])
movie_similarity = cosine_similarity(tfidf_matrix)

# --------------------------------------------------
# COLLABORATIVE FILTERING MODEL
# --------------------------------------------------

rating_matrix = ratings.pivot_table(
    index="userId",
    columns="movieId",
    values="rating",
    fill_value=0
)

user_similarity = cosine_similarity(rating_matrix.values)

# --------------------------------------------------
# SVD MODEL
# --------------------------------------------------

reader = Reader(rating_scale=(0.5, 5.0))

dataset = Dataset.load_from_df(
    ratings[["userId", "movieId", "rating"]],
    reader
)

trainset = dataset.build_full_trainset()

svd_model = SVD(
    n_factors=50,
    n_epochs=20,
    lr_all=0.005,
    reg_all=0.02,
    random_state=42
)

svd_model.fit(trainset)

print("Movie recommendation models loaded successfully!")


# --------------------------------------------------
# HELPER FUNCTIONS
# --------------------------------------------------

def _find_movie(movie_name):
    """Find a movie by its title, ignoring letter case."""

    if not isinstance(movie_name, str) or not movie_name.strip():
        print("Please enter a valid movie title.")
        return None

    matches = movies[
        movies["title"].str.contains(
            movie_name.strip(),
            case=False,
            regex=False,
            na=False
        )
    ]

    if matches.empty:
        print(f"No movie found matching '{movie_name}'.")
        return None

    if len(matches) == 1:
        return int(matches.index[0])

    print("\nMultiple movies found:")
    for number, (_, movie) in enumerate(matches.iterrows(), start=1):
        print(f"{number}. {movie['title']}")

    try:
        choice = int(input("Choose a movie number: "))
        if 1 <= choice <= len(matches):
            return int(matches.index[choice - 1])
    except ValueError:
        pass

    print("Invalid selection.")
    return None


def _valid_user(user_id):
    """Check whether a user exists in the ratings data."""

    try:
        user_id = int(user_id)
    except (ValueError, TypeError):
        print("User ID must be a number.")
        return None

    if user_id not in rating_matrix.index:
        print(f"User {user_id} was not found in the ratings data.")
        return None

    return user_id


def _movie_details(movie_ids):
    """Return movie rows for the supplied movie IDs."""

    return movies[movies["movieId"].isin(movie_ids)].copy()


def _print_recommendations(results, score_name="Score"):
    """Display recommendation results."""

    if results is None or results.empty:
        print("\nNo recommendations available.")
        return

    print("\nRecommended movies:")
    for number, (_, row) in enumerate(results.iterrows(), start=1):
        if score_name in row.index:
            print(
                f"{number}. {row['title']} "
                f"({score_name}: {row[score_name]:.2f})"
            )
        else:
            print(f"{number}. {row['title']}")


def _svd_scores(user_id, candidate_ids=None):
    """Predict ratings for candidate movies using SVD."""

    rated_ids = set(
        ratings.loc[ratings["userId"] == user_id, "movieId"]
    )

    if candidate_ids is None:
        candidate_ids = movies["movieId"].tolist()

    candidate_ids = [
        movie_id for movie_id in candidate_ids
        if movie_id not in rated_ids
    ]

    predictions = []

    for movie_id in candidate_ids:
        prediction = svd_model.predict(user_id, movie_id).est
        predictions.append((movie_id, prediction))

    return dict(predictions)


def _collaborative_scores(user_id, candidate_ids=None):
    """Estimate movie preferences using similar users' ratings."""

    user_position = rating_matrix.index.get_loc(user_id)
    similarities = user_similarity[user_position]

    similar_positions = np.argsort(similarities)[::-1]
    similar_user_ids = rating_matrix.index[similar_positions]

    rated_ids = set(
        ratings.loc[ratings["userId"] == user_id, "movieId"]
    )

    if candidate_ids is None:
        candidate_ids = movies["movieId"].tolist()

    candidate_ids = [
        movie_id for movie_id in candidate_ids
        if movie_id not in rated_ids
    ]

    scores = {}

    for movie_id in candidate_ids:
        weighted_sum = 0.0
        similarity_sum = 0.0

        for other_user_id in similar_user_ids:
            if other_user_id == user_id:
                continue

            if movie_id not in rating_matrix.columns:
                continue

            rating = rating_matrix.loc[other_user_id, movie_id]

            if rating > 0:
                similarity = similarities[
                    rating_matrix.index.get_loc(other_user_id)
                ]

                if similarity > 0:
                    weighted_sum += similarity * rating
                    similarity_sum += similarity

        if similarity_sum > 0:
            scores[movie_id] = weighted_sum / similarity_sum

    return scores


# --------------------------------------------------
# 1. RECOMMEND BY MOVIE
# --------------------------------------------------

def recommend_by_movie(movie_name, top_n=10):
    movie_position = _find_movie(movie_name)

    if movie_position is None:
        return

    scores = movie_similarity[movie_position]
    ranked_positions = np.argsort(scores)[::-1]

    selected_movie_id = movies.iloc[movie_position]["movieId"]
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

    _print_recommendations(pd.DataFrame(results), "Similarity")


# --------------------------------------------------
# 2. RECOMMEND FOR USER
# --------------------------------------------------

def recommend_for_user(user_id, top_n=10):
    user_id = _valid_user(user_id)

    if user_id is None:
        return

    scores = _collaborative_scores(user_id)

    if not scores:
        print("Not enough similar-user ratings. Try SVD recommendations.")
        return

    ranked = sorted(scores.items(), key=lambda item: item[1], reverse=True)
    top_ids = [movie_id for movie_id, _ in ranked[:top_n]]
    score_lookup = dict(ranked[:top_n])

    results = _movie_details(top_ids)
    results["Score"] = results["movieId"].map(score_lookup)
    results = results.sort_values("Score", ascending=False)

    _print_recommendations(results, "Score")


# --------------------------------------------------
# 3. SVD RECOMMENDATIONS
# --------------------------------------------------

def recommend_by_svd(user_id, top_n=10):
    user_id = _valid_user(user_id)

    if user_id is None:
        return

    scores = _svd_scores(user_id)

    if not scores:
        print("No unrated movies available to recommend.")
        return

    ranked = sorted(scores.items(), key=lambda item: item[1], reverse=True)
    top_items = ranked[:top_n]
    score_lookup = dict(top_items)

    results = _movie_details([movie_id for movie_id, _ in top_items])
    results["Predicted Rating"] = results["movieId"].map(score_lookup)
    results = results.sort_values("Predicted Rating", ascending=False)

    _print_recommendations(results, "Predicted Rating")


# --------------------------------------------------
# 4. HYBRID RECOMMENDATIONS
# --------------------------------------------------

def recommend_hybrid(user_id, movie_name, top_n=10):
    user_id = _valid_user(user_id)

    if user_id is None:
        return

    movie_position = _find_movie(movie_name)

    if movie_position is None:
        return

    selected_movie_id = movies.iloc[movie_position]["movieId"]

    rated_ids = set(
        ratings.loc[ratings["userId"] == user_id, "movieId"]
    )

    candidate_movies = movies[
        (~movies["movieId"].isin(rated_ids))
        & (movies["movieId"] != selected_movie_id)
    ].copy()

    if candidate_movies.empty:
        print("No unrated movies available.")
        return

    candidate_ids = candidate_movies["movieId"].tolist()

    content_lookup = {
        movies.iloc[position]["movieId"]: float(
            movie_similarity[movie_position][position]
        )
        for position in range(len(movies))
    }

    collaborative = _collaborative_scores(user_id, candidate_ids)
    svd = _svd_scores(user_id, candidate_ids)

    candidate_movies["Content"] = candidate_movies["movieId"].map(
        content_lookup
    ).fillna(0)

    candidate_movies["Collaborative"] = (
        candidate_movies["movieId"].map(collaborative).fillna(0)
    )

    candidate_movies["SVD"] = (
        candidate_movies["movieId"].map(svd).fillna(0)
    )

    # Normalize each score to a 0–1 scale.
    for column in ["Content", "Collaborative", "SVD"]:
        minimum = candidate_movies[column].min()
        maximum = candidate_movies[column].max()

        if maximum > minimum:
            candidate_movies[column] = (
                candidate_movies[column] - minimum
            ) / (maximum - minimum)
        else:
            candidate_movies[column] = 0.0

    candidate_movies["Hybrid Score"] = (
        0.1 * candidate_movies["Content"]
        + 0.3 * candidate_movies["Collaborative"]
        + 0.6 * candidate_movies["SVD"]
    )

    results = candidate_movies.sort_values(
        "Hybrid Score", ascending=False
    ).head(top_n)

    print(f"\nMovies similar to '{movies.iloc[movie_position]['title']}'")
    _print_recommendations(results, "Hybrid Score")


# --------------------------------------------------
# 5. GENERATE CANDIDATES
# --------------------------------------------------

def generate_candidates(user_id, movie_name, candidate_limit=100):
    user_id = _valid_user(user_id)

    if user_id is None:
        return []

    if not isinstance(candidate_limit, int) or candidate_limit <= 0:
        print("Candidate limit must be a positive integer.")
        return []

    movie_position = _find_movie(movie_name)

    if movie_position is None:
        return []

    selected_movie_id = movies.iloc[movie_position]["movieId"]

    rated_ids = set(
        ratings.loc[ratings["userId"] == user_id, "movieId"]
    )

    excluded_ids = rated_ids | {selected_movie_id}

    # Content-based candidates
    content_positions = np.argsort(
        movie_similarity[movie_position]
    )[::-1]

    content_ids = [
        movies.iloc[position]["movieId"]
        for position in content_positions
        if movies.iloc[position]["movieId"] not in excluded_ids
    ]

    # SVD candidates
    svd_scores = _svd_scores(user_id)
    svd_ids = [
        movie_id for movie_id, score in sorted(
            svd_scores.items(), key=lambda item: item[1], reverse=True
        )
        if movie_id not in excluded_ids
    ]

    # Collaborative candidates
    collaborative_scores = _collaborative_scores(user_id)
    collaborative_ids = [
        movie_id for movie_id, score in sorted(
            collaborative_scores.items(),
            key=lambda item: item[1],
            reverse=True
        )
        if movie_id not in excluded_ids
    ]

    # Combine the three sources fairly and remove duplicates.
    candidate_ids = []
    seen = set()

    sources = [content_ids, svd_ids, collaborative_ids]
    max_length = max((len(source) for source in sources), default=0)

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

    print(f"\nGenerated {len(candidate_ids)} candidates:")
    results = _movie_details(candidate_ids[:10])

    for number, title in enumerate(results["title"], start=1):
        print(f"{number}. {title}")

    if len(candidate_ids) > 10:
        print(f"...and {len(candidate_ids) - 10} more.")

    return candidate_ids
