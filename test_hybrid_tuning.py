
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from surprise import Dataset, Reader, SVD


# ==================================================
# CONFIGURATION
# ==================================================

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"

TOP_K = 10
RANDOM_STATE = 42
MAX_SIMILAR_USERS = 50
MIN_SUPPORT = 3

# Content, Collaborative, SVD, Genre
# Every configuration adds up to 1.0.

WEIGHT_CONFIGS = [
    (0.05, 0.20, 0.60, 0.15),
    (0.05, 0.25, 0.55, 0.15),
    (0.05, 0.30, 0.50, 0.15),
    (0.10, 0.20, 0.55, 0.15),
    (0.10, 0.25, 0.50, 0.15),
    (0.10, 0.30, 0.45, 0.15),
    (0.10, 0.25, 0.45, 0.20),
    (0.05, 0.25, 0.50, 0.20),
    (0.10, 0.20, 0.50, 0.20),
    (0.05, 0.30, 0.45, 0.20),
]


# ==================================================
# LOAD DATA
# ==================================================

movies = pd.read_csv(DATA_DIR / "movies.csv").reset_index(drop=True)
ratings = pd.read_csv(DATA_DIR / "ratings.csv")

movies["genres"] = movies["genres"].fillna("")
movies["title"] = movies["title"].fillna("Unknown")

ratings = ratings[
    ratings["movieId"].isin(movies["movieId"])
].copy()

if ratings.empty:
    raise ValueError("No matching movie ratings found.")

if ratings.duplicated(["userId", "movieId"]).any():
    raise ValueError("Duplicate userId/movieId ratings found.")

print("\nData loaded successfully!")


# ==================================================
# CONTENT MODEL
# ==================================================

tfidf = TfidfVectorizer(token_pattern=r"[^|]+")

genre_matrix = tfidf.fit_transform(
    movies["genres"]
)

movie_similarity = cosine_similarity(genre_matrix)

movie_id_to_index = {
    movie_id: index
    for index, movie_id in enumerate(movies["movieId"])
}


# ==================================================
# TRAIN / TEST SPLIT
# ==================================================

train_data, test_data = train_test_split(
    ratings,
    test_size=0.2,
    random_state=RANDOM_STATE
)

print("Training ratings:", len(train_data))
print("Testing ratings:", len(test_data))


# ==================================================
# TRAIN SVD
# ==================================================

reader = Reader(rating_scale=(0.5, 5.0))

train_dataset = Dataset.load_from_df(
    train_data[["userId", "movieId", "rating"]],
    reader
)

trainset = train_dataset.build_full_trainset()

svd_model = SVD(
    n_factors=50,
    n_epochs=20,
    lr_all=0.005,
    reg_all=0.02,
    random_state=RANDOM_STATE
)

svd_model.fit(trainset)

print("\nSVD model trained!")


# ==================================================
# COLLABORATIVE FILTERING MODEL
# ==================================================

rating_matrix = train_data.pivot_table(
    index="userId",
    columns="movieId",
    values="rating",
    fill_value=0
)

user_mean_ratings = train_data.groupby(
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

np.fill_diagonal(user_similarity, 0)

user_ids = rating_matrix.index.to_numpy()

user_index_map = {
    user_id: index
    for index, user_id in enumerate(user_ids)
}

train_movies_by_user = (
    train_data.groupby("userId")["movieId"]
    .apply(set)
    .to_dict()
)

print("Users prepared:", len(user_ids))


# ==================================================
# NORMALIZATION
# ==================================================

def normalize_scores(scores):

    if not scores:
        return {}

    values = np.array(
        list(scores.values()),
        dtype=float
    )

    minimum = values.min()
    maximum = values.max()

    if maximum <= minimum:
        return {
            key: 0.0
            for key in scores
        }

    return {
        key: float((value - minimum) / (maximum - minimum))
        for key, value in scores.items()
    }


# ==================================================
# COLLABORATIVE SCORES
# ==================================================

def get_collaborative_scores(user_id, candidate_ids):

    if user_id not in user_index_map:
        return {}

    user_position = user_index_map[user_id]

    similarities = user_similarity[user_position]

    similar_positions = np.argsort(similarities)[::-1]

    similar_users = []

    for position in similar_positions:

        similarity = float(similarities[position])

        if similarity <= 0:
            continue

        other_user_id = user_ids[position]

        if other_user_id == user_id:
            continue

        similar_users.append(
            (other_user_id, similarity)
        )

        if len(similar_users) >= MAX_SIMILAR_USERS:
            break

    if not similar_users:
        return {}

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

            weighted_deviation += similarity * deviation
            similarity_sum += similarity
            support_count += 1

        if support_count < MIN_SUPPORT:
            continue

        if similarity_sum == 0:
            continue

        prediction = (
            target_mean
            + weighted_deviation / similarity_sum
        )

        scores[movie_id] = float(
            np.clip(prediction, 0.5, 5.0)
        )

    return scores


# ==================================================
# GENRE PROFILE
# ==================================================

def get_genre_profile(user_id):

    user_ratings = train_data[
        train_data["userId"] == user_id
    ].merge(
        movies[["movieId", "genres"]],
        on="movieId",
        how="inner"
    )

    if user_ratings.empty:
        return {}

    genre_rows = []

    for _, row in user_ratings.iterrows():

        genres = [
            genre
            for genre in str(row["genres"]).split("|")
            if genre and genre != "(no genres listed)"
        ]

        for genre in genres:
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

    return profile.to_dict()


def get_genre_scores(user_id, candidate_ids):

    profile = get_genre_profile(user_id)

    scores = {}

    candidate_movies = movies[
        movies["movieId"].isin(candidate_ids)
    ]

    for _, movie in candidate_movies.iterrows():

        genres = [
            genre
            for genre in str(movie["genres"]).split("|")
            if genre and genre != "(no genres listed)"
        ]

        if not genres or not profile:
            scores[movie["movieId"]] = 0.0
            continue

        scores[movie["movieId"]] = float(
            np.mean([
                profile.get(genre, 0.0)
                for genre in genres
            ])
        )

    return scores


# ==================================================
# PREPARE EVALUATION USERS
# ==================================================

test_relevant_by_user = {}

for user_id, group in test_data.groupby("userId"):

    relevant = set(
        group[
            group["rating"] >= 4.0
        ]["movieId"]
    )

    if relevant:
        test_relevant_by_user[user_id] = relevant


evaluation_users = []

for user_id, relevant_movies in test_relevant_by_user.items():

    if user_id not in train_movies_by_user:
        continue

    user_train = train_data[
        train_data["userId"] == user_id
    ]

    if user_train.empty:
        continue

    # Highest-rated training movie acts as the
    # reference movie for content recommendations.

    reference_row = user_train.sort_values(
        ["rating", "movieId"],
        ascending=[False, True]
    ).iloc[0]

    reference_movie_id = reference_row["movieId"]

    if reference_movie_id not in movie_id_to_index:
        continue

    evaluation_users.append({
        "user_id": user_id,
        "relevant_movies": relevant_movies,
        "rated_movies": train_movies_by_user[user_id],
        "reference_index": movie_id_to_index[
            reference_movie_id
        ]
    })


print("\nEvaluation users:", len(evaluation_users))


# ==================================================
# PRE-COMPUTE FOUR COMPONENT SCORES
# ==================================================

print("\nPre-computing recommendation scores...")

all_movie_ids = movies["movieId"].tolist()

base_scores = {}

for user_data in evaluation_users:

    user_id = user_data["user_id"]
    rated_movies = user_data["rated_movies"]
    reference_index = user_data["reference_index"]

    reference_movie_id = movies.iloc[
        reference_index
    ]["movieId"]

    candidate_ids = [
        movie_id
        for movie_id in all_movie_ids
        if movie_id not in rated_movies
        and movie_id != reference_movie_id
    ]

    if not candidate_ids:
        continue

    # Content scores

    content_raw = {
        movie_id: float(
            movie_similarity[
                reference_index,
                movie_id_to_index[movie_id]
            ]
        )
        for movie_id in candidate_ids
    }

    # Collaborative scores

    collaborative_raw = get_collaborative_scores(
        user_id,
        candidate_ids
    )

    collaborative_complete = {
        movie_id: collaborative_raw.get(movie_id, 0.0)
        for movie_id in candidate_ids
    }

    # SVD scores

    svd_raw = {
        movie_id: float(
            svd_model.predict(user_id, movie_id).est
        )
        for movie_id in candidate_ids
    }

    # Genre preference scores

    genre_raw = get_genre_scores(
        user_id,
        candidate_ids
    )

    # Normalize three signals to 0-1.
    # Genre preference is already between 0 and 1.

    content_norm = normalize_scores(content_raw)

    collaborative_norm = normalize_scores(
        collaborative_complete
    )

    svd_norm = normalize_scores(svd_raw)

    base_scores[user_id] = {
        movie_id: (
            content_norm.get(movie_id, 0.0),
            collaborative_norm.get(movie_id, 0.0),
            svd_norm.get(movie_id, 0.0),
            genre_raw.get(movie_id, 0.0)
        )
        for movie_id in candidate_ids
    }


# ==================================================
# NDCG CALCULATION
# ==================================================

def calculate_ndcg(top_movies, relevant_movies):

    relevance = np.array([
        1.0 if movie_id in relevant_movies else 0.0
        for movie_id in top_movies
    ])

    discounts = 1 / np.log2(
        np.arange(2, len(relevance) + 2)
    )

    dcg = np.sum(relevance * discounts)

    ideal_hits = min(
        len(relevant_movies),
        TOP_K
    )

    if ideal_hits == 0:
        return 0.0

    ideal_discounts = 1 / np.log2(
        np.arange(2, ideal_hits + 2)
    )

    idcg = np.sum(ideal_discounts)

    return float(dcg / idcg) if idcg > 0 else 0.0


# ==================================================
# TEST WEIGHT CONFIGURATIONS
# ==================================================

results = []

print("\nTesting four-component configurations...")

for (
    content_weight,
    collab_weight,
    svd_weight,
    genre_weight
) in WEIGHT_CONFIGS:

    precisions = []
    recalls = []
    ndcgs = []

    print(
        f"\nTesting: Content={content_weight}, "
        f"Collab={collab_weight}, "
        f"SVD={svd_weight}, "
        f"Genre={genre_weight}"
    )

    for user_data in evaluation_users:

        user_id = user_data["user_id"]

        if user_id not in base_scores:
            continue

        relevant_movies = user_data["relevant_movies"]

        user_scores = base_scores[user_id]

        recommendations = []

        for movie_id, components in user_scores.items():

            (
                content_score,
                collaborative_score,
                svd_score,
                genre_score
            ) = components

            hybrid_score = (
                content_weight * content_score
                + collab_weight * collaborative_score
                + svd_weight * svd_score
                + genre_weight * genre_score
            )

            recommendations.append(
                (movie_id, hybrid_score)
            )

        recommendations.sort(
            key=lambda item: item[1],
            reverse=True
        )

        top_movies = [
            movie_id
            for movie_id, score in recommendations[:TOP_K]
        ]

        if not top_movies:
            continue

        hits = len(
            set(top_movies) & relevant_movies
        )

        precisions.append(hits / TOP_K)

        recalls.append(
            hits / len(relevant_movies)
        )

        ndcgs.append(
            calculate_ndcg(
                top_movies,
                relevant_movies
            )
        )

    results.append({
        "Content Weight": content_weight,
        "Collaborative Weight": collab_weight,
        "SVD Weight": svd_weight,
        "Genre Weight": genre_weight,
        "Precision@10": np.mean(precisions) if precisions else 0,
        "Recall@10": np.mean(recalls) if recalls else 0,
        "NDCG@10": np.mean(ndcgs) if ndcgs else 0,
        "Users Evaluated": len(precisions)
    })


# ==================================================
# FINAL RESULTS
# ==================================================

results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    by=["NDCG@10", "Recall@10", "Precision@10"],
    ascending=False
)

print("\n" + "=" * 100)
print("CINEMATCH FOUR-COMPONENT HYBRID TUNING RESULTS")
print("=" * 100)

print(
    results_df.to_string(
        index=False,
        formatters={
            "Content Weight": "{:.2f}".format,
            "Collaborative Weight": "{:.2f}".format,
            "SVD Weight": "{:.2f}".format,
            "Genre Weight": "{:.2f}".format,
            "Precision@10": "{:.4f}".format,
            "Recall@10": "{:.4f}".format,
            "NDCG@10": "{:.4f}".format
        }
    )
)

print("=" * 100)

best = results_df.iloc[0]

print("\nBEST CONFIGURATION:")
print(
    f"Content:       {best['Content Weight']:.2f}\n"
    f"Collaborative: {best['Collaborative Weight']:.2f}\n"
    f"SVD:           {best['SVD Weight']:.2f}\n"
    f"Genre:         {best['Genre Weight']:.2f}"
)

print(
    f"\nPrecision@10: {best['Precision@10']:.4f}"
    f"\nRecall@10:    {best['Recall@10']:.4f}"
    f"\nNDCG@10:      {best['NDCG@10']:.4f}"
)

print(
    "\nNote: The reference movie is the user's highest-rated "
    "training movie. This is an offline evaluation proxy, "
    "not an exact reproduction of a user-selected movie."
)

print("\nHybrid tuning completed!")
