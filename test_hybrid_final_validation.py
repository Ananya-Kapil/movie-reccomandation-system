
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from surprise import Dataset, Reader, SVD


# ==========================================
# CONFIGURATION
# ==========================================

TOP_K = 10
RANDOM_STATE = 123

# Tuned four-component hybrid weights
CONTENT_WEIGHT = 0.05
COLLAB_WEIGHT = 0.20
SVD_WEIGHT = 0.60
GENRE_WEIGHT = 0.15

MIN_SUPPORT = 3
MAX_SIMILAR_USERS = 50


# ==========================================
# LOAD DATA
# ==========================================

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

movies["genres"] = movies["genres"].fillna("")
movies["title"] = movies["title"].fillna("Unknown")

ratings = ratings[
    ratings["movieId"].isin(movies["movieId"])
].copy()

if ratings.empty:
    raise ValueError("No valid ratings found.")

movie_ids = movies["movieId"].tolist()

movie_id_to_index = {
    movie_id: index
    for index, movie_id in enumerate(movie_ids)
}

print("Data loaded successfully!")


# ==========================================
# CONTENT MODEL
# ==========================================

tfidf = TfidfVectorizer(
    token_pattern=r"[^|]+"
)

tfidf_matrix = tfidf.fit_transform(
    movies["genres"]
)

movie_similarity = cosine_similarity(
    tfidf_matrix
)

print("Content model prepared!")


# ==========================================
# TRAIN / TEST SPLIT
# ==========================================

train_data, test_data = train_test_split(
    ratings,
    test_size=0.20,
    random_state=RANDOM_STATE
)

print(f"Training ratings: {len(train_data)}")
print(f"Testing ratings:  {len(test_data)}")


# ==========================================
# SVD MODEL
# ==========================================

reader = Reader(
    rating_scale=(0.5, 5.0)
)

dataset = Dataset.load_from_df(
    train_data[["userId", "movieId", "rating"]],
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

print("SVD model trained!")


# ==========================================
# COLLABORATIVE FILTERING
# ==========================================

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

user_index_map = {
    user_id: index
    for index, user_id in enumerate(rating_matrix.index)
}

print("Collaborative model prepared!")


# ==========================================
# USER GENRE PROFILE
# ==========================================

def get_genre_profile(user_id):

    user_ratings = train_data[
        train_data["userId"] == user_id
    ].merge(
        movies[["movieId", "genres"]],
        on="movieId",
        how="inner"
    )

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


def get_genre_scores(user_id, candidate_movies):

    profile = get_genre_profile(user_id)

    scores = {}

    for _, movie in candidate_movies.iterrows():

        genres = [
            genre
            for genre in str(movie["genres"]).split("|")
            if genre and genre != "(no genres listed)"
        ]

        if not genres or not profile:
            scores[movie["movieId"]] = 0.0
        else:
            scores[movie["movieId"]] = float(
                np.mean([
                    profile.get(genre, 0.0)
                    for genre in genres
                ])
            )

    return scores


# ==========================================
# COLLABORATIVE SCORES
# ==========================================

def get_collaborative_scores(user_id, candidate_ids):

    user_position = user_index_map[user_id]

    similarities = user_similarity[user_position]

    similar_positions = np.argsort(similarities)[::-1]

    similar_users = []

    for position in similar_positions:

        similarity = similarities[position]

        if similarity <= 0:
            continue

        other_user_id = rating_matrix.index[position]

        similar_users.append(
            (other_user_id, float(similarity))
        )

        if len(similar_users) >= MAX_SIMILAR_USERS:
            break

    if not similar_users:
        return {}

    valid_candidates = [
        movie_id
        for movie_id in candidate_ids
        if movie_id in rating_matrix.columns
    ]

    if not valid_candidates:
        return {}

    neighbor_ids = [
        user_id
        for user_id, _ in similar_users
    ]

    similarities_array = np.array(
        [score for _, score in similar_users]
    )

    neighbor_ratings = rating_matrix.loc[
        neighbor_ids,
        valid_candidates
    ].to_numpy(dtype=float)

    neighbor_means = user_mean_ratings.loc[
        neighbor_ids
    ].to_numpy(dtype=float)

    observed = neighbor_ratings > 0

    deviations = (
        neighbor_ratings - neighbor_means[:, None]
    )

    weighted_deviations = np.where(
        observed,
        deviations * similarities_array[:, None],
        0
    )

    similarity_sums = (
        observed * similarities_array[:, None]
    ).sum(axis=0)

    support_counts = observed.sum(axis=0)

    target_mean = float(
        user_mean_ratings.loc[user_id]
    )

    scores = {}

    for index, movie_id in enumerate(valid_candidates):

        if support_counts[index] < MIN_SUPPORT:
            continue

        if similarity_sums[index] == 0:
            continue

        prediction = (
            target_mean
            + weighted_deviations[:, index].sum()
            / similarity_sums[index]
        )

        scores[movie_id] = float(
            np.clip(prediction, 0.5, 5.0)
        )

    return scores


# ==========================================
# FAST SVD SCORING
# ==========================================

def get_svd_scores(user_id, candidate_ids):
    """
    Calculate SVD predictions directly from learned factors.
    This avoids millions of individual predict() calls.
    """

    inner_user_id = trainset.to_inner_uid(user_id)

    known_ids = []
    known_inner_ids = []
    unknown_ids = []

    for movie_id in candidate_ids:

        try:
            inner_id = trainset.to_inner_iid(movie_id)

            known_ids.append(movie_id)
            known_inner_ids.append(inner_id)

        except ValueError:
            unknown_ids.append(movie_id)

    scores = {}

    if known_inner_ids:

        inner_ids = np.array(
            known_inner_ids,
            dtype=int
        )

        predictions = (
            trainset.global_mean
            + svd_model.bu[inner_user_id]
            + svd_model.bi[inner_ids]
            + np.dot(
                svd_model.qi[inner_ids],
                svd_model.pu[inner_user_id]
            )
        )

        predictions = np.clip(
            predictions,
            0.5,
            5.0
        )

        scores.update(
            zip(known_ids, predictions)
        )

    # Surprise fallback for movies absent from SVD training.
    for movie_id in unknown_ids:

        scores[movie_id] = svd_model.predict(
            user_id,
            movie_id
        ).est

    return scores


# ==========================================
# NORMALIZATION
# ==========================================

def normalize_scores(series):

    minimum = series.min()
    maximum = series.max()

    if maximum > minimum:
        return (
            series - minimum
        ) / (
            maximum - minimum
        )

    return pd.Series(
        0.0,
        index=series.index
    )


# ==========================================
# RELEVANT TEST MOVIES
# ==========================================

test_relevant_by_user = {}

for user_id, group in test_data.groupby("userId"):

    relevant = set(
        group.loc[
            group["rating"] >= 4,
            "movieId"
        ]
    )

    if relevant:
        test_relevant_by_user[user_id] = relevant


train_movies_by_user = (
    train_data.groupby("userId")["movieId"]
    .apply(set)
    .to_dict()
)


# ==========================================
# HYBRID EVALUATION
# ==========================================

precisions = []
recalls = []
ndcgs = []

users_evaluated = 0

print("\nStarting hybrid validation...")

for user_id, relevant_movies in test_relevant_by_user.items():

    if user_id not in user_index_map:
        continue

    rated_ids = train_movies_by_user.get(
        user_id,
        set()
    )

    if not rated_ids:
        continue

    # Highest-rated training movie as reference.
    user_train = train_data[
        train_data["userId"] == user_id
    ]

    reference_row = user_train.loc[
        user_train["rating"].idxmax()
    ]

    reference_movie_id = reference_row["movieId"]

    if reference_movie_id not in movie_id_to_index:
        continue

    reference_index = movie_id_to_index[
        reference_movie_id
    ]

    # Candidate generation.
    candidate_movies = movies[
        (~movies["movieId"].isin(rated_ids))
        & (movies["movieId"] != reference_movie_id)
    ].copy()

    if candidate_movies.empty:
        continue

    candidate_ids = candidate_movies[
        "movieId"
    ].tolist()

    # Content scores.
    content_scores = {
        movie_id: float(
            movie_similarity[
                reference_index,
                movie_id_to_index[movie_id]
            ]
        )
        for movie_id in candidate_ids
    }

    # Collaborative scores.
    collaborative_scores = get_collaborative_scores(
        user_id,
        candidate_ids
    )

    # Fast SVD scores.
    svd_scores = get_svd_scores(
        user_id,
        candidate_ids
    )

    # Genre preference scores.
    genre_scores = get_genre_scores(
        user_id,
        candidate_movies
    )

    # Combine recommendation signals.
    candidate_movies["Content"] = (
        candidate_movies["movieId"]
        .map(content_scores)
        .fillna(0)
    )

    candidate_movies["Collaborative"] = (
        candidate_movies["movieId"]
        .map(collaborative_scores)
        .fillna(0)
    )

    candidate_movies["SVD"] = (
        candidate_movies["movieId"]
        .map(svd_scores)
        .fillna(0)
    )

    candidate_movies["Genre Preference"] = (
        candidate_movies["movieId"]
        .map(genre_scores)
        .fillna(0)
    )

    # Match production normalization.
    for column in [
        "Content",
        "Collaborative",
        "SVD"
    ]:

        candidate_movies[column] = normalize_scores(
            candidate_movies[column]
        )

    # Tuned four-component hybrid weights.
    candidate_movies["Hybrid Score"] = (
        CONTENT_WEIGHT * candidate_movies["Content"]
        + COLLAB_WEIGHT * candidate_movies["Collaborative"]
        + SVD_WEIGHT * candidate_movies["SVD"]
        + GENRE_WEIGHT * candidate_movies["Genre Preference"]
    )

    # Top K recommendations.
    top_movies = candidate_movies.nlargest(
        TOP_K,
        "Hybrid Score"
    )

    recommended_ids = top_movies["movieId"].tolist()

    hits = len(
        set(recommended_ids) & relevant_movies
    )

    precision = hits / TOP_K
    recall = hits / len(relevant_movies)

    # ======================================
    # CORRECTED BINARY NDCG@10
    # ======================================

    relevance = np.array([
        1 if movie_id in relevant_movies else 0
        for movie_id in recommended_ids
    ])

    discounts = np.log2(
        np.arange(2, len(relevance) + 2)
    )

    dcg = np.sum(
        relevance / discounts
    )

    # Ideal ranking uses ALL relevant held-out
    # movies, not only hits in the recommendations.
    ideal_hits = min(
        len(relevant_movies),
        TOP_K
    )

    ideal_discounts = np.log2(
        np.arange(2, ideal_hits + 2)
    )

    idcg = np.sum(
        1.0 / ideal_discounts
    )

    ndcg = (
        dcg / idcg
        if idcg > 0
        else 0.0
    )

    precisions.append(precision)
    recalls.append(recall)
    ndcgs.append(ndcg)

    users_evaluated += 1

    if users_evaluated % 50 == 0:
        print(
            f"Evaluated {users_evaluated} users..."
        )


# ==========================================
# FINAL RESULTS
# ==========================================

print("\n")
print("=" * 55)
print("CINEMATCH HYBRID VALIDATION")
print("=" * 55)

print(f"Content Weight:       {CONTENT_WEIGHT}")
print(f"Collaborative Weight: {COLLAB_WEIGHT}")
print(f"SVD Weight:           {SVD_WEIGHT}")
print(f"Genre Weight:         {GENRE_WEIGHT}")

print()

if users_evaluated > 0:

    print(
        f"Precision@{TOP_K}: "
        f"{np.mean(precisions):.4f}"
    )

    print(
        f"Recall@{TOP_K}:    "
        f"{np.mean(recalls):.4f}"
    )

    print(
        f"NDCG@{TOP_K}:      "
        f"{np.mean(ndcgs):.4f}"
    )

    print(
        f"Users evaluated: {users_evaluated}"
    )

else:
    print("No users could be evaluated.")

print("=" * 55)
print("Hybrid validation completed!")

print(
    "\nNote: Reference movie is the user's highest-rated "
    "training movie. This is an offline evaluation proxy, "
    "not an exact reproduction of interactive user-selected "
    "reference movie recommendations."
)

