import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from surprise import Dataset, Reader, SVD


# ==========================================
# CONFIG
# ==========================================

TOP_K = 10

CONTENT_WEIGHT = 0.3
COLLAB_WEIGHT = 0.2
SVD_WEIGHT = 0.5

RANDOM_STATE = 42


# ==========================================
# LOAD DATA
# ==========================================

movies = pd.read_csv("data/movies.csv")
ratings = pd.read_csv("data/ratings.csv")

print("\n📂 Data loaded")


# ==========================================
# CONTENT MODEL
# ==========================================

movies["genres"] = movies["genres"].fillna("")

tfidf = TfidfVectorizer()

genre_matrix = tfidf.fit_transform(
    movies["genres"]
)

movie_similarity = cosine_similarity(
    genre_matrix
)

movie_id_to_index = dict(
    zip(
        movies["movieId"],
        movies.index
    )
)


# ==========================================
# TRAIN / TEST SPLIT
# ==========================================

train_data, test_data = train_test_split(
    ratings,
    test_size=0.2,
    random_state=RANDOM_STATE
)

print(
    f"Train ratings: {len(train_data)}"
)

print(
    f"Test ratings:  {len(test_data)}"
)


# ==========================================
# SVD MODEL
# ==========================================

reader = Reader(
    rating_scale=(0.5, 5.0)
)

train_dataset = Dataset.load_from_df(
    train_data[
        ["userId", "movieId", "rating"]
    ],
    reader
)

trainset = train_dataset.build_full_trainset()

svd_model = SVD(
    n_factors=50,
    n_epochs=20,
    lr_all=0.005,
    reg_all=0.02
)

svd_model.fit(trainset)

print("\n✅ SVD model trained!")


# ==========================================
# TRAINING RATING MATRIX
# ==========================================

rating_matrix = train_data.pivot_table(
    index="userId",
    columns="movieId",
    values="rating"
)

rating_matrix_filled = rating_matrix.fillna(0)

user_similarity = cosine_similarity(
    rating_matrix_filled
)

user_index_map = {
    user_id: index
    for index, user_id
    in enumerate(rating_matrix.index)
}


# ==========================================
# USER TRAINING HISTORY
# ==========================================

train_movies_by_user = (
    train_data
    .groupby("userId")["movieId"]
    .apply(set)
    .to_dict()
)


# ==========================================
# USER RATINGS
# ==========================================

train_ratings_by_user = (
    train_data
    .groupby("userId")
)


# ==========================================
# TEST RELEVANT MOVIES
# ==========================================

test_relevant_by_user = {}

for user_id, group in test_data.groupby("userId"):

    relevant_movies = set(
        group[
            group["rating"] >= 4
        ]["movieId"]
    )

    if relevant_movies:
        test_relevant_by_user[user_id] = (
            relevant_movies
        )


# ==========================================
# SIMILAR USERS
# ==========================================

similar_users_cache = {}


def get_similar_users(user_id):

    if user_id in similar_users_cache:
        return similar_users_cache[user_id]

    if user_id not in user_index_map:
        return []

    user_index = user_index_map[user_id]

    similarities = list(
        enumerate(
            user_similarity[user_index]
        )
    )

    similarities.sort(
        key=lambda x: x[1],
        reverse=True
    )

    similar_users = []

    for index, similarity_score in similarities:

        similar_user_id = rating_matrix.index[
            index
        ]

        if similar_user_id == user_id:
            continue

        similar_users.append(
            (
                similar_user_id,
                similarity_score
            )
        )

        if len(similar_users) == 5:
            break

    similar_users_cache[user_id] = (
        similar_users
    )

    return similar_users


# ==========================================
# COLLABORATIVE SCORES
# ==========================================

def get_collaborative_scores(
    user_id,
    rated_movies
):

    scores = {}

    similar_users = get_similar_users(
        user_id
    )

    for similar_user_id, similarity_score in similar_users:

        similar_user_ratings = train_data[
            train_data["userId"]
            == similar_user_id
        ]

        for _, row in similar_user_ratings.iterrows():

            movie_id = row["movieId"]
            rating = row["rating"]

            if movie_id in rated_movies:
                continue

            if rating < 4:
                continue

            score = (
                similarity_score
                * rating
            )

            scores[movie_id] = (
                scores.get(movie_id, 0)
                + score
            )

    if not scores:
        return {}

    max_score = max(
        scores.values()
    )

    if max_score > 0:

        scores = {
            movie_id: score / max_score
            for movie_id, score
            in scores.items()
        }

    return scores


# ==========================================
# EVALUATION
# ==========================================

precisions = []
recalls = []

users_evaluated = 0


print("\n🚀 Starting hybrid evaluation...")


for user_id, relevant_movies in test_relevant_by_user.items():

    if user_id not in train_movies_by_user:
        continue

    if user_id not in user_index_map:
        continue

    rated_movies = train_movies_by_user[
        user_id
    ]

    # --------------------------------------
    # Select reference movie
    # --------------------------------------

    user_train = train_data[
        train_data["userId"] == user_id
    ]

    if user_train.empty:
        continue

    # Highest-rated movie from TRAIN data
    reference_row = (
        user_train
        .sort_values(
            "rating",
            ascending=False
        )
        .iloc[0]
    )

    reference_movie_id = (
        reference_row["movieId"]
    )

    if reference_movie_id not in movie_id_to_index:
        continue

    reference_index = movie_id_to_index[
        reference_movie_id
    ]

    # --------------------------------------
    # Collaborative scores
    # --------------------------------------

    collaborative_scores = (
        get_collaborative_scores(
            user_id,
            rated_movies
        )
    )

    # --------------------------------------
    # Candidate movies
    # --------------------------------------

    # All movies that user has NOT seen
    candidate_movies = [
        movie_id
        for movie_id in movie_id_to_index
        if movie_id not in rated_movies
    ]

    # --------------------------------------
    # Score candidates
    # --------------------------------------

    recommendations = []

    for movie_id in candidate_movies:

        movie_index = movie_id_to_index[
            movie_id
        ]

        # Content
        content_score = movie_similarity[
            reference_index,
            movie_index
        ]

        # SVD
        svd_prediction = svd_model.predict(
            user_id,
            movie_id
        )

        svd_score = (
            svd_prediction.est / 5
        )

        # Collaborative
        collaborative_score = (
            collaborative_scores.get(
                movie_id,
                0
            )
        )

        # Hybrid
        hybrid_score = (
            CONTENT_WEIGHT
            * content_score
            +
            COLLAB_WEIGHT
            * collaborative_score
            +
            SVD_WEIGHT
            * svd_score
        )

        recommendations.append(
            (
                movie_id,
                hybrid_score
            )
        )

    # --------------------------------------
    # Top K
    # --------------------------------------

    recommendations.sort(
        key=lambda x: x[1],
        reverse=True
    )

    top_movies = [
        movie_id
        for movie_id, score
        in recommendations[:TOP_K]
    ]

    # --------------------------------------
    # Hits
    # --------------------------------------

    hits = len(
        set(top_movies)
        & relevant_movies
    )

    # --------------------------------------
    # Precision
    # --------------------------------------

    precision = (
        hits / TOP_K
    )

    # --------------------------------------
    # Recall
    # --------------------------------------

    recall = (
        hits / len(relevant_movies)
    )

    precisions.append(
        precision
    )

    recalls.append(
        recall
    )

    users_evaluated += 1

    # Progress
    if users_evaluated % 50 == 0:

        print(
            f"Evaluated "
            f"{users_evaluated} users..."
        )


# ==========================================
# RESULTS
# ==========================================

print("\n")
print("=" * 50)
print("📊 HYBRID RECOMMENDATION EVALUATION")
print("=" * 50)

if precisions:

    print(
        f"Precision@10: "
        f"{np.mean(precisions):.4f}"
    )

    print(
        f"Recall@10:    "
        f"{np.mean(recalls):.4f}"
    )

    print(
        f"Users evaluated: "
        f"{users_evaluated}"
    )

else:

    print(
        "❌ No users could be evaluated."
    )

print("=" * 50)