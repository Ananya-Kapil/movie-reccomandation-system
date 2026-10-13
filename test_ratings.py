import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity


# Load datasets
ratings = pd.read_csv("data/ratings.csv")
movies = pd.read_csv("data/movies.csv")


# Create User-Movie Rating Matrix
rating_matrix = ratings.pivot_table(
    index="userId",
    columns="movieId",
    values="rating"
)


# Fill missing ratings with 0
rating_matrix_filled = rating_matrix.fillna(0)


# Calculate User-to-User Similarity
user_similarity = cosine_similarity(rating_matrix_filled)


# Target user
user_id = 1
user_index = rating_matrix.index.get_loc(user_id)


# Get similarity scores
similar_users = list(
    enumerate(user_similarity[user_index])
)


# Sort by similarity
similar_users = sorted(
    similar_users,
    key=lambda x: x[1],
    reverse=True
)


# Select top 5 similar users
top_users = []

for index, similarity_score in similar_users:

    similar_user_id = rating_matrix.index[index]

    if similar_user_id == user_id:
        continue

    top_users.append(
        (similar_user_id, similarity_score)
    )

    if len(top_users) == 5:
        break


print(f"\nTop similar users to User {user_id}:\n")

for similar_user_id, similarity_score in top_users:
    print(
        f"User {similar_user_id} → "
        f"Similarity: {similarity_score:.2f}"
    )


# Movies already rated by target user
user_movies = set(
    ratings[
        ratings["userId"] == user_id
    ]["movieId"]
)


# Store weighted recommendation scores
recommendation_scores = {}


# Process similar users
for similar_user_id, similarity_score in top_users:

    similar_user_ratings = ratings[
        ratings["userId"] == similar_user_id
    ]

    for _, row in similar_user_ratings.iterrows():

        movie_id = row["movieId"]
        rating = row["rating"]

        # Skip movies already rated by target user
        if movie_id in user_movies:
            continue

        # Only consider good ratings
        if rating < 4:
            continue

        # Weighted score
        score = similarity_score * rating

        # Add score if movie already exists
        if movie_id in recommendation_scores:
            recommendation_scores[movie_id] += score
        else:
            recommendation_scores[movie_id] = score


# Sort movies by weighted score
recommendations = sorted(
    recommendation_scores.items(),
    key=lambda x: x[1],
    reverse=True
)


# Display recommendations
print("\n🎬 Weighted Movie Recommendations:\n")

count = 0

for movie_id, score in recommendations:

    movie = movies[
        movies["movieId"] == movie_id
    ]

    if movie.empty:
        continue

    title = movie.iloc[0]["title"]

    print(
        f"- {title} "
        f"(Score: {score:.2f})"
    )

    count += 1

    if count == 10:
        break