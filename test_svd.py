import pandas as pd

from surprise import Dataset
from surprise import Reader
from surprise import SVD


# ==========================================
# LOAD RATINGS
# ==========================================

ratings = pd.read_csv("data/ratings.csv")


# ==========================================
# PREPARE DATA FOR SURPRISE
# ==========================================

reader = Reader(
    rating_scale=(0.5, 5.0)
)

data = Dataset.load_from_df(
    ratings[["userId", "movieId", "rating"]],
    reader
)


# ==========================================
# TRAIN SVD MODEL
# ==========================================

trainset = data.build_full_trainset()

model = SVD()

model.fit(trainset)


print("✅ SVD model trained successfully!")


# ==========================================
# LOAD MOVIES
# ==========================================

movies = pd.read_csv("data/movies.csv")


# ==========================================
# USER RECOMMENDATIONS
# ==========================================

user_id = 1


# Movies already rated by User 1
rated_movies = set(
    ratings[
        ratings["userId"] == user_id
    ]["movieId"]
)


# Store predictions
predictions = []


# Predict rating for every movie
for movie_id in movies["movieId"]:

    # Skip movies already rated
    if movie_id in rated_movies:
        continue

    prediction = model.predict(
        user_id,
        movie_id
    )

    predictions.append(
        (
            movie_id,
            prediction.est
        )
    )


# Sort by predicted rating
predictions = sorted(
    predictions,
    key=lambda x: x[1],
    reverse=True
)


# ==========================================
# DISPLAY RESULTS
# ==========================================

print(
    f"\n🎬 SVD Recommendations for User {user_id}:\n"
)


for movie_id, predicted_rating in predictions[:10]:

    movie = movies[
        movies["movieId"] == movie_id
    ]

    if movie.empty:
        continue

    title = movie.iloc[0]["title"]

    print(
        f"- {title} "
        f"(Predicted Rating: {predicted_rating:.2f})"
    )