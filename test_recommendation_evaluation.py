
import pandas as pd
import numpy as np

from surprise import Dataset, Reader, SVD
from surprise.model_selection import train_test_split


# ==========================================
# LOAD DATA
# ==========================================

ratings = pd.read_csv("data/ratings.csv")


# ==========================================
# PREPARE DATA
# ==========================================

reader = Reader(rating_scale=(0.5, 5.0))

data = Dataset.load_from_df(
    ratings[["userId", "movieId", "rating"]],
    reader
)


# ==========================================
# TRAIN / TEST SPLIT
# ==========================================

trainset, testset = train_test_split(
    data,
    test_size=0.2,
    random_state=42
)


# ==========================================
# TRAIN SVD
# ==========================================

model = SVD(
    n_factors=50,
    n_epochs=20,
    lr_all=0.005,
    reg_all=0.02,
    random_state=42
)

model.fit(trainset)

print("SVD model trained!")


# ==========================================
# GENERATE PREDICTIONS
# ==========================================

predictions = model.test(testset)


# ==========================================
# PRECISION@K AND RECALL@K
# ==========================================

def precision_recall_at_k(
    predictions,
    k=10,
    threshold=4.0
):

    user_predictions = {}

    for prediction in predictions:
        user_id = prediction.uid

        if user_id not in user_predictions:
            user_predictions[user_id] = []

        user_predictions[user_id].append(prediction)

    precisions = []
    recalls = []

    for user_id, user_ratings in user_predictions.items():

        user_ratings = sorted(
            user_ratings,
            key=lambda x: x.est,
            reverse=True
        )

        top_k = user_ratings[:k]

        relevant_movies = [
            prediction
            for prediction in user_ratings
            if prediction.r_ui >= threshold
        ]

        if not relevant_movies or not top_k:
            continue

        relevant_in_top_k = sum(
            prediction.r_ui >= threshold
            for prediction in top_k
        )

        precision = relevant_in_top_k / len(top_k)

        recall = relevant_in_top_k / len(relevant_movies)

        precisions.append(precision)
        recalls.append(recall)

    if not precisions:
        return 0.0, 0.0

    return np.mean(precisions), np.mean(recalls)


# ==========================================
# NDCG@K
# ==========================================

def ndcg_at_k(predictions, k=10):

    user_predictions = {}

    for prediction in predictions:
        user_id = prediction.uid

        if user_id not in user_predictions:
            user_predictions[user_id] = []

        user_predictions[user_id].append(prediction)

    ndcg_scores = []

    for user_id, user_ratings in user_predictions.items():

        ranked = sorted(
            user_ratings,
            key=lambda x: x.est,
            reverse=True
        )[:k]

        ideal = sorted(
            user_ratings,
            key=lambda x: x.r_ui,
            reverse=True
        )[:k]

        dcg = sum(
            (2 ** (prediction.r_ui - 1) - 1)
            / np.log2(position + 2)
            for position, prediction in enumerate(ranked)
        )

        idcg = sum(
            (2 ** (prediction.r_ui - 1) - 1)
            / np.log2(position + 2)
            for position, prediction in enumerate(ideal)
        )

        if idcg > 0:
            ndcg_scores.append(dcg / idcg)

    if not ndcg_scores:
        return 0.0

    return np.mean(ndcg_scores)


# ==========================================
# EVALUATE
# ==========================================

precision, recall = precision_recall_at_k(
    predictions,
    k=10,
    threshold=4.0
)

ndcg = ndcg_at_k(
    predictions,
    k=10
)


# ==========================================
# RESULTS
# ==========================================

print("\nRECOMMENDATION EVALUATION")
print("=" * 40)

print(f"Precision@10: {precision:.4f}")
print(f"Recall@10:    {recall:.4f}")
print(f"NDCG@10:      {ndcg:.4f}")

print("=" * 40)
print("Evaluation completed!")
