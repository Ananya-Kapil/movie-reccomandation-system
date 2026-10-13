import pandas as pd

from surprise import Dataset
from surprise import Reader
from surprise import SVD
from surprise.model_selection import train_test_split
from surprise import accuracy


ratings = pd.read_csv("data/ratings.csv")

reader = Reader(rating_scale=(0.5, 5.0))

data = Dataset.load_from_df(
    ratings[["userId", "movieId", "rating"]],
    reader
)

trainset, testset = train_test_split(
    data,
    test_size=0.2,
    random_state=42
)


models = [
    {
        "name": "Model 1",
        "n_factors": 50,
        "n_epochs": 20,
        "lr_all": 0.005,
        "reg_all": 0.02
    },
    {
        "name": "Model 2",
        "n_factors": 100,
        "n_epochs": 30,
        "lr_all": 0.005,
        "reg_all": 0.02
    },
    {
        "name": "Model 3",
        "n_factors": 150,
        "n_epochs": 30,
        "lr_all": 0.005,
        "reg_all": 0.02
    }
]


for config in models:

    print("\n" + "=" * 40)
    print(config["name"])
    print("=" * 40)

    model = SVD(
        n_factors=config["n_factors"],
        n_epochs=config["n_epochs"],
        lr_all=config["lr_all"],
        reg_all=config["reg_all"]
    )

    model.fit(trainset)

    predictions = model.test(testset)

    rmse = accuracy.rmse(
        predictions,
        verbose=False
    )

    mae = accuracy.mae(
        predictions,
        verbose=False
    )

    print(f"n_factors: {config['n_factors']}")
    print(f"n_epochs:  {config['n_epochs']}")
    print(f"RMSE:      {rmse:.4f}")
    print(f"MAE:       {mae:.4f}")