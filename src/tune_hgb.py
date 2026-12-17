import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


# --------------------------------------------------
# 1. Load dataset
# --------------------------------------------------

df = pd.read_csv("data/train-test.csv")
df["date"] = pd.to_datetime(df["date"])

print("Dataset shape:", df.shape)


# --------------------------------------------------
# 2. Feature engineering
# --------------------------------------------------

def create_features(data):
    data = data.copy()

    date = pd.to_datetime(data["date"])

    data["month"] = date.dt.month
    data["day_of_year"] = date.dt.dayofyear
    data["day_of_week"] = date.dt.dayofweek

    data["month_sin"] = np.sin(
        2 * np.pi * data["month"] / 12
    )
    data["month_cos"] = np.cos(
        2 * np.pi * data["month"] / 12
    )

    data["weight_abs"] = data["weight"].abs()

    data["negative_weight"] = (
        data["weight"] < 0
    ).astype(int)

    data["weight_missing"] = (
        data["weight"].isna()
    ).astype(int)

    data["market_missing"] = (
        data["market_index"].isna()
    ).astype(int)

    data["lat_diff"] = (
        data["delivery_lat"] - data["pickup_lat"]
    )

    data["lon_diff"] = (
        data["delivery_lon"] - data["pickup_lon"]
    )

    # Haversine geographic distance
    lat1 = np.radians(data["pickup_lat"])
    lat2 = np.radians(data["delivery_lat"])

    lon1 = np.radians(data["pickup_lon"])
    lon2 = np.radians(data["delivery_lon"])

    dlat = lat2 - lat1
    dlon = lon2 - lon1

    a = (
        np.sin(dlat / 2) ** 2
        + np.cos(lat1)
        * np.cos(lat2)
        * np.sin(dlon / 2) ** 2
    )

    data["geo_distance"] = (
        2 * 6371
        * np.arcsin(np.sqrt(np.clip(a, 0, 1)))
    )

    # Prevent target leakage
    data = data.drop(
        columns=[
            "date",
            "load_id",
            "posted_rate"
        ],
        errors="ignore"
    )

    return data


# --------------------------------------------------
# 3. Chronological validation folds
# --------------------------------------------------

folds = [
    (
        "Fold 1",
        "2025-07-01",
        "2025-09-01"
    ),
    (
        "Fold 2",
        "2025-09-01",
        "2025-11-01"
    )
]


# --------------------------------------------------
# 4. Hyperparameter configurations
# --------------------------------------------------

experiments = []

for loss in ["squared_error", "absolute_error"]:
    for leaves in [15, 31, 63]:
        for learning_rate in [0.05, 0.08]:

            experiments.append({
                "loss": loss,
                "max_leaf_nodes": leaves,
                "learning_rate": learning_rate,
                "max_iter": 300,
                "l2_regularization": 1.0
            })


# --------------------------------------------------
# 5. Run experiments
# --------------------------------------------------

results = []

for fold_name, train_end, valid_end in folds:

    train = df[df["date"] < train_end].copy()

    valid = df[
        (df["date"] >= train_end)
        & (df["date"] < valid_end)
    ].copy()

    print("\n" + "=" * 65)
    print(fold_name)

    print("Training rows:", len(train))
    print("Validation rows:", len(valid))

    X_train = create_features(train)
    X_valid = create_features(valid)

    y_train = train["posted_rate"]
    y_valid = valid["posted_rate"]

    categorical = [
        "pickup",
        "delivery",
        "equipment"
    ]

    numerical = [
        col for col in X_train.columns
        if col not in categorical
    ]

    # Preprocessing
    preprocessor = ColumnTransformer(
        transformers=[
            (
                "num",
                Pipeline([
                    (
                        "imputer",
                        SimpleImputer(
                            strategy="median",
                            add_indicator=True
                        )
                    )
                ]),
                numerical
            ),
            (
                "cat",
                Pipeline([
                    (
                        "imputer",
                        SimpleImputer(
                            strategy="most_frequent"
                        )
                    ),
                    (
                        "encoder",
                        OneHotEncoder(
                            handle_unknown="ignore",
                            sparse_output=False
                        )
                    )
                ]),
                categorical
            )
        ],
        sparse_threshold=0
    )

    for params in experiments:

        print("\nTesting:", params)

        model = Pipeline([
            ("preprocessor", preprocessor),
            (
                "regressor",
                HistGradientBoostingRegressor(
                    **params,
                    random_state=42
                )
            )
        ])

        model.fit(X_train, y_train)

        predictions = model.predict(X_valid)

        predictions = np.maximum(
            predictions,
            0.01
        )

        rmse = np.sqrt(
            mean_squared_error(
                y_valid,
                predictions
            )
        )

        mae = mean_absolute_error(
            y_valid,
            predictions
        )

        r2 = r2_score(
            y_valid,
            predictions
        )

        results.append({
            "fold": fold_name,
            **params,
            "RMSE": rmse,
            "MAE": mae,
            "R2": r2
        })

        print(
            f"RMSE: ${rmse:.2f} | "
            f"MAE: ${mae:.2f} | "
            f"R2: {r2:.4f}"
        )


# --------------------------------------------------
# 6. Save detailed results
# --------------------------------------------------

results_df = pd.DataFrame(results)

results_df.to_csv(
    "scorer_results/hgb_tuning_results.csv",
    index=False
)


# --------------------------------------------------
# 7. Compare average performance
# --------------------------------------------------

summary = (
    results_df.groupby(
        [
            "loss",
            "max_leaf_nodes",
            "learning_rate",
            "max_iter",
            "l2_regularization"
        ]
    )[["RMSE", "MAE", "R2"]]
    .mean()
    .sort_values("RMSE")
)

print("\n")
print("=" * 65)
print("BEST 10 CONFIGURATIONS")
print("=" * 65)

print(
    summary.head(10).to_string()
)


# --------------------------------------------------
# 8. Display best configuration
# --------------------------------------------------

best = summary.index[0]

print("\nBEST CONFIGURATION")
print("-" * 45)

print("Loss:", best[0])
print("Max leaf nodes:", best[1])
print("Learning rate:", best[2])
print("Max iterations:", best[3])
print("L2 regularization:", best[4])

print("\nSaved:")
print("scorer_results/hgb_tuning_results.csv")
