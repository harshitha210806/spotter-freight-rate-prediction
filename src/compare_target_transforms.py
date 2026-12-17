import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


df = pd.read_csv("data/train-test.csv")
df["date"] = pd.to_datetime(df["date"])


def features(data):
    x = data.copy()
    date = pd.to_datetime(x["date"])

    x["month"] = date.dt.month
    x["day_of_year"] = date.dt.dayofyear
    x["day_of_week"] = date.dt.dayofweek

    x["month_sin"] = np.sin(2 * np.pi * x["month"] / 12)
    x["month_cos"] = np.cos(2 * np.pi * x["month"] / 12)

    x["weight_abs"] = x["weight"].abs()
    x["negative_weight"] = (x["weight"] < 0).astype(int)
    x["weight_missing"] = x["weight"].isna().astype(int)
    x["market_missing"] = x["market_index"].isna().astype(int)

    x["lat_diff"] = x["delivery_lat"] - x["pickup_lat"]
    x["lon_diff"] = x["delivery_lon"] - x["pickup_lon"]

    lat1 = np.radians(x["pickup_lat"])
    lat2 = np.radians(x["delivery_lat"])
    lon1 = np.radians(x["pickup_lon"])
    lon2 = np.radians(x["delivery_lon"])

    a = (
        np.sin((lat2 - lat1) / 2) ** 2
        + np.cos(lat1) * np.cos(lat2)
        * np.sin((lon2 - lon1) / 2) ** 2
    )

    x["geo_distance"] = (
        2 * 6371 * np.arcsin(np.sqrt(np.clip(a, 0, 1)))
    )

    return x.drop(
        columns=["date", "load_id", "posted_rate"],
        errors="ignore"
    )


folds = [
    ("Fold 1", "2025-07-01", "2025-09-01"),
    ("Fold 2", "2025-09-01", "2025-11-01")
]

all_results = []

for fold_name, train_end, valid_end in folds:

    train = df[df["date"] < train_end].copy()
    valid = df[
        (df["date"] >= train_end) &
        (df["date"] < valid_end)
    ].copy()

    X_train = features(train)
    X_valid = features(valid)

    y_train = train["posted_rate"]
    y_valid = valid["posted_rate"]

    categorical = ["pickup", "delivery", "equipment"]
    numerical = [
        col for col in X_train.columns
        if col not in categorical
    ]

    for strategy in ["original", "log"]:

        preprocessor = ColumnTransformer(
            [
                (
                    "num",
                    SimpleImputer(strategy="median", add_indicator=True),
                    numerical
                ),
                (
                    "cat",
                    Pipeline([
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("encoder", OneHotEncoder(
                            handle_unknown="ignore",
                            sparse_output=False
                        ))
                    ]),
                    categorical
                )
            ],
            sparse_threshold=0
        )

        model = Pipeline([
            ("preprocessor", preprocessor),
            ("regressor", HistGradientBoostingRegressor(
                loss="absolute_error",
                max_leaf_nodes=15,
                learning_rate=0.05,
                max_iter=300,
                l2_regularization=1.0,
                random_state=42
            ))
        ])

        if strategy == "original":
            target = y_train
        else:
            target = np.log1p(y_train)

        print(f"\n{fold_name} | Strategy: {strategy}")

        model.fit(X_train, target)

        prediction = model.predict(X_valid)

        if strategy == "log":
            prediction = np.expm1(prediction)

        prediction = np.maximum(prediction, 0.01)

        rmse = np.sqrt(mean_squared_error(y_valid, prediction))
        mae = mean_absolute_error(y_valid, prediction)
        r2 = r2_score(y_valid, prediction)

        print(f"RMSE: ${rmse:.2f}")
        print(f"MAE: ${mae:.2f}")
        print(f"R2: {r2:.4f}")

        all_results.append({
            "fold": fold_name,
            "strategy": strategy,
            "RMSE": rmse,
            "MAE": mae,
            "R2": r2
        })


results = pd.DataFrame(all_results)

print("\n========== TARGET TRANSFORMATION COMPARISON ==========")
print(results.to_string(index=False))

print("\nAVERAGE PERFORMANCE")
print(
    results.groupby("strategy")[["RMSE", "MAE", "R2"]]
    .mean()
    .to_string()
)

results.to_csv(
    "scorer_results/target_transform_comparison.csv",
    index=False
)

print("\nSaved: scorer_results/target_transform_comparison.csv")
