import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    ExtraTreesRegressor,
    HistGradientBoostingRegressor,
    RandomForestRegressor
)
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


# --------------------------------------------------
# 1. Load data
# --------------------------------------------------

df = pd.read_csv("data/train-test.csv")
df["date"] = pd.to_datetime(df["date"])

print("Dataset shape:", df.shape)


# --------------------------------------------------
# 2. Feature engineering
# --------------------------------------------------

def create_features(data, include_market=True):
    data = data.copy()

    date = pd.to_datetime(data["date"])

    data["month"] = date.dt.month
    data["day_of_year"] = date.dt.dayofyear
    data["day_of_week"] = date.dt.dayofweek

    data["month_sin"] = np.sin(2 * np.pi * data["month"] / 12)
    data["month_cos"] = np.cos(2 * np.pi * data["month"] / 12)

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

    data["latitude_difference"] = (
        data["delivery_lat"] - data["pickup_lat"]
    )

    data["longitude_difference"] = (
        data["delivery_lon"] - data["pickup_lon"]
    )

    data["latitude_difference_abs"] = (
        data["latitude_difference"].abs()
    )

    data["longitude_difference_abs"] = (
        data["longitude_difference"].abs()
    )

    # Approximate straight-line distance using haversine formula
    lat1 = np.radians(data["pickup_lat"])
    lat2 = np.radians(data["delivery_lat"])
    lon1 = np.radians(data["pickup_lon"])
    lon2 = np.radians(data["delivery_lon"])

    a = (
        np.sin((lat2 - lat1) / 2) ** 2
        + np.cos(lat1) * np.cos(lat2)
        * np.sin((lon2 - lon1) / 2) ** 2
    )

    data["geographic_distance"] = (
        3958.8 * 2 * np.arcsin(np.sqrt(np.clip(a, 0, 1)))
    )

    data = data.drop(
        columns=["date", "load_id", "posted_rate"],
        errors="ignore"
    )

    if not include_market:
        data = data.drop(
            columns=["market_index", "market_missing"],
            errors="ignore"
        )

    return data


# --------------------------------------------------
# 3. Define chronological folds
# --------------------------------------------------

folds = [
    (
        "Fold 1: Jan-Jun to Jul-Aug",
        "2025-07-01",
        "2025-09-01"
    ),
    (
        "Fold 2: Jan-Aug to Sep-Oct",
        "2025-09-01",
        "2025-11-01"
    )
]


# --------------------------------------------------
# 4. Define model configurations
# --------------------------------------------------

experiments = [
    {
        "name": "HistGradientBoosting_All",
        "model": HistGradientBoostingRegressor(
            learning_rate=0.07,
            max_iter=300,
            max_leaf_nodes=31,
            l2_regularization=1.0,
            random_state=42
        ),
        "include_market": True
    },
    {
        "name": "HistGradientBoosting_NoMarket",
        "model": HistGradientBoostingRegressor(
            learning_rate=0.07,
            max_iter=300,
            max_leaf_nodes=31,
            l2_regularization=1.0,
            random_state=42
        ),
        "include_market": False
    },
    {
        "name": "ExtraTrees_All",
        "model": ExtraTreesRegressor(
            n_estimators=300,
            min_samples_leaf=2,
            max_features=1.0,
            n_jobs=-1,
            random_state=42
        ),
        "include_market": True
    },
    {
        "name": "RandomForest_All",
        "model": RandomForestRegressor(
            n_estimators=300,
            min_samples_leaf=2,
            max_features=1.0,
            n_jobs=-1,
            random_state=42
        ),
        "include_market": True
    }
]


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
    print("Testing rows:", len(valid))

    y_train = train["posted_rate"]
    y_valid = valid["posted_rate"]

    for experiment in experiments:

        name = experiment["name"]
        include_market = experiment["include_market"]

        print("\nTraining:", name)

        X_train = create_features(
            train, include_market
        )

        X_valid = create_features(
            valid, include_market
        )

        categorical = [
            "pickup", "delivery", "equipment"
        ]

        numerical = [
            col for col in X_train.columns
            if col not in categorical
        ]

        preprocessor = ColumnTransformer([
            (
                "numeric",
                Pipeline([
                    ("imputer", SimpleImputer(
                        strategy="median",
                        add_indicator=True
                    ))
                ]),
                numerical
            ),
            (
                "categorical",
                Pipeline([
                    ("imputer", SimpleImputer(
                        strategy="most_frequent"
                    )),
                    ("encoder", OneHotEncoder(
                        handle_unknown="ignore",
                        sparse_output=False
                    ))
                ]),
                categorical
            )
        ])

        model = Pipeline([
            ("preprocessor", preprocessor),
            ("regressor", experiment["model"])
        ])

        model.fit(X_train, y_train)

        predictions = model.predict(X_valid)
        predictions = np.maximum(predictions, 0.01)

        rmse = np.sqrt(
            mean_squared_error(y_valid, predictions)
        )

        mae = mean_absolute_error(
            y_valid, predictions
        )

        r2 = r2_score(y_valid, predictions)

        results.append({
            "Fold": fold_name,
            "Model": name,
            "RMSE": rmse,
            "MAE": mae,
            "R2": r2
        })

        print("RMSE:", round(rmse, 2))
        print("MAE:", round(mae, 2))
        print("R2:", round(r2, 4))


# --------------------------------------------------
# 6. Save comparison
# --------------------------------------------------

results_df = pd.DataFrame(results)

print("\n========== COMPLETE MODEL COMPARISON ==========")
print(
    results_df.sort_values(
        ["Fold", "RMSE"]
    ).to_string(index=False)
)

results_df.to_csv(
    "scorer_results/model_comparison.csv",
    index=False
)

print("\nSaved: scorer_results/model_comparison.csv")
