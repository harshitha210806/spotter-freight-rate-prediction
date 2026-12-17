
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


# --------------------------------------------------
# 1. Load development data
# --------------------------------------------------

df = pd.read_csv("data/train-test.csv")
df["date"] = pd.to_datetime(df["date"])

# Chronological split: Jan-Aug for training, Sep-Oct for validation
train = df[df["date"] < "2025-09-01"].copy()
valid = df[df["date"] >= "2025-09-01"].copy()

print("Training rows:", len(train))
print("Holdout rows:", len(valid))


# --------------------------------------------------
# 2. Feature engineering
# --------------------------------------------------

def create_features(data):
    data = data.copy()

    data["month"] = data["date"].dt.month
    data["day_of_year"] = data["date"].dt.dayofyear
    data["day_of_week"] = data["date"].dt.dayofweek

    data["month_sin"] = np.sin(2 * np.pi * data["month"] / 12)
    data["month_cos"] = np.cos(2 * np.pi * data["month"] / 12)

    data["weight_abs"] = data["weight"].abs()
    data["negative_weight"] = (data["weight"] < 0).astype(int)
    data["weight_missing"] = data["weight"].isna().astype(int)

    data["latitude_difference"] = (
        data["delivery_lat"] - data["pickup_lat"]
    )

    data["longitude_difference"] = (
        data["delivery_lon"] - data["pickup_lon"]
    )

    data["latitude_difference_abs"] = data["latitude_difference"].abs()
    data["longitude_difference_abs"] = data["longitude_difference"].abs()

    return data.drop(columns=["date", "load_id"], errors="ignore")


X_train = create_features(train)
X_valid = create_features(valid)

y_train = train["posted_rate"].copy()
y_valid = valid["posted_rate"].copy()


# --------------------------------------------------
# 3. Define preprocessing
# --------------------------------------------------

categorical_features = ["pickup", "delivery", "equipment"]

numeric_features = [
    col for col in X_train.columns
    if col not in categorical_features
]

numeric_pipeline = Pipeline([
    ("imputer", SimpleImputer(
        strategy="median",
        add_indicator=True
    ))
])

categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(
        handle_unknown="ignore",
        sparse_output=False
    ))
])

preprocessor = ColumnTransformer([
    ("numeric", numeric_pipeline, numeric_features),
    ("categorical", categorical_pipeline, categorical_features)
])


# --------------------------------------------------
# 4. Train and compare two target approaches
# --------------------------------------------------

results = []

for target_type in ["raw", "log"]:

    print(f"\nTraining {target_type.upper()} target model...")

    model = Pipeline([
        ("preprocessor", preprocessor),
        ("regressor", HistGradientBoostingRegressor(
            learning_rate=0.07,
            max_iter=250,
            max_leaf_nodes=31,
            l2_regularization=1.0,
            random_state=42
        ))
    ])

    if target_type == "raw":
        model.fit(X_train, y_train)
        predictions = model.predict(X_valid)

    else:
        model.fit(X_train, np.log1p(y_train))
        predictions = np.expm1(model.predict(X_valid))

    predictions = np.maximum(predictions, 0.01)

    rmse = np.sqrt(mean_squared_error(y_valid, predictions))
    mae = mean_absolute_error(y_valid, predictions)
    r2 = r2_score(y_valid, predictions)

    results.append({
        "Target": target_type,
        "RMSE": rmse,
        "MAE": mae,
        "R2": r2
    })

    print("RMSE:", round(rmse, 2))
    print("MAE:", round(mae, 2))
    print("R2:", round(r2, 4))


# --------------------------------------------------
# 5. Compare results
# --------------------------------------------------

results_df = pd.DataFrame(results)

print("\n========== BASELINE MODEL COMPARISON ==========")
print(results_df.to_string(index=False))

results_df.to_csv(
    "scorer_results/baseline_comparison.csv",
    index=False
)

print("\nBaseline experiment completed.")
