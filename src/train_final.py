
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


# --------------------------------------------------
# 1. PROJECT PATHS
# --------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "data"
OUTPUT_DIR = ROOT / "scorer_results"

TRAIN_PATH = DATA_DIR / "train-test.csv"
VALIDATION_PATH = DATA_DIR / "validation.csv"
TEMPLATE_PATH = DATA_DIR / "validation-predictions-template.csv"
DECEMBER_PATH = DATA_DIR / "december-chart-inputs.csv"

MODEL_PATH = ROOT / "final_model.joblib"
VALIDATION_OUTPUT_PATH = ROOT / "validation_predictions.csv"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# 2. FEATURE ENGINEERING
# --------------------------------------------------

def create_features(data):
    x = data.copy()

    # Add optional columns if they are missing
    optional_columns = [
        "market_index",
        "quote_signal",
        "weight",
        "pickup_lat",
        "pickup_lon",
        "delivery_lat",
        "delivery_lon",
    ]

    for col in optional_columns:
        if col not in x.columns:
            x[col] = np.nan

    # Date features
    x["date"] = pd.to_datetime(x["date"], errors="coerce")

    x["month"] = x["date"].dt.month
    x["day_of_year"] = x["date"].dt.dayofyear
    x["day_of_week"] = x["date"].dt.dayofweek

    # Cyclic month features
    x["month_sin"] = np.sin(
        2 * np.pi * x["month"] / 12
    )

    x["month_cos"] = np.cos(
        2 * np.pi * x["month"] / 12
    )

    # Weight features
    x["weight_abs"] = x["weight"].abs()

    x["weight_negative"] = (
        x["weight"] < 0
    ).astype(int)

    x["weight_missing"] = (
        x["weight"].isna()
    ).astype(int)

    # Missing-value indicators
    x["market_missing"] = (
        x["market_index"].isna()
    ).astype(int)

    x["quote_missing"] = (
        x["quote_signal"].isna()
    ).astype(int)

    # Geographic differences
    x["lat_diff"] = (
        x["pickup_lat"] - x["delivery_lat"]
    )

    x["lon_diff"] = (
        x["pickup_lon"] - x["delivery_lon"]
    )

    # Haversine geographic distance
    lat1 = np.radians(x["pickup_lat"])
    lon1 = np.radians(x["pickup_lon"])

    lat2 = np.radians(x["delivery_lat"])
    lon2 = np.radians(x["delivery_lon"])

    dlat = lat2 - lat1
    dlon = lon2 - lon1

    a = (
        np.sin(dlat / 2) ** 2
        + np.cos(lat1)
        * np.cos(lat2)
        * np.sin(dlon / 2) ** 2
    )

    a = a.clip(0, 1)

    x["geo_distance"] = (
        6371 * 2 * np.arcsin(np.sqrt(a))
    )

    # Remove identifiers, original date and target
    x = x.drop(
        columns=[
            "date",
            "load_id",
            "posted_rate",
            "predicted_rate",
        ],
        errors="ignore",
    )

    return x


# --------------------------------------------------
# 3. LOAD DATASETS
# --------------------------------------------------

print("\nLoading datasets...")

train = pd.read_csv(TRAIN_PATH)
validation = pd.read_csv(VALIDATION_PATH)
template = pd.read_csv(TEMPLATE_PATH)
december = pd.read_csv(DECEMBER_PATH)

print(f"Training rows: {len(train)}")
print(f"Validation rows: {len(validation)}")
print(f"December rows: {len(december)}")


# --------------------------------------------------
# 4. PREPARE FEATURES AND TARGET
# --------------------------------------------------

print("\nPreparing features...")

X_train = create_features(train)

y_train = train["posted_rate"]

X_validation = create_features(validation)

X_december = create_features(december)

# Ensure identical feature columns and order
X_validation = X_validation.reindex(
    columns=X_train.columns
)

X_december = X_december.reindex(
    columns=X_train.columns
)

# Separate categorical and numerical columns
categorical_columns = [
    "pickup",
    "delivery",
    "equipment",
]

numeric_columns = [
    col for col in X_train.columns
    if col not in categorical_columns
]

print(f"Total features: {len(X_train.columns)}")
print(f"Numerical features: {len(numeric_columns)}")
print(f"Categorical features: {len(categorical_columns)}")


# --------------------------------------------------
# 5. BUILD PREPROCESSING PIPELINE
# --------------------------------------------------

numeric_transformer = Pipeline(
    steps=[
        (
            "imputer",
            SimpleImputer(
                strategy="median",
                add_indicator=True
            ),
        )
    ]
)

categorical_transformer = Pipeline(
    steps=[
        (
            "imputer",
            SimpleImputer(
                strategy="most_frequent"
            ),
        ),
        (
            "onehot",
            OneHotEncoder(
                handle_unknown="ignore",
                sparse_output=False
            ),
        ),
    ]
)

preprocessor = ColumnTransformer(
    transformers=[
        (
            "numeric",
            numeric_transformer,
            numeric_columns,
        ),
        (
            "categorical",
            categorical_transformer,
            categorical_columns,
        ),
    ],
    sparse_threshold=0,
)


# --------------------------------------------------
# 6. BUILD FINAL MODEL
# --------------------------------------------------

model = Pipeline(
    steps=[
        ("preprocessor", preprocessor),

        (
            "regressor",
            HistGradientBoostingRegressor(
                loss="absolute_error",
                max_leaf_nodes=15,
                learning_rate=0.05,
                max_iter=300,
                l2_regularization=1.0,
                random_state=42,
            ),
        ),
    ]
)


# --------------------------------------------------
# 7. TRAIN MODEL ON ALL TRAINING DATA
# --------------------------------------------------

print("\nTraining final model...")

model.fit(X_train, y_train)

print("Model training completed.")


# --------------------------------------------------
# 8. SAVE TRAINED MODEL
# --------------------------------------------------

joblib.dump(model, MODEL_PATH)

print(f"\nModel saved: {MODEL_PATH}")


# --------------------------------------------------
# 9. GENERATE VALIDATION PREDICTIONS
# --------------------------------------------------

print("\nGenerating validation predictions...")

if not validation["load_id"].equals(template["load_id"]):
    raise ValueError(
        "Validation load IDs do not match template order."
    )

validation_predictions = model.predict(X_validation)

# Ensure predictions are positive and finite
validation_predictions = np.nan_to_num(
    validation_predictions,
    nan=float(y_train.median()),
    posinf=float(y_train.max()),
    neginf=float(y_train.median()),
)

validation_predictions = np.maximum(
    validation_predictions,
    0.01
)

validation_output = pd.DataFrame(
    {
        "load_id": template["load_id"],
        "predicted_rate": validation_predictions,
    }
)

validation_output.to_csv(
    VALIDATION_OUTPUT_PATH,
    index=False,
)

print(
    f"Validation predictions saved: "
    f"{VALIDATION_OUTPUT_PATH}"
)

print(
    f"Validation prediction rows: "
    f"{len(validation_output)}"
)


# --------------------------------------------------
# 10. GENERATE DECEMBER PREDICTIONS
# --------------------------------------------------

print("\nGenerating December predictions...")

december_predictions = model.predict(X_december)

december_predictions = np.nan_to_num(
    december_predictions,
    nan=float(y_train.median()),
    posinf=float(y_train.max()),
    neginf=float(y_train.median()),
)

december_predictions = np.maximum(
    december_predictions,
    0.01
)

december_output = december.copy()

december_output["predicted_rate"] = (
    december_predictions
)

# Preserve the exact required column order
required_december_columns = [
    "pickup",
    "delivery",
    "distance",
    "equipment",
    "weight",
    "date",
    "predicted_rate",
]

december_output = december_output[
    required_december_columns
]

december_output.to_csv(
    DECEMBER_PATH,
    index=False,
)

print(
    f"December predictions saved: {DECEMBER_PATH}"
)


# --------------------------------------------------
# 11. FINAL OUTPUT VALIDATION
# --------------------------------------------------

print("\nChecking output files...")

assert len(validation_output) == 12000, (
    "Validation file must contain exactly 12,000 rows."
)

assert validation_output["load_id"].is_unique, (
    "Duplicate load IDs found."
)

assert validation_output["predicted_rate"].notna().all(), (
    "Missing validation predictions found."
)

assert (
    validation_output["predicted_rate"] > 0
).all(), (
    "Validation predictions must be positive."
)

assert len(december_output) == 31, (
    "December file must contain exactly 31 rows."
)

assert list(december_output.columns) == (
    required_december_columns
), (
    "December columns or their order are incorrect."
)

assert december_output["predicted_rate"].notna().all(), (
    "Missing December predictions found."
)

assert (
    december_output["predicted_rate"] > 0
).all(), (
    "December predictions must be positive."
)

expected_dates = pd.date_range(
    "2025-12-01",
    "2025-12-31",
    freq="D",
)

actual_dates = pd.to_datetime(
    december_output["date"]
)

assert actual_dates.dt.normalize().tolist() == (
    expected_dates.tolist()
), (
    "December dates are incorrect or out of order."
)

print("\n====================================")
print("       FINAL TRAINING COMPLETE")
print("====================================")

print("\nValidation predictions:")
print(f"Rows: {len(validation_output)}")
print(
    "Prediction range: "
    f"${validation_output['predicted_rate'].min():,.2f} "
    f"to ${validation_output['predicted_rate'].max():,.2f}"
)

print("\nDecember predictions:")
print(f"Rows: {len(december_output)}")

print(
    "Prediction range: "
    f"${december_output['predicted_rate'].min():,.2f} "
    f"to ${december_output['predicted_rate'].max():,.2f}"
)

print("\nAll output checks passed.")
print("====================================")
