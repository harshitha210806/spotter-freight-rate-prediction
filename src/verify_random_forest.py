import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


TRAIN_PATH = "data/train-test.csv"


def features(df):
    x = df.copy()

    date = pd.to_datetime(x["date"], errors="coerce")
    x["month"] = date.dt.month
    x["day_of_year"] = date.dt.dayofyear
    x["day_of_week"] = date.dt.dayofweek
    x["month_sin"] = np.sin(2 * np.pi * x["month"] / 12)
    x["month_cos"] = np.cos(2 * np.pi * x["month"] / 12)

    x["weight_abs"] = x["weight"].abs()
    x["weight_negative"] = (x["weight"] < 0).astype(int)
    x["weight_missing"] = x["weight"].isna().astype(int)
    x["market_missing"] = x["market_index"].isna().astype(int)

    x["lat_diff"] = x["delivery_lat"] - x["pickup_lat"]
    x["lon_diff"] = x["delivery_lon"] - x["pickup_lon"]

    # Correct Haversine distance calculation
    lat1 = np.radians(x["pickup_lat"])
    lat2 = np.radians(x["delivery_lat"])
    lon1 = np.radians(x["pickup_lon"])
    lon2 = np.radians(x["delivery_lon"])

    dlat = lat2 - lat1
    dlon = lon2 - lon1

    a = (
        np.sin(dlat / 2) ** 2
        + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2) ** 2
    )

    x["geo_distance"] = (
        2 * 6371 * np.arcsin(np.sqrt(np.clip(a, 0, 1)))
    )

    x = x.drop(
        columns=["load_id", "date", "posted_rate"],
        errors="ignore"
    )

    return x


def main():
    df = pd.read_csv(TRAIN_PATH)
    df["date"] = pd.to_datetime(df["date"], errors="coerce")

    # Chronological holdout: Jan-Aug train, Sep-Oct test
    train = df[df["date"] < "2025-09-01"].copy()
    valid = df[
        (df["date"] >= "2025-09-01")
        & (df["date"] <= "2025-10-31")
    ].copy()

    X_train = features(train)
    X_valid = features(valid)

    y_train = train["posted_rate"]
    y_valid = valid["posted_rate"]

    categorical = ["pickup", "delivery", "equipment"]
    numeric = [
        col for col in X_train.columns
        if col not in categorical
    ]

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "num",
                SimpleImputer(strategy="median"),
                numeric
            ),
            (
                "cat",
                Pipeline([
                    (
                        "imputer",
                        SimpleImputer(strategy="most_frequent")
                    ),
                    (
                        "onehot",
                        OneHotEncoder(handle_unknown="ignore")
                    )
                ]),
                categorical
            )
        ]
    )

    model = Pipeline([
        ("preprocessor", preprocessor),
        (
            "model",
            RandomForestRegressor(
                n_estimators=300,
                min_samples_leaf=2,
                max_features=1.0,
                n_jobs=-1,
                random_state=42
            )
        )
    ])

    print("Training Random Forest...")
    model.fit(X_train, y_train)

    train_pred = model.predict(X_train)
    valid_pred = model.predict(X_valid)

    def report(name, actual, predicted):
        print(f"\n{name}")
        print("-" * 45)
        print(f"RMSE: ${np.sqrt(mean_squared_error(actual, predicted)):,.2f}")
        print(f"MAE : ${mean_absolute_error(actual, predicted):,.2f}")
        print(f"R2  : {r2_score(actual, predicted):.6f}")

    report("TRAIN PERFORMANCE", y_train, train_pred)
    report("HOLDOUT PERFORMANCE", y_valid, valid_pred)

    # Residual analysis
    errors = np.abs(y_valid.to_numpy() - valid_pred)

    print("\nABSOLUTE ERROR DISTRIBUTION")
    print("-" * 45)
    print(pd.Series(errors).describe(
        percentiles=[0.50, 0.75, 0.90, 0.95, 0.99]
    ))

    # Route generalization
    train_routes = set(
        zip(train["pickup"], train["delivery"])
    )
    valid_routes = list(
        zip(valid["pickup"], valid["delivery"])
    )

    valid["route_seen"] = [
        route in train_routes for route in valid_routes
    ]

    print("\nSEEN VS UNSEEN ROUTES")
    print("-" * 45)

    for label, group in valid.groupby("route_seen"):
        positions = valid.index.get_indexer(group.index)
        actual = y_valid.loc[group.index]
        predicted = valid_pred[positions]

        print(
            f"\n{'Seen routes' if label else 'Unseen routes'}"
            f" | Rows: {len(group)}"
        )
        print(
            f"MAE: ${mean_absolute_error(actual, predicted):,.2f}"
        )
        print(
            f"RMSE: ${np.sqrt(mean_squared_error(actual, predicted)):,.2f}"
        )

    # Unseen pickup and delivery cities
    train_cities = set(train["pickup"]) | set(train["delivery"])

    unseen_city_mask = (
        ~valid["pickup"].isin(train_cities)
        | ~valid["delivery"].isin(train_cities)
    )

    print("\nUNSEEN CITY PERFORMANCE")
    print("-" * 45)

    if unseen_city_mask.any():
        unseen_positions = np.where(unseen_city_mask.to_numpy())[0]
        unseen_actual = y_valid.iloc[unseen_positions]
        unseen_predicted = valid_pred[unseen_positions]

        print(f"Rows: {len(unseen_positions)}")
        print(
            f"MAE: ${mean_absolute_error(unseen_actual, unseen_predicted):,.2f}"
        )
        print(
            f"RMSE: ${np.sqrt(mean_squared_error(unseen_actual, unseen_predicted)):,.2f}"
        )
    else:
        print("No unseen cities in holdout.")

    # Feature importance
    fitted_preprocessor = model.named_steps["preprocessor"]
    fitted_rf = model.named_steps["model"]

    feature_names = fitted_preprocessor.get_feature_names_out()
    importances = fitted_rf.feature_importances_

    importance_df = pd.DataFrame({
        "feature": feature_names,
        "importance": importances
    }).sort_values("importance", ascending=False)

    print("\nTOP 20 FEATURE IMPORTANCES")
    print("-" * 45)
    print(importance_df.head(20).to_string(index=False))

    # Worst prediction errors
    diagnostics = valid[
        ["load_id", "pickup", "delivery", "distance", "equipment", "date"]
    ].copy()

    diagnostics["actual_rate"] = y_valid.to_numpy()
    diagnostics["predicted_rate"] = valid_pred
    diagnostics["absolute_error"] = errors

    print("\n15 WORST PREDICTIONS")
    print("-" * 45)
    print(
        diagnostics.nlargest(15, "absolute_error").to_string(index=False)
    )

    # Save diagnostics for later inspection
    diagnostics.to_csv(
        "random_forest_holdout_diagnostics.csv",
        index=False
    )
    importance_df.to_csv(
        "random_forest_feature_importance.csv",
        index=False
    )

    print("\nSaved:")
    print("- random_forest_holdout_diagnostics.csv")
    print("- random_forest_feature_importance.csv")


if __name__ == "__main__":
    main()
