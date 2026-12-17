import pandas as pd
import numpy as np

df = pd.read_csv("data/train-test.csv")
df["date"] = pd.to_datetime(df["date"])
df["month"] = df["date"].dt.month

print("\n===== MONTHLY FEATURE TRENDS =====")
print(
    df.groupby("month").agg(
        rows=("posted_rate", "count"),
        avg_rate=("posted_rate", "mean"),
        avg_distance=("distance", "mean"),
        avg_market_index=("market_index", "mean"),
        avg_quote_signal=("quote_signal", "mean"),
        avg_weight=("weight", "mean")
    ).round(3).to_string()
)

print("\n===== DISTANCE-ADJUSTED RATE =====")
df["rate_per_mile"] = df["posted_rate"] / df["distance"]

print(
    df.groupby("equipment")["rate_per_mile"]
    .agg(["count", "mean", "median", "std"])
    .round(4)
)

print("\n===== MARKET INDEX CORRELATION BY PERIOD =====")
for name, subset in [
    ("January-August", df[df["date"] < "2025-09-01"]),
    ("September-October", df[df["date"] >= "2025-09-01"])
]:
    print("\n", name)
    print(
        subset[[
            "posted_rate", "distance",
            "market_index", "quote_signal", "weight"
        ]].corr()["posted_rate"].round(4)
    )

print("\n===== NEGATIVE WEIGHT RATE ANALYSIS =====")
print(
    df.assign(
        weight_type=np.where(
            df["weight"].isna(), "Missing",
            np.where(df["weight"] < 0, "Negative", "Positive")
        )
    ).groupby("weight_type")["posted_rate"]
    .agg(["count", "mean", "median", "min", "max"])
    .round(2)
)

print("\nAnalysis completed.")
