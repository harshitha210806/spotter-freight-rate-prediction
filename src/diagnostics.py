import pandas as pd
import numpy as np

df = pd.read_csv("data/train-test.csv")
val = pd.read_csv("data/validation.csv")

df["date"] = pd.to_datetime(df["date"])
val["date"] = pd.to_datetime(val["date"])

print("\n========== TARGET STATISTICS ==========")
print(df["posted_rate"].describe(percentiles=[
    .01, .05, .25, .50, .75, .95, .99
]))

print("\n========== MONTHLY TARGET TREND ==========")
print(
    df.groupby(df["date"].dt.month)["posted_rate"]
    .agg(["count", "mean", "median", "std", "min", "max"])
    .round(2)
)

print("\n========== NUMERIC CORRELATIONS ==========")
numeric = df.select_dtypes(include=np.number)
print(
    numeric.corr()["posted_rate"]
    .sort_values(ascending=False)
    .round(4)
)

print("\n========== FEATURE DISTRIBUTION SHIFT ==========")
for col in ["distance", "weight", "market_index", "quote_signal"]:
    print(f"\n{col}")
    print("TRAIN:")
    print(df[col].describe().round(3))
    print("VALIDATION:")
    print(val[col].describe().round(3))

print("\n========== EQUIPMENT DISTRIBUTION ==========")
print("TRAIN:")
print(df["equipment"].value_counts(normalize=True).round(3))
print("VALIDATION:")
print(val["equipment"].value_counts(normalize=True).round(3))

print("\n========== CITY GENERALISATION ==========")
train_cities = set(df["pickup"]) | set(df["delivery"])
valid_cities = set(val["pickup"]) | set(val["delivery"])

print("Training cities:", len(train_cities))
print("Validation cities:", len(valid_cities))
print("Unseen validation cities:", len(valid_cities - train_cities))
print(sorted(valid_cities - train_cities))

print("\n========== WEIGHT INVESTIGATION ==========")
print("Negative weights:", (df["weight"] < 0).sum())
print("Zero weights:", (df["weight"] == 0).sum())
print("Missing weights:", df["weight"].isna().sum())

print("\n========== TARGET OUTLIERS ==========")
q99 = df["posted_rate"].quantile(.99)
print("99th percentile:", q99)
print("Above 99th percentile:", (df["posted_rate"] > q99).sum())
print("Above 99th percentile percentage:",
      round((df["posted_rate"] > q99).mean() * 100, 3), "%")

print("\nDiagnostics completed.")
