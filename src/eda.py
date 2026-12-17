
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

Path("scorer_results").mkdir(exist_ok=True)

train = pd.read_csv("data/train-test.csv")
val = pd.read_csv("data/validation.csv")

train["date"] = pd.to_datetime(train["date"])

print("\n========== DATA QUALITY ==========")

print("\nDuplicate load IDs:", train["load_id"].duplicated().sum())
print("Duplicate rows:", train.duplicated().sum())

print("\nNegative weights:", (train["weight"] < 0).sum())
print("Zero weights:", (train["weight"] == 0).sum())

print("\nTraining weight statistics:")
print(train["weight"].describe())

print("\nMissing values (%):")
print((train.isnull().mean() * 100).round(2))

print("\nUnique pickup cities:", train["pickup"].nunique())
print("Unique delivery cities:", train["delivery"].nunique())
print("Equipment categories:", train["equipment"].unique())

print("\n========== TARGET ANALYSIS ==========")

print("Target skewness:", train["posted_rate"].skew())
print("Target kurtosis:", train["posted_rate"].kurtosis())

print("\nMonthly average freight rate:")
print(train.groupby(train["date"].dt.month)["posted_rate"].mean())

# 1. Target distribution
plt.figure(figsize=(10, 5))
plt.hist(train["posted_rate"], bins=60)
plt.title("Freight Rate Distribution")
plt.xlabel("Posted Rate ($)")
plt.ylabel("Frequency")
plt.tight_layout()
plt.savefig("scorer_results/target_distribution.png")
plt.close()

# 2. Log target distribution
plt.figure(figsize=(10, 5))
plt.hist(np.log1p(train["posted_rate"]), bins=60)
plt.title("Log-Transformed Freight Rate Distribution")
plt.xlabel("log1p(Posted Rate)")
plt.ylabel("Frequency")
plt.tight_layout()
plt.savefig("scorer_results/log_target_distribution.png")
plt.close()

# 3. Monthly rate trend
monthly = train.groupby(train["date"].dt.to_period("M"))["posted_rate"].mean()

plt.figure(figsize=(11, 5))
monthly.plot(marker="o")
plt.title("Monthly Average Freight Rate")
plt.xlabel("Month")
plt.ylabel("Average Rate ($)")
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig("scorer_results/monthly_rate_trend.png")
plt.close()

# 4. Distance vs freight rate
plt.figure(figsize=(10, 5))
plt.scatter(train["distance"], train["posted_rate"], alpha=0.2)
plt.title("Distance vs Freight Rate")
plt.xlabel("Distance (miles)")
plt.ylabel("Posted Rate ($)")
plt.tight_layout()
plt.savefig("scorer_results/distance_vs_rate.png")
plt.close()

# 5. Weight vs freight rate
plt.figure(figsize=(10, 5))
plt.scatter(train["weight"], train["posted_rate"], alpha=0.2)
plt.title("Weight vs Freight Rate")
plt.xlabel("Weight")
plt.ylabel("Posted Rate ($)")
plt.tight_layout()
plt.savefig("scorer_results/weight_vs_rate.png")
plt.close()

print("\nEDA completed.")
print("Charts saved inside scorer_results/")
