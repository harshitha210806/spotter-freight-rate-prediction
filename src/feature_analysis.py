
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

train = pd.read_csv("data/train-test.csv")
val = pd.read_csv("data/validation.csv")

train["date"] = pd.to_datetime(train["date"])
val["date"] = pd.to_datetime(val["date"])

print("\n========== FEATURE ANALYSIS ==========")

# 1. Freight rate by equipment
print("\nAverage rate by equipment:")
print(train.groupby("equipment")["posted_rate"].agg(
    ["count", "mean", "median", "std"]
).round(2))

# 2. Distance relationship
print("\nDistance correlation with rate:")
print(train[["distance", "posted_rate"]].corr())

# 3. Weight relationship
print("\nWeight correlation with rate:")
print(train[["weight", "posted_rate"]].corr())

# 4. Numerical correlation
print("\nNumerical correlations:")
print(
    train.select_dtypes(include=np.number)
    .corr()["posted_rate"]
    .sort_values(ascending=False)
    .round(3)
)

# 5. Negative weight investigation
print("\nNegative vs positive weight rate:")
train["weight_type"] = np.where(
    train["weight"] < 0, "Negative",
    np.where(train["weight"].isna(), "Missing", "Positive")
)

print(train.groupby("weight_type")["posted_rate"].agg(
    ["count", "mean", "median"]
).round(2))

# 6. Equipment-wise rate chart
train.boxplot(column="posted_rate", by="equipment", figsize=(9, 5))
plt.title("Freight Rates by Equipment")
plt.suptitle("")
plt.xlabel("Equipment")
plt.ylabel("Posted Rate ($)")
plt.tight_layout()
plt.savefig("scorer_results/equipment_rates.png")
plt.close()

# 7. Train vs validation city comparison
train_cities = set(train["pickup"]) | set(train["delivery"])
val_cities = set(val["pickup"]) | set(val["delivery"])

print("\nCities in training:", len(train_cities))
print("Cities in validation:", len(val_cities))
print("Unseen validation cities:", sorted(val_cities - train_cities))

# 8. Date distribution
print("\nTraining records per month:")
print(train.groupby(train["date"].dt.month).size())

print("\nValidation records per month:")
print(val.groupby(val["date"].dt.month).size())

# 9. Check feature ranges
print("\nDistance statistics:")
print(train["distance"].describe())

print("\nMarket index statistics:")
print(train["market_index"].describe())

print("\nQuote signal statistics:")
print(train["quote_signal"].describe())

print("\nFeature analysis completed.")
