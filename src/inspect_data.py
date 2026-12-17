
import pandas as pd
from pathlib import Path

DATA = Path("data")

files = [
    "train-test.csv",
    "validation.csv",
    "validation-predictions-template.csv",
    "december-chart-inputs.csv"
]

for file in files:
    print("\n" + "=" * 65)
    print("FILE:", file)
    print("=" * 65)

    df = pd.read_csv(DATA / file)

    print("\nShape:", df.shape)

    print("\nColumns:")
    print(df.columns.tolist())

    print("\nData types:")
    print(df.dtypes)

    print("\nMissing values:")
    print(df.isnull().sum())

    print("\nFirst 5 rows:")
    print(df.head())

    if "date" in df.columns:
        print("\nDate range:")
        print(df["date"].min(), "to", df["date"].max())

    if "posted_rate" in df.columns:
        print("\nTarget statistics:")
        print(df["posted_rate"].describe())
