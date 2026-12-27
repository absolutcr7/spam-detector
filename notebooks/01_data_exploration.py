import csv
import pandas as pd

df = pd.read_csv(
    "data/raw/SMSSpamCollection",
    sep="\t",
    header=None,
    names=["label", "message"],
    quoting=csv.QUOTE_NONE,
)

print(df.shape)
print(df.head())

print(df["label"].value_counts())
print((df["label"].value_counts(normalize=True) * 100).round(2))