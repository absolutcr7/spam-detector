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

# Creates a new column, length, holding the number of characters in each message.
df["length"] = df["message"].str.len()
print(df["length"].describe())
# Prints summary statistics of length separately for ham and spam.
print(df.groupby("label")["length"].describe())