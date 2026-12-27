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

# goal is to see which words show up most in spam and in ham.
from collections import Counter

spam_messages = df[df["label"] == "spam"]["message"]
ham_messages = df[df["label"] == "ham"]["message"]

spam_words = Counter()
for message in spam_messages:
    spam_words.update(message.lower().split())

ham_words = Counter()
for message in ham_messages:
    ham_words.update(message.lower().split())

print("SPAM:", spam_words.most_common(20))
print("HAM:", ham_words.most_common(20))

duplicate_count = df.duplicated(subset="message").sum()
print("Duplicate messages:", duplicate_count)

df_unique = df.drop_duplicates(subset="message", keep="first")

print(df_unique.shape)
print(df_unique["label"].value_counts())
