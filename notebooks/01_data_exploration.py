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

from sklearn.model_selection import train_test_split

X = df_unique["message"]
y = df_unique["label"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    stratify=y,
    random_state=42,
)

print("Train:", len(X_train), "Test:", len(X_test))
print(y_train.value_counts())
print(y_test.value_counts())

from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.model_selection import cross_val_predict
from sklearn.metrics import confusion_matrix, classification_report

model = Pipeline([
    ("tfidf", TfidfVectorizer()),
    ("nb", MultinomialNB()),
])

predictions = cross_val_predict(model, X_train, y_train, cv=5)

print(confusion_matrix(y_train, predictions, labels=["ham", "spam"]))
print(classification_report(y_train, predictions, digits=3))

from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.metrics import precision_score, recall_score, f1_score

models = {
    "Naive Bayes": MultinomialNB(),
    "Logistic Regression": LogisticRegression(),
    "Linear SVM": LinearSVC(),
}

for name, classifier in models.items():
    pipe = Pipeline([
        ("tfidf", TfidfVectorizer()),
        ("clf", classifier),
    ])
    preds = cross_val_predict(pipe, X_train, y_train, cv=5)

    print(name)
    print("  precision:", round(precision_score(y_train, preds, pos_label="spam"), 3))
    print("  recall:   ", round(recall_score(y_train, preds, pos_label="spam"), 3))
    print("  f1:       ", round(f1_score(y_train, preds, pos_label="spam"), 3))

    vectorizers = {
    "Default": TfidfVectorizer(),
    "Keep symbols": TfidfVectorizer(token_pattern=r"\S+"),
    "Character pieces": TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5)),
}

for name, vectorizer in vectorizers.items():
    pipe = Pipeline([("tfidf", vectorizer), ("clf", LinearSVC())])
    preds = cross_val_predict(pipe, X_train, y_train, cv=5)

    print(name)
    print(confusion_matrix(y_train, preds, labels=["ham", "spam"]))
    print("  f1:", round(f1_score(y_train, preds, pos_label="spam"), 3))

    final_model = Pipeline([
    ("tfidf", TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5))),
    ("clf", LinearSVC()),
])

final_model.fit(X_train, y_train)
test_preds = final_model.predict(X_test)

print(confusion_matrix(y_test, test_preds, labels=["ham", "spam"]))
print(classification_report(y_test, test_preds, digits=3))

errors = pd.DataFrame({
    "message": X_test,
    "actual": y_test,
    "predicted": test_preds,
})
errors = errors[errors["actual"] != errors["predicted"]]

for row in errors.itertuples():
    print(f"\nactual={row.actual} predicted={row.predicted}")
    print(row.message)

from pathlib import Path
import joblib

Path("models").mkdir(exist_ok=True)
joblib.dump(final_model, "models/spam_model.joblib")

loaded_model = joblib.load("models/spam_model.joblib")

samples = [
    "Congratulations! You have won a prize. Call now to claim",
    "I'll reach college by 10, wait for me",
]
print(loaded_model.predict(samples))