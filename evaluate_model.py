
import pandas as pd
import re
from urllib.parse import urlparse
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

DATASET_PATH = "dataset/PhiUSIIL_Phishing_URL_Dataset.csv"

print("Loading dataset...")
df = pd.read_csv(DATASET_PATH)

df = df[["URL", "label"]].dropna()
df["URL"] = df["URL"].astype(str)
df["label"] = df["label"].astype(int)

# Group URLs by hostname so the same hostname is not in both sets.
def get_hostname(url):
    try:
        value = url if "://" in url else "http://" + url
        host = urlparse(value).hostname
        return host.lower() if host else url.lower()
    except Exception:
        return url.lower()

df["hostname"] = df["URL"].apply(get_hostname)

splitter = GroupShuffleSplit(
    n_splits=1,
    test_size=0.20,
    random_state=42
)

train_idx, test_idx = next(
    splitter.split(df["URL"], df["label"], groups=df["hostname"])
)

X_train = df.iloc[train_idx]["URL"]
y_train = df.iloc[train_idx]["label"]
X_test = df.iloc[test_idx]["URL"]
y_test = df.iloc[test_idx]["label"]

print("Training URLs:", len(X_train))
print("Testing URLs:", len(X_test))
print("Training unique hostnames:", df.iloc[train_idx]["hostname"].nunique())
train_hosts = set(df.iloc[train_idx]["hostname"])
test_hosts = set(df.iloc[test_idx]["hostname"])
print("Hostname overlap:", len(train_hosts & test_hosts))
print("Testing unique hostnames:", df.iloc[test_idx]["hostname"].nunique())

model = Pipeline([
    ("tfidfvectorizer", TfidfVectorizer(
        analyzer="char",
        ngram_range=(3, 5),
        max_features=200000,
        sublinear_tf=True
    )),
    ("logisticregression", LogisticRegression(
        max_iter=1000,
        random_state=42
    ))
])

print("\nTraining model on training hostnames...")
model.fit(X_train, y_train)

predictions = model.predict(X_test)

print("\n--- HOSTNAME-GROUPED EVALUATION ---")
print("Accuracy :", round(accuracy_score(y_test, predictions), 4))
print("Precision:", round(precision_score(y_test, predictions, pos_label=0, zero_division=0), 4))
print("Recall   :", round(recall_score(y_test, predictions, pos_label=0, zero_division=0), 4))
print("F1-score :", round(f1_score(y_test, predictions, pos_label=0, zero_division=0), 4))

print("\nConfusion Matrix (label order: Phishing=0, Legitimate=1):")
print(confusion_matrix(y_test, predictions, labels=[0, 1]))

print("\nClassification Report:")
print(classification_report(
    y_test,
    predictions,
    labels=[0, 1],
    target_names=["Phishing", "Legitimate"],
    zero_division=0
))

print("\nNote: This split separates exact hostnames, but different subdomains")
print("or related domains may still overlap. It is not a fully verified")
print("real-world performance estimate.")
