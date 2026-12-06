
import re
import os
import joblib
import numpy as np
import pandas as pd

from urllib.parse import urlparse
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline, FeatureUnion
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import StandardScaler, FunctionTransformer
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

DATA_PATH = "dataset/PhiUSIIL_Phishing_URL_Dataset.csv"
OUTPUT_PATH = "models/combined_url_model.pkl"

def get_hostname(url):
    try:
        value = str(url).strip()
        parsed = urlparse(value if "://" in value else "//" + value)
        return (parsed.hostname or "").lower()
    except Exception:
        return ""

def extract_features(url):
    url = str(url)
    parsed = urlparse(url if "://" in url else "//" + url)
    host = (parsed.hostname or "").lower()
    domain = host.removeprefix("www.").split(".")[0]

    return [
        len(url),
        len(host),
        len(domain),
        sum(c.isdigit() for c in url),
        sum(c.isdigit() for c in domain),
        url.count("."),
        url.count("-"),
        url.count("@"),
        url.count("?"),
        url.count("="),
        url.count("/"),
        int(url.lower().startswith("https://")),
        int("@" in url),
        int("-" in domain),
        int(bool(re.search(r"\d", domain))),
        sum(c.isalpha() for c in domain) / max(len(domain), 1),
    ]

def feature_matrix(urls):
    return np.asarray([extract_features(u) for u in urls], dtype=float)

def hostname_groups(urls):
    return np.asarray([get_hostname(u) for u in urls])

def main():
    os.makedirs("models", exist_ok=True)

    df = pd.read_csv(DATA_PATH, usecols=["URL", "label"])
    df = df.dropna(subset=["URL", "label"]).copy()
    df["URL"] = df["URL"].astype(str)
    df["label"] = pd.to_numeric(df["label"], errors="coerce")
    df = df.dropna(subset=["label"])
    df["label"] = df["label"].astype(int)
    df = df[df["label"].isin([0, 1])]

    X = df["URL"].to_numpy()
    y = df["label"].to_numpy()
    groups = hostname_groups(X)

    split = GroupShuffleSplit(
        n_splits=1, test_size=0.20, random_state=42
    )
    train_idx, test_idx = next(split.split(X, y, groups=groups))

    X_train, X_test = X[train_idx], X[test_idx]
    y_train, y_test = y[train_idx], y[test_idx]

    # Character n-grams and numeric URL structure features
    model = Pipeline([
        ("features", FeatureUnion([
            ("text", TfidfVectorizer(
                analyzer="char",
                ngram_range=(3, 5),
                max_features=200000,
                min_df=2,
                sublinear_tf=True
            )),
            ("structure", Pipeline([
                ("extract", FunctionTransformer(
                    feature_matrix, validate=False
                )),
                ("scale", StandardScaler())
            ]))
        ])),
        ("classifier", LogisticRegression(
            class_weight="balanced",
            max_iter=1000
        ))
    ])

    print("Training combined model...")
    model.fit(X_train, y_train)

    predictions = model.predict(X_test)
    print("\n--- Combined Model Evaluation ---")
    print("Training URLs:", len(X_train))
    print("Testing URLs:", len(X_test))
    print("Hostname overlap:", len(
        set(hostname_groups(X_train)) &
        set(hostname_groups(X_test))
    ))
    print(f"Accuracy:  {accuracy_score(y_test, predictions):.4f}")
    print(f"Precision (Phishing): {precision_score(y_test, predictions, pos_label=0, zero_division=0):.4f}")
    print(f"Recall (Phishing):    {recall_score(y_test, predictions, pos_label=0, zero_division=0):.4f}")
    print(f"F1 (Phishing):        {f1_score(y_test, predictions, pos_label=0, zero_division=0):.4f}")
    print("\nConfusion matrix [Phishing=0, Legitimate=1]:")
    print(confusion_matrix(y_test, predictions, labels=[0, 1]))
    print("\nClassification report:")
    print(classification_report(
        y_test, predictions,
        labels=[0, 1],
        target_names=["Phishing", "Legitimate"],
        zero_division=0
    ))

    joblib.dump(model, OUTPUT_PATH)
    print("\nSaved new model to:", OUTPUT_PATH)
    print("The existing raw_url_logistic_regression.pkl was not changed.")

    test_url = "https://www.youtub4r4r34te.com/"
    probabilities = model.predict_proba([test_url])[0]
    prediction = model.predict([test_url])[0]
    print("\n--- Look-alike URL test ---")
    print("URL:", test_url)
    print("Prediction:", "Phishing" if prediction == 0 else "Legitimate")
    print(f"Phishing score: {probabilities[0] * 100:.2f}%")
    print(f"Legitimate score: {probabilities[1] * 100:.2f}%")

if __name__ == "__main__":
    main()
