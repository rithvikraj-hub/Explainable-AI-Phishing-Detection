
import re
import pandas as pd
from urllib.parse import urlparse
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import joblib
import os

DATASET = "dataset/PhiUSIIL_Phishing_URL_Dataset.csv"
MODEL_DIR = "models"

def normalize_url(url):
    url = str(url).strip().lower()
    if not url.startswith(("http://", "https://")):
        url = "http://" + url
    return url

def main():
    data = pd.read_csv(DATASET)
    data = data.dropna(subset=["URL", "label"]).copy()
    data["URL"] = data["URL"].map(normalize_url)
    data = data.drop_duplicates(subset=["URL"])

    X = data["URL"]
    y = data["label"].astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    model = make_pipeline(
        TfidfVectorizer(
            analyzer="char",
            ngram_range=(3, 5),
            min_df=2,
            max_features=200000,
            sublinear_tf=True
        ),
        LogisticRegression(max_iter=1000, class_weight="balanced")
    )

    print("Training raw URL model...")
    model.fit(X_train, y_train)

    predictions = model.predict(X_test)
    print("\nAccuracy:", round(accuracy_score(y_test, predictions), 4))
    print("\nClassification report:")
    print(classification_report(y_test, predictions, zero_division=0))
    print("Confusion matrix (label order 0, 1):")
    print(confusion_matrix(y_test, predictions, labels=[0, 1]))

    os.makedirs(MODEL_DIR, exist_ok=True)
    joblib.dump(model, os.path.join(MODEL_DIR, "raw_url_logistic_regression.pkl"))
    print("\nSaved model to models/raw_url_logistic_regression.pkl")

if __name__ == "__main__":
    main()
