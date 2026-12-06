
import os
import re
import time
import numpy as np
import pandas as pd

from urllib.parse import urlparse
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline, FeatureUnion
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import StandardScaler, FunctionTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import LinearSVC
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score
)
from xgboost import XGBClassifier


DATA_PATH = "dataset/PhiUSIIL_Phishing_URL_Dataset.csv"
RESULT_PATH = "models/ml_model_comparison.csv"


def get_hostname(url):
    try:
        value = str(url).strip()
        parsed = urlparse(
            value if "://" in value else "//" + value
        )
        return (parsed.hostname or "").lower()
    except Exception:
        return ""


def extract_features(url):
    url = str(url)
    parsed = urlparse(
        url if "://" in url else "//" + url
    )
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
    return np.asarray(
        [extract_features(u) for u in urls],
        dtype=np.float32
    )


def hostname_groups(urls):
    return np.asarray([get_hostname(u) for u in urls])


def save_results(results):
    if results:
        result_df = pd.DataFrame(results)
        result_df = result_df.sort_values(
            by="Phishing F1 (%)",
            ascending=False
        )
        result_df.to_csv(RESULT_PATH, index=False)


def main():
    os.makedirs("models", exist_ok=True)

    print("Loading dataset...")
    df = pd.read_csv(
        DATA_PATH,
        usecols=["URL", "label"]
    )

    df = df.dropna(subset=["URL", "label"]).copy()
    df["URL"] = df["URL"].astype(str)
    df["label"] = pd.to_numeric(
        df["label"], errors="coerce"
    )
    df = df.dropna(subset=["label"])
    df["label"] = df["label"].astype(int)
    df = df[df["label"].isin([0, 1])]

    X = df["URL"].to_numpy()
    y = df["label"].to_numpy()
    groups = hostname_groups(X)

    split = GroupShuffleSplit(
        n_splits=1,
        test_size=0.20,
        random_state=42
    )

    train_idx, test_idx = next(
        split.split(X, y, groups=groups)
    )

    X_train, X_test = X[train_idx], X[test_idx]
    y_train, y_test = y[train_idx], y[test_idx]

    print("Training URLs:", len(X_train))
    print("Testing URLs:", len(X_test))
    print(
        "Hostname overlap:",
        len(set(hostname_groups(X_train)) &
            set(hostname_groups(X_test)))
    )

    feature_pipeline = FeatureUnion([
        ("text", TfidfVectorizer(
            analyzer="char",
            ngram_range=(3, 5),
            max_features=200000,
            min_df=2,
            sublinear_tf=True,
            dtype=np.float32
        )),
        ("structure", Pipeline([
            ("extract", FunctionTransformer(
                feature_matrix,
                validate=False
            )),
            ("scale", StandardScaler())
        ]))
    ])

    print("\nExtracting features...")
    print("This may take several minutes.")

    X_train_features = feature_pipeline.fit_transform(
        X_train
    )
    X_test_features = feature_pipeline.transform(X_test)

    print(
        "Training feature matrix:",
        X_train_features.shape
    )

    models = {
        "Logistic Regression": LogisticRegression(
            class_weight="balanced",
            max_iter=1000
        ),

        "Decision Tree": DecisionTreeClassifier(
            class_weight="balanced",
            random_state=42
        ),

        "Random Forest": RandomForestClassifier(
            n_estimators=100,
            class_weight="balanced",
            random_state=42,
            n_jobs=2
        ),

        "Linear SVM": LinearSVC(
            class_weight="balanced",
            random_state=42,
            max_iter=3000
        ),

        "XGBoost": XGBClassifier(
            n_estimators=50,
            max_depth=3,
            learning_rate=0.1,
            subsample=0.8,
            colsample_bytree=0.3,
            max_bin=64,
            objective="binary:logistic",
            eval_metric="logloss",
            random_state=42,
            n_jobs=2,
            tree_method="hist"
        )
    }

    results = []

    for name, classifier in models.items():
        print(f"\nTraining {name}...", flush=True)
        start = time.time()

        try:
            classifier.fit(
                X_train_features,
                y_train
            )

            predictions = classifier.predict(
                X_test_features
            )

            phishing_precision = precision_score(
                y_test,
                predictions,
                pos_label=0,
                zero_division=0
            )

            phishing_recall = recall_score(
                y_test,
                predictions,
                pos_label=0,
                zero_division=0
            )

            phishing_f1 = f1_score(
                y_test,
                predictions,
                pos_label=0,
                zero_division=0
            )

            if hasattr(classifier, "predict_proba"):
                probabilities = classifier.predict_proba(
                    X_test_features
                )
                class_list = list(classifier.classes_)
                phishing_scores = probabilities[
                    :, class_list.index(0)
                ]
            else:
                decision_scores = (
                    classifier.decision_function(
                        X_test_features
                    )
                )
                class_list = list(classifier.classes_)
                phishing_scores = (
                    -decision_scores
                    if class_list[-1] == 1
                    else decision_scores
                )

            elapsed = round(time.time() - start, 2)

            metrics = {
                "Model": name,
                "Accuracy (%)": round(
                    accuracy_score(
                        y_test, predictions
                    ) * 100, 3
                ),
                "Phishing Precision (%)": round(
                    phishing_precision * 100, 3
                ),
                "Phishing Recall (%)": round(
                    phishing_recall * 100, 3
                ),
                "Phishing F1 (%)": round(
                    phishing_f1 * 100, 3
                ),
                "ROC-AUC (%)": round(
                    roc_auc_score(
                        (y_test == 0).astype(int),
                        phishing_scores
                    ) * 100, 3
                ),
                "Training Time (seconds)": elapsed,
                "Status": "Completed"
            }

            results.append(metrics)
            save_results(results)

            print(
                pd.DataFrame([metrics]).to_string(
                    index=False
                )
            )

        except Exception as error:
            print(f"{name} failed: {error}")
            print("Continuing with the next model.")

    print("\n========== FINAL MODEL COMPARISON ==========")

    if results:
        results_df = pd.DataFrame(results)
        results_df = results_df.sort_values(
            by="Phishing F1 (%)",
            ascending=False
        )

        print(results_df.to_string(index=False))
        print("\nResults saved to:", RESULT_PATH)
    else:
        print("No models completed successfully.")

    print(
        "\nNote: These are dataset test results, "
        "not guaranteed real-world performance."
    )


if __name__ == "__main__":
    main()
