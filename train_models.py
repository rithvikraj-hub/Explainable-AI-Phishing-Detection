
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
import joblib
import os

DATA_PATH = "dataset/PhiUSIIL_Phishing_URL_Dataset.csv"
df = pd.read_csv(DATA_PATH)

drop_cols = [
    "FILENAME", "URL", "Domain", "Title", "TLD",
    "URLSimilarityIndex", "label"
]

X = df.drop(columns=drop_cols)
y = df["label"]

splitter = GroupShuffleSplit(
    n_splits=1, test_size=0.2, random_state=42
)

train_idx, test_idx = next(
    splitter.split(X, y, groups=df["Domain"])
)

X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

print("Training records:", len(X_train))
print("Testing records:", len(X_test))
print(
    "Shared domains:",
    len(set(df.iloc[train_idx]["Domain"]) &
        set(df.iloc[test_idx]["Domain"]))
)

models = {
    "Decision Tree": DecisionTreeClassifier(
        max_depth=20,
        min_samples_leaf=5,
        random_state=42
    ),
    "Random Forest": RandomForestClassifier(
        n_estimators=100,
        max_depth=20,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=-1
    )
}

os.makedirs("models", exist_ok=True)
results = []

for name, model in models.items():
    print(f"\nTraining {name}...")
    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)
    precision = precision_score(
        y_test, predictions, pos_label=0, zero_division=0
    )
    recall = recall_score(
        y_test, predictions, pos_label=0, zero_division=0
    )
    f1 = f1_score(
        y_test, predictions, pos_label=0, zero_division=0
    )

    print(f"Accuracy: {accuracy:.4f}")
    print(f"Phishing Precision: {precision:.4f}")
    print(f"Phishing Recall: {recall:.4f}")
    print(f"Phishing F1-score: {f1:.4f}")
    print("Confusion Matrix (rows/columns: phishing, legitimate):")
    print(confusion_matrix(y_test, predictions, labels=[0, 1]))

    print("\nClassification Report:")
    print(classification_report(
        y_test,
        predictions,
        labels=[0, 1],
        target_names=["Phishing", "Legitimate"],
        zero_division=0
    ))

    safe_name = name.lower().replace(" ", "_")
    joblib.dump(model, f"models/{safe_name}.pkl")

    results.append({
        "Model": name,
        "Accuracy": accuracy,
        "Phishing Precision": precision,
        "Phishing Recall": recall,
        "Phishing F1": f1
    })

results_df = pd.DataFrame(results)
results_df.to_csv("models/model_results.csv", index=False)

print("\nSaved results to models/model_results.csv")
print(results_df.to_string(index=False))
