
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, confusion_matrix, classification_report
)
import os
import joblib

DATA_PATH = "dataset/PhiUSIIL_Phishing_URL_Dataset.csv"

URL_FEATURES = [
    "URLLength", "IsDomainIP", "TLDLength", "NoOfSubDomain",
    "HasObfuscation", "NoOfObfuscatedChar", "ObfuscationRatio",
    "NoOfLettersInURL", "LetterRatioInURL", "NoOfDegitsInURL",
    "DegitRatioInURL", "NoOfEqualsInURL", "NoOfQMarkInURL",
    "NoOfAmpersandInURL", 
    "IsHTTPS"
]

df = pd.read_csv(DATA_PATH)

X = df[URL_FEATURES]
y = df["label"]

splitter = GroupShuffleSplit(
    n_splits=1,
    test_size=0.2,
    random_state=42
)

train_idx, test_idx = next(
    splitter.split(X, y, groups=df["Domain"])
)

X_train = X.iloc[train_idx]
X_test = X.iloc[test_idx]
y_train = y.iloc[train_idx]
y_test = y.iloc[test_idx]

print("Training records:", len(X_train))
print("Testing records:", len(X_test))
print(
    "Shared domains:",
    len(set(df.iloc[train_idx]["Domain"]) &
        set(df.iloc[test_idx]["Domain"]))
)

model = RandomForestClassifier(
    n_estimators=100,
    max_depth=20,
    min_samples_leaf=2,
    random_state=42,
    n_jobs=-1
)

print("\nTraining URL-only Random Forest...")
model.fit(X_train, y_train)

predictions = model.predict(X_test)

print(f"\nAccuracy: {accuracy_score(y_test, predictions):.4f}")
print(
    "Phishing Precision:",
    f"{precision_score(y_test, predictions, pos_label=0, zero_division=0):.4f}"
)
print(
    "Phishing Recall:",
    f"{recall_score(y_test, predictions, pos_label=0, zero_division=0):.4f}"
)
print(
    "Phishing F1:",
    f"{f1_score(y_test, predictions, pos_label=0, zero_division=0):.4f}"
)

print("\nConfusion Matrix (phishing first, legitimate second):")
print(confusion_matrix(y_test, predictions, labels=[0, 1]))

print("\nClassification Report:")
print(classification_report(
    y_test,
    predictions,
    labels=[0, 1],
    target_names=["Phishing", "Legitimate"],
    zero_division=0
))

os.makedirs("models", exist_ok=True)
joblib.dump(model, "models/url_only_random_forest.pkl")
joblib.dump(URL_FEATURES, "models/url_only_features.pkl")

print("\nSaved URL-only model and feature list.")
