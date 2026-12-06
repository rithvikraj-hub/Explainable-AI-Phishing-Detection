
import joblib
import os

MODEL_PATH = os.path.join(
    "models",
    "raw_url_logistic_regression.pkl"
)

model = joblib.load(MODEL_PATH)

# Example URLs for a preliminary sanity check.
# These are not a verified ground-truth benchmark.
urls = [
    "https://www.microsoft.com",
    "https://www.apple.com",
    "https://www.amazon.com",
    "https://www.bbc.com",
    "https://www.python.org",
    "http://paypal-login-security-check.example.com/verify",
    "http://account-verify-security.example.org/login",
    "http://secure-update.example.net/signin"
]

print("\nURL MODEL SANITY CHECK")
print("=" * 65)

for url in urls:
    prediction = int(model.predict([url])[0])
    probabilities = model.predict_proba([url])[0]
    classes = list(model.classes_)
    phishing_score = probabilities[classes.index(0)] * 100

    label = "Phishing" if prediction == 0 else "Legitimate"

    print(f"\nURL: {url}")
    print(f"Prediction: {label}")
    print(f"Phishing score: {phishing_score:.2f}%")

print("\nNote: These predictions are not proof of actual URL safety.")
