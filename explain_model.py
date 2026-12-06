
import joblib
import numpy as np

MODEL_PATH = "models/raw_url_logistic_regression.pkl"


def explain_url(url):
    model = joblib.load(MODEL_PATH)

    # The model is a pipeline: TF-IDF vectorizer + Logistic Regression
    vectorizer = model.named_steps["tfidfvectorizer"]
    classifier = model.named_steps["logisticregression"]

    url_vector = vectorizer.transform([url])
    feature_names = vectorizer.get_feature_names_out()
    contributions = url_vector.multiply(classifier.coef_[0]).toarray()[0]

    # Find the character patterns contributing most toward phishing
    top_indices = np.argsort(contributions)[::-1]

    explanations = []
    for index in top_indices:
        if contributions[index] <= 0:
            break

        pattern = feature_names[index]
        explanations.append({
            "pattern": pattern,
            "contribution": round(float(contributions[index]), 4)
        })

        if len(explanations) == 5:
            break

    return explanations


if __name__ == "__main__":
    test_url = input("Enter URL: ").strip()
    if test_url:
        print("\nTop URL patterns contributing toward phishing:")
        results = explain_url(test_url)

        if results:
            for item in results:
                print(
                    f"Pattern: {item['pattern']!r} | "
                    f"Contribution: {item['contribution']}"
                )
        else:
            print("No positive phishing contributions found.")
