
from flask import Flask, request, jsonify
from flask_cors import CORS
import joblib
import os
import numpy as np
import re
from urllib.parse import urlparse
import __main__

try:
    from backend.utils.model_features import feature_matrix as saved_feature_matrix
except ModuleNotFoundError:
    from utils.model_features import feature_matrix as saved_feature_matrix

app = Flask(__name__)
CORS(app)

MODEL_PATH = os.path.join(
    os.path.dirname(__file__),
    "..",
    "models",
    "combined_url_model.pkl"
)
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
    return np.asarray(
        [extract_features(url) for url in urls],
        dtype=float
    )
from difflib import SequenceMatcher

BRAND_NAMES = [
    "instagram",
    "youtube",
    "facebook",
    "google",
    "microsoft",
]

def check_brand_lookalike(url):
    parsed = urlparse(url if "://" in url else "//" + url)
    host = (parsed.hostname or "").lower()
    domain = host.removeprefix("www.").split(".")[0]

    matches = []

    for brand in BRAND_NAMES:
        similarity = SequenceMatcher(None, domain, brand).ratio()

        if similarity >= 0.70 and domain != brand:
            matches.append({
                "brand": brand,
                "similarity": round(similarity * 100, 1)
            })

    matches.sort(key=lambda item: item["similarity"], reverse=True)

    return matches
__main__.feature_matrix = saved_feature_matrix
model = joblib.load(MODEL_PATH)

# Explain the raw URL model using its learned character n-grams.

def explain_url(url, limit=5):
    """
    Explain the combined model using the strongest active
    character n-gram contributions. Numeric URL features
    are not included in this explanation yet.
    """
    features = model.named_steps["features"]
    classifier = model.named_steps["classifier"]

    text_vectorizer = features.transformer_list[0][1]
    vector = text_vectorizer.transform([url])
    feature_names = text_vectorizer.get_feature_names_out()

    contributions = np.asarray(
        vector.multiply(classifier.coef_[0][:len(feature_names)]).toarray()
    )[0]

    indices = np.argsort(contributions)[::-1]
    explanations = []

    for index in indices:
        value = float(contributions[index])

        if value <= 0:
            break

        explanations.append({
            "pattern": str(feature_names[index]),
            "contribution": round(value, 4)
        })

        if len(explanations) >= limit:
            break

    return explanations


@app.route("/")
def home():
    return """
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>PhishGuard | URL Security</title>
<style>
* { box-sizing: border-box; }
body { margin:0; font-family:Arial,sans-serif; background:#0b1120; color:#e5e7eb; }
header { padding:22px 8%; display:flex; justify-content:space-between; align-items:center; border-bottom:1px solid #263247; }
.brand { font-size:23px; font-weight:bold; color:#60a5fa; }
.status { color:#86efac; font-size:13px; }
main { max-width:900px; margin:65px auto; padding:20px; }
.hero { text-align:center; margin-bottom:35px; }
.tag { color:#93c5fd; background:#172554; padding:8px 14px; border-radius:20px; display:inline-block; font-size:13px; }
h1 { font-size:clamp(30px,5vw,48px); margin-bottom:15px; }
.hero p { color:#9ca3af; line-height:1.7; }
.panel { background:#111c30; border:1px solid #293750; border-radius:18px; padding:28px; }
label { display:block; margin-bottom:12px; font-weight:bold; }
.input-row { display:flex; gap:10px; }
input { flex:1; min-width:0; padding:15px; border-radius:9px; border:1px solid #3b4b65; background:#0b1120; color:white; font-size:15px; }
button { padding:14px 22px; border:0; border-radius:9px; background:#3b82f6; color:white; font-weight:bold; cursor:pointer; }
button:hover { background:#2563eb; }
button:disabled { opacity:.6; cursor:wait; }
.examples { margin-top:18px; color:#9ca3af; font-size:13px; }
.examples button { background:#1e293b; padding:8px 12px; margin:8px 5px 0 0; font-size:12px; }
#result { display:none; margin-top:24px; }
.result-card { border:1px solid #34445d; border-radius:12px; padding:22px; background:#0b1526; }
.result-card h2 { margin-top:0; }
.score { font-size:36px; font-weight:bold; margin:10px 0; }
.meter { height:9px; background:#334155; border-radius:10px; overflow:hidden; }
#bar { height:100%; width:0; background:#22c55e; transition:width .4s; }
.note { color:#9ca3af; font-size:13px; line-height:1.6; overflow-wrap:anywhere; }
#patterns { margin-top:12px; }
.pattern-row { display:flex; justify-content:space-between; gap:15px; padding:12px; margin-top:8px; background:#111c30; border-radius:8px; }
.pattern-name { color:#93c5fd; font-family:monospace; overflow-wrap:anywhere; }
.pattern-value { color:#fca5a5; }
footer { text-align:center; color:#64748b; padding:30px 15px; font-size:12px; }
@media(max-width:600px) {
 main { margin:30px auto; }
 .input-row { flex-direction:column; }
 .input-row button { width:100%; }
 .panel { padding:18px; }
}
</style>
</head>
<body>
<header>
    <div class="brand">🛡 PhishGuard</div>
    <div class="status">● Model Ready</div>
</header>
<main>
    <section class="hero">
        <span class="tag">MACHINE LEARNING SECURITY</span>
        <h1>Check Before You Click.</h1>
        <p>Analyze a URL using our machine-learning model<br>
        and inspect the character patterns influencing its prediction.</p>
    </section>
    <section class="panel">
        <form id="urlForm">
            <label for="url">Website URL</label>
            <div class="input-row">
                <input id="url" type="text" placeholder="https://example.com" required>
                <button id="submitBtn" type="submit">Analyze URL →</button>
            </div>
        </form>
        <div class="examples">
            Try a sample:
            <button type="button" onclick="setUrl('https://www.google.com')">Google</button>
            <button type="button" onclick="setUrl('https://www.wikipedia.org')">Wikipedia</button>
        </div>
        <div id="result">
            <div class="result-card">
                <p class="note">ANALYSIS RESULT</p>
                <h2 id="prediction"></h2>
                <p id="checkedUrl" class="note"></p>
                <div class="score" id="score"></div>
                <p>Model-estimated phishing probability</p>
                <div class="meter"><div id="bar"></div></div>
                <p id="explanation" class="note"></p>
                <hr style="border-color:#293750; margin:25px 0">
                <h3>Why this prediction?</h3>
                <p class="note">Top character patterns pushing the model toward phishing:</p>
                <div id="patterns"></div>
                <p class="note">These are model contributions, not proof that a URL is malicious. Patterns such as ".com" are not inherently suspicious.</p>
            </div>
        </div>
    </section>
</main>
<footer>PhishGuard · Explainable AI-Based Phishing URL Detection · Academic prototype</footer>
<script>
function setUrl(value) {
    document.getElementById("url").value = value;
}

document.getElementById("urlForm").addEventListener("submit", async function(e) {
    e.preventDefault();

    const url = document.getElementById("url").value.trim();
    const result = document.getElementById("result");
    const btn = document.getElementById("submitBtn");

    result.style.display = "block";
    document.getElementById("prediction").textContent = "Analyzing...";
    document.getElementById("score").textContent = "";
    document.getElementById("explanation").textContent = "";
    document.getElementById("patterns").textContent = "";
    document.getElementById("bar").style.width = "0";
    btn.disabled = true;
    btn.textContent = "Analyzing...";

    try {
        const response = await fetch("/predict", {
            method: "POST",
            headers: {"Content-Type":"application/json"},
            body: JSON.stringify({url:url})
        });

        const data = await response.json();
        if (!response.ok) throw new Error(data.error || "Analysis failed.");

        document.getElementById("prediction").textContent = data.prediction;
        document.getElementById("checkedUrl").textContent = data.url;
        document.getElementById("score").textContent = data.phishing_score + "%";

        const phishing = data.prediction === "Phishing";
        document.getElementById("prediction").style.color = phishing ? "#f87171" : "#86efac";
        document.getElementById("score").style.color = phishing ? "#f87171" : "#86efac";
        document.getElementById("bar").style.width = data.phishing_score + "%";
        document.getElementById("bar").style.background = phishing ? "#ef4444" : "#22c55e";

        document.getElementById("explanation").textContent =
            "The model classified this URL as " + data.prediction +
            ". This is a model estimate, not a guarantee of website safety.";

        const patterns = document.getElementById("patterns");

        if (data.explanations && data.explanations.length > 0) {
            data.explanations.forEach(item => {
                const row = document.createElement("div");
                row.className = "pattern-row";

                const name = document.createElement("span");
                name.className = "pattern-name";
                name.textContent = "'" + item.pattern + "'";

                const value = document.createElement("span");
                value.className = "pattern-value";
                value.textContent = "+" + item.contribution;

                row.appendChild(name);
                row.appendChild(value);
                patterns.appendChild(row);
            });
        } else {
            patterns.textContent = "No positive phishing contributions found for this URL.";
        }
    } catch (error) {
        document.getElementById("prediction").textContent = "Unable to analyze";
        document.getElementById("explanation").textContent = error.message;
    } finally {
        btn.disabled = false;
        btn.textContent = "Analyze URL →";
    }
});
</script>
</body>
</html>
"""


@app.route("/predict", methods=["POST"])

@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json(silent=True) or {}
    url = str(data.get("url", "")).strip()

    if not url:
        return jsonify({"error": "Please enter a URL."}), 400

    if len(url) > 2048 or any(ch.isspace() for ch in url):
        return jsonify({"error": "Enter a valid URL without spaces."}), 400

    if not url.startswith(("http://", "https://")):
        url = "http://" + url

    try:
        prediction = int(model.predict([url])[0])
        probabilities = model.predict_proba([url])[0]
        classes = list(model.classes_)
        score = round(
            float(probabilities[classes.index(0)]) * 100, 2
        )

        brand_matches = check_brand_lookalike(url)

        # A close brand-name match is a warning signal,
        # not proof that the URL is malicious.
        lookalike_warning = bool(brand_matches)

        final_prediction = (
            "Phishing"
            if prediction == 0 or lookalike_warning
            else "Legitimate"
        )

        return jsonify({
            "url": url,
            "prediction": final_prediction,
            "model_prediction": (
                "Phishing" if prediction == 0 else "Legitimate"
            ),
            "phishing_score": score,
            "brand_lookalike_warning": lookalike_warning,
            "brand_matches": brand_matches,
            "explanations": explain_url(url)
        })

    except Exception:
        app.logger.exception("Prediction failed")
        return jsonify({
            "error": "Prediction failed. Check the server terminal."
        }), 500


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
