
const API_URL = "http://127.0.0.1:5000/predict";

const form = document.getElementById("scanForm");
const urlInput = document.getElementById("urlInput");
const scanButton = document.getElementById("scanButton");
const loading = document.getElementById("loading");
const errorMessage = document.getElementById("errorMessage");
const resultSection = document.getElementById("resultSection");
const predictionValue = document.getElementById("predictionValue");
const scoreValue = document.getElementById("scoreValue");
const scoreBar = document.getElementById("scoreBar");
const resultBadge = document.getElementById("resultBadge");
const explanations = document.getElementById("explanations");
const historyBody = document.getElementById("historyBody");
const clearHistoryButton = document.getElementById("clearHistory");

const HISTORY_KEY = "phishguard_scan_history";

function getHistory() {
    try {
        const saved = JSON.parse(localStorage.getItem(HISTORY_KEY) || "[]");
        return Array.isArray(saved) ? saved : [];
    } catch {
        return [];
    }
}

function saveHistory(item) {
    const history = getHistory();
    history.unshift(item);

    // Keep only the latest 20 scans.
    localStorage.setItem(HISTORY_KEY, JSON.stringify(history.slice(0, 20)));
    renderHistory();
}

function renderHistory() {
    const history = getHistory();

    historyBody.replaceChildren();

    if (history.length === 0) {
        const row = document.createElement("tr");
        const cell = document.createElement("td");

        cell.colSpan = 4;
        cell.className = "empty";
        cell.textContent = "No scans yet. Analyze a URL to begin.";

        row.appendChild(cell);
        historyBody.appendChild(row);
        return;
    }

    history.forEach(item => {
        const row = document.createElement("tr");

        const urlCell = document.createElement("td");
        urlCell.textContent = item.url;

        const predictionCell = document.createElement("td");
        predictionCell.textContent = item.prediction;
        predictionCell.className =
            "table-prediction " +
            (item.prediction === "Phishing"
                ? "phishing-text"
                : "legitimate-text");

        const scoreCell = document.createElement("td");
        scoreCell.textContent = `${Number(item.score).toFixed(2)}%`;

        const timeCell = document.createElement("td");
        timeCell.textContent = item.time;

        row.append(urlCell, predictionCell, scoreCell, timeCell);
        historyBody.appendChild(row);
    });
}

function displayExplanations(items) {
    explanations.replaceChildren();

    if (!Array.isArray(items) || items.length === 0) {
        const message = document.createElement("p");
        message.className = "no-explanation";
        message.textContent = "No feature explanations were returned by the API.";
        explanations.appendChild(message);
        return;
    }

    items.forEach(item => {
        const row = document.createElement("div");
        row.className = "explanation-item";

        const pattern = document.createElement("span");
        pattern.className = "pattern";

        const value = item.pattern ?? item.feature ?? item.name ?? "URL pattern";
        pattern.textContent = String(value);

        const contribution = document.createElement("span");
        const amount = Number(
            item.contribution ?? item.impact ?? item.value ?? 0
        );

        contribution.className =
            "contribution " + (amount >= 0 ? "positive" : "negative");

        contribution.textContent =
            `${amount >= 0 ? "+" : ""}${amount.toFixed(4)}`;

        row.append(pattern, contribution);
        explanations.appendChild(row);
    });
}

function showResult(data) {
    // Backend label convention: 0 = Phishing, 1 = Legitimate.
    const prediction =
        typeof data.prediction === "number"
            ? (data.prediction === 0 ? "Phishing" : "Legitimate")
            : String(data.prediction);

    const rawScore = Number(
        data.phishing_score ?? data.phishing_probability ?? data.risk_score
    );

    if (!Number.isFinite(rawScore)) {
        throw new Error("The API did not return a valid phishing score.");
    }

    // Accept either a probability from 0 to 1 or a percentage from 0 to 100.
    const score = Math.max(
        0,
        Math.min(100, rawScore <= 1 ? rawScore * 100 : rawScore)
    );

    predictionValue.textContent = prediction;
    predictionValue.className =
        prediction.toLowerCase() === "phishing"
            ? "phishing-text"
            : "legitimate-text";

    scoreValue.textContent = `${score.toFixed(2)}%`;
    scoreBar.style.width = `${score}%`;

    resultBadge.textContent = prediction.toUpperCase();
    resultBadge.className =
        "result-badge " +
        (prediction.toLowerCase() === "phishing"
            ? "phishing"
            : "legitimate");

    displayExplanations(data.explanations);

    resultSection.classList.remove("hidden");
    resultSection.scrollIntoView({ behavior: "smooth", block: "start" });

    saveHistory({
        url: String(data.url || urlInput.value.trim()),
        prediction,
        score,
        time: new Date().toLocaleString()
    });
}

form.addEventListener("submit", async event => {
    event.preventDefault();

    const url = urlInput.value.trim();

    if (!url) {
        errorMessage.textContent = "Please enter a URL.";
        errorMessage.classList.remove("hidden");
        return;
    }

    errorMessage.classList.add("hidden");
    resultSection.classList.add("hidden");
    loading.classList.remove("hidden");
    scanButton.disabled = true;
    scanButton.textContent = "Analyzing...";

    try {
        const response = await fetch(API_URL, {
            method: "POST",
            headers: {
                "Content-Type": "application/json"
            },
            body: JSON.stringify({ url })
        });

        let data;

        try {
            data = await response.json();
        } catch {
            throw new Error("The server returned an invalid response.");
        }

        if (!response.ok) {
            throw new Error(data.error || data.message || "URL analysis failed.");
        }

        showResult(data);
    } catch (error) {
        errorMessage.textContent =
            error.message.includes("Failed to fetch")
                ? "Cannot connect to the AI server. Start the Flask backend and try again."
                : error.message;

        errorMessage.classList.remove("hidden");
    } finally {
        loading.classList.add("hidden");
        scanButton.disabled = false;
        scanButton.textContent = "Analyze URL ↗";
    }
});

clearHistoryButton.addEventListener("click", () => {
    if (getHistory().length === 0) return;

    if (confirm("Clear all scan history saved in this browser?")) {
        localStorage.removeItem(HISTORY_KEY);
        renderHistory();
    }
});

// Display saved scans when the page opens.
renderHistory();
