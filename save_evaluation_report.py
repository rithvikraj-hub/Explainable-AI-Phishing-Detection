
from datetime import datetime

report = """
PHISHGUARD - MODEL EVALUATION REPORT
====================================

Model:
TF-IDF Character N-grams (3-5) + Logistic Regression

Dataset:
PhiUSIIL_Phishing_URL_Dataset.csv

Evaluation method:
80% training and 20% testing using GroupShuffleSplit.
URLs were grouped by exact hostname.

DATASET SPLIT
-------------
Training URLs: 188212
Testing URLs: 47583
Training unique hostnames: 176061
Testing unique hostnames: 44016
Exact hostname overlap: 0

PERFORMANCE METRICS
-------------------
Accuracy: 99.62%
Phishing precision: 100.00%
Phishing recall: 99.13%
Phishing F1-score: 99.56%

CONFUSION MATRIX
----------------
Label order: Phishing = 0, Legitimate = 1

                    Predicted
                    Phishing  Legitimate
Actual Phishing       20382       179
Actual Legitimate         0     27022

INTERPRETATION
--------------
The model correctly detected 20382 phishing URLs.
It missed 179 phishing URLs.
It correctly classified 27022 legitimate URLs.
No legitimate URLs were incorrectly flagged as phishing
in this particular test set.

LIMITATIONS
-----------
1. Exact hostnames were separated between training and testing.
2. Related domains and different subdomains may still overlap.
3. Dataset labels were not independently verified.
4. These results do not guarantee real-world performance.
5. Further testing on independently verified URLs and
   parent-domain-separated data is recommended.

Note:
Metrics are from the current evaluation run.
"""

filename = "evaluation_report.txt"

with open(filename, "w", encoding="utf-8") as file:
    file.write(report.strip() + "\n")
    file.write(
        "\nReport generated: "
        + datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        + "\n"
    )

print(f"Report saved successfully: {filename}")
