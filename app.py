from flask import Flask, render_template, request, jsonify
from pathlib import Path
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
)

app = Flask(__name__)
BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "symptom_demo_dataset.csv"

SYMPTOMS = [
    "fever", "cough", "headache", "fatigue", "sore_throat", "body_pain",
    "sneezing", "runny_nose", "itchy_eyes", "nausea", "diarrhea", "breathlessness"
]

# This is a classroom demonstration trained on SIMULATED examples, not clinical data.
data = pd.read_csv(DATA_PATH)
X = data[SYMPTOMS]
y = data["pattern_label"]
class_names = sorted(y.unique())

# Hold out a stratified test split to demonstrate evaluation on unseen rows.
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42, stratify=y
)
evaluation_model = RandomForestClassifier(
    n_estimators=120, random_state=42, class_weight="balanced"
)
evaluation_model.fit(X_train, y_train)
y_pred = evaluation_model.predict(X_test)

model_metrics = {
    "accuracy": accuracy_score(y_test, y_pred),
    "precision": precision_score(y_test, y_pred, average="macro", zero_division=0),
    "recall": recall_score(y_test, y_pred, average="macro", zero_division=0),
    "f1": f1_score(y_test, y_pred, average="macro", zero_division=0),
    "train_count": len(X_train),
    "test_count": len(X_test),
}

# Confusion matrix and per-class report for the dashboard.
cm = confusion_matrix(y_test, y_pred, labels=class_names)
confusion_rows = [
    {"label": class_names[i], "values": cm[i].tolist()}
    for i in range(len(class_names))
]
report = classification_report(
    y_test, y_pred, labels=class_names, output_dict=True, zero_division=0
)
class_report_rows = [
    {
        "label": name,
        "precision": report[name]["precision"],
        "recall": report[name]["recall"],
        "f1": report[name]["f1-score"],
        "support": int(report[name]["support"]),
    }
    for name in class_names
]

# Train the demo predictor on the complete simulated dataset after evaluation.
model = RandomForestClassifier(
    n_estimators=120, random_state=42, class_weight="balanced"
)
model.fit(X, y)


def get_prediction(selected):
    values = [1 if symptom in selected else 0 for symptom in SYMPTOMS]
    return model.predict([values])[0]


@app.route("/")
def home():
    return render_template(
        "index.html",
        symptoms=SYMPTOMS,
        metrics=model_metrics,
        confusion_rows=confusion_rows,
        class_names=class_names,
        class_report_rows=class_report_rows,
    )


@app.route("/predict", methods=["POST"])
def predict():
    payload = request.get_json(silent=True) or {}
    selected = payload.get("symptoms", [])
    if not isinstance(selected, list):
        return jsonify({"error": "Please send a list of selected symptoms."}), 400
    selected = [s for s in selected if s in SYMPTOMS]
    if not selected:
        return jsonify({"error": "Select at least one symptom first."}), 400

    prediction = get_prediction(selected)
    return jsonify({
        "prediction": prediction,
        "selected": selected,
        "notice": "Educational output from a model trained on simulated examples. It is not a diagnosis or a medically validated prediction."
    })


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
