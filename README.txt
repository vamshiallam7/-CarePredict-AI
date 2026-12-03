CarePredict AI – AIML classroom demonstration

Run locally on Windows:
1. Open Command Prompt in this folder.
2. Install dependencies: python -m pip install -r requirements.txt
3. Start the app: python app.py
4. Open http://127.0.0.1:5000 in Chrome.

The home page now includes a model performance dashboard (accuracy, macro precision,
macro recall, macro F1-score, confusion matrix, and per-class evaluation) and the
interactive symptom-pattern demo.

Evaluation uses a stratified 75/25 train/test split with random_state=42. After the
evaluation is calculated, a separate Random Forest model is trained on the full
simulated dataset for the interactive demonstration.

IMPORTANT: The CSV data is simulated solely for demonstrating a machine-learning
workflow. Metrics are not evidence of clinical performance. Outputs are not medical
diagnoses, screening, triage, or treatment advice. Do not use this project for real
health decisions. Real-world medical use would require appropriate licensed clinical
data, expert review, rigorous external validation, and regulatory/privacy assessment.

For public deployment, use a Python-capable host (for example, Render). A static
Netlify Drop upload cannot run this Flask/Python backend.
