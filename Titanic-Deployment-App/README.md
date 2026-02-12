Titanic Deployment App

A minimal Flask app for demonstrating Titanic survival predictions.

Setup

1. Create and activate a Python virtual environment (Windows PowerShell example):

```
python -m venv .venv
.venv\Scripts\Activate.ps1
```

2. Install dependencies:

```
pip install -r requirements.txt
```

Run

```
python app.py
```

Open http://127.0.0.1:5000 in your browser. The app supports a simple web form and a JSON POST to `/predict`.

Optional: place a trained scikit-learn model saved with joblib as `model.joblib` in this folder to enable real predictions. The app will fall back to a simple rule-based predictor if no model is found.
