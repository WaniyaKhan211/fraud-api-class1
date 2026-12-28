# Fraud Scoring API (Class 1)

Scores a card transaction and returns a fraud probability and a label.

## Run it

    python -m venv venv
    # Windows PowerShell:  .\venv\Scripts\Activate.ps1
    # macOS / Linux:       source venv/bin/activate
    pip install -r requirements.txt

Put `creditcard.csv` (Kaggle: mlg-ulb/creditcardfraud) in `data/`, then:

    python -m src.train
    uvicorn app.main:app --reload

Open http://127.0.0.1:8000/docs. With the server running: `python tests/test_api.py`

## Endpoints

- `GET /health` — server status, model name, training timestamp, and threshold
- `POST /predict` — score a single transaction
- `POST /predict_batch` — score a list of 1–100 transactions (rejects empty lists and lists over 100)

## Settings

Edit `config.json`. The threshold can also be set with the `FRAUD_THRESHOLD`
environment variable. Restart the server after changing it.

## The saved model

`.gitignore` excludes model files. For the class deliverable, add this one small
file on purpose:  `git add -f models/fraud_pipeline.joblib models/metrics.json`
Never load a model file from a source you do not trust.
