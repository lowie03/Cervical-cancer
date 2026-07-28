# Cervical Cancer Risk Triage API

A screening decision-support API that estimates cervical cancer risk from routinely collected clinical and demographic data, and sorts patients into three referral tiers. Built for low-resource settings where advanced diagnostics (colposcopy, pathology) are scarce and the priority is deciding *who needs them most urgently*.

The core design decision: the model does not use the default 0.5 classification cutoff. The decision threshold is tuned on validation data to prioritize sensitivity — in cancer screening, a false negative (a missed case) costs far more than a false positive (an extra screening). The deployed threshold is **0.03**: any patient above it is flagged for at least additional screening.

## Triage strategy

Predicted probability from a Random Forest classifier is mapped to three tiers:

| Risk tier | Probability | Recommended action |
| :--- | :--- | :--- |
| High Risk | ≥ 0.50 | Urgent referral |
| Medium Risk | ≥ 0.03 (tuned threshold) | Additional screening |
| Low Risk | < 0.03 | Routine follow-up |

The threshold is loaded from `models/decision_threshold.pkl` at startup, so it can be re-tuned and redeployed without touching code.

## API

FastAPI app exposing two endpoints:

- `GET /` — health check; reports whether model artifacts loaded.
- `POST /predict` — takes a JSON payload of 13 clinical features, returns risk assessment.

### Example request

```json
{
  "Age": 45,
  "Number of sexual partners": 3,
  "First sexual intercourse": 16,
  "Num of pregnancies": 4,
  "Hormonal Contraceptives": 1,
  "Hormonal Contraceptives (years)": 5,
  "STDs": 1,
  "STDs:condylomatosis": 0,
  "Dx:Cancer": 0,
  "Dx": 0,
  "Hinselmann": 1,
  "Schiller": 1,
  "Citology": 1
}
```

Both spaced names (as above) and snake_case field names are accepted — the Pydantic schema resolves either.

### Example response

```json
{
  "probability": 0.2841,
  "threshold_used": 0.03,
  "prediction": 1,
  "risk_assessment": "Medium Risk – Additional Screening"
}
```

## Model development

- **Dataset**: [UCI Cervical Cancer (Risk Factors)](https://archive.ics.uci.edu/ml/datasets/Cervical+cancer+%28Risk+Factors%29) — 858 patient records, biopsy-confirmed target.
- **Model**: Random Forest classifier, chosen for robustness to noise on small tabular clinical data.
- **Features**: reduced to a 13-feature subset combining demographic history, contraceptive and STD history, prior diagnoses, and the three standard screening test results (Hinselmann, Schiller, cytology) — keeping inputs realistic to collect in a low-resource clinic.
- **Threshold tuning**: the decision threshold was selected on a validation split to maximize recall for the positive (cancer) class.

<!-- TODO: add validation metrics (sensitivity / recall, AUC) from the training notebook -->

Artifacts shipped in `models/`: the trained model, feature scaler, selected feature list, and tuned decision threshold.

## Project structure

```
├── app/
│   ├── main.py        # FastAPI app: health check, /predict
│   ├── predictor.py   # artifact loading, preprocessing, triage logic
│   └── schemas.py     # Pydantic input/output schemas
├── models/            # trained model, scaler, features, threshold
├── app.py             # single-file variant of the API
└── requirements.txt
```

## Running locally

Requires Python 3.9+.

```bash
pip install -r requirements.txt
uvicorn app.main:app --reload --port 8000
```

Interactive docs at `http://localhost:8000/docs` (FastAPI auto-generates them). For production the app runs under Gunicorn (e.g. on Render).

## Limitations & intended use

- **This is a triage aid, not a diagnostic tool.** Output is a screening prioritization signal intended to support — never replace — clinical judgment and standard diagnostic pathways.
- Trained on a single-site dataset (858 records) with significant class imbalance; performance on other populations is not established.
- Several input features are self-reported and sensitive; deployments must handle patient data under applicable health-privacy regulations.
- Not approved for clinical use.
