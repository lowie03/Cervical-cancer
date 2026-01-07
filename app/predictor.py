import joblib
import pandas as pd
import pathlib
import os

class Predictor:
    def __init__(self):
        # Dynamically find the models directory
        self.model_path = pathlib.Path(__file__).parent.parent / "models"
        self.model = None
        self.scaler = None
        self.features = None
        self.threshold = 0.030 # Default from notebook
        self.load_artifacts()

    def load_artifacts(self):
        try:
            self.model = joblib.load(self.model_path / "cervical_cancer_rf_model.pkl")
            self.scaler = joblib.load(self.model_path / "feature_scaler.pkl")
            self.features = joblib.load(self.model_path / "selected_features.pkl")
            # Try to load saved threshold if it exists, otherwise use 0.030
            if os.path.exists(self.model_path / "decision_threshold.pkl"):
                self.threshold = joblib.load(self.model_path / "decision_threshold.pkl")
        except Exception as e:
            print(f"Error loading model artifacts: {e}")

    def predict(self, data_input):
        # Convert Pydantic model to dict. Try aliases first (what Postman sends),
        # then fall back to field names. This makes the API robust to either format.
        data_dict_alias = data_input.model_dump(by_alias=True)

        # Try selecting features from alias-keyed DataFrame
        df_alias = pd.DataFrame([data_dict_alias])
        try:
            df = df_alias[self.features]
        except KeyError:
            # Fallback: try using field (attribute) names
            data_dict_name = data_input.model_dump()
            df_name = pd.DataFrame([data_dict_name])
            try:
                df = df_name[self.features]
            except KeyError:
                # Final attempt: merge both dicts and check what's missing
                merged = {**data_dict_name, **data_dict_alias}
                df_merged = pd.DataFrame([merged])
                missing = [f for f in self.features if f not in df_merged.columns]
                if missing:
                    raise ValueError(
                        f"Missing features in input. Expected features: {self.features}. "
                        f"Provided columns: {list(df_merged.columns)}. Missing: {missing}"
                    )
                df = df_merged[self.features]

        # Preprocessing: Scale the data
        scaled_data = self.scaler.transform(df)

        # Inference
        proba = self.model.predict_proba(scaled_data)[:, 1][0]
        
        # Risk logic from notebook evaluation
        if proba >= 0.5:
            risk = "High Risk – Urgent Referral"
        elif proba >= self.threshold:
            risk = "Medium Risk – Additional Screening"
        else:
            risk = "Low Risk – Routine Follow-up"

        return {
            "probability": round(float(proba), 4),
            "threshold_used": self.threshold,
            "prediction": int(proba >= self.threshold),
            "risk_assessment": risk
        }

# Singleton instance
model_predictor = Predictor()