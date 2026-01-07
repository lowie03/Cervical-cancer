import joblib
import os
import pandas as pd
from fastapi import FastAPI, HTTPException, Response, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel
import warnings

# Suppress warnings about sklearn version mismatch
warnings.filterwarnings("ignore", category=UserWarning, module="sklearn")

# 1. Initialize FastAPI
app = FastAPI(title="Cervical Cancer Risk API")

# Debugging: Print validation errors to console
@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request: Request, exc: RequestValidationError):
    print(f"\nValidation Error: {exc.errors()}\n")
    return JSONResponse(status_code=422, content={"detail": exc.errors()})

# 2. Load the artifacts saved in your notebook
# Ensure these files are in the same directory as this script
script_dir = os.path.dirname(os.path.abspath(__file__))

# Check if artifacts are in a 'models' subdirectory
if os.path.exists(os.path.join(script_dir, 'models', 'cervical_cancer_rf_model.pkl')):
    script_dir = os.path.join(script_dir, 'models')

try:
    model = joblib.load(os.path.join(script_dir, 'cervical_cancer_rf_model.pkl'))
    scaler = joblib.load(os.path.join(script_dir, 'feature_scaler.pkl'))
    selected_features = joblib.load(os.path.join(script_dir, 'selected_features.pkl'))
except FileNotFoundError as e:
    print(f"\nCRITICAL ERROR: Model file not found.")
    print(f"Looking in: {script_dir}")
    print(f"Files actually present: {os.listdir(script_dir)}")
    print("Please rename your .pkl files to match the code or update the code to match the filenames.\n")
    raise e

optimal_threshold = 0.030  # As determined in your notebook for high recall

# 3. Define the Input Data Schema (Pydantic)
class PatientData(BaseModel):
    Age: float
    Number_of_sexual_partners: float
    First_sexual_intercourse: float
    Num_of_pregnancies: float
    Hormonal_Contraceptives: float
    Hormonal_Contraceptives_years: float
    STDs: float
    STDs_condylomatosis: float
    Dx_Cancer: float
    Dx: float
    Hinselmann: int
    Schiller: int
    Citology: int

@app.get("/")
def home():
    return {"message": "Cervical Cancer Prediction API is running"}

@app.get("/favicon.ico", include_in_schema=False)
async def favicon():
    return Response(status_code=204)

@app.post("/predict")
def predict(data: PatientData):
    try:
        # Convert input data to Dictionary then DataFrame
        input_dict = data.dict()
        
        # Rename keys to match the names used during model training if necessary
        # (Replacing underscores with spaces to match your notebook's CSV column names)
        mapping = {
            "Number_of_sexual_partners": "Number of sexual partners",
            "First_sexual_intercourse": "First sexual intercourse",
            "Num_of_pregnancies": "Num of pregnancies",
            "Hormonal_Contraceptives_years": "Hormonal Contraceptives (years)",
            "Hormonal_Contraceptives": "Hormonal Contraceptives",
            "STDs_condylomatosis": "STDs:condylomatosis",
            "Dx_Cancer": "Dx:Cancer"
        }
        processed_dict = {mapping.get(k, k): v for k, v in input_dict.items()}
        
        input_df = pd.DataFrame([processed_dict])

        # 4. Preprocessing: Scaling
        # Handle case where Scaler expects ALL features (e.g. 35) but Model expects SUBSET (e.g. 13)
        if hasattr(scaler, "feature_names_in_"):
            # Get features the scaler expects
            scaler_features = scaler.feature_names_in_
            
            # Expand input to include all scaler features, filling missing with 0
            # (Assumes missing binary/count fields like 'Dx:CIN' are 0)
            input_df_expanded = input_df.reindex(columns=scaler_features, fill_value=0)
            
            # Scale all features
            input_scaled_all = scaler.transform(input_df_expanded)
            
            # Convert back to DataFrame to select only the features the model needs
            input_scaled_df = pd.DataFrame(input_scaled_all, columns=scaler_features)
            input_model = input_scaled_df[selected_features].values
        else:
            # Fallback: Assume scaler and model expect the same features
            input_df = input_df[selected_features]
            input_model = scaler.transform(input_df)

        # 5. Prediction with Custom Threshold
        prob = model.predict_proba(input_model)[:, 1][0]
        
        # Risk Logic based on your notebook's output categories
        if prob >= 0.5:
            risk_level = "High Risk – Urgent Referral"
        elif prob >= optimal_threshold:
            risk_level = "Medium Risk – Additional Screening"
        else:
            risk_level = "Low Risk – Routine Follow-up"

        return {
            "probability": round(float(prob), 4),
            "threshold_used": optimal_threshold,
            "prediction": int(prob >= optimal_threshold),
            "risk_assessment": risk_level
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)