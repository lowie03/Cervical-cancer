from fastapi import FastAPI, HTTPException
from .schemas import PatientData, PredictionResponse
from .predictor import model_predictor

app = FastAPI(
    title="Cervical Cancer Screening API",
    description="High-sensitivity triage API based on Random Forest model."
)

@app.get("/")
async def health_check():
    return {"status": "online", "model_loaded": model_predictor.model is not None}

@app.post("/predict", response_model=PredictionResponse)
async def get_prediction(payload: PatientData):
    if model_predictor.model is None:
        raise HTTPException(status_code=500, detail="Model artifacts not loaded.")
    
    try:
        result = model_predictor.predict(payload)
        return result
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))