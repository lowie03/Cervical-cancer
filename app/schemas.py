from pydantic import BaseModel, Field, ConfigDict

class PatientData(BaseModel):
    # validation_alias ensures FastAPI looks for the spaced name in Postman
    age: float = Field(..., alias="Age")
    number_of_sexual_partners: float = Field(..., alias="Number of sexual partners")
    first_sexual_intercourse: float = Field(..., alias="First sexual intercourse")
    num_of_pregnancies: float = Field(..., alias="Num of pregnancies")
    hormonal_contraceptives: float = Field(..., alias="Hormonal Contraceptives")
    hormonal_contraceptives_years: float = Field(..., alias="Hormonal Contraceptives (years)")
    stds: float = Field(..., alias="STDs")
    stds_condylomatosis: float = Field(..., alias="STDs:condylomatosis")
    dx_cancer: float = Field(..., alias="Dx:Cancer")
    dx: float = Field(..., alias="Dx")
    hinselmann: int = Field(..., alias="Hinselmann")
    schiller: int = Field(..., alias="Schiller")
    citology: int = Field(..., alias="Citology")

    # This config is crucial for Pydantic V2
    model_config = ConfigDict(populate_by_name=True)

class PredictionResponse(BaseModel):
    probability: float
    threshold_used: float
    prediction: int
    risk_assessment: str