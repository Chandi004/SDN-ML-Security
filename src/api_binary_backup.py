from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import pandas as pd
import joblib


# ==========================================
# LOAD MODEL
# ==========================================

print("Loading XGBoost model...")

model = joblib.load(
    "models/xgboost_model.pkl"
)

feature_names = joblib.load(
    "models/feature_names.pkl"
)

print("Model loaded successfully.")
print("Number of features:", len(feature_names))


# ==========================================
# FASTAPI APP
# ==========================================

app = FastAPI(
    title="SDN ML Security API",
    description="XGBoost-based Network Attack Detection API",
    version="1.0"
)


# ==========================================
# REQUEST FORMAT
# ==========================================

class PredictionRequest(BaseModel):
    features: list[float]


# ==========================================
# HOME / HEALTH CHECK
# ==========================================

@app.get("/")
def home():

    return {
        "status": "running",
        "model": "XGBoost",
        "features_required": len(feature_names)
    }


# ==========================================
# PREDICTION
# ==========================================

@app.post("/predict")
def predict(request: PredictionRequest):

    # Check number of features
    if len(request.features) != len(feature_names):

        raise HTTPException(
            status_code=400,
            detail=f"Expected {len(feature_names)} features, "
                   f"but received {len(request.features)}"
        )

    # Create DataFrame
    input_data = pd.DataFrame(
        [request.features],
        columns=feature_names
    )

    # Make prediction
    prediction = model.predict(input_data)[0]

    # Probability
    probability = model.predict_proba(input_data)[0][1]

    # Convert prediction
    if prediction == 1:
        result = "ATTACK"
    else:
        result = "NORMAL"

    # Threat score
    threat_score = round(
        float(probability) * 100,
        2
    )

    return {
        "prediction": result,
        "attack_probability": round(
            float(probability),
            4
        ),
        "threat_score": threat_score
    }

@app.get("/health")
def health():
    return {
        "status": "OK",
        "model": "XGBoost"
    }