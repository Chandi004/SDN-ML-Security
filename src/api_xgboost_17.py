from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import joblib
import numpy as np

app = FastAPI(
    title="SDN XGBoost 17-Feature Attack Detection API",
    description="Network attack detection using XGBoost",
    version="1.0"
)

# ============================================================
# LOAD MODEL
# ============================================================

MODEL_PATH = "models/reduced/xgboost_17_model.pkl"
FEATURES_PATH = "models/reduced/xgboost_17_features.pkl"
LABEL_MAPPING_PATH = "models/reduced/xgboost_17_label_mapping.pkl"

model = joblib.load(MODEL_PATH)
feature_names = joblib.load(FEATURES_PATH)
label_mapping = joblib.load(LABEL_MAPPING_PATH)

print("Model loaded successfully")
print("Number of features:", len(feature_names))


# ============================================================
# REQUEST FORMAT
# ============================================================

class PredictionRequest(BaseModel):
    features: list[float]


# ============================================================
# ROOT
# ============================================================

@app.get("/")
def root():
    return {
        "status": "running",
        "model": "XGBoost",
        "number_of_features": len(feature_names),
        "features": feature_names
    }


# ============================================================
# HEALTH CHECK
# ============================================================

@app.get("/health")
def health():
    return {
        "status": "OK"
    }


# ============================================================
# PREDICTION
# ============================================================

@app.post("/predict")
def predict(request: PredictionRequest):

    # Check number of features
    if len(request.features) != len(feature_names):
        raise HTTPException(
            status_code=400,
            detail=f"Expected {len(feature_names)} features, "
                   f"but received {len(request.features)}"
        )

    # Convert to numpy array
    input_data = np.array(request.features, dtype=float).reshape(1, -1)

    # Prediction
    prediction = model.predict(input_data)[0]

    # Probability
    probabilities = model.predict_proba(input_data)[0]

    # Attack probability
    attack_probability = float(probabilities[1])

    # Threat score
    threat_score = attack_probability * 100

    # Convert prediction to label
    if prediction == 1:
        result = "ATTACK"
    else:
        result = "NORMAL"

    return {
        "prediction": result,
        "attack_probability": round(attack_probability, 4),
        "threat_score": round(threat_score, 2)
    }