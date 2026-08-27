from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import pandas as pd
import joblib


# ==========================================
# LOAD MULTICLASS MODEL
# ==========================================

print("Loading multiclass XGBoost model...")

model = joblib.load(
    "models/xgboost_multiclass_model.pkl"
)

feature_names = joblib.load(
    "models/multiclass_feature_names.pkl"
)

label_mapping = joblib.load(
    "models/label_mapping.pkl"
)

# Reverse mapping:
# 0 -> NORMAL
# 1 -> DDOS
# etc.

reverse_mapping = {
    value: key
    for key, value in label_mapping.items()
}

print("Multiclass model loaded successfully.")
print("Number of features:", len(feature_names))
print("Label mapping:", label_mapping)


# ==========================================
# FASTAPI APP
# ==========================================

app = FastAPI(
    title="SDN ML Security API",
    description="Multiclass XGBoost Network Attack Detection API",
    version="2.0"
)


# ==========================================
# REQUEST FORMAT
# ==========================================

class PredictionRequest(BaseModel):

    features: list[float]


# ==========================================
# HOME
# ==========================================

@app.get("/")
def home():

    return {
        "status": "running",
        "model": "XGBoost Multiclass",
        "features_required": len(feature_names),
        "classes": list(label_mapping.keys())
    }


# ==========================================
# HEALTH CHECK
# ==========================================

@app.get("/health")
def health():

    return {
        "status": "OK",
        "model": "XGBoost Multiclass",
        "features_required": len(feature_names)
    }


# ==========================================
# PREDICTION
# ==========================================

@app.post("/predict")
def predict(request: PredictionRequest):

    # --------------------------------------
    # CHECK NUMBER OF FEATURES
    # --------------------------------------

    if len(request.features) != len(feature_names):

        raise HTTPException(
            status_code=400,
            detail=f"Expected {len(feature_names)} features, "
                   f"but received {len(request.features)}"
        )


    # --------------------------------------
    # CREATE DATAFRAME
    # --------------------------------------

    input_data = pd.DataFrame(
        [request.features],
        columns=feature_names
    )


    # --------------------------------------
    # PREDICTION
    # --------------------------------------

    prediction_encoded = model.predict(
        input_data
    )[0]

    prediction_encoded = int(prediction_encoded)


    # --------------------------------------
    # CONVERT NUMBER TO LABEL
    # --------------------------------------

    attack_type = reverse_mapping[
        prediction_encoded
    ]


    # --------------------------------------
    # PROBABILITIES
    # --------------------------------------

    probabilities = model.predict_proba(
        input_data
    )[0]


    # Probability of predicted class

    predicted_probability = float(
        probabilities[prediction_encoded]
    )


    # --------------------------------------
    # NORMAL / ATTACK
    # --------------------------------------

    if attack_type == "NORMAL":

        prediction = "NORMAL"
        attack_type_response = None

    else:

        prediction = "ATTACK"
        attack_type_response = attack_type


    # --------------------------------------
    # THREAT SCORE
    # --------------------------------------

    if prediction == "NORMAL":

        threat_score = 0.0

    else:

        threat_score = round(
            predicted_probability * 100,
            2
        )


    # --------------------------------------
    # RETURN RESPONSE
    # --------------------------------------

    return {

        "prediction": prediction,

        "attack_type": attack_type_response,

        "attack_probability": round(
            predicted_probability,
            4
        ),

        "threat_score": threat_score
    }