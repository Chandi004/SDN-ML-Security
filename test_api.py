import pandas as pd
import joblib
import requests


# ==========================================
# 1. LOAD PROCESSED DATA
# ==========================================

print("Loading processed dataset...")

df = pd.read_csv("data/processed_data.csv")

print("Dataset shape:", df.shape)


# ==========================================
# 2. LOAD MODEL FEATURE NAMES
# ==========================================

feature_names = joblib.load("models/feature_names.pkl")

print("Model features:", len(feature_names))


# ==========================================
# 3. SELECT NORMAL SAMPLE
# Target 0 = NORMAL
# Target 1 = ATTACK
# ==========================================

attack_row = df[df["Target"] == 1].iloc[0]

features = attack_row[feature_names].tolist()

features = [
    value.item() if hasattr(value, "item") else value
    for value in features
]

response = requests.post(
    "http://127.0.0.1:8000/predict",
    json={
        "features": features
    }
)

print("\n==========================================")
print("ATTACK SAMPLE API RESPONSE")
print("==========================================")

print("Status code:", response.status_code)
print("Response:", response.json())