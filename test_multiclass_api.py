import pandas as pd
import requests
import joblib


# ==========================================
# LOAD DATA
# ==========================================

print("Loading multiclass dataset...")

df = pd.read_csv(
    "data/processed_multiclass.csv"
)

print("Dataset shape:", df.shape)


# ==========================================
# LOAD FEATURE NAMES
# ==========================================

feature_names = joblib.load(
    "models/multiclass_feature_names.pkl"
)

print("Number of model features:", len(feature_names))


# ==========================================
# SELECT ONE SAMPLE
# ==========================================

sample = df.iloc[0]

features = sample[feature_names].tolist()

# Convert NumPy values to normal Python floats
features = [
    float(value)
    for value in features
]


print("Features prepared:", len(features))


# ==========================================
# SEND REQUEST
# ==========================================

url = "http://127.0.0.1:8000/predict"

print("\nSending request to FastAPI...")

response = requests.post(
    url,
    json={
        "features": features
    }
)


# ==========================================
# RESPONSE
# ==========================================

print("\n==========================================")
print("API RESPONSE")
print("==========================================")

print("Status code:", response.status_code)

print("Response:")

print(response.json())