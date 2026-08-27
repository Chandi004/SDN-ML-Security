import requests
import pandas as pd
import joblib


# ============================================================
# CONFIGURATION
# ============================================================

API_URL = "http://127.0.0.1:8000/predict"

DATA_PATH = "data/selected_17_features.csv"

FEATURES_PATH = "models/reduced/xgboost_17_features.pkl"


# ============================================================
# 1. LOAD FEATURE NAMES
# ============================================================

print("=" * 50)
print("17-FEATURE XGBOOST API TEST")
print("=" * 50)

print("\nLoading feature names...")

feature_names = joblib.load(FEATURES_PATH)

print("Number of model features:", len(feature_names))

print("Features:")

for i, feature in enumerate(feature_names, start=1):
    print(f"{i}. {feature}")


# ============================================================
# 2. LOAD DATASET
# ============================================================

print("\nLoading dataset...")

df = pd.read_csv(DATA_PATH)

print("Dataset shape:", df.shape)


# ============================================================
# 3. CHECK FEATURES
# ============================================================

missing_features = [
    feature for feature in feature_names
    if feature not in df.columns
]

if missing_features:
    print("\nERROR: Missing features:")
    print(missing_features)
    exit()


# ============================================================
# 4. SELECT A DDOS SAMPLE
# ============================================================

if "Attack_Type" not in df.columns:
    print("\nERROR: Attack_Type column not found in dataset.")
    exit()

# Select only DDOS samples
ddos_samples = df[df["Attack_Type"] == "DDOS"]

if ddos_samples.empty:
    print("\nERROR: No DDOS samples found in dataset.")
    exit()

# Select first DDOS sample
sample = ddos_samples.iloc[0]

print("\nDDOS sample selected successfully.")


# ============================================================
# 5. PREPARE 17 FEATURES
# ============================================================

features = []

for feature in feature_names:

    value = sample[feature]

    # Convert NumPy value to normal Python float
    features.append(float(value))


print("\nFeatures prepared:", len(features))


# ============================================================
# 6. DISPLAY FEATURE VALUES
# ============================================================

print("\nFeature values being sent:")

for i, (name, value) in enumerate(
    zip(feature_names, features),
    start=1
):
    print(f"{i}. {name}: {value}")


# ============================================================
# 7. GET ACTUAL LABEL
# ============================================================

actual_label = sample["Attack_Type"]

print("\nActual class in dataset:", actual_label)


# ============================================================
# 8. CHECK FEATURE COUNT
# ============================================================

if len(features) != 17:

    print("\nERROR: Incorrect number of features!")

    print("Expected: 17")
    print("Received:", len(features))

    exit()

print("\n17 features are ready to send.")


# ============================================================
# 9. CREATE API REQUEST
# ============================================================

payload = {
    "features": features
}


# ============================================================
# 10. SEND REQUEST TO FASTAPI
# ============================================================

print("\n" + "=" * 50)
print("SENDING REQUEST TO FASTAPI...")
print("=" * 50)

try:

    response = requests.post(
        API_URL,
        json=payload
    )

except requests.exceptions.ConnectionError:

    print("\nERROR: Could not connect to FastAPI.")

    print("\nMake sure FastAPI is running in another terminal:")

    print(
        "uvicorn src.api_xgboost_17:app --reload"
    )

    exit()


# ============================================================
# 11. DISPLAY API RESPONSE
# ============================================================

print("\n" + "=" * 50)
print("API RESPONSE")
print("=" * 50)

print("Status code:", response.status_code)

print("\nResponse:")

try:

    print(response.json())

except Exception:

    print(response.text)


# ============================================================
# 12. DISPLAY FINAL RESULT
# ============================================================

if response.status_code == 200:

    result = response.json()

    print("\n" + "=" * 50)
    print("PREDICTION RESULT")
    print("=" * 50)

    print("Actual class      :", actual_label)

    print(
        "Prediction        :",
        result.get("prediction")
    )

    print(
        "Attack type       :",
        result.get("attack_type")
    )

    print(
        "Attack probability:",
        result.get("attack_probability")
    )

    print(
        "Threat score      :",
        result.get("threat_score")
    )

    print("\n" + "=" * 50)
    print("17-FEATURE XGBOOST API TEST COMPLETED")
    print("=" * 50)


else:

    print("\nAPI returned an error.")

    print("Response:")

    print(response.text)