import pandas as pd
import requests
import joblib


# ==========================================
# LOAD DATA
# ==========================================

df = pd.read_csv(
    "data/processed_multiclass.csv"
)

feature_names = joblib.load(
    "models/multiclass_feature_names.pkl"
)


# ==========================================
# CLASSES TO TEST
# ==========================================

classes = [
    "NORMAL",
    "DDOS",
    "DOS",
    "PROBE",
    "BFA",
    "WEB-ATTACK",
    "BOTNET",
    "U2R"
]


url = "http://127.0.0.1:8000/predict"


# ==========================================
# TEST EACH CLASS
# ==========================================

for class_name in classes:

    print("\n==========================================")
    print("TESTING:", class_name)
    print("==========================================")

    class_rows = df[
        df["Attack_Type"] == class_name
    ]

    if len(class_rows) == 0:

        print("No samples found.")
        continue


    # Take first sample
    sample = class_rows.iloc[0]


    # Prepare features
    features = sample[
        feature_names
    ].tolist()

    features = [
        float(value)
        for value in features
    ]


    # Send request
    response = requests.post(
        url,
        json={
            "features": features
        }
    )


    print("Status:", response.status_code)

    print("Actual class:", class_name)

    print("API response:")

    print(response.json())