import pandas as pd
import joblib

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

print("Loading processed dataset...")

df = pd.read_csv("data/processed_data.csv")

model = joblib.load("models/xgboost_model.pkl")

feature_names = joblib.load("models/feature_names.pkl")

print("Model loaded.")


# ==========================================
# TEST EACH ORIGINAL DATASET
# ==========================================

sources = df["Dataset_Source"].unique()

for source in sources:

    print("\n==========================================")
    print(f"TESTING: {source}")
    print("==========================================")

    source_df = df[
        df["Dataset_Source"] == source
    ]

    X = source_df[feature_names]

    y = source_df["Target"]

    predictions = model.predict(X)

    accuracy = accuracy_score(
        y,
        predictions
    )

    precision = precision_score(
        y,
        predictions,
        zero_division=0
    )

    recall = recall_score(
        y,
        predictions,
        zero_division=0
    )

    f1 = f1_score(
        y,
        predictions,
        zero_division=0
    )

    cm = confusion_matrix(
        y,
        predictions
    )

    print("Samples   :", len(source_df))
    print(f"Accuracy  : {accuracy:.4f}")
    print(f"Precision : {precision:.4f}")
    print(f"Recall    : {recall:.4f}")
    print(f"F1 Score  : {f1:.4f}")

    print("\nConfusion Matrix:")
    print(cm)


print("\n==========================================")
print("SOURCE VALIDATION COMPLETED")
print("==========================================")