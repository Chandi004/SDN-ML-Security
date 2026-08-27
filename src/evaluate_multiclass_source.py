import pandas as pd
import joblib

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)

print("Loading multiclass dataset...")

df = pd.read_csv("data/processed_multiclass.csv")

model = joblib.load(
    "models/xgboost_multiclass_model.pkl"
)

feature_names = joblib.load(
    "models/multiclass_feature_names.pkl"
)

label_mapping = joblib.load(
    "models/label_mapping.pkl"
)

print("Model loaded.")
print("Number of features:", len(feature_names))

# Reverse mapping
reverse_mapping = {
    value: key
    for key, value in label_mapping.items()
}

# Dataset sources
sources = df["Dataset_Source"].unique()

for source in sources:

    print("\n==========================================")
    print("TESTING SOURCE:", source)
    print("==========================================")

    source_df = df[
        df["Dataset_Source"] == source
    ]

    X = source_df[feature_names]
    y = source_df["Attack_Type"].map(label_mapping)

    predictions = model.predict(X)

    print("Samples:", len(source_df))

    accuracy = accuracy_score(
        y,
        predictions
    )

    precision = precision_score(
        y,
        predictions,
        average="weighted",
        zero_division=0
    )

    recall = recall_score(
        y,
        predictions,
        average="weighted",
        zero_division=0
    )

    f1 = f1_score(
        y,
        predictions,
        average="weighted",
        zero_division=0
    )

    print(f"Accuracy  : {accuracy:.4f}")
    print(f"Precision : {precision:.4f}")
    print(f"Recall    : {recall:.4f}")
    print(f"F1 Score  : {f1:.4f}")

    print("\nClassification Report:")

    print(
        classification_report(
            y,
            predictions,
            labels=list(label_mapping.values()),
            target_names=list(label_mapping.keys()),
            zero_division=0
        )
    )

    print("Confusion Matrix:")

    cm = confusion_matrix(
        y,
        predictions,
        labels=list(label_mapping.values())
    )

    print(cm)


print("\n==========================================")
print("SOURCE MULTICLASS VALIDATION COMPLETED")
print("==========================================")