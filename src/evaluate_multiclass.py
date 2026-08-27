import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

print("Loading multiclass dataset...")

df = pd.read_csv("data/processed_multiclass.csv")

print("Dataset shape:", df.shape)


# ==========================================
# 1. LOAD MODEL
# ==========================================

print("\nLoading multiclass model...")

model = joblib.load(
    "models/xgboost_multiclass_model.pkl"
)

feature_names = joblib.load(
    "models/multiclass_feature_names.pkl"
)

label_mapping = joblib.load(
    "models/label_mapping.pkl"
)

print("Model loaded successfully.")
print("Number of features:", len(feature_names))
print("Label mapping:", label_mapping)


# ==========================================
# 2. FEATURES AND TARGET
# ==========================================

X = df[feature_names]

y = df["Attack_Type"]


# ==========================================
# 3. SAME TRAIN/TEST SPLIT
# ==========================================

print("\nCreating test split...")

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)


# ==========================================
# 4. PREDICTIONS
# ==========================================

print("\nMaking predictions...")

y_pred_encoded = model.predict(X_test)

y_pred_encoded = y_pred_encoded.astype(int).ravel()


# Convert encoded predictions to labels

reverse_mapping = {
    value: key
    for key, value in label_mapping.items()
}

y_pred = pd.Series(
    y_pred_encoded,
    index=y_test.index
).map(reverse_mapping)


# ==========================================
# 5. ACCURACY
# ==========================================

accuracy = accuracy_score(
    y_test,
    y_pred
)

print("\n==========================================")
print("MULTICLASS VALIDATION")
print("==========================================")

print(f"Accuracy: {accuracy:.4f}")


# ==========================================
# 6. CLASSIFICATION REPORT
# ==========================================

print("\n==========================================")
print("CLASSIFICATION REPORT")
print("==========================================")

print(
    classification_report(
        y_test,
        y_pred,
        zero_division=0
    )
)


# ==========================================
# 7. CONFUSION MATRIX
# ==========================================

print("\n==========================================")
print("CONFUSION MATRIX")
print("==========================================")

labels = list(label_mapping.keys())

cm = confusion_matrix(
    y_test,
    y_pred,
    labels=labels
)

print("Labels:")
print(labels)

print("\nMatrix:")
print(cm)


# ==========================================
# 8. SAVE RESULTS
# ==========================================

results = pd.DataFrame(
    cm,
    index=labels,
    columns=labels
)

results.to_csv(
    "models/multiclass_confusion_matrix.csv"
)

print("\nConfusion matrix saved to:")
print("models/multiclass_confusion_matrix.csv")


print("\n==========================================")
print("MULTICLASS VALIDATION COMPLETED")
print("==========================================")