import pandas as pd
import numpy as np
import joblib

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)


# ============================================================
# CONFIGURATION
# ============================================================

DATA_PATH = "data/selected_17_features.csv"

MODEL_PATH = "models/reduced/xgboost_17_model.pkl"

FEATURES_PATH = "models/reduced/xgboost_17_features.pkl"


# ============================================================
# 1. LOAD DATASET
# ============================================================

print("=" * 60)
print("17-FEATURE XGBOOST OVERFITTING CHECK")
print("=" * 60)

print("\nLoading dataset...")

df = pd.read_csv(DATA_PATH)

print("Dataset shape:", df.shape)


# ============================================================
# 2. LOAD MODEL
# ============================================================

print("\nLoading trained XGBoost model...")

model = joblib.load(MODEL_PATH)

print("Model loaded successfully.")


# ============================================================
# 3. LOAD FEATURE NAMES
# ============================================================

feature_names = joblib.load(FEATURES_PATH)

print("\nNumber of model features:", len(feature_names))

print("\nFeatures:")

for i, feature in enumerate(feature_names, start=1):
    print(f"{i}. {feature}")


# ============================================================
# 4. PREPARE X AND y
# ============================================================

print("Preparing data...")

X = df[feature_names]
y = df["Attack_Type"]

# Convert string labels to the numeric labels used by XGBoost
label_mapping = {
    "NORMAL": 0,
    "DDOS": 1,
    "DOS": 2,
    "PROBE": 3,
    "BFA": 4,
    "WEB-ATTACK": 5,
    "BOTNET": 6,
    "U2R": 7
}

y = y.map(label_mapping)

print("X shape:", X.shape)
print("y shape:", y.shape)

# ============================================================
# 5. CREATE SAME 80/20 SPLIT
# ============================================================

print("\n" + "=" * 60)
print("CREATING TRAIN / TEST SPLIT")
print("=" * 60)

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nTraining samples:", len(X_train))
print("Testing samples :", len(X_test))


# ============================================================
# 6. TRAINING PERFORMANCE
# ============================================================

print("\n" + "=" * 60)
print("TRAINING PERFORMANCE")
print("=" * 60)

train_predictions = model.predict(X_train)

train_accuracy = accuracy_score(
    y_train,
    train_predictions
)

print("\nTraining Accuracy:", f"{train_accuracy:.4f}")
print("Training Accuracy:", f"{train_accuracy * 100:.2f}%")


# ============================================================
# 7. TESTING PERFORMANCE
# ============================================================

print("\n" + "=" * 60)
print("TESTING PERFORMANCE")
print("=" * 60)

test_predictions = model.predict(X_test)

test_accuracy = accuracy_score(
    y_test,
    test_predictions
)

print("\nTesting Accuracy:", f"{test_accuracy:.4f}")
print("Testing Accuracy:", f"{test_accuracy * 100:.2f}%")


# ============================================================
# 8. TRAINING VS TESTING GAP
# ============================================================

gap = train_accuracy - test_accuracy

print("\n" + "=" * 60)
print("TRAINING vs TESTING GAP")
print("=" * 60)

print("\nTraining Accuracy:", f"{train_accuracy * 100:.2f}%")
print("Testing Accuracy :", f"{test_accuracy * 100:.2f}%")
print("Accuracy Gap     :", f"{gap * 100:.2f}%")


if gap < 0.01:

    print("\nRESULT:")
    print("Training and testing performance are very close.")
    print("No strong evidence of overfitting from this split.")

elif gap < 0.03:

    print("\nRESULT:")
    print("There is a small training/testing gap.")
    print("Some overfitting may be present, but it is not necessarily severe.")

else:

    print("\nRESULT:")
    print("Large training/testing gap detected.")
    print("This may indicate overfitting.")


# ============================================================
# 9. TEST CLASSIFICATION REPORT
# ============================================================

print("\n" + "=" * 60)
print("TEST CLASSIFICATION REPORT")
print("=" * 60)

print(
    classification_report(
        y_test,
        test_predictions,
        zero_division=0
    )
)


# ============================================================
# 10. CONFUSION MATRIX
# ============================================================

print("\n" + "=" * 60)
print("CONFUSION MATRIX")
print("=" * 60)

labels = sorted(y.unique())

cm = confusion_matrix(
    y_test,
    test_predictions,
    labels=labels
)

print("\nLabels:")
print(labels)

print("\nMatrix:")
print(cm)


# ============================================================
# 11. 5-FOLD STRATIFIED CROSS VALIDATION
# ============================================================

print("\n" + "=" * 60)
print("5-FOLD STRATIFIED CROSS VALIDATION")
print("=" * 60)

print("\nRunning 5-fold cross-validation...")
print("This may take some time...")

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

cv_scores = cross_val_score(
    model,
    X,
    y,
    cv=cv,
    scoring="accuracy",
    n_jobs=-1
)

print("\nFold Results:")

for i, score in enumerate(cv_scores, start=1):

    print(
        f"Fold {i}: "
        f"{score:.4f} "
        f"({score * 100:.2f}%)"
    )


cv_mean = cv_scores.mean()
cv_std = cv_scores.std()


print("\nCross-validation mean:")
print(f"{cv_mean:.4f} ({cv_mean * 100:.2f}%)")

print("\nCross-validation standard deviation:")
print(f"{cv_std:.4f}")


# ============================================================
# 12. FINAL INTERPRETATION
# ============================================================

print("\n" + "=" * 60)
print("FINAL OVERFITTING ASSESSMENT")
print("=" * 60)

print(
    f"\nTraining Accuracy : {train_accuracy * 100:.2f}%"
)

print(
    f"Testing Accuracy  : {test_accuracy * 100:.2f}%"
)

print(
    f"Accuracy Gap      : {gap * 100:.2f}%"
)

print(
    f"CV Mean Accuracy  : {cv_mean * 100:.2f}%"
)

print(
    f"CV Std            : {cv_std * 100:.2f}%"
)


if gap < 0.01 and cv_std < 0.01:

    print("\nOVERALL RESULT:")
    print("No strong evidence of overfitting based on these tests.")

elif gap < 0.03:

    print("\nOVERALL RESULT:")
    print("There is a mild train/test difference.")
    print("Further testing is recommended.")

else:

    print("\nOVERALL RESULT:")
    print("Possible overfitting detected.")
    print("Consider tuning the XGBoost model.")


print("\n" + "=" * 60)
print("OVERFITTING CHECK COMPLETED")
print("=" * 60)