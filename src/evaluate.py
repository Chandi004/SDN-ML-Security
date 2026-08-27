import pandas as pd
import joblib
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    classification_report,
    confusion_matrix
)

# ==========================================
# 1. LOAD PROCESSED DATA
# ==========================================

print("Loading processed dataset...")

df = pd.read_csv("data/processed_data.csv")

X = df.drop("Target", axis=1)
y = df["Target"]

print("Dataset shape:", df.shape)


# ==========================================
# 2. LOAD TRAINED MODEL
# ==========================================

print("\nLoading XGBoost model...")

model = joblib.load("models/xgboost_model.pkl")

print("Model loaded successfully.")


# ==========================================
# 3. CREATE SAME TEST SPLIT
# ==========================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)


# ==========================================
# 4. MAKE PREDICTIONS
# ==========================================

print("\nMaking predictions...")

y_pred = model.predict(X_test)

y_probability = model.predict_proba(X_test)[:, 1]


# ==========================================
# 5. BASIC METRICS
# ==========================================

accuracy = accuracy_score(y_test, y_pred)

precision = precision_score(
    y_test,
    y_pred,
    zero_division=0
)

recall = recall_score(
    y_test,
    y_pred,
    zero_division=0
)

f1 = f1_score(
    y_test,
    y_pred,
    zero_division=0
)

roc_auc = roc_auc_score(
    y_test,
    y_probability
)


print("\n==========================================")
print("MODEL VALIDATION")
print("==========================================")

print(f"Accuracy  : {accuracy:.4f}")
print(f"Precision : {precision:.4f}")
print(f"Recall    : {recall:.4f}")
print(f"F1 Score  : {f1:.4f}")
print(f"ROC-AUC   : {roc_auc:.4f}")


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
        target_names=["NORMAL", "ATTACK"],
        zero_division=0
    )
)


# ==========================================
# 7. CONFUSION MATRIX
# ==========================================

print("\n==========================================")
print("CONFUSION MATRIX")
print("==========================================")

cm = confusion_matrix(y_test, y_pred)

print(cm)

print("\nTN:", cm[0][0])
print("FP:", cm[0][1])
print("FN:", cm[1][0])
print("TP:", cm[1][1])


# ==========================================
# 8. FEATURE IMPORTANCE
# ==========================================

print("\n==========================================")
print("TOP 20 IMPORTANT FEATURES")
print("==========================================")

feature_importance = pd.DataFrame({
    "Feature": X.columns,
    "Importance": model.feature_importances_
})

feature_importance = feature_importance.sort_values(
    by="Importance",
    ascending=False
)

print(
    feature_importance.head(20).to_string(index=False)
)


# ==========================================
# 9. SAVE FEATURE IMPORTANCE
# ==========================================

feature_importance.to_csv(
    "models/feature_importance.csv",
    index=False
)

print("\nFeature importance saved to:")
print("models/feature_importance.csv")


# ==========================================
# 10. TEST DIFFERENT THREAT THRESHOLDS
# ==========================================

print("\n==========================================")
print("THREAT THRESHOLD TEST")
print("==========================================")

for threshold in [0.3, 0.5, 0.7, 0.9]:

    threshold_prediction = (
        y_probability >= threshold
    ).astype(int)

    threshold_recall = recall_score(
        y_test,
        threshold_prediction,
        zero_division=0
    )

    threshold_precision = precision_score(
        y_test,
        threshold_prediction,
        zero_division=0
    )

    print(
        f"Threshold {threshold:.1f} -> "
        f"Precision: {threshold_precision:.4f}, "
        f"Recall: {threshold_recall:.4f}"
    )


print("\n==========================================")
print("VALIDATION COMPLETED")
print("==========================================")