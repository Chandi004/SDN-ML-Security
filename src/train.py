import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_sample_weight
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)

from xgboost import XGBClassifier


# ==========================================
# 1. LOAD PROCESSED DATA
# ==========================================

print("Loading processed dataset...")

df = pd.read_csv("data/processed_data.csv")

print("Dataset shape:", df.shape)


# ==========================================
# 2. SEPARATE FEATURES AND TARGET
# ==========================================

X = df.drop(["Target", "Dataset_Source"], axis=1)
y = df["Target"]


print("\nNumber of features:", X.shape[1])
print("Number of samples:", X.shape[0])


# ==========================================
# 3. TRAIN / TEST SPLIT
# ==========================================

print("\nSplitting dataset...")

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)


print("Training samples:", X_train.shape[0])
print("Testing samples:", X_test.shape[0])


# ==========================================
# 4. HANDLE CLASS IMBALANCE
# ==========================================

print("\nCalculating class weights...")

sample_weights = compute_sample_weight(
    class_weight="balanced",
    y=y_train
)

print("Class weights calculated.")


# ==========================================
# 5. CREATE XGBOOST MODEL
# ==========================================

print("\nCreating XGBoost model...")

model = XGBClassifier(
    n_estimators=200,
    max_depth=6,
    learning_rate=0.1,
    subsample=0.8,
    colsample_bytree=0.8,
    objective="binary:logistic",
    eval_metric="logloss",
    tree_method="hist",
    random_state=42,
    n_jobs=-1
)


# ==========================================
# 6. TRAIN MODEL
# ==========================================

print("\nTraining XGBoost...")
print("This may take some time.")

model.fit(
    X_train,
    y_train,
    sample_weight=sample_weights
)


print("\nXGBoost training completed!")


# ==========================================
# 7. MAKE PREDICTIONS
# ==========================================

print("\nMaking predictions...")

y_pred = model.predict(X_test)

y_probability = model.predict_proba(X_test)[:, 1]


# ==========================================
# 8. EVALUATE MODEL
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


print("\n==========================================")
print("MODEL PERFORMANCE")
print("==========================================")

print(f"Accuracy  : {accuracy:.4f}")
print(f"Precision : {precision:.4f}")
print(f"Recall    : {recall:.4f}")
print(f"F1 Score  : {f1:.4f}")


# ==========================================
# 9. CLASSIFICATION REPORT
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
# 10. CONFUSION MATRIX
# ==========================================

print("\n==========================================")
print("CONFUSION MATRIX")
print("==========================================")

cm = confusion_matrix(y_test, y_pred)

print(cm)


# ==========================================
# 11. SAVE MODEL
# ==========================================

print("\nSaving model...")

joblib.dump(
    model,
    "models/xgboost_model.pkl"
)


# ==========================================
# 12. SAVE FEATURE NAMES
# ==========================================

joblib.dump(
    list(X.columns),
    "models/feature_names.pkl"
)


print("\n==========================================")
print("MODEL SAVED")
print("==========================================")

print("Model:")
print("models/xgboost_model.pkl")

print("\nFeatures:")
print("models/feature_names.pkl")