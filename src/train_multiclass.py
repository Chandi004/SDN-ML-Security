import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_sample_weight
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

from xgboost import XGBClassifier


# ==========================================
# 1. LOAD MULTICLASS DATA
# ==========================================

print("Loading multiclass dataset...")

df = pd.read_csv("data/processed_multiclass.csv")

print("Dataset shape:", df.shape)


# ==========================================
# 2. SEPARATE FEATURES AND TARGET
# ==========================================

X = df.drop(
    ["Attack_Type", "Target", "Dataset_Source"],
    axis=1
)

y = df["Attack_Type"]


print("\nNumber of features:", X.shape[1])
print("Number of samples:", X.shape[0])

print("\nClass distribution:")
print(y.value_counts())


# ==========================================
# 3. CONVERT LABELS TO NUMBERS
# ==========================================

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

y_encoded = y.map(label_mapping)


if y_encoded.isnull().any():
    print("ERROR: Unknown labels found!")
    print(y[y_encoded.isnull()].unique())
    raise ValueError("Unknown attack label")


# ==========================================
# 4. TRAIN / TEST SPLIT
# ==========================================

print("\nSplitting dataset...")

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y_encoded,
    test_size=0.20,
    random_state=42,
    stratify=y_encoded
)

print("Training samples:", X_train.shape[0])
print("Testing samples:", X_test.shape[0])


# ==========================================
# 5. HANDLE CLASS IMBALANCE
# ==========================================

print("\nCalculating class weights...")

sample_weights = compute_sample_weight(
    class_weight="balanced",
    y=y_train
)

print("Class weights calculated.")


# ==========================================
# 6. CREATE XGBOOST MULTICLASS MODEL
# ==========================================

print("\nCreating multiclass XGBoost model...")

model = XGBClassifier(
    n_estimators=200,
    max_depth=6,
    learning_rate=0.1,
    subsample=0.8,
    colsample_bytree=0.8,

    objective="multi:softprob",
    num_class=8,

    eval_metric="mlogloss",

    tree_method="hist",

    random_state=42,
    n_jobs=-1
)


# ==========================================
# 7. TRAIN
# ==========================================

print("\nTraining multiclass XGBoost...")
print("This may take some time.")

model.fit(
    X_train,
    y_train,
    sample_weight=sample_weights
)

print("\nMulticlass XGBoost training completed!")


# ==========================================
# 8. PREDICTIONS
# ==========================================

print("\nMaking predictions...")

y_pred = model.predict(X_test)

y_probability = model.predict_proba(X_test)


# ==========================================
# 9. MODEL PERFORMANCE
# ==========================================

accuracy = accuracy_score(
    y_test,
    y_pred
)

print("\n==========================================")
print("MULTICLASS MODEL PERFORMANCE")
print("==========================================")

print(f"Accuracy : {accuracy:.4f}")


# ==========================================
# 10. CLASSIFICATION REPORT
# ==========================================

class_names = [
    "NORMAL",
    "DDOS",
    "DOS",
    "PROBE",
    "BFA",
    "WEB-ATTACK",
    "BOTNET",
    "U2R"
]

print("\n==========================================")
print("CLASSIFICATION REPORT")
print("==========================================")

print(
    classification_report(
        y_test,
        y_pred,
        labels=list(range(8)),
        target_names=class_names,
        zero_division=0
    )
)


# ==========================================
# 11. CONFUSION MATRIX
# ==========================================

print("\n==========================================")
print("CONFUSION MATRIX")
print("==========================================")

cm = confusion_matrix(
    y_test,
    y_pred,
    labels=list(range(8))
)

print(cm)


# ==========================================
# 12. SAVE MODEL
# ==========================================

print("\nSaving multiclass model...")

joblib.dump(
    model,
    "models/xgboost_multiclass_model.pkl"
)


# ==========================================
# 13. SAVE FEATURE NAMES
# ==========================================

joblib.dump(
    list(X.columns),
    "models/multiclass_feature_names.pkl"
)


# ==========================================
# 14. SAVE LABEL MAPPING
# ==========================================

joblib.dump(
    label_mapping,
    "models/label_mapping.pkl"
)


print("\n==========================================")
print("MULTICLASS MODEL SAVED")
print("==========================================")

print("Model:")
print("models/xgboost_multiclass_model.pkl")

print("\nFeatures:")
print("models/multiclass_feature_names.pkl")

print("\nLabel mapping:")
print("models/label_mapping.pkl")