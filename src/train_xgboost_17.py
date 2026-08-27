import pandas as pd
import joblib
import os

from xgboost import XGBClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

from selected_features import SELECTED_FEATURES


DATA_FILE = "data/selected_17_features.csv"
MODEL_DIR = "models/reduced"


os.makedirs(MODEL_DIR, exist_ok=True)


print("Loading reduced dataset...")

df = pd.read_csv(DATA_FILE)

print("Dataset shape:", df.shape)


# Features
X = df[SELECTED_FEATURES]

# Target
y_text = df["Attack_Type"]


# Label mapping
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

y = y_text.map(label_mapping)


print("\nNumber of features:", X.shape[1])
print("Number of samples:", X.shape[0])

print("\nClass distribution:")
print(y_text.value_counts())


# Train/test split
print("\nSplitting dataset...")

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("Training samples:", len(X_train))
print("Testing samples:", len(X_test))


# XGBoost
print("\nCreating XGBoost model...")

model = XGBClassifier(
    objective="multi:softprob",
    num_class=8,
    n_estimators=200,
    max_depth=6,
    learning_rate=0.1,
    subsample=0.8,
    colsample_bytree=0.8,
    random_state=42,
    eval_metric="mlogloss"
)


print("\nTraining XGBoost...")

model.fit(X_train, y_train)

print("XGBoost training completed!")


# Predictions
y_pred = model.predict(X_test)


accuracy = accuracy_score(y_test, y_pred)

print("\n==========================================")
print("XGBOOST 17-FEATURE MODEL")
print("==========================================")

print("Accuracy:", round(accuracy, 4))


labels = [
    "NORMAL",
    "DDOS",
    "DOS",
    "PROBE",
    "BFA",
    "WEB-ATTACK",
    "BOTNET",
    "U2R"
]


print("\nClassification Report:")

print(
    classification_report(
        y_test,
        y_pred,
        labels=list(range(8)),
        target_names=labels,
        zero_division=0
    )
)


# Confusion matrix
cm = confusion_matrix(
    y_test,
    y_pred,
    labels=list(range(8))
)

cm_df = pd.DataFrame(
    cm,
    index=labels,
    columns=labels
)

cm_df.to_csv(
    f"{MODEL_DIR}/xgboost_17_confusion_matrix.csv"
)


# Save model
joblib.dump(
    model,
    f"{MODEL_DIR}/xgboost_17_model.pkl"
)


# Save features
joblib.dump(
    SELECTED_FEATURES,
    f"{MODEL_DIR}/xgboost_17_features.pkl"
)


# Save label mapping
joblib.dump(
    label_mapping,
    f"{MODEL_DIR}/xgboost_17_label_mapping.pkl"
)


print("\n==========================================")
print("MODEL SAVED")
print("==========================================")

print("Model:")
print(f"{MODEL_DIR}/xgboost_17_model.pkl")

print("\nFeatures:")
print(f"{MODEL_DIR}/xgboost_17_features.pkl")

print("\nLabel mapping:")
print(f"{MODEL_DIR}/xgboost_17_label_mapping.pkl")