import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

from selected_features import SELECTED_FEATURES


DATA_FILE = "data/selected_17_features.csv"
MODEL_FILE = "models/reduced/xgboost_17_model.pkl"


print("Loading dataset...")

df = pd.read_csv(DATA_FILE)

print("Dataset shape:", df.shape)


print("\nLoading XGBoost model...")

model = joblib.load(MODEL_FILE)

print("Model loaded successfully.")


label_mapping = joblib.load(
    "models/reduced/xgboost_17_label_mapping.pkl"
)

reverse_mapping = {
    value: key
    for key, value in label_mapping.items()
}


X = df[SELECTED_FEATURES]

y = df["Attack_Type"].map(label_mapping)


X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)


print("\nMaking predictions...")

y_pred = model.predict(X_test)


accuracy = accuracy_score(y_test, y_pred)


print("\n==========================================")
print("17-FEATURE XGBOOST VALIDATION")
print("==========================================")

print("Accuracy:", round(accuracy, 4))


labels = list(label_mapping.keys())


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


print("\nConfusion Matrix:")

cm = confusion_matrix(
    y_test,
    y_pred,
    labels=list(range(8))
)

print(cm)


print("\n==========================================")
print("VALIDATION COMPLETED")
print("==========================================")