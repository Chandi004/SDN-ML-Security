import pandas as pd
import numpy as np

# ==========================================
# 1. LOAD THE THREE InSDN DATASETS
# ==========================================

print("Loading datasets...")

metasploitable = pd.read_csv("data/metasploitable-2.csv")
metasploitable["Dataset_Source"] = "Metasploitable-2"

ovs = pd.read_csv("data/OVS.csv")
ovs["Dataset_Source"] = "OVS"

normal = pd.read_csv("data/Normal_data.csv")
normal["Dataset_Source"] = "Normal_data"


# ==========================================
# 2. COMBINE ALL DATASETS
# ==========================================

df = pd.concat(
    [metasploitable, ovs, normal],
    ignore_index=True
)

print("\nCombined dataset shape:", df.shape)


# ==========================================
# 3. CLEAN LABELS
# ==========================================

df["Label"] = (
    df["Label"]
    .astype(str)
    .str.strip()
    .str.upper()
)


# ==========================================
# 4. REMOVE DUPLICATE ROWS
# ==========================================

before = len(df)

df = df.drop_duplicates()

after = len(df)

print("Removed duplicates:", before - after)
print("Dataset shape after removing duplicates:", df.shape)


# ==========================================
# 5. CREATE BINARY TARGET
# ==========================================
#
# NORMAL = 0
# ATTACK = 1
#
# ==========================================

df["Target"] = (
    df["Label"]
    .apply(lambda x: 0 if x == "NORMAL" else 1)
)


# ==========================================
# 6. REMOVE NON-ML COLUMNS
# ==========================================

columns_to_remove = [
    "Flow ID",
    "Src IP",
    "Dst IP",
    "Timestamp",
    "Label",
    "Dataset_Source"
]

dataset_source = df["Dataset_Source"]

X = df.drop(columns=columns_to_remove + ["Target"])

y = df["Target"]

# ==========================================
# 7. REPLACE INFINITY VALUES
# ==========================================

X = X.replace([np.inf, -np.inf], np.nan)


# ==========================================
# 8. CHECK MISSING VALUES
# ==========================================

missing_values = X.isnull().sum().sum()

print("\nMissing values after infinity check:", missing_values)


# ==========================================
# 9. FILL MISSING VALUES
# ==========================================

if missing_values > 0:
    X = X.fillna(X.median(numeric_only=True))


# ==========================================
# 10. DISPLAY FINAL INFORMATION
# ==========================================

print("\n==========================================")
print("FINAL ML DATA")
print("==========================================")

print("Number of samples:", len(X))
print("Number of features:", X.shape[1])

print("\nTarget distribution:")

print(
    y.value_counts()
    .rename(index={
        0: "NORMAL",
        1: "ATTACK"
    })
)


# ==========================================
# 11. DISPLAY FEATURE NAMES
# ==========================================

print("\n==========================================")
print("FEATURES USED BY XGBOOST")
print("==========================================")

for i, column in enumerate(X.columns, start=1):
    print(i, "->", column)


# ==========================================
# 12. SAVE PROCESSED DATA
# ==========================================

processed = X.copy()

processed["Target"] = y
processed["Dataset_Source"] = dataset_source

processed.to_csv(
    "data/processed_data.csv",
    index=False
)

print("\nProcessed dataset saved to:")
print("data/processed_data.csv")