import pandas as pd
import numpy as np

# ==========================================
# 1. LOAD DATASETS
# ==========================================

print("Loading datasets...")

metasploitable = pd.read_csv("data/metasploitable-2.csv")
metasploitable["Dataset_Source"] = "Metasploitable-2"

ovs = pd.read_csv("data/OVS.csv")
ovs["Dataset_Source"] = "OVS"

normal = pd.read_csv("data/Normal_data.csv")
normal["Dataset_Source"] = "Normal_data"


# ==========================================
# 2. COMBINE DATASETS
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
# 4. REMOVE DUPLICATES
# ==========================================

before = len(df)

df = df.drop_duplicates()

after = len(df)

print("Removed duplicates:", before - after)
print("Dataset shape after removing duplicates:", df.shape)


# ==========================================
# 5. DISPLAY ATTACK TYPE DISTRIBUTION
# ==========================================

print("\n==========================================")
print("ATTACK TYPE DISTRIBUTION")
print("==========================================")

print(df["Label"].value_counts())


# ==========================================
# 6. CREATE BINARY TARGET
# ==========================================

# NORMAL = 0
# ATTACK = 1

df["Target"] = (
    df["Label"]
    .apply(lambda x: 0 if x == "NORMAL" else 1)
)


# ==========================================
# 7. CREATE ATTACK TYPE
# ==========================================

df["Attack_Type"] = df["Label"]


# ==========================================
# 8. REMOVE NON-ML COLUMNS
# ==========================================

columns_to_remove = [
    "Flow ID",
    "Src IP",
    "Dst IP",
    "Timestamp",
    "Label",
    "Dataset_Source",
    "Target",
    "Attack_Type"
]

X = df.drop(columns=columns_to_remove)

y_binary = df["Target"]

y_attack = df["Attack_Type"]


# ==========================================
# 9. REPLACE INFINITY VALUES
# ==========================================

X = X.replace(
    [np.inf, -np.inf],
    np.nan
)


# ==========================================
# 10. CHECK MISSING VALUES
# ==========================================

missing_values = X.isnull().sum().sum()

print("\nMissing values:", missing_values)


# ==========================================
# 11. FILL MISSING VALUES
# ==========================================

if missing_values > 0:

    X = X.fillna(
        X.median(numeric_only=True)
    )


# ==========================================
# 12. CREATE FINAL DATASET
# ==========================================

processed = X.copy()

processed["Target"] = y_binary

processed["Attack_Type"] = y_attack

processed["Dataset_Source"] = df["Dataset_Source"]


# ==========================================
# 13. DISPLAY FINAL INFORMATION
# ==========================================

print("\n==========================================")
print("FINAL MULTICLASS DATA")
print("==========================================")

print("Number of samples:", len(processed))

print(
    "Number of features:",
    X.shape[1]
)

print("\nAttack type distribution:")

print(
    processed["Attack_Type"].value_counts()
)


# ==========================================
# 14. DISPLAY FEATURES
# ==========================================

print("\n==========================================")
print("FEATURES")
print("==========================================")

for i, column in enumerate(
    X.columns,
    start=1
):

    print(
        i,
        "->",
        column
    )


# ==========================================
# 15. SAVE DATASET
# ==========================================

processed.to_csv(
    "data/processed_multiclass.csv",
    index=False
)

print("\n==========================================")
print("MULTICLASS PREPROCESSING COMPLETED")
print("==========================================")

print(
    "Saved to:"
)

print(
    "data/processed_multiclass.csv"
)