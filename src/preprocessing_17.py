import pandas as pd
from selected_features import SELECTED_FEATURES

DATASETS = [
    "data/metasploitable-2.csv",
    "data/OVS.csv",
    "data/Normal_data.csv"
]

OUTPUT_FILE = "data/selected_17_features.csv"


print("Loading datasets...")

frames = []

for file in DATASETS:
    print(f"Loading: {file}")

    df = pd.read_csv(file)

    # Clean column names
    df.columns = df.columns.str.strip()

    frames.append(df)


# Combine datasets
df = pd.concat(frames, ignore_index=True)

print("\nCombined dataset shape:", df.shape)


# Remove duplicate rows
before = len(df)

df = df.drop_duplicates()

after = len(df)

print("Removed duplicates:", before - after)


# Check required features
missing_features = [
    feature for feature in SELECTED_FEATURES
    if feature not in df.columns
]

if missing_features:
    print("\nERROR: Missing features:")
    for feature in missing_features:
        print("-", feature)

    raise ValueError("Some selected features are missing from dataset.")


# Make sure Label exists
if "Label" not in df.columns:
    raise ValueError("Label column not found.")


# Clean labels
df["Label"] = df["Label"].astype(str).str.strip().str.upper()

# Convert labels
label_map = {
    "NORMAL": "NORMAL",
    "DDOS": "DDOS",
    "DOS": "DOS",
    "PROBE": "PROBE",
    "BFA": "BFA",
    "WEB-ATTACK": "WEB-ATTACK",
    "BOTNET": "BOTNET",
    "U2R": "U2R"
}

df["Attack_Type"] = df["Label"].map(label_map)

# Check unknown labels
unknown = df[df["Attack_Type"].isna()]

if len(unknown) > 0:
    print("\nWARNING: Unknown labels found:")
    print(unknown["Label"].value_counts())


# Select only required columns
final_df = df[SELECTED_FEATURES + ["Attack_Type"]].copy()


# Replace infinity
final_df = final_df.replace([float("inf"), float("-inf")], 0)


# Convert features to numeric
for feature in SELECTED_FEATURES:
    final_df[feature] = pd.to_numeric(
        final_df[feature],
        errors="coerce"
    )


# Fill missing values
final_df[SELECTED_FEATURES] = (
    final_df[SELECTED_FEATURES]
    .fillna(0)
)


# Remove rows with unknown labels
final_df = final_df.dropna(subset=["Attack_Type"])


print("\n==========================================")
print("REDUCED FEATURE DATASET")
print("==========================================")

print("Number of samples:", len(final_df))
print("Number of features:", len(SELECTED_FEATURES))

print("\nSelected features:")

for i, feature in enumerate(SELECTED_FEATURES, 1):
    print(f"{i}. {feature}")


print("\nAttack distribution:")
print(final_df["Attack_Type"].value_counts())


# Save
final_df.to_csv(OUTPUT_FILE, index=False)

print("\n==========================================")
print("PREPROCESSING COMPLETED")
print("==========================================")

print("Saved to:", OUTPUT_FILE)