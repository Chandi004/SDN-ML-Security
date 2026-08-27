import pandas as pd

files = [
    "data/metasploitable-2.csv",
    "data/OVS.csv",
    "data/Normal_data.csv"
]

for file in files:

    print("\n==========================================")
    print("FILE:", file)
    print("==========================================")

    df = pd.read_csv(file)

    print("Number of samples:", len(df))

    print("\nLabel distribution:")
    print(df["Label"].astype(str).str.strip().value_counts())

    print("\nUnique labels:")
    print(df["Label"].astype(str).str.strip().unique())