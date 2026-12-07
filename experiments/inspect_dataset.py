import pandas as pd
import json
from pathlib import Path

# Dataset directory
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "dataset" / "ddxplus"

# Dataset file paths
train_path = DATA_DIR / "release_train_patients.csv"
val_path = DATA_DIR / "release_validate_patients.csv"
test_path = DATA_DIR / "release_test_patients.csv"

evidence_path = DATA_DIR / "release_evidences.json"
condition_path = DATA_DIR / "release_conditions.json"

# Check whether files exist
print("=" * 60)
print("FILE VALIDATION")
print("=" * 60)

files = [
    train_path,
    val_path,
    test_path,
    evidence_path,
    condition_path
]

for file in files:
    if not file.exists():
        raise FileNotFoundError(f"Missing file: {file}")

    size_mb = file.stat().st_size / (1024 ** 2)
    print(f"{file.name}: {size_mb:.2f} MB")

# Load a sample to avoid high memory usage
print("\nLoading training sample...")

df = pd.read_csv(train_path, nrows=10000)

# Dataset shape
print("\n" + "=" * 60)
print("DATASET SHAPE")
print("=" * 60)

print("Sample shape:", df.shape)

# Column names
print("\nCOLUMN NAMES")
print(df.columns.tolist())

# First five records
print("\nFIRST FIVE RECORDS")
print(df.head())

# Dataset information
print("\nDATASET INFORMATION")
df.info()

# Missing values
print("\nMISSING VALUES")
print(df.isnull().sum())

# Duplicate records
print("\nDUPLICATE RECORDS")
print(df.duplicated().sum())

# Disease distribution
if "PATHOLOGY" in df.columns:
    print("\nNUMBER OF DISEASES IN SAMPLE")
    print(df["PATHOLOGY"].nunique())

    print("\nDISEASE DISTRIBUTION")
    print(df["PATHOLOGY"].value_counts())

# Age distribution
if "AGE" in df.columns:
    print("\nAGE DISTRIBUTION")
    print(df["AGE"].describe())

# Sex distribution
if "SEX" in df.columns:
    print("\nSEX DISTRIBUTION")
    print(df["SEX"].value_counts())

# Load evidence metadata
with open(evidence_path, encoding="utf-8") as file:
    evidences = json.load(file)

# Load disease metadata
with open(condition_path, encoding="utf-8") as file:
    conditions = json.load(file)

print("\n" + "=" * 60)
print("METADATA INFORMATION")
print("=" * 60)

print("Total evidence types:", len(evidences))
print("Total disease conditions:", len(conditions))

# Display one evidence example
print("\nSAMPLE EVIDENCE")
first_evidence = next(iter(evidences.items()))
print(json.dumps(first_evidence, indent=4))

# Display one disease example
print("\nSAMPLE DISEASE")
first_condition = next(iter(conditions.items()))
print(json.dumps(first_condition, indent=4))

print("\n" + "=" * 60)
print("DATASET INSPECTION COMPLETED")
print("=" * 60)