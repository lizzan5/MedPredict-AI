
import pandas as pd
import json
import ast

from pathlib import Path
from collections import Counter

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "dataset" / "ddxplus"

# Load evidence metadata
with open(
    DATA_DIR / "release_evidences.json",
    encoding="utf-8"
) as file:
    evidences = json.load(file)

# Load training sample
df = pd.read_csv(
    DATA_DIR / "release_train_patients.csv",
    nrows=10000
)

print("=" * 60)
print("EVIDENCE TYPE DISTRIBUTION")
print("=" * 60)

types = Counter(
    evidence["data_type"]
    for evidence in evidences.values()
)

for evidence_type, count in types.items():
    print(f"{evidence_type}: {count}")

# Separate symptoms and medical history
symptoms = {
    key: value
    for key, value in evidences.items()
    if not value.get("is_antecedent", False)
}

antecedents = {
    key: value
    for key, value in evidences.items()
    if value.get("is_antecedent", False)
}

print("\nTotal symptoms:", len(symptoms))
print("Total antecedents:", len(antecedents))

# Display examples of each evidence type
for evidence_type in ["B", "C", "M"]:

    print("\n" + "=" * 60)
    print(f"EVIDENCE TYPE: {evidence_type}")
    print("=" * 60)

    examples = [
        (key, value)
        for key, value in evidences.items()
        if value["data_type"] == evidence_type
    ]

    for key, value in examples[:2]:
        print("Evidence ID:", key)
        print("Question:", value.get("question_en"))
        print("Default:", value.get("default_value"))
        print("Possible values:",
              value.get("possible-values"))
        print("Value meaning:",
              value.get("value_meaning"))
        print()

# Inspect raw evidence records
print("\n" + "=" * 60)
print("RAW PATIENT EVIDENCES")
print("=" * 60)

for index in range(3):

    row = df.iloc[index]

    print("\nPatient:", index + 1)
    print("Age:", row["AGE"])
    print("Sex:", row["SEX"])
    print("Disease:", row["PATHOLOGY"])
    print("Initial evidence:", row["INITIAL_EVIDENCE"])
    print("Raw evidences:", row["EVIDENCES"])

# Decode evidence records
print("\n" + "=" * 60)
print("DECODED PATIENT EVIDENCES")
print("=" * 60)

for index in range(3):

    row = df.iloc[index]
    patient_evidences = ast.literal_eval(row["EVIDENCES"])

    print("\nPatient:", index + 1)

    for item in patient_evidences:

        evidence_id, separator, value = item.partition("_@_")

        metadata = evidences.get(evidence_id, {})

        question = metadata.get(
            "question_en",
            "Unknown evidence"
        )

        print(f"{evidence_id}: {question}")

        if separator:
            print("  Encoded value:", value)
        else:
            print("  Evidence listed")

# Validate evidence IDs in the sample
print("\n" + "=" * 60)
print("EVIDENCE VALIDATION")
print("=" * 60)

unknown_evidences = set()
evidence_counts = []
invalid_records = 0

for raw_evidences in df["EVIDENCES"]:

    try:
        parsed = ast.literal_eval(raw_evidences)

        if not isinstance(parsed, list):
            invalid_records += 1
            continue

        if not all(isinstance(item, str) for item in parsed):
            invalid_records += 1
            continue

        evidence_counts.append(len(parsed))

        for item in parsed:
            evidence_id = item.split("_@_", 1)[0]

            if evidence_id not in evidences:
                unknown_evidences.add(evidence_id)

    except (ValueError, SyntaxError, TypeError):
        invalid_records += 1

print("Invalid records:", invalid_records)
print("Unknown evidence IDs:", unknown_evidences)

if evidence_counts:
    print("Minimum evidence count:", min(evidence_counts))
    print("Maximum evidence count:", max(evidence_counts))
    print(
        "Average evidence count:",
        round(sum(evidence_counts) / len(evidence_counts), 2)
    )

print("\n" + "=" * 60)
print("EVIDENCE INSPECTION COMPLETED")
print("=" * 60)
