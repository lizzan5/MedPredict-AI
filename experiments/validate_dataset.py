
import numpy as np
import pandas as pd
import joblib
import hashlib

from pathlib import Path
from scipy.sparse import load_npz

# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent
OUTPUT_DIR = BASE_DIR / "experiments" / "outputs"
MODEL_DIR = BASE_DIR / "models_v2"

print("=" * 60)
print("DATASET VALIDATION AND DATA LEAKAGE AUDIT")
print("=" * 60)

# Load datasets
X_train = load_npz(OUTPUT_DIR / "X_train.npz").tocsr()
X_val = load_npz(OUTPUT_DIR / "X_val.npz").tocsr()

y_train = np.load(OUTPUT_DIR / "y_train.npy")
y_val = np.load(OUTPUT_DIR / "y_val.npy")

vectorizer = joblib.load(
    MODEL_DIR / "vectorizer.pkl"
)

label_encoder = joblib.load(
    MODEL_DIR / "label_encoder.pkl"
)

feature_names = vectorizer.get_feature_names_out()
disease_names = label_encoder.classes_

# Standardize sparse matrix representation
for matrix in [X_train, X_val]:
    matrix.sum_duplicates()
    matrix.eliminate_zeros()
    matrix.sort_indices()

# --------------------------------------------------
# 1. Dataset dimensions
# --------------------------------------------------

print("\n" + "=" * 60)
print("1. DATASET DIMENSIONS")
print("=" * 60)

print("Training features:", X_train.shape)
print("Validation features:", X_val.shape)
print("Training labels:", y_train.shape)
print("Validation labels:", y_val.shape)
print("Number of diseases:", len(disease_names))

assert X_train.shape[0] == len(y_train)
assert X_val.shape[0] == len(y_val)
assert X_train.shape[1] == X_val.shape[1]
assert X_train.shape[1] == len(feature_names)

print("Dimension checks passed.")

# --------------------------------------------------
# 2. Missing and invalid values
# --------------------------------------------------

print("\n" + "=" * 60)
print("2. MISSING AND INVALID VALUES")
print("=" * 60)

train_nan = int(np.isnan(X_train.data).sum())
val_nan = int(np.isnan(X_val.data).sum())

train_inf = int(np.isinf(X_train.data).sum())
val_inf = int(np.isinf(X_val.data).sum())

print("Training NaN values:", train_nan)
print("Validation NaN values:", val_nan)
print("Training infinite values:", train_inf)
print("Validation infinite values:", val_inf)

train_missing_labels = int(pd.isna(y_train).sum())
val_missing_labels = int(pd.isna(y_val).sum())

print("Missing training labels:", train_missing_labels)
print("Missing validation labels:", val_missing_labels)

valid_labels = np.arange(len(disease_names))

train_invalid_labels = int(
    (~np.isin(y_train, valid_labels)).sum()
)

val_invalid_labels = int(
    (~np.isin(y_val, valid_labels)).sum()
)

print("Invalid training labels:", train_invalid_labels)
print("Invalid validation labels:", val_invalid_labels)

# --------------------------------------------------
# 3. Suspicious feature names
# --------------------------------------------------

print("\n" + "=" * 60)
print("3. FEATURE LEAKAGE CHECK")
print("=" * 60)

suspicious_keywords = [
    "pathology",
    "prognosis",
    "diagnosis",
    "target",
    "label",
    "disease"
]

suspicious_features = [
    name for name in feature_names
    if any(
        keyword in name.lower()
        for keyword in suspicious_keywords
    )
]

print("Suspicious feature names:", suspicious_features)

unexpected_features = [
    name for name in feature_names
    if not (
        name == "AGE"
        or name.startswith("SEX_")
        or name.startswith("E_")
    )
]

print("Unexpected feature names:", unexpected_features)

# --------------------------------------------------
# 4. Generate feature-pattern hashes
# --------------------------------------------------

print("\n" + "=" * 60)
print("4. DUPLICATE FEATURE PATTERN CHECK")
print("=" * 60)

def generate_row_hashes(matrix):

    hashes = []

    for row in range(matrix.shape[0]):

        start = matrix.indptr[row]
        end = matrix.indptr[row + 1]

        indices = matrix.indices[start:end].astype(
            np.int64
        )

        values = matrix.data[start:end].astype(
            np.float64
        )

        row_hash = hashlib.sha256()

        row_hash.update(indices.tobytes())
        row_hash.update(values.tobytes())

        hashes.append(row_hash.hexdigest())

    return hashes


print("Generating training hashes...")
train_hashes = generate_row_hashes(X_train)

print("Generating validation hashes...")
val_hashes = generate_row_hashes(X_val)

train_unique = set(train_hashes)
val_unique = set(val_hashes)

train_duplicates = len(train_hashes) - len(train_unique)
val_duplicates = len(val_hashes) - len(val_unique)

print("Unique training patterns:", len(train_unique))
print("Duplicate training patterns:", train_duplicates)

print("Unique validation patterns:", len(val_unique))
print("Duplicate validation patterns:", val_duplicates)

# --------------------------------------------------
# 5. Cross-dataset overlap
# --------------------------------------------------

print("\n" + "=" * 60)
print("5. TRAINING-VALIDATION OVERLAP")
print("=" * 60)

overlapping_patterns = train_unique.intersection(
    val_unique
)

overlap_mask = np.array([
    row_hash in train_unique
    for row_hash in val_hashes
])

overlap_count = int(overlap_mask.sum())

overlap_percentage = (
    overlap_count / len(val_hashes)
) * 100

print(
    "Unique overlapping patterns:",
    len(overlapping_patterns)
)

print("Overlapping validation rows:", overlap_count)

print(
    f"Validation overlap percentage: "
    f"{overlap_percentage:.4f}%"
)

print(
    "Unseen validation rows:",
    len(val_hashes) - overlap_count
)

# --------------------------------------------------
# 6. Conflicting labels
# --------------------------------------------------

print("\n" + "=" * 60)
print("6. CONFLICTING LABEL CHECK")
print("=" * 60)

train_patterns = pd.DataFrame({
    "Pattern": train_hashes,
    "Label": y_train,
    "Split": "Training"
})

val_patterns = pd.DataFrame({
    "Pattern": val_hashes,
    "Label": y_val,
    "Split": "Validation"
})

all_patterns = pd.concat(
    [train_patterns, val_patterns],
    ignore_index=True
)

def count_conflicts(data):

    label_counts = data.groupby(
        "Pattern"
    )["Label"].nunique()

    return label_counts[label_counts > 1]


train_conflicts = count_conflicts(train_patterns)
val_conflicts = count_conflicts(val_patterns)
all_conflicts = count_conflicts(all_patterns)

print(
    "Conflicting training patterns:",
    len(train_conflicts)
)

print(
    "Conflicting validation patterns:",
    len(val_conflicts)
)

print(
    "Conflicting patterns across combined data:",
    len(all_conflicts)
)

conflicting_rows = all_patterns[
    all_patterns["Pattern"].isin(all_conflicts.index)
].copy()

conflicting_rows["Disease"] = (
    label_encoder.inverse_transform(
        conflicting_rows["Label"].to_numpy()
    )
)

conflicting_rows.to_csv(
    OUTPUT_DIR / "conflicting_patterns.csv",
    index=False
)

# --------------------------------------------------
# 7. Class distribution
# --------------------------------------------------

print("\n" + "=" * 60)
print("7. DISEASE CLASS DISTRIBUTION")
print("=" * 60)

distribution = pd.DataFrame({
    "Disease": disease_names,
    "Training Count": np.bincount(
        y_train.astype(int),
        minlength=len(disease_names)
    ),
    "Validation Count": np.bincount(
        y_val.astype(int),
        minlength=len(disease_names)
    )
})

distribution = distribution.sort_values(
    "Training Count"
)

print(distribution.to_string(index=False))

print("\nDiseases with fewer than 50 training cases:")

rare_diseases = distribution[
    distribution["Training Count"] < 50
]

print(rare_diseases.to_string(index=False))

print("\nDiseases with fewer than 20 validation cases:")

rare_validation = distribution[
    distribution["Validation Count"] < 20
]

print(rare_validation.to_string(index=False))

distribution.to_csv(
    OUTPUT_DIR / "disease_class_distribution.csv",
    index=False
)

# --------------------------------------------------
# 8. Constant feature check
# --------------------------------------------------

print("\n" + "=" * 60)
print("8. CONSTANT FEATURE CHECK")
print("=" * 60)

train_min = X_train.min(axis=0).toarray().ravel()
train_max = X_train.max(axis=0).toarray().ravel()

constant_mask = train_min == train_max

constant_features = feature_names[constant_mask]

print("Constant training features:", len(constant_features))
print(constant_features.tolist())

# --------------------------------------------------
# 9. Dataset sparsity
# --------------------------------------------------

print("\n" + "=" * 60)
print("9. DATASET SPARSITY")
print("=" * 60)

train_density = X_train.nnz / (
    X_train.shape[0] * X_train.shape[1]
)

val_density = X_val.nnz / (
    X_val.shape[0] * X_val.shape[1]
)

print(f"Training density: {train_density:.4%}")
print(f"Training sparsity: {1 - train_density:.4%}")

print(f"Validation density: {val_density:.4%}")
print(f"Validation sparsity: {1 - val_density:.4%}")

# --------------------------------------------------
# 10. Save audit results
# --------------------------------------------------

audit_results = pd.DataFrame([{
    "Training Rows": X_train.shape[0],
    "Validation Rows": X_val.shape[0],
    "Features": X_train.shape[1],
    "Diseases": len(disease_names),
    "Training NaN": train_nan,
    "Validation NaN": val_nan,
    "Training Infinity": train_inf,
    "Validation Infinity": val_inf,
    "Missing Training Labels": train_missing_labels,
    "Missing Validation Labels": val_missing_labels,
    "Invalid Training Labels": train_invalid_labels,
    "Invalid Validation Labels": val_invalid_labels,
    "Training Duplicates": train_duplicates,
    "Validation Duplicates": val_duplicates,
    "Overlapping Validation Rows": overlap_count,
    "Overlap Percentage": overlap_percentage,
    "Training Conflicts": len(train_conflicts),
    "Validation Conflicts": len(val_conflicts),
    "Combined Conflicts": len(all_conflicts),
    "Suspicious Features": len(suspicious_features),
    "Unexpected Features": len(unexpected_features),
    "Constant Features": len(constant_features)
}])

audit_results.to_csv(
    OUTPUT_DIR / "dataset_audit_results.csv",
    index=False
)

# Save unseen validation row indices
np.save(
    OUTPUT_DIR / "unseen_validation_indices.npy",
    np.flatnonzero(~overlap_mask)
)

# --------------------------------------------------
# Final audit summary
# --------------------------------------------------

print("\n" + "=" * 60)
print("FINAL AUDIT SUMMARY")
print("=" * 60)

print(audit_results.transpose().to_string(header=False))

if overlap_count == 0:
    print("\nNo exact training-validation overlap detected.")
else:
    print("\nWARNING: Exact feature overlap detected.")
    print("Evaluate models on unseen validation rows.")

if len(all_conflicts) > 0:
    print("\nWARNING: Identical inputs have different labels.")

if suspicious_features or unexpected_features:
    print("\nWARNING: Review feature definitions.")

print("\nDataset audit results saved.")
print("Disease distribution saved.")
print("Conflicting patterns saved.")
print("Unseen validation indices saved.")

print("\n" + "=" * 60)
print("DATASET VALIDATION COMPLETED")
print("=" * 60)
