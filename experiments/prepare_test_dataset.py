
import ast
import json
import hashlib
import time
import joblib
import numpy as np
import pandas as pd

from pathlib import Path

from scipy.sparse import (
    load_npz,
    save_npz,
    vstack
)

# --------------------------------------------------
# Project paths
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = BASE_DIR / "dataset" / "ddxplus"
MODEL_DIR = BASE_DIR / "models_v2"
OUTPUT_DIR = BASE_DIR / "experiments" / "outputs"

TEST_OUTPUT_DIR = OUTPUT_DIR / "final_test"

TEST_OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

CHUNK_SIZE = 10000

start_time = time.perf_counter()

print("=" * 60)
print("MEDPREDICT AI V2 - FINAL TEST DATA PREPARATION")
print("=" * 60)

# --------------------------------------------------
# 1. Locate official test dataset
# --------------------------------------------------

test_files = [
    path
    for path in DATA_DIR.rglob("*")
    if path.is_file()
    and "test" in path.name.lower()
    and path.suffix.lower() in [".csv", ""]
]

if len(test_files) != 1:

    raise RuntimeError(
        f"Expected one test dataset. Found: {test_files}"
    )

TEST_FILE = test_files[0]

print("\nOfficial test file:")
print(TEST_FILE)

print(
    f"File size: "
    f"{TEST_FILE.stat().st_size / (1024 ** 2):.2f} MB"
)

# --------------------------------------------------
# 2. Load evidence metadata
# --------------------------------------------------

evidence_files = [
    path
    for path in DATA_DIR.rglob("*")
    if path.is_file()
    and "evidences" in path.name.lower()
    and path.suffix.lower() in [".json", ""]
]

if len(evidence_files) != 1:

    raise RuntimeError(
        f"Expected one evidence metadata file. "
        f"Found: {evidence_files}"
    )

with open(
    evidence_files[0],
    "r",
    encoding="utf-8"
) as file:

    evidence_metadata = json.load(file)

print(
    "\nEvidence categories:",
    len(evidence_metadata)
)

# --------------------------------------------------
# 3. Load existing encoders
# --------------------------------------------------

vectorizer = joblib.load(
    MODEL_DIR / "vectorizer.pkl"
)

label_encoder = joblib.load(
    MODEL_DIR / "label_encoder.pkl"
)

feature_names = (
    vectorizer.get_feature_names_out().tolist()
)

feature_set = set(feature_names)

disease_names = label_encoder.classes_

disease_set = set(disease_names)

print("\nExisting feature encoder loaded.")

print("Features:", len(feature_names))

print("Disease categories:", len(disease_names))

# --------------------------------------------------
# 4. Load development datasets
# --------------------------------------------------

print("\n" + "=" * 60)
print("1. LOADING DEVELOPMENT DATASETS")
print("=" * 60)

X_train = load_npz(
    OUTPUT_DIR / "X_train.npz"
).tocsr()

X_val = load_npz(
    OUTPUT_DIR / "X_val.npz"
).tocsr()

y_train = np.load(
    OUTPUT_DIR / "y_train.npy"
)

y_val = np.load(
    OUTPUT_DIR / "y_val.npy"
)

assert X_train.shape[1] == len(feature_names)

assert X_val.shape[1] == len(feature_names)

assert X_train.shape[0] == len(y_train)

assert X_val.shape[0] == len(y_val)

print("Training records:", X_train.shape[0])

print("Validation records:", X_val.shape[0])

# --------------------------------------------------
# 5. Generate canonical feature hashes
# --------------------------------------------------

def canonicalize(X):

    X = X.tocsr(copy=True)

    X.sum_duplicates()
    X.eliminate_zeros()
    X.sort_indices()

    return X


def row_hash(X, row):

    start = X.indptr[row]
    end = X.indptr[row + 1]

    indices = X.indices[start:end].astype(
        "<i8"
    )

    values = X.data[start:end].astype(
        "<f8"
    )

    hasher = hashlib.sha256()

    hasher.update(
        indices.tobytes()
    )

    hasher.update(
        values.tobytes()
    )

    return hasher.digest()


def build_hash_index(X, y):

    X = canonicalize(X)

    index = {}

    for row in range(X.shape[0]):

        key = row_hash(X, row)

        index.setdefault(
            key,
            set()
        ).add(int(y[row]))

    return index


print("\nGenerating training feature hashes...")

train_index = build_hash_index(
    X_train,
    y_train
)

print(
    "Unique training patterns:",
    len(train_index)
)

print("\nGenerating validation feature hashes...")

val_index = build_hash_index(
    X_val,
    y_val
)

print(
    "Unique validation patterns:",
    len(val_index)
)

del X_train
del X_val

# --------------------------------------------------
# 6. Encode evidence using existing feature format
# --------------------------------------------------

unknown_features = set()


def encode_record(age, sex, evidences):

    age = float(age)

    if not np.isfinite(age) or age < 0:

        raise ValueError(
            f"Invalid age: {age}"
        )

    if sex not in ["M", "F"]:

        raise ValueError(
            f"Invalid sex: {sex}"
        )

    features = {
        "AGE": age,
        f"SEX_{sex}": 1.0
    }

    evidence_list = ast.literal_eval(
        evidences
    )

    if not isinstance(evidence_list, list):

        raise ValueError(
            "Invalid evidence list."
        )

    for item in evidence_list:

        if not isinstance(item, str):

            raise ValueError(
                f"Invalid evidence: {item}"
            )

        evidence_id, separator, value = (
            item.partition("_@_")
        )

        if evidence_id not in evidence_metadata:

            raise ValueError(
                f"Unknown evidence ID: {evidence_id}"
            )

        metadata = evidence_metadata[
            evidence_id
        ]

        data_type = metadata["data_type"]

        if data_type == "B":

            if separator:

                raise ValueError(
                    f"Unexpected binary value: {item}"
                )

            feature = evidence_id

        elif data_type in ["C", "M"]:

            if not separator:

                raise ValueError(
                    f"Missing evidence value: {item}"
                )

            possible_values = {
                str(v)
                for v in metadata["possible-values"]
            }

            if value not in possible_values:

                raise ValueError(
                    f"Unknown evidence value: {item}"
                )

            feature = (
                f"{evidence_id}_{value}"
            )

        else:

            raise ValueError(
                f"Unsupported evidence type: {data_type}"
            )

        features[feature] = 1.0

        if feature not in feature_set:

            unknown_features.add(feature)

    return features

# --------------------------------------------------
# 7. Process official test dataset in chunks
# --------------------------------------------------

print("\n" + "=" * 60)
print("2. PREPROCESSING OFFICIAL TEST DATA")
print("=" * 60)

required_columns = [
    "AGE",
    "SEX",
    "EVIDENCES",
    "PATHOLOGY"
]

X_chunks = []
y_chunks = []

source_indices = []

total_records = 0
missing_records = 0

reader = pd.read_csv(
    TEST_FILE,
    usecols=required_columns,
    chunksize=CHUNK_SIZE
)

for chunk_number, chunk in enumerate(
    reader,
    start=1
):

    total_records += len(chunk)

    missing_mask = chunk[
        required_columns
    ].isna().any(axis=1)

    missing_records += int(
        missing_mask.sum()
    )

    chunk = chunk.loc[
        ~missing_mask
    ].copy()

    unknown_diseases = (
        set(chunk["PATHOLOGY"])
        - disease_set
    )

    if unknown_diseases:

        raise ValueError(
            f"Unknown test diseases: "
            f"{unknown_diseases}"
        )

    records = []

    for age, sex, evidences in chunk[
        ["AGE", "SEX", "EVIDENCES"]
    ].itertuples(
        index=False,
        name=None
    ):

        record = encode_record(
            age,
            sex,
            evidences
        )

        records.append(record)

    # Transform only. Never fit on test data.

    X_chunk = vectorizer.transform(
        records
    ).astype(np.float32)

    y_chunk = label_encoder.transform(
        chunk["PATHOLOGY"]
    )

    X_chunks.append(X_chunk)

    y_chunks.append(y_chunk)

    source_indices.extend(
        chunk.index.tolist()
    )

    print(
        f"Chunk {chunk_number}: "
        f"{total_records:,} records processed"
    )

if not X_chunks:

    raise RuntimeError(
        "No valid test records found."
    )

X_test = vstack(
    X_chunks,
    format="csr"
)

X_test = canonicalize(X_test)

y_test = np.concatenate(
    y_chunks
)

source_indices = np.asarray(
    source_indices,
    dtype=np.int64
)

del X_chunks
del y_chunks

assert X_test.shape[0] == len(y_test)

assert X_test.shape[1] == len(feature_names)

assert np.isfinite(X_test.data).all()

print("\nOfficial test preprocessing completed.")

print("Original records:", total_records)

print("Missing records:", missing_records)

print("Processed shape:", X_test.shape)

print(
    "Test disease categories:",
    len(np.unique(y_test))
)

print(
    "Unseen encoded features:",
    len(unknown_features)
)

# --------------------------------------------------
# 8. Audit test dataset overlap
# --------------------------------------------------

print("\n" + "=" * 60)
print("3. TEST DATASET LEAKAGE CHECK")
print("=" * 60)

test_index = {}

train_overlap_mask = np.zeros(
    len(y_test),
    dtype=bool
)

val_overlap_mask = np.zeros(
    len(y_test),
    dtype=bool
)

duplicate_mask = np.zeros(
    len(y_test),
    dtype=bool
)

conflict_keys = set()

test_hashes = []

for row in range(X_test.shape[0]):

    key = row_hash(X_test, row)

    label = int(y_test[row])

    test_hashes.append(key)

    if key in train_index:

        train_overlap_mask[row] = True

        if train_index[key] != {label}:

            conflict_keys.add(key)

    if key in val_index:

        val_overlap_mask[row] = True

        if val_index[key] != {label}:

            conflict_keys.add(key)

    if key in test_index:

        duplicate_mask[row] = True

        if test_index[key] != {label}:

            conflict_keys.add(key)

    test_index.setdefault(
        key,
        set()
    ).add(label)

    if (row + 1) % 25000 == 0:

        print(
            f"Audited {row + 1:,} test records"
        )

overlap_mask = (
    train_overlap_mask
    | val_overlap_mask
)

conflict_mask = np.array([
    key in conflict_keys
    for key in test_hashes
])

clean_mask = ~(
    overlap_mask
    | duplicate_mask
    | conflict_mask
)

clean_indices = np.flatnonzero(
    clean_mask
)

X_test_clean = X_test[
    clean_indices
]

y_test_clean = y_test[
    clean_indices
]

print("\nTotal processed test records:", len(y_test))

print(
    "Training overlap:",
    int(train_overlap_mask.sum())
)

print(
    "Validation overlap:",
    int(val_overlap_mask.sum())
)

print(
    "Combined development overlap:",
    int(overlap_mask.sum())
)

print(
    "Duplicate test patterns:",
    int(duplicate_mask.sum())
)

print(
    "Conflicting feature patterns:",
    len(conflict_keys)
)

print(
    "Rows with conflicting patterns:",
    int(conflict_mask.sum())
)

print(
    "Clean independent test records:",
    len(y_test_clean)
)

if len(y_test_clean) == 0:

    raise RuntimeError(
        "No clean test records remain."
    )

print(
    "Clean test disease categories:",
    len(np.unique(y_test_clean))
)

# --------------------------------------------------
# 9. Test disease distribution
# --------------------------------------------------

print("\n" + "=" * 60)
print("4. TEST DISEASE DISTRIBUTION")
print("=" * 60)

distribution = pd.DataFrame({

    "Disease": disease_names,

    "Official Test Records": np.bincount(
        y_test,
        minlength=len(disease_names)
    ),

    "Clean Test Records": np.bincount(
        y_test_clean,
        minlength=len(disease_names)
    )
})

distribution["Removed Records"] = (
    distribution["Official Test Records"]
    - distribution["Clean Test Records"]
)

print(
    distribution.sort_values(
        "Clean Test Records"
    ).to_string(index=False)
)

missing_classes = distribution.loc[
    distribution["Clean Test Records"] == 0,
    "Disease"
].tolist()

print(
    "\nMissing diseases in clean test:",
    missing_classes
)

distribution.to_csv(
    TEST_OUTPUT_DIR /
    "test_disease_distribution.csv",
    index=False
)

# --------------------------------------------------
# 10. Save official and clean test datasets
# --------------------------------------------------

print("\n" + "=" * 60)
print("5. SAVING TEST DATASETS")
print("=" * 60)

save_npz(
    TEST_OUTPUT_DIR / "X_test.npz",
    X_test
)

np.save(
    TEST_OUTPUT_DIR / "y_test.npy",
    y_test
)

save_npz(
    TEST_OUTPUT_DIR / "X_test_clean.npz",
    X_test_clean
)

np.save(
    TEST_OUTPUT_DIR / "y_test_clean.npy",
    y_test_clean
)

np.save(
    TEST_OUTPUT_DIR / "clean_test_indices.npy",
    clean_indices
)

np.save(
    TEST_OUTPUT_DIR / "test_source_indices.npy",
    source_indices
)

np.save(
    TEST_OUTPUT_DIR /
    "clean_test_source_indices.npy",
    source_indices[clean_indices]
)

pd.DataFrame({

    "Source Row": source_indices,

    "Training Overlap": train_overlap_mask,

    "Validation Overlap": val_overlap_mask,

    "Duplicate": duplicate_mask,

    "Conflicting Pattern": conflict_mask,

    "Retained": clean_mask

}).to_csv(
    TEST_OUTPUT_DIR / "test_row_audit.csv",
    index=False
)

# --------------------------------------------------
# 11. Save audit summary
# --------------------------------------------------

summary = {

    "Original Test Records": total_records,

    "Missing Records": missing_records,

    "Processed Test Records": len(y_test),

    "Training Overlap":
        int(train_overlap_mask.sum()),

    "Validation Overlap":
        int(val_overlap_mask.sum()),

    "Combined Development Overlap":
        int(overlap_mask.sum()),

    "Duplicate Test Patterns":
        int(duplicate_mask.sum()),

    "Conflicting Feature Patterns":
        len(conflict_keys),

    "Conflicting Rows":
        int(conflict_mask.sum()),

    "Clean Test Records":
        len(y_test_clean),

    "Removed Processed Records":
        len(y_test) - len(y_test_clean),

    "Features": X_test.shape[1],

    "Official Test Diseases":
        len(np.unique(y_test)),

    "Clean Test Diseases":
        len(np.unique(y_test_clean)),

    "Unknown Encoded Features":
        len(unknown_features),

    "Test Retention Rate":
        len(y_test_clean) / len(y_test)
}

pd.DataFrame(
    [summary]
).to_csv(
    TEST_OUTPUT_DIR / "test_dataset_audit.csv",
    index=False
)

with open(
    TEST_OUTPUT_DIR / "unknown_test_features.json",
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        sorted(unknown_features),
        file,
        indent=4
    )

# --------------------------------------------------
# 12. Final summary
# --------------------------------------------------

elapsed = time.perf_counter() - start_time

print("\n" + "=" * 60)
print("FINAL TEST DATA PREPARATION SUMMARY")
print("=" * 60)

for key, value in summary.items():

    print(f"{key}: {value}")

print(
    f"\nExecution time: {elapsed:.2f} seconds"
)

print("\nOfficial test dataset saved.")
print("Clean test dataset saved.")
print("Test leakage audit saved.")
print("Disease distribution saved.")
print("Source row indices saved.")

print("\nResults directory:")
print(TEST_OUTPUT_DIR)

print("\nNOTE:")
print("Existing encoders were reused.")
print("No models were retrained.")
print("No test predictions were generated.")
print("Exact feature overlap was audited.")
print("Clinical reliability is not established.")

print("\n" + "=" * 60)
print("FINAL TEST DATA PREPARATION COMPLETED")
print("=" * 60)
