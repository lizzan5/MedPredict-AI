
import pandas as pd
import numpy as np
import json
import ast
import joblib

from pathlib import Path
from scipy.sparse import save_npz
from sklearn.feature_extraction import DictVectorizer
from sklearn.preprocessing import LabelEncoder

# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "dataset" / "ddxplus"
OUTPUT_DIR = BASE_DIR / "experiments" / "outputs"
MODEL_DIR = BASE_DIR / "models_v2"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
MODEL_DIR.mkdir(parents=True, exist_ok=True)

# Initial sample sizes
TRAIN_SIZE = 100000
VAL_SIZE = 20000

# Load metadata
with open(
    DATA_DIR / "release_evidences.json",
    encoding="utf-8"
) as file:
    evidence_metadata = json.load(file)

with open(
    DATA_DIR / "release_conditions.json",
    encoding="utf-8"
) as file:
    conditions = json.load(file)


# Convert one patient into numerical features
def encode_patient(age, sex, raw_evidences):

    features = {
        "AGE": float(age),
        f"SEX_{sex}": 1.0
    }

    patient_evidences = ast.literal_eval(raw_evidences)

    for item in patient_evidences:

        evidence_id, separator, value = item.partition("_@_")

        if evidence_id not in evidence_metadata:
            raise ValueError(
                f"Unknown evidence: {evidence_id}"
            )

        metadata = evidence_metadata[evidence_id]
        evidence_type = metadata["data_type"]

        # Binary evidence
        if evidence_type == "B":

            if separator:
                raise ValueError(f"Invalid binary evidence: {item}")

            features[evidence_id] = 1.0

        # Categorical and multi-choice evidence
        elif evidence_type in ["C", "M"]:

            if not separator:
                raise ValueError(f"Missing evidence value: {item}")

            allowed_values = {
                str(v)
                for v in metadata["possible-values"]
            }

            if value not in allowed_values:
                raise ValueError(f"Invalid evidence value: {item}")

            feature_name = f"{evidence_id}_{value}"
            features[feature_name] = 1.0

        else:
            raise ValueError(f"Unknown evidence type: {evidence_type}")

    return features


# Build feature dictionaries
def prepare_features(df):

    records = []

    for row in df.itertuples(index=False):

        features = encode_patient(
            row.AGE,
            row.SEX,
            row.EVIDENCES
        )

        records.append(features)

    return records


def main():

    print("=" * 60)
    print("DDXPLUS PREPROCESSING")
    print("=" * 60)

    columns = [
        "AGE",
        "SEX",
        "EVIDENCES",
        "PATHOLOGY"
    ]

    print("\nLoading training dataset...")

    train_df = pd.read_csv(
        DATA_DIR / "release_train_patients.csv",
        usecols=columns,
        nrows=TRAIN_SIZE
    )

    print("Loading validation dataset...")

    val_df = pd.read_csv(
        DATA_DIR / "release_validate_patients.csv",
        usecols=columns,
        nrows=VAL_SIZE
    )

    print("\nOriginal training shape:", train_df.shape)
    print("Original validation shape:", val_df.shape)

    # Remove missing records
    train_df = train_df.dropna()
    val_df = val_df.dropna()

    # Remove duplicate training records
    train_df = train_df.drop_duplicates()

    print("\nCleaned training shape:", train_df.shape)
    print("Validation shape:", val_df.shape)

    # Encode patient features
    print("\nEncoding training features...")
    train_features = prepare_features(train_df)

    print("Encoding validation features...")
    val_features = prepare_features(val_df)

    # Convert dictionaries into sparse matrices
    vectorizer = DictVectorizer(
        sparse=True,
        dtype=np.float32
    )

    X_train = vectorizer.fit_transform(train_features)
    X_val = vectorizer.transform(val_features)

    # Encode target diseases
    label_encoder = LabelEncoder()

    y_train = label_encoder.fit_transform(
        train_df["PATHOLOGY"]
    )

    unseen = set(val_df["PATHOLOGY"]) - set(
        label_encoder.classes_
    )

    if unseen:
        raise ValueError(
            f"Unseen validation diseases: {unseen}"
        )

    y_val = label_encoder.transform(
        val_df["PATHOLOGY"]
    )

    print("\n" + "=" * 60)
    print("PROCESSED DATASET")
    print("=" * 60)

    print("X_train:", X_train.shape)
    print("X_val:", X_val.shape)
    print("y_train:", y_train.shape)
    print("y_val:", y_val.shape)

    print("\nNumber of features:", X_train.shape[1])
    print("Number of training diseases:",
          len(label_encoder.classes_))

    print("\nFirst 20 feature names:")
    print(vectorizer.get_feature_names_out()[:20])

    # Save sparse feature matrices
    save_npz(
        OUTPUT_DIR / "X_train.npz",
        X_train
    )

    save_npz(
        OUTPUT_DIR / "X_val.npz",
        X_val
    )

    # Save target labels
    np.save(
        OUTPUT_DIR / "y_train.npy",
        y_train
    )

    np.save(
        OUTPUT_DIR / "y_val.npy",
        y_val
    )

    # Save preprocessing objects
    joblib.dump(
        vectorizer,
        MODEL_DIR / "vectorizer.pkl"
    )

    joblib.dump(
        label_encoder,
        MODEL_DIR / "label_encoder.pkl"
    )

    print("\nProcessed datasets saved successfully.")
    print("Vectorizer saved successfully.")
    print("Label encoder saved successfully.")

    print("\n" + "=" * 60)
    print("PREPROCESSING COMPLETED")
    print("=" * 60)


if __name__ == "__main__":
    main()
