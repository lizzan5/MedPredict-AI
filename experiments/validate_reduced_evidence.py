
import sys
import re
import time
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from scipy import sparse

from sklearn.metrics import (
    accuracy_score,
    f1_score,
)

# ========================================
# CONFIGURATION
# ========================================

BASE_DIR = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(BASE_DIR))

OUTPUT_DIR = (
    BASE_DIR
    / "experiments"
    / "outputs"
)

MODEL_DIR = BASE_DIR / "models_v2"

RESULT_DIR = OUTPUT_DIR / "reduced_evidence"

RESULT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

RANDOM_STATE = 42

EVIDENCE_LEVELS = [
    1, 2, 3, 4, 5, 7, 10, "all"
]

MIN_TOP_SCORE = 0.60
MIN_SCORE_MARGIN = 0.20
MIN_MODEL_AGREEMENT = 0.80
MAX_NORMALIZED_ENTROPY = 0.50

MINIMUM_OPTIONS = [3, 5]

start_time = time.perf_counter()

print("=" * 70)
print("MEDPREDICT AI V2")
print("REDUCED EVIDENCE VALIDATION")
print("=" * 70)


# ========================================
# LOAD CLEAN VALIDATION DATA
# ========================================

print("\nLoading validation dataset...")

X_val = sparse.load_npz(
    OUTPUT_DIR / "X_val_clean.npz"
).tocsr()

y_val = np.load(
    OUTPUT_DIR / "y_val_clean.npy"
)

vectorizer = joblib.load(
    MODEL_DIR / "vectorizer.pkl"
)

label_encoder = joblib.load(
    MODEL_DIR / "label_encoder.pkl"
)

feature_names = np.asarray(
    vectorizer.get_feature_names_out()
)

n_classes = len(label_encoder.classes_)

assert X_val.shape[0] == len(y_val)
assert X_val.shape[1] == len(feature_names)

print("Validation records:", X_val.shape[0])
print("Encoded features:", X_val.shape[1])
print("Disease classes:", n_classes)


# ========================================
# LOAD ENSEMBLE CONFIGURATION
# ========================================

with open(
    MODEL_DIR / "best_ensemble_config.json",
    encoding="utf-8"
) as file:

    ensemble_config = json.load(file)


MODEL_FILES = {
    "Logistic Regression":
        "logistic_regression.pkl",

    "Tuned Logistic Regression":
        "tuned_logistic_regression.pkl",

    "Random Forest":
        "random_forest.pkl",

    "LightGBM":
        "lightgbm.pkl",

    "Tuned LightGBM":
        "tuned_lightgbm.pkl",
}

model_names = ensemble_config["models"]

weights = np.asarray(
    ensemble_config["weights"],
    dtype=np.float64
)

assert len(model_names) == len(weights)
assert np.isclose(weights.sum(), 1.0)
assert np.all(weights >= 0)

models = {}

print("\nLoading ensemble models...")

for name in model_names:

    if name not in MODEL_FILES:
        raise ValueError(
            f"Unexpected model name: {name}"
        )

    model = joblib.load(
        MODEL_DIR / MODEL_FILES[name]
    )

    if name == "Random Forest":
        model.n_jobs = 1

    assert np.array_equal(
        model.classes_,
        np.arange(n_classes)
    ), f"Class mismatch: {name}"

    models[name] = model

    print(f"Loaded: {name}")

print("Ensemble weights:", weights)


# ========================================
# IDENTIFY EVIDENCE FEATURE GROUPS
# ========================================

feature_groups = {}

demographic_indices = set()

for index, feature in enumerate(feature_names):

    match = re.match(
        r"^(E_\d+)(?:_|$)",
        feature
    )

    if match:

        group = match.group(1)

        feature_groups[index] = group

    else:

        if (
            feature.upper() == "AGE"
            or feature.startswith("SEX_")
        ):
            demographic_indices.add(index)

        else:
            raise ValueError(
                f"Unexpected feature: {feature}"
            )

print(
    "\nEvidence groups:",
    len(set(feature_groups.values()))
)

print(
    "Demographic features:",
    len(demographic_indices)
)


# ========================================
# GENERATE REPRODUCIBLE EVIDENCE ORDER
# ========================================

rng = np.random.default_rng(
    RANDOM_STATE
)

row_group_orders = []

original_counts = []

for row_index in range(X_val.shape[0]):

    row = X_val.getrow(row_index)

    groups = sorted({
        feature_groups[index]

        for index, value in zip(
            row.indices,
            row.data
        )

        if value != 0
        and index in feature_groups
    })

    shuffled = rng.permutation(
        groups
    ).tolist()

    row_group_orders.append(shuffled)

    original_counts.append(len(groups))

original_counts = np.asarray(
    original_counts
)

print(
    "Mean original evidence groups:",
    round(original_counts.mean(), 2)
)


# ========================================
# MASK EVIDENCE
# ========================================

def mask_evidence(level):

    if level == "all":

        return (
            X_val.copy(),
            original_counts.copy()
        )

    rows = []
    columns = []
    values = []

    retained_counts = []

    for row_index in range(X_val.shape[0]):

        row = X_val.getrow(row_index)

        retained_groups = set(
            row_group_orders[row_index][:level]
        )

        retained_counts.append(
            len(retained_groups)
        )

        for index, value in zip(
            row.indices,
            row.data
        ):

            if value == 0:
                continue

            if index in demographic_indices:

                keep = True

            else:

                keep = (
                    feature_groups.get(index)
                    in retained_groups
                )

            if keep:

                rows.append(row_index)
                columns.append(index)
                values.append(value)

    masked = sparse.csr_matrix(
        (
            np.asarray(
                values,
                dtype=np.float32
            ),
            (rows, columns)
        ),
        shape=X_val.shape
    )

    return (
        masked,
        np.asarray(retained_counts)
    )


# ========================================
# ENSEMBLE INFERENCE
# ========================================

def ensemble_predict(X):

    combined = np.zeros(
        (X.shape[0], n_classes),
        dtype=np.float64
    )

    individual_predictions = []

    dense_frame = None

    for name, weight in zip(
        model_names,
        weights
    ):

        model = models[name]

        if "LightGBM" in name:

            if dense_frame is None:

                dense_frame = pd.DataFrame(
                    X.toarray(),
                    columns=feature_names
                )

            probabilities = model.predict_proba(
                dense_frame
            )

        else:

            probabilities = model.predict_proba(
                X
            )

        probabilities = np.asarray(
            probabilities,
            dtype=np.float64
        )

        combined += weight * probabilities

        individual_predictions.append(
            probabilities.argmax(axis=1)
        )

    assert np.all(
        np.isfinite(combined)
    )

    assert np.allclose(
        combined.sum(axis=1),
        1.0,
        atol=1e-5
    )

    return (
        combined,
        np.asarray(individual_predictions)
    )


# ========================================
# UNCERTAINTY METRICS
# ========================================

def calculate_uncertainty(
    probabilities,
    individual_predictions
):

    predicted = probabilities.argmax(
        axis=1
    )

    sorted_probabilities = np.sort(
        probabilities,
        axis=1
    )

    top_score = sorted_probabilities[:, -1]

    margin = (
        sorted_probabilities[:, -1]
        - sorted_probabilities[:, -2]
    )

    agreement = (
        individual_predictions
        == predicted[None, :]
    ).mean(axis=0)

    safe_probabilities = np.clip(
        probabilities,
        1e-12,
        1.0
    )

    entropy = -np.sum(
        probabilities
        * np.log(safe_probabilities),
        axis=1
    ) / np.log(n_classes)

    return (
        predicted,
        top_score,
        margin,
        agreement,
        entropy
    )


# ========================================
# EVALUATE EACH EVIDENCE LEVEL
# ========================================

results = []

for level in EVIDENCE_LEVELS:

    experiment_start = time.perf_counter()

    print("\n" + "-" * 70)
    print("Evidence level:", level)
    print("-" * 70)

    X_masked, retained_counts = mask_evidence(
        level
    )

    probabilities, individual = ensemble_predict(
        X_masked
    )

    (
        predicted,
        top_score,
        margin,
        agreement,
        entropy
    ) = calculate_uncertainty(
        probabilities,
        individual
    )

    correct = predicted == y_val

    accuracy = accuracy_score(
        y_val,
        predicted
    )

    macro_f1 = f1_score(
        y_val,
        predicted,
        labels=np.arange(n_classes),
        average="macro",
        zero_division=0
    )

    top3_indices = np.argsort(
        probabilities,
        axis=1
    )[:, -3:]

    top3_accuracy = np.mean(
        np.any(
            top3_indices == y_val[:, None],
            axis=1
        )
    )

    quality_checks = (
        (top_score >= MIN_TOP_SCORE)
        & (margin >= MIN_SCORE_MARGIN)
        & (agreement >= MIN_MODEL_AGREEMENT)
        & (entropy <= MAX_NORMALIZED_ENTROPY)
    )

    print(
        f"Mean retained groups: "
        f"{retained_counts.mean():.2f}"
    )

    print(
        f"Overall accuracy: "
        f"{accuracy * 100:.4f}%"
    )

    print(
        f"Macro F1: "
        f"{macro_f1 * 100:.4f}%"
    )

    print(
        f"Top-3 accuracy: "
        f"{top3_accuracy * 100:.4f}%"
    )

    # Compare both minimum requirements

    for minimum in MINIMUM_OPTIONS:

        accepted = (
            (retained_counts >= minimum)
            & quality_checks
        )

        accepted_count = int(
            accepted.sum()
        )

        rejected_count = int(
            len(y_val) - accepted_count
        )

        correct_accepted = int(
            (accepted & correct).sum()
        )

        incorrect_accepted = int(
            (accepted & ~correct).sum()
        )

        coverage = accepted.mean()

        accepted_accuracy = (
            correct_accepted / accepted_count

            if accepted_count > 0

            else None
        )

        error_rate = (
            incorrect_accepted / len(y_val)
        )

        result = {
            "evidence_level": level,

            "minimum_required": minimum,

            "records": len(y_val),

            "mean_retained_evidence":
                float(retained_counts.mean()),

            "exact_requested_count_records":
                int(
                    (retained_counts == level).sum()
                )
                if level != "all"
                else None,

            "overall_accuracy": float(accuracy),

            "macro_f1": float(macro_f1),

            "top3_accuracy": float(top3_accuracy),

            "accepted_predictions": accepted_count,

            "withheld_predictions": rejected_count,

            "coverage": float(coverage),

            "accepted_accuracy": accepted_accuracy,

            "correct_accepted": correct_accepted,

            "incorrect_accepted": incorrect_accepted,

            "incorrect_accepted_rate":
                float(error_rate),
        }

        results.append(result)

        print(
            f"\nMinimum requirement: {minimum}"
        )

        print(
            f"Accepted predictions: "
            f"{accepted_count:,}"
        )

        print(
            f"Withheld predictions: "
            f"{rejected_count:,}"
        )

        print(
            f"Coverage: "
            f"{coverage * 100:.4f}%"
        )

        if accepted_accuracy is not None:

            print(
                f"Accepted accuracy: "
                f"{accepted_accuracy * 100:.4f}%"
            )

        else:

            print("Accepted accuracy: N/A")

        print(
            f"Incorrect accepted predictions: "
            f"{incorrect_accepted:,}"
        )

    elapsed = (
        time.perf_counter()
        - experiment_start
    )

    print(
        f"\nExperiment time: {elapsed:.2f}s"
    )


# ========================================
# SAVE RESULTS
# ========================================

results_df = pd.DataFrame(results)

csv_path = (
    RESULT_DIR
    / "reduced_evidence_validation.csv"
)

results_df.to_csv(
    csv_path,
    index=False
)

json_path = (
    RESULT_DIR
    / "reduced_evidence_validation.json"
)

report = {
    "dataset": "DDXPlus clean validation",
    "data_type": "Simulated",
    "random_state": RANDOM_STATE,
    "calibration_enabled": False,
    "thresholds_validated": False,
    "evidence_levels": EVIDENCE_LEVELS,
    "minimum_options": MINIMUM_OPTIONS,
    "results": results,
}

with open(
    json_path,
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        report,
        file,
        indent=4,
        allow_nan=False
    )


# ========================================
# FINAL SUMMARY
# ========================================

print("\n" + "=" * 70)
print("FINAL VALIDATION SUMMARY")
print("=" * 70)

summary_columns = [
    "evidence_level",
    "minimum_required",
    "overall_accuracy",
    "coverage",
    "accepted_accuracy",
    "incorrect_accepted",
]

summary = results_df[
    summary_columns
].copy()

for column in [
    "overall_accuracy",
    "coverage",
    "accepted_accuracy",
]:

    summary[column] = (
        summary[column] * 100
    ).round(4)

print(
    summary.to_string(
        index=False,
        na_rep="N/A"
    )
)

print("\nResults saved:")
print(csv_path)
print(json_path)

print(
    "\nTotal execution time:",
    round(
        time.perf_counter() - start_time,
        2
    ),
    "seconds"
)

print(
    "\nVALIDATION EXPERIMENT COMPLETED"
)

print(
    "Research benchmark only. "
    "No clinical reliability established."
)
