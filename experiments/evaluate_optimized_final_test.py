
import os
import gc
import json
import time

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import joblib
import numpy as np
import pandas as pd

from pathlib import Path
from scipy.sparse import load_npz

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    log_loss,
    confusion_matrix,
    classification_report
)


# --------------------------------------------------
# 1. Configuration
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = BASE_DIR / "experiments" / "outputs"

TEST_DIR = DATA_DIR / "final_test"

MODEL_DIR = (
    BASE_DIR / "backend" / "assets_v2" / "models"
)

OUTPUT_DIR = DATA_DIR / "optimized_final_test"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OPTIMIZED_RF = (
    DATA_DIR
    / "random_forest_optimization"
    / "random_forest_75.pkl"
)

BATCH_SIZE = 1000

MODEL_NAME = "Optimized Five-Model Ensemble"

experiment_start = time.perf_counter()

print("=" * 70)
print("MEDPREDICT AI - OPTIMIZED FINAL TEST EVALUATION")
print("=" * 70)


# --------------------------------------------------
# 2. Load clean official test dataset
# --------------------------------------------------

print("\nLoading clean official test dataset...")

X_test = load_npz(
    TEST_DIR / "X_test_clean.npz"
).tocsr().astype(np.float32)

y_test = np.load(
    TEST_DIR / "y_test_clean.npy"
)

vectorizer = joblib.load(
    MODEL_DIR / "vectorizer.pkl"
)

label_encoder = joblib.load(
    MODEL_DIR / "label_encoder.pkl"
)

feature_names = vectorizer.get_feature_names_out()

disease_names = label_encoder.classes_

classes = np.arange(len(disease_names))

N_RECORDS = X_test.shape[0]

N_CLASSES = len(classes)

assert N_RECORDS == 133437
assert X_test.shape[1] == 509
assert N_CLASSES == 49
assert len(y_test) == N_RECORDS

print("Clean test records:", N_RECORDS)
print("Encoded features:", X_test.shape[1])
print("Disease categories:", N_CLASSES)
print("Random Forest trees: 75")
print("Calibration: DISABLED")


# --------------------------------------------------
# 3. Load ensemble configuration
# --------------------------------------------------

with open(
    MODEL_DIR / "best_ensemble_config.json",
    "r",
    encoding="utf-8"
) as file:

    config = json.load(file)

weights = dict(zip(
    config["models"],
    config["weights"]
))

MODEL_FILES = {

    "Logistic Regression":
        MODEL_DIR / "logistic_regression.pkl",

    "Tuned Logistic Regression":
        MODEL_DIR / "tuned_logistic_regression.pkl",

    "Random Forest":
        OPTIMIZED_RF,

    "LightGBM":
        MODEL_DIR / "lightgbm.pkl",

    "Tuned LightGBM":
        MODEL_DIR / "tuned_lightgbm.pkl"
}

assert set(weights) == set(MODEL_FILES)

assert np.isclose(sum(weights.values()), 1.0)

print("\nEnsemble configuration:")

for name, weight in weights.items():

    print(f"{name}: {weight:.2f}")


# --------------------------------------------------
# 4. Batched probability prediction
# --------------------------------------------------

def predict_probabilities(model, name):

    if not np.array_equal(
        model.classes_,
        classes
    ):

        raise ValueError(
            f"Class mismatch: {name}"
        )

    outputs = []

    for start in range(
        0,
        N_RECORDS,
        BATCH_SIZE
    ):

        batch = X_test[
            start:start + BATCH_SIZE
        ]

        if "LightGBM" in name:

            batch = pd.DataFrame(

                batch.toarray().astype(
                    np.float32
                ),

                columns=feature_names
            )

        probabilities = model.predict_proba(
            batch
        )

        outputs.append(probabilities)

    probabilities = np.vstack(outputs)

    assert probabilities.shape == (
        N_RECORDS,
        N_CLASSES
    )

    assert np.isfinite(probabilities).all()

    assert np.all(probabilities >= 0)

    row_sums = probabilities.sum(
        axis=1,
        keepdims=True
    )

    assert np.all(row_sums > 0)

    probabilities /= row_sums

    return probabilities


# --------------------------------------------------
# 5. Evaluate individual models
# --------------------------------------------------

combined_probabilities = np.zeros(

    (N_RECORDS, N_CLASSES),

    dtype=np.float64
)

component_predictions = []

component_results = []

for name, model_path in MODEL_FILES.items():

    print("\n" + "=" * 70)
    print("EVALUATING:", name)
    print("=" * 70)

    start = time.perf_counter()

    model = joblib.load(model_path)

    if hasattr(model, "n_jobs"):

        model.n_jobs = 1

    if name == "Random Forest":

        model.verbose = 0

        assert len(
            model.estimators_
        ) == 75

    probabilities = predict_probabilities(
        model,
        name
    )

    predictions = np.argmax(
        probabilities,
        axis=1
    )

    combined_probabilities += (

        weights[name] * probabilities
    )

    component_predictions.append(
        predictions
    )

    elapsed = time.perf_counter() - start

    result = {

        "model": name,

        "accuracy": float(
            accuracy_score(
                y_test,
                predictions
            )
        ),

        "macro_f1": float(
            f1_score(
                y_test,
                predictions,
                average="macro",
                zero_division=0
            )
        ),

        "log_loss": float(
            log_loss(
                y_test,
                probabilities,
                labels=classes
            )
        ),

        "incorrect_predictions": int(
            np.sum(predictions != y_test)
        ),

        "evaluation_seconds": elapsed
    }

    component_results.append(result)

    print(
        f"Accuracy: "
        f"{result['accuracy']:.4%}"
    )

    print(
        f"Macro F1: "
        f"{result['macro_f1']:.4%}"
    )

    print(
        f"Log loss: "
        f"{result['log_loss']:.6f}"
    )

    print(
        "Incorrect predictions:",
        result["incorrect_predictions"]
    )

    print(
        f"Evaluation time: "
        f"{elapsed:.2f} seconds"
    )

    del model
    del probabilities

    gc.collect()


# --------------------------------------------------
# 6. Final ensemble predictions
# --------------------------------------------------

combined_probabilities /= (

    combined_probabilities.sum(
        axis=1,
        keepdims=True
    )
)

y_pred = np.argmax(
    combined_probabilities,
    axis=1
)

correct = y_pred == y_test

rankings = np.argsort(
    -combined_probabilities,
    axis=1,
    kind="stable"
)

top3_accuracy = np.mean(

    np.any(
        rankings[:, :3]
        == y_test[:, None],
        axis=1
    )
)

top5_accuracy = np.mean(

    np.any(
        rankings[:, :5]
        == y_test[:, None],
        axis=1
    )
)


# --------------------------------------------------
# 7. Calculate final metrics
# --------------------------------------------------

accuracy = accuracy_score(
    y_test,
    y_pred
)

macro_precision = precision_score(
    y_test,
    y_pred,
    average="macro",
    zero_division=0
)

macro_recall = recall_score(
    y_test,
    y_pred,
    average="macro",
    zero_division=0
)

macro_f1 = f1_score(
    y_test,
    y_pred,
    average="macro",
    zero_division=0
)

weighted_f1 = f1_score(
    y_test,
    y_pred,
    average="weighted",
    zero_division=0
)

ensemble_log_loss = log_loss(

    y_test,

    combined_probabilities,

    labels=classes
)

correct_predictions = int(correct.sum())

incorrect_predictions = int(
    (~correct).sum()
)


# --------------------------------------------------
# 8. Probability quality metrics
# --------------------------------------------------

confidence = combined_probabilities.max(
    axis=1
)

high_confidence_errors = int(

    np.sum(
        (confidence >= 0.90)
        & ~correct
    )
)

# Multiclass Brier score
# Sum squared probability error across classes.

true_probabilities = combined_probabilities[
    np.arange(N_RECORDS),
    y_test
]

brier_score = np.mean(

    np.sum(
        combined_probabilities ** 2,
        axis=1
    )

    - 2 * true_probabilities

    + 1
)


# Expected Calibration Error: 15 equal-width bins

ece = 0.0

bin_edges = np.linspace(
    0,
    1,
    16
)

for index in range(15):

    lower = bin_edges[index]

    upper = bin_edges[index + 1]

    if index == 14:

        mask = (
            (confidence >= lower)
            & (confidence <= upper)
        )

    else:

        mask = (
            (confidence >= lower)
            & (confidence < upper)
        )

    if mask.any():

        bin_accuracy = correct[mask].mean()

        bin_confidence = confidence[mask].mean()

        ece += (

            mask.mean()

            * abs(
                bin_accuracy
                - bin_confidence
            )
        )


# --------------------------------------------------
# 9. Simulated uncertainty safeguards
# --------------------------------------------------

import re

evidence_groups = {}

for index, feature in enumerate(feature_names):

    match = re.match(
        r"^(E_\d+)(?:_|$)",
        str(feature)
    )

    if match:

        evidence_groups[index] = match.group(1)

X_test.eliminate_zeros()

active_counts = np.zeros(
    N_RECORDS,
    dtype=np.int32
)

for row in range(N_RECORDS):

    start = X_test.indptr[row]

    end = X_test.indptr[row + 1]

    indices = X_test.indices[start:end]

    groups = {

        evidence_groups[index]

        for index in indices

        if index in evidence_groups
    }

    active_counts[row] = len(groups)

component_predictions = np.column_stack(
    component_predictions
)

agreement = np.mean(

    component_predictions
    == y_pred[:, None],

    axis=1
)

sorted_probabilities = np.sort(
    combined_probabilities,
    axis=1
)

score_margin = (

    sorted_probabilities[:, -1]

    - sorted_probabilities[:, -2]
)

entropy = -np.sum(

    combined_probabilities

    * np.log(
        np.clip(
            combined_probabilities,
            1e-15,
            1.0
        )
    ),

    axis=1

) / np.log(N_CLASSES)

accepted = (

    (active_counts >= 5)

    & (confidence >= 0.60)

    & (score_margin >= 0.20)

    & (agreement >= 0.80)

    & (entropy <= 0.50)
)

accepted_count = int(accepted.sum())

incorrect_accepted = int(

    np.sum(accepted & ~correct)
)

correct_accepted = int(

    np.sum(accepted & correct)
)

coverage = float(accepted.mean())

accepted_accuracy = (

    correct_accepted / accepted_count

    if accepted_count > 0

    else None
)


# --------------------------------------------------
# 10. Disease-wise classification report
# --------------------------------------------------

report = classification_report(

    y_test,

    y_pred,

    labels=classes,

    target_names=disease_names,

    output_dict=True,

    zero_division=0
)

disease_results = []

for disease in disease_names:

    metrics = report[disease]

    disease_results.append({

        "disease": str(disease),

        "precision": metrics["precision"],

        "recall": metrics["recall"],

        "f1_score": metrics["f1-score"],

        "support": int(metrics["support"])
    })

disease_df = pd.DataFrame(
    disease_results
)

disease_df = disease_df.sort_values(
    "recall"
)

disease_df.to_csv(

    OUTPUT_DIR / "disease_performance.csv",

    index=False
)


# --------------------------------------------------
# 11. Save confusion matrix
# --------------------------------------------------

matrix = confusion_matrix(

    y_test,

    y_pred,

    labels=classes
)

matrix_df = pd.DataFrame(

    matrix,

    index=disease_names,

    columns=disease_names
)

matrix_df.to_csv(

    OUTPUT_DIR / "confusion_matrix.csv"
)

np.save(

    OUTPUT_DIR / "confusion_matrix.npy",

    matrix
)


# --------------------------------------------------
# 12. Final model report
# --------------------------------------------------

final_result = {

    "model": MODEL_NAME,

    "dataset": "DDXPlus",

    "data_type": "Synthetic",

    "test_records": N_RECORDS,

    "encoded_features": X_test.shape[1],

    "disease_categories": N_CLASSES,

    "random_forest_trees": 75,

    "ensemble_components": 5,

    "weights": weights,

    "calibrated": False,

    "accuracy": float(accuracy),

    "macro_precision": float(
        macro_precision
    ),

    "macro_recall": float(
        macro_recall
    ),

    "macro_f1": float(macro_f1),

    "weighted_f1": float(weighted_f1),

    "top3_accuracy": float(
        top3_accuracy
    ),

    "top5_accuracy": float(
        top5_accuracy
    ),

    "log_loss": float(
        ensemble_log_loss
    ),

    "brier_score": float(
        brier_score
    ),

    "ece": float(ece),

    "correct_predictions": correct_predictions,

    "incorrect_predictions": incorrect_predictions,

    "high_confidence_errors": high_confidence_errors,

    "uncertainty": {

        "policy": "Simulated backend thresholds",

        "thresholds_validated": False,

        "coverage": coverage,

        "accepted_accuracy": accepted_accuracy,

        "accepted_predictions": accepted_count,

        "correct_accepted": correct_accepted,

        "incorrect_accepted": incorrect_accepted,

        "withheld_predictions":
            N_RECORDS - accepted_count
    },

    "component_results": component_results,

    "weakest_diseases": disease_df.head(
        10
    ).to_dict(orient="records"),

    "limitations": [

        "Synthetic benchmark data only.",

        "Not clinically validated.",

        "Previously used comparative test dataset.",

        "Calibration disabled.",

        "Uncertainty policy simulated.",

        "No candidate selection or tuning on test data."
    ]
}

with open(

    OUTPUT_DIR / "optimized_test_report.json",

    "w",

    encoding="utf-8"

) as file:

    json.dump(

        final_result,

        file,

        indent=4,

        allow_nan=False
    )

pd.DataFrame(
    component_results
).to_csv(

    OUTPUT_DIR / "component_comparison.csv",

    index=False
)

np.save(

    OUTPUT_DIR / "ensemble_probabilities.npy",

    combined_probabilities
)

np.save(

    OUTPUT_DIR / "ensemble_predictions.npy",

    y_pred
)


# --------------------------------------------------
# 13. Display final results
# --------------------------------------------------

print("\n" + "=" * 70)
print("FINAL OPTIMIZED ENSEMBLE TEST RESULTS")
print("=" * 70)

print("Test records:", N_RECORDS)

print("Random Forest trees: 75")

print("Ensemble components: 5")

print(f"Accuracy: {accuracy:.4%}")

print(
    f"Macro precision: "
    f"{macro_precision:.4%}"
)

print(
    f"Macro recall: "
    f"{macro_recall:.4%}"
)

print(f"Macro F1: {macro_f1:.4%}")

print(
    f"Weighted F1: "
    f"{weighted_f1:.4%}"
)

print(
    f"Top-3 accuracy: "
    f"{top3_accuracy:.4%}"
)

print(
    f"Top-5 accuracy: "
    f"{top5_accuracy:.4%}"
)

print(
    f"Log loss: "
    f"{ensemble_log_loss:.6f}"
)

print(
    f"Brier score: "
    f"{brier_score:.6f}"
)

print(f"ECE (15 bins): {ece:.4%}")

print(
    "Correct predictions:",
    correct_predictions
)

print(
    "Incorrect predictions:",
    incorrect_predictions
)

print(
    "High-confidence errors:",
    high_confidence_errors
)

print("\n" + "=" * 70)
print("SIMULATED UNCERTAINTY RESULTS")
print("=" * 70)

print(f"Coverage: {coverage:.4%}")

if accepted_accuracy is not None:

    print(
        f"Accepted accuracy: "
        f"{accepted_accuracy:.4%}"
    )

else:

    print("Accepted accuracy: N/A")

print(
    "Accepted predictions:",
    accepted_count
)

print(
    "Correct accepted:",
    correct_accepted
)

print(
    "Incorrect accepted:",
    incorrect_accepted
)

print(
    "Withheld predictions:",
    N_RECORDS - accepted_count
)

print("\n" + "=" * 70)
print("10 WEAKEST DISEASE CATEGORIES")
print("=" * 70)

print(
    disease_df.head(10).to_string(
        index=False
    )
)

elapsed = time.perf_counter() - experiment_start

print(
    f"\nTotal evaluation time: "
    f"{elapsed:.2f} seconds"
)

print("\nResults saved to:", OUTPUT_DIR)

print("\nOriginal production model preserved.")
print("No model retraining performed.")
print("No test-based model tuning performed.")
print("Calibration disabled.")
print("Synthetic benchmark only.")

print("\n" + "=" * 70)
print("FINAL TEST EVALUATION COMPLETED")
print("=" * 70)
