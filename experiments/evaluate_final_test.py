
import gc
import json
import time
import joblib
import numpy as np
import pandas as pd

from pathlib import Path

from scipy.sparse import load_npz
from scipy.special import softmax

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    log_loss,
    top_k_accuracy_score,
    classification_report,
    confusion_matrix
)

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import seaborn as sns

# --------------------------------------------------
# Project paths
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_DIR = BASE_DIR / "models_v2"

OUTPUT_DIR = BASE_DIR / "experiments" / "outputs"

TEST_DIR = OUTPUT_DIR / "final_test"

RESULT_DIR = TEST_DIR / "evaluation"

PROBABILITY_DIR = RESULT_DIR / "probabilities"

RESULT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

PROBABILITY_DIR.mkdir(
    parents=True,
    exist_ok=True
)

BATCH_SIZE = 5000
N_BINS = 15

start_time = time.perf_counter()

print("=" * 60)
print("MEDPREDICT AI V2 - FINAL INDEPENDENT EVALUATION")
print("=" * 60)

# --------------------------------------------------
# 1. Load official test data
# --------------------------------------------------

X_test = load_npz(
    TEST_DIR / "X_test.npz"
).tocsr()

y_test = np.load(
    TEST_DIR / "y_test.npy"
)

clean_indices = np.load(
    TEST_DIR / "clean_test_indices.npy"
)

y_clean = np.load(
    TEST_DIR / "y_test_clean.npy"
)

vectorizer = joblib.load(
    MODEL_DIR / "vectorizer.pkl"
)

label_encoder = joblib.load(
    MODEL_DIR / "label_encoder.pkl"
)

feature_names = (
    vectorizer.get_feature_names_out().tolist()
)

disease_names = label_encoder.classes_

classes = np.arange(
    len(disease_names)
)

assert X_test.shape[0] == len(y_test)

assert X_test.shape[1] == len(feature_names)

assert np.array_equal(
    y_test[clean_indices],
    y_clean
)

assert len(np.unique(clean_indices)) == len(clean_indices)

assert np.isfinite(X_test.data).all()

print("\nOfficial test records:", len(y_test))

print("Clean test records:", len(y_clean))

print("Features:", len(feature_names))

print("Disease categories:", len(classes))

# --------------------------------------------------
# 2. Load frozen ensemble and calibration settings
# --------------------------------------------------

with open(
    MODEL_DIR / "best_ensemble_config.json",
    "r",
    encoding="utf-8"
) as file:

    ensemble_config = json.load(file)

with open(
    MODEL_DIR / "calibration_config.json",
    "r",
    encoding="utf-8"
) as file:

    calibration_config = json.load(file)

assert ensemble_config["classes"] == disease_names.tolist()

assert calibration_config["classes"] == disease_names.tolist()

# --------------------------------------------------
# 3. Define individual models
# --------------------------------------------------

model_files = {

    "Logistic Regression":
        "logistic_regression.pkl",

    "Tuned Logistic Regression":
        "tuned_logistic_regression.pkl",

    "Random Forest":
        "random_forest.pkl",

    "XGBoost":
        "xgboost.pkl",

    "LightGBM":
        "lightgbm.pkl",

    "Tuned LightGBM":
        "tuned_lightgbm.pkl",

    "CatBoost":
        "catboost.pkl",

    "Neural Network":
        "neural_network.pkl"
}

ensemble_models = {

    "Two-Model Ensemble": {

        "models": [
            "Tuned Logistic Regression",
            "LightGBM"
        ],

        "weights": [0.5, 0.5]
    },

    "Five-Model Ensemble": {

        "models": ensemble_config["models"],

        "weights": ensemble_config["weights"]
    }
}

# --------------------------------------------------
# 4. Helper functions
# --------------------------------------------------

def safe_filename(name):

    return (
        name.lower()
        .replace(" ", "_")
        .replace("-", "_")
    )


def prepare_input(model_name, X):

    if model_name == "XGBoost":

        return X.toarray().astype(
            np.float32,
            copy=False
        )

    if model_name in [
        "LightGBM",
        "Tuned LightGBM",
        "CatBoost"
    ]:

        return pd.DataFrame(
            X.toarray(),
            columns=feature_names
        )

    return X


def validate_probabilities(probabilities):

    probabilities = np.asarray(
        probabilities,
        dtype=np.float64
    )

    assert probabilities.ndim == 2

    assert probabilities.shape[1] == len(classes)

    assert np.isfinite(probabilities).all()

    assert np.all(probabilities >= 0)

    row_sums = probabilities.sum(
        axis=1,
        keepdims=True
    )

    assert np.allclose(
        row_sums,
        1.0,
        atol=1e-5
    )

    return probabilities / row_sums


def temperature_scale(probabilities, temperature):

    if temperature <= 0:

        raise ValueError(
            "Temperature must be positive."
        )

    logits = np.log(
        np.clip(
            probabilities,
            1e-15,
            1.0
        )
    )

    return softmax(
        logits / temperature,
        axis=1
    )

# --------------------------------------------------
# 5. Calibration metrics
# --------------------------------------------------

def calculate_ece(labels, probabilities):

    confidence = probabilities.max(axis=1)

    predictions = probabilities.argmax(axis=1)

    correct = (
        predictions == labels
    ).astype(float)

    edges = np.linspace(
        0,
        1,
        N_BINS + 1
    )

    ece = 0.0

    for index in range(N_BINS):

        lower = edges[index]
        upper = edges[index + 1]

        if index == N_BINS - 1:

            mask = (
                (confidence >= lower)
                & (confidence <= upper)
            )

        else:

            mask = (
                (confidence >= lower)
                & (confidence < upper)
            )

        count = int(mask.sum())

        if count == 0:
            continue

        ece += (
            count / len(labels)
            * abs(
                correct[mask].mean()
                - confidence[mask].mean()
            )
        )

    return float(ece)


def calculate_brier(labels, probabilities):

    # Equivalent to the multiclass Brier score
    # without constructing a large one-hot matrix.

    squared_sum = np.sum(
        probabilities ** 2,
        axis=1
    )

    true_probability = probabilities[
        np.arange(len(labels)),
        labels
    ]

    return float(
        np.mean(
            squared_sum
            - 2 * true_probability
            + 1
        )
    )

# --------------------------------------------------
# 6. Evaluation function
# --------------------------------------------------

results = []


def evaluate(
    model_name,
    dataset_name,
    labels,
    probabilities,
    method="Original",
    temperature=1.0,
    inference_time=None
):

    predictions = probabilities.argmax(axis=1)

    confidence = probabilities.max(axis=1)

    incorrect = predictions != labels

    high_confidence = confidence >= 0.90

    high_count = int(
        high_confidence.sum()
    )

    high_errors = int(
        np.sum(
            incorrect & high_confidence
        )
    )

    result = {

        "Model": model_name,

        "Dataset": dataset_name,

        "Method": method,

        "Temperature": temperature,

        "Records": len(labels),

        "Accuracy": accuracy_score(
            labels,
            predictions
        ),

        "Macro Precision": precision_score(
            labels,
            predictions,
            labels=classes,
            average="macro",
            zero_division=0
        ),

        "Macro Recall": recall_score(
            labels,
            predictions,
            labels=classes,
            average="macro",
            zero_division=0
        ),

        "Macro F1": f1_score(
            labels,
            predictions,
            labels=classes,
            average="macro",
            zero_division=0
        ),

        "Weighted F1": f1_score(
            labels,
            predictions,
            labels=classes,
            average="weighted",
            zero_division=0
        ),

        "Top-3 Accuracy": top_k_accuracy_score(
            labels,
            probabilities,
            k=3,
            labels=classes
        ),

        "Top-5 Accuracy": top_k_accuracy_score(
            labels,
            probabilities,
            k=5,
            labels=classes
        ),

        "Log Loss": log_loss(
            labels,
            probabilities,
            labels=classes
        ),

        "Brier Score": calculate_brier(
            labels,
            probabilities
        ),

        "ECE": calculate_ece(
            labels,
            probabilities
        ),

        "Average Confidence":
            float(confidence.mean()),

        "Incorrect Predictions":
            int(incorrect.sum()),

        "High Confidence Predictions":
            high_count,

        "High Confidence Errors":
            high_errors,

        "High Confidence Coverage":
            high_count / len(labels),

        "High Confidence Error Rate":
            (
                high_errors / high_count

                if high_count > 0

                else np.nan
            ),

        "Inference Time": inference_time,

        "Milliseconds per Record":
            (
                inference_time
                / len(labels)
                * 1000

                if inference_time is not None

                else np.nan
            )
    }

    results.append(result)

    print(
        f"\nDataset: {dataset_name}"
    )

    print(
        f"Method: {method}"
    )

    print(
        f'Accuracy: {result["Accuracy"]:.4%}'
    )

    print(
        f'Macro F1: {result["Macro F1"]:.4%}'
    )

    print(
        f'Top-3 Accuracy: '
        f'{result["Top-3 Accuracy"]:.4%}'
    )

    print(
        f'Top-5 Accuracy: '
        f'{result["Top-5 Accuracy"]:.4%}'
    )

    print(
        f'Log Loss: {result["Log Loss"]:.6f}'
    )

    print(
        f'ECE: {result["ECE"]:.4%}'
    )

    print(
        f'Incorrect Predictions: '
        f'{result["Incorrect Predictions"]}'
    )

    print(
        f'High Confidence Errors: '
        f'{high_errors}'
    )

    # Save detailed reports for original predictions.
    # Calibration preserves class predictions.

    if method == "Original":

        prefix = (
            safe_filename(model_name)
            + "_"
            + safe_filename(dataset_name)
        )

        report = classification_report(
            labels,
            predictions,
            labels=classes,
            target_names=disease_names,
            output_dict=True,
            zero_division=0
        )

        report_df = pd.DataFrame(
            report
        ).transpose()

        report_df.to_csv(
            RESULT_DIR /
            f"{prefix}_classification_report.csv"
        )

        matrix = confusion_matrix(
            labels,
            predictions,
            labels=classes
        )

        pd.DataFrame(
            matrix,
            index=disease_names,
            columns=disease_names
        ).to_csv(
            RESULT_DIR /
            f"{prefix}_confusion_matrix.csv"
        )

        np.save(
            RESULT_DIR /
            f"{prefix}_predictions.npy",
            predictions
        )

    return result

# --------------------------------------------------
# 7. Evaluate official and clean datasets
# --------------------------------------------------

def evaluate_both_datasets(
    model_name,
    probabilities,
    inference_time=None
):

    evaluate(
        model_name,
        "Official Test",
        y_test,
        probabilities,
        inference_time=inference_time
    )

    clean_probabilities = probabilities[
        clean_indices
    ]

    evaluate(
        model_name,
        "Clean Test",
        y_clean,
        clean_probabilities
    )

    # Apply temperatures previously fitted
    # on validation data only.

    if model_name in calibration_config["models"]:

        temperature = float(
            calibration_config["models"][
                model_name
            ]["temperature"]
        )

        calibrated = temperature_scale(
            probabilities,
            temperature
        )

        assert np.array_equal(
            probabilities.argmax(axis=1),
            calibrated.argmax(axis=1)
        )

        evaluate(
            model_name,
            "Official Test",
            y_test,
            calibrated,
            method="Calibrated",
            temperature=temperature
        )

        evaluate(
            model_name,
            "Clean Test",
            y_clean,
            calibrated[clean_indices],
            method="Calibrated",
            temperature=temperature
        )

        del calibrated

    del clean_probabilities

# --------------------------------------------------
# 8. Independent individual model evaluation
# --------------------------------------------------

print("\n" + "=" * 60)
print("1. INDIVIDUAL MODEL EVALUATION")
print("=" * 60)

model_inference_times = {}

for model_name, filename in model_files.items():

    print("\n" + "=" * 60)
    print(model_name.upper())
    print("=" * 60)

    model = joblib.load(
        MODEL_DIR / filename
    )

    assert np.array_equal(
        np.asarray(
            model.classes_,
            dtype=int
        ),
        classes
    )

    probability_file = (
        PROBABILITY_DIR /
        f"{safe_filename(model_name)}.npy"
    )

    # Store probabilities directly on disk
    # to reduce memory consumption.

    probabilities = np.lib.format.open_memmap(
        probability_file,
        mode="w+",
        dtype=np.float64,
        shape=(
            len(y_test),
            len(classes)
        )
    )

    prediction_time = 0.0

    for start in range(
        0,
        len(y_test),
        BATCH_SIZE
    ):

        end = min(
            start + BATCH_SIZE,
            len(y_test)
        )

        X_batch = X_test[start:end]

        batch_start = time.perf_counter()

        X_input = prepare_input(
            model_name,
            X_batch
        )

        batch_probabilities = (
            model.predict_proba(X_input)
        )

        prediction_time += (
            time.perf_counter()
            - batch_start
        )

        probabilities[start:end] = (
            validate_probabilities(
                batch_probabilities
            )
        )

        if (
            end % 25000 == 0
            or end == len(y_test)
        ):

            print(
                f"Predicted "
                f"{end:,}/{len(y_test):,}"
            )

        del X_batch
        del X_input
        del batch_probabilities

    probabilities.flush()

    model_inference_times[
        model_name
    ] = prediction_time

    print(
        f"\nInference time: "
        f"{prediction_time:.2f} seconds"
    )

    evaluate_both_datasets(
        model_name,
        probabilities,
        inference_time=prediction_time
    )

    del probabilities
    del model

    gc.collect()

# --------------------------------------------------
# 9. Independent ensemble evaluation
# --------------------------------------------------

print("\n" + "=" * 60)
print("2. ENSEMBLE MODEL EVALUATION")
print("=" * 60)

for ensemble_name, config in ensemble_models.items():

    print("\n" + "=" * 60)
    print(ensemble_name.upper())
    print("=" * 60)

    weights = np.asarray(
        config["weights"],
        dtype=np.float64
    )

    assert len(weights) == len(config["models"])

    assert np.all(weights >= 0)

    assert weights.sum() > 0

    weights = weights / weights.sum()

    component_arrays = []

    for model_name, weight in zip(
        config["models"],
        weights
    ):

        print(
            f"{model_name}: {weight:.2%}"
        )

        component_arrays.append(
            np.load(
                PROBABILITY_DIR /
                f"{safe_filename(model_name)}.npy",
                mmap_mode="r"
            )
        )

    combined = np.lib.format.open_memmap(
        PROBABILITY_DIR /
        f"{safe_filename(ensemble_name)}.npy",
        mode="w+",
        dtype=np.float64,
        shape=(
            len(y_test),
            len(classes)
        )
    )

    voting_time = 0.0

    for start in range(
        0,
        len(y_test),
        BATCH_SIZE
    ):

        end = min(
            start + BATCH_SIZE,
            len(y_test)
        )

        batch_start = time.perf_counter()

        batch_combined = np.zeros(
            (
                end - start,
                len(classes)
            ),
            dtype=np.float64
        )

        for array, weight in zip(
            component_arrays,
            weights
        ):

            batch_combined += (
                weight * array[start:end]
            )

        combined[start:end] = (
            validate_probabilities(
                batch_combined
            )
        )

        voting_time += (
            time.perf_counter()
            - batch_start
        )

    combined.flush()

    estimated_inference_time = (
        sum(
            model_inference_times[name]

            for name in config["models"]
        )
        + voting_time
    )

    print(
        f"\nEstimated sequential inference time: "
        f"{estimated_inference_time:.2f} seconds"
    )

    evaluate_both_datasets(
        ensemble_name,
        combined,
        inference_time=estimated_inference_time
    )

    del combined
    del component_arrays

    gc.collect()

# --------------------------------------------------
# 10. Save all evaluation results
# --------------------------------------------------

results_df = pd.DataFrame(results)

results_df.to_csv(
    RESULT_DIR /
    "final_test_results.csv",
    index=False
)

official_results = results_df[
    (results_df["Dataset"] == "Official Test")
    & (results_df["Method"] == "Original")
].copy()

clean_results = results_df[
    (results_df["Dataset"] == "Clean Test")
    & (results_df["Method"] == "Original")
].copy()

calibrated_results = results_df[
    (results_df["Dataset"] == "Clean Test")
    & (results_df["Method"] == "Calibrated")
].copy()

official_results = official_results.sort_values(
    ["Accuracy", "Macro F1"],
    ascending=False
)

clean_results = clean_results.sort_values(
    ["Accuracy", "Macro F1"],
    ascending=False
)

official_results.to_csv(
    RESULT_DIR /
    "official_test_model_comparison.csv",
    index=False
)

clean_results.to_csv(
    RESULT_DIR /
    "clean_test_model_comparison.csv",
    index=False
)

calibrated_results.to_csv(
    RESULT_DIR /
    "calibrated_test_model_comparison.csv",
    index=False
)

# --------------------------------------------------
# 11. Print official test comparison
# --------------------------------------------------

display_columns = [

    "Model",

    "Accuracy",

    "Macro Precision",

    "Macro Recall",

    "Macro F1",

    "Top-3 Accuracy",

    "Top-5 Accuracy",

    "Log Loss",

    "Incorrect Predictions"
]

print("\n" + "=" * 60)
print("3. OFFICIAL TEST MODEL COMPARISON")
print("=" * 60)

print(
    official_results[display_columns]
    .round(6)
    .to_string(index=False)
)

print("\n" + "=" * 60)
print("4. CLEAN TEST MODEL COMPARISON")
print("=" * 60)

print(
    clean_results[display_columns]
    .round(6)
    .to_string(index=False)
)

# --------------------------------------------------
# 12. Calibration comparison
# --------------------------------------------------

print("\n" + "=" * 60)
print("5. INDEPENDENT CALIBRATION RESULTS")
print("=" * 60)

calibration_comparison = results_df[
    (results_df["Dataset"] == "Clean Test")
    & (
        results_df["Model"].isin(
            calibration_config["models"].keys()
        )
    )
]

print(
    calibration_comparison[
        [
            "Model",
            "Method",
            "Temperature",
            "Accuracy",
            "Log Loss",
            "Brier Score",
            "ECE",
            "High Confidence Errors",
            "High Confidence Error Rate"
        ]
    ].round(6).to_string(index=False)
)

calibration_comparison.to_csv(
    RESULT_DIR /
    "test_calibration_comparison.csv",
    index=False
)

# --------------------------------------------------
# 13. Validation versus test performance
# --------------------------------------------------

validation = pd.read_csv(
    OUTPUT_DIR /
    "tuned_model_comparison.csv"
)

validation_accuracy = dict(
    zip(
        validation["Model"],
        validation["Clean Accuracy"]
    )
)

# Previously observed validation results.
# These are fixed references, not fitted test values.

validation_accuracy[
    "Two-Model Ensemble"
] = 19831 / 19887

validation_accuracy[
    "Five-Model Ensemble"
] = 19832 / 19887

generalization = clean_results[
    [
        "Model",
        "Accuracy",
        "Macro F1"
    ]
].copy()

generalization = generalization.rename(
    columns={
        "Accuracy": "Clean Test Accuracy"
    }
)

generalization["Clean Validation Accuracy"] = (
    generalization["Model"].map(
        validation_accuracy
    )
)

generalization["Accuracy Change (pp)"] = (
    generalization["Clean Test Accuracy"]
    - generalization["Clean Validation Accuracy"]
) * 100

generalization.to_csv(
    RESULT_DIR /
    "validation_vs_test.csv",
    index=False
)

print("\n" + "=" * 60)
print("6. VALIDATION VS TEST PERFORMANCE")
print("=" * 60)

print(
    generalization.round(6)
    .to_string(index=False)
)

# --------------------------------------------------
# 14. Primary model evaluation
# --------------------------------------------------

PRIMARY_MODEL = "Five-Model Ensemble"

primary_result = clean_results[
    clean_results["Model"] == PRIMARY_MODEL
].iloc[0]

primary_calibrated = calibrated_results[
    calibrated_results["Model"] == PRIMARY_MODEL
].iloc[0]

print("\n" + "=" * 60)
print("7. PRESELECTED PRIMARY MODEL")
print("=" * 60)

print("Model:", PRIMARY_MODEL)

print(
    f'Clean Test Accuracy: '
    f'{primary_result["Accuracy"]:.4%}'
)

print(
    f'Macro Precision: '
    f'{primary_result["Macro Precision"]:.4%}'
)

print(
    f'Macro Recall: '
    f'{primary_result["Macro Recall"]:.4%}'
)

print(
    f'Macro F1: '
    f'{primary_result["Macro F1"]:.4%}'
)

print(
    f'Top-3 Accuracy: '
    f'{primary_result["Top-3 Accuracy"]:.4%}'
)

print(
    f'Top-5 Accuracy: '
    f'{primary_result["Top-5 Accuracy"]:.4%}'
)

print(
    f'Calibrated Log Loss: '
    f'{primary_calibrated["Log Loss"]:.6f}'
)

print(
    f'Calibrated ECE: '
    f'{primary_calibrated["ECE"]:.4%}'
)

print(
    f'Incorrect Predictions: '
    f'{primary_result["Incorrect Predictions"]}'
)

# --------------------------------------------------
# 15. Weakest disease categories
# --------------------------------------------------

primary_prefix = (
    safe_filename(PRIMARY_MODEL)
    + "_clean_test"
)

primary_report = pd.read_csv(
    RESULT_DIR /
    f"{primary_prefix}_classification_report.csv",
    index_col=0
)

disease_report = primary_report.loc[
    disease_names
]

weakest = disease_report.sort_values(
    "recall"
).head(10)

print("\nTen weakest disease categories:")

print(
    weakest.round(6).to_string()
)

weakest.to_csv(
    RESULT_DIR /
    "primary_model_weakest_diseases.csv"
)

# --------------------------------------------------
# 16. Generate visualizations
# --------------------------------------------------

print("\nGenerating final visualizations...")

plot_data = clean_results.sort_values(
    "Accuracy",
    ascending=True
)

# Accuracy comparison

plt.figure(figsize=(12, 7))

plt.barh(
    plot_data["Model"],
    plot_data["Accuracy"] * 100,
    color="#0d9488"
)

plt.xlabel("Clean Test Accuracy (%)")

plt.title(
    "MedPredict AI V2 - Independent Test Accuracy"
)

plt.xlim(0, 100)

plt.tight_layout()

plt.savefig(
    RESULT_DIR /
    "final_accuracy_comparison.png",
    dpi=300
)

plt.close()

# Incorrect predictions comparison

plt.figure(figsize=(12, 7))

plt.barh(
    plot_data["Model"],
    plot_data["Incorrect Predictions"],
    color="#ef4444"
)

plt.xlabel("Incorrect Predictions")

plt.title(
    "Independent Test Prediction Errors"
)

plt.tight_layout()

plt.savefig(
    RESULT_DIR /
    "final_error_comparison.png",
    dpi=300
)

plt.close()

# Macro F1 comparison

plt.figure(figsize=(12, 7))

plt.barh(
    plot_data["Model"],
    plot_data["Macro F1"] * 100,
    color="#2563eb"
)

plt.xlabel("Macro F1 (%)")

plt.title(
    "Independent Test Macro F1 Comparison"
)

plt.xlim(0, 100)

plt.tight_layout()

plt.savefig(
    RESULT_DIR /
    "final_macro_f1_comparison.png",
    dpi=300
)

plt.close()

# Primary model confusion matrix

matrix = pd.read_csv(
    RESULT_DIR /
    f"{primary_prefix}_confusion_matrix.csv",
    index_col=0
)

matrix_values = matrix.to_numpy(
    dtype=float
)

row_sums = matrix_values.sum(
    axis=1,
    keepdims=True
)

normalized = np.divide(
    matrix_values,
    row_sums,
    out=np.zeros_like(matrix_values),
    where=row_sums != 0
)

plt.figure(figsize=(22, 19))

sns.heatmap(
    normalized,
    cmap="Blues",
    vmin=0,
    vmax=1,
    xticklabels=disease_names,
    yticklabels=disease_names
)

plt.title(
    "Five-Model Ensemble - Normalized Confusion Matrix"
)

plt.xlabel("Predicted Disease")

plt.ylabel("Actual Disease")

plt.xticks(rotation=90)

plt.yticks(rotation=0)

plt.tight_layout()

plt.savefig(
    RESULT_DIR /
    "primary_model_confusion_matrix.png",
    dpi=250
)

plt.close()

# Weakest disease recall

plt.figure(figsize=(12, 7))

plt.barh(
    weakest.index,
    weakest["recall"] * 100,
    color="#f59e0b"
)

plt.xlabel("Recall (%)")

plt.title(
    "Primary Model - Ten Weakest Disease Categories"
)

plt.xlim(0, 100)

plt.tight_layout()

plt.savefig(
    RESULT_DIR /
    "weakest_disease_recall.png",
    dpi=300
)

plt.close()

# Validation versus test

comparison = generalization.set_index(
    "Model"
)[
    [
        "Clean Validation Accuracy",
        "Clean Test Accuracy"
    ]
] * 100

ax = comparison.plot(
    kind="bar",
    figsize=(14, 7),
    rot=25
)

ax.set_ylabel("Accuracy (%)")

ax.set_xlabel("")

ax.set_title(
    "Validation vs Independent Test Accuracy"
)

ax.set_ylim(0, 100)

plt.tight_layout()

plt.savefig(
    RESULT_DIR /
    "validation_vs_test_accuracy.png",
    dpi=300
)

plt.close()

# --------------------------------------------------
# 17. Final evaluation summary
# --------------------------------------------------

best_observed = clean_results.iloc[0]

elapsed = time.perf_counter() - start_time

print("\n" + "=" * 60)
print("FINAL INDEPENDENT EVALUATION SUMMARY")
print("=" * 60)

print("Individual models:", len(model_files))

print("Ensemble models:", len(ensemble_models))

print("Total evaluations:", len(results_df))

print("Official test records:", len(y_test))

print("Clean test records:", len(y_clean))

print("Disease categories:", len(classes))

print("\nPreselected primary model:", PRIMARY_MODEL)

print(
    f'Primary model accuracy: '
    f'{primary_result["Accuracy"]:.4%}'
)

print(
    "\nHighest observed test accuracy:",
    best_observed["Model"]
)

print(
    f'Observed accuracy: '
    f'{best_observed["Accuracy"]:.4%}'
)

print(
    f"\nTotal execution time: "
    f"{elapsed:.2f} seconds"
)

print("\nFinal evaluation results saved.")

print("Classification reports saved.")

print("Confusion matrices saved.")

print("Prediction probabilities saved.")

print("Final visualizations saved.")

print("\nResults directory:")

print(RESULT_DIR)

print("\nNOTE:")

print("No models were retrained.")

print("No hyperparameters were changed.")

print("Calibration temperatures were frozen.")

print("Primary model was selected before test evaluation.")

print("Test rankings are descriptive comparisons.")

print("DDXPlus contains simulated patient records.")

print("Clinical diagnostic reliability is not established.")

print("\n" + "=" * 60)
print("FINAL INDEPENDENT EVALUATION COMPLETED")
print("=" * 60)
