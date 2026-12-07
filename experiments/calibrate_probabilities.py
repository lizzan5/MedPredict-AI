
import numpy as np
import pandas as pd
import joblib
import json
import time

from pathlib import Path
from scipy.optimize import minimize_scalar
from scipy.special import softmax

from sklearn.model_selection import train_test_split

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    log_loss,
    top_k_accuracy_score
)

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

# --------------------------------------------------
# Project paths
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent

OUTPUT_DIR = BASE_DIR / "experiments" / "outputs"
MODEL_DIR = BASE_DIR / "models_v2"

CALIBRATION_DIR = OUTPUT_DIR / "calibration"

CALIBRATION_DIR.mkdir(
    parents=True,
    exist_ok=True
)

RANDOM_STATE = 42
N_BINS = 15

start_time = time.perf_counter()

print("=" * 60)
print("MEDPREDICT AI V2 - PROBABILITY CALIBRATION")
print("=" * 60)

# --------------------------------------------------
# 1. Load validation labels
# --------------------------------------------------

y_val = np.load(
    OUTPUT_DIR / "y_val_clean.npy"
)

label_encoder = joblib.load(
    MODEL_DIR / "label_encoder.pkl"
)

disease_names = label_encoder.classes_
classes = np.arange(len(disease_names))

print("\nValidation records:", len(y_val))
print("Disease categories:", len(classes))

# --------------------------------------------------
# 2. Create calibration and assessment subsets
# --------------------------------------------------

indices = np.arange(len(y_val))

cal_indices, assess_indices = train_test_split(
    indices,
    test_size=0.5,
    stratify=y_val,
    random_state=RANDOM_STATE
)

y_cal = y_val[cal_indices]
y_assess = y_val[assess_indices]

assert len(
    np.intersect1d(cal_indices, assess_indices)
) == 0

print("\nCalibration records:", len(y_cal))
print("Assessment records:", len(y_assess))

print(
    "Calibration diseases:",
    len(np.unique(y_cal))
)

print(
    "Assessment diseases:",
    len(np.unique(y_assess))
)

np.save(
    CALIBRATION_DIR / "calibration_indices.npy",
    cal_indices
)

np.save(
    CALIBRATION_DIR / "assessment_indices.npy",
    assess_indices
)

# --------------------------------------------------
# 3. Load saved prediction probabilities
# --------------------------------------------------

def load_probabilities(filename):

    probabilities = np.load(
        OUTPUT_DIR / filename
    ).astype(np.float64)

    expected_shape = (
        len(y_val),
        len(classes)
    )

    if probabilities.shape != expected_shape:

        raise ValueError(
            f"Invalid shape: {filename}"
        )

    if not np.isfinite(probabilities).all():

        raise ValueError(
            f"Invalid values: {filename}"
        )

    if np.any(probabilities < 0):

        raise ValueError(
            f"Negative probabilities: {filename}"
        )

    row_sums = probabilities.sum(
        axis=1,
        keepdims=True
    )

    if not np.allclose(
        row_sums,
        1.0,
        atol=1e-5
    ):

        raise ValueError(
            f"Probability sum mismatch: {filename}"
        )

    return probabilities / row_sums


print("\n" + "=" * 60)
print("1. LOADING MODEL PROBABILITIES")
print("=" * 60)

lr_proba = load_probabilities(
    "logistic_regression_clean_probabilities.npy"
)

tuned_lr_proba = load_probabilities(
    "tuned_logistic_regression_clean_probabilities.npy"
)

lightgbm_proba = load_probabilities(
    "lightgbm_clean_probabilities.npy"
)

five_model_proba = load_probabilities(
    "best_ensemble_probabilities.npy"
)

two_model_proba = (
    0.5 * tuned_lr_proba
    + 0.5 * lightgbm_proba
)

model_probabilities = {
    "Logistic Regression": lr_proba,

    "Tuned Logistic Regression":
        tuned_lr_proba,

    "Two-Model Ensemble":
        two_model_proba,

    "Five-Model Ensemble":
        five_model_proba
}

for name, probabilities in model_probabilities.items():

    print(
        f"{name}: {probabilities.shape}"
    )

# --------------------------------------------------
# 4. Temperature scaling
# --------------------------------------------------

def temperature_scale(probabilities, temperature):

    if temperature <= 0:

        raise ValueError(
            "Temperature must be positive."
        )

    safe_probabilities = np.clip(
        probabilities,
        1e-15,
        1.0
    )

    logits = np.log(
        safe_probabilities
    )

    calibrated = softmax(
        logits / temperature,
        axis=1
    )

    return calibrated


def optimize_temperature(probabilities, labels):

    def objective(temperature):

        calibrated = temperature_scale(
            probabilities,
            temperature
        )

        return log_loss(
            labels,
            calibrated,
            labels=classes
        )

    result = minimize_scalar(
        objective,
        bounds=(0.05, 10.0),
        method="bounded",
        options={"xatol": 1e-6}
    )

    if not result.success:

        raise RuntimeError(
            "Temperature optimization failed."
        )

    # Retain T=1 if optimization does not improve
    # calibration-subset log loss.

    if result.fun >= objective(1.0):

        return 1.0

    return float(result.x)

# --------------------------------------------------
# 5. Reliability metrics
# --------------------------------------------------

def reliability_bins(labels, probabilities):

    predictions = np.argmax(
        probabilities,
        axis=1
    )

    confidence = np.max(
        probabilities,
        axis=1
    )

    correct = (
        predictions == labels
    ).astype(float)

    bin_edges = np.linspace(
        0.0,
        1.0,
        N_BINS + 1
    )

    rows = []

    for i in range(N_BINS):

        lower = bin_edges[i]
        upper = bin_edges[i + 1]

        if i == N_BINS - 1:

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

        bin_accuracy = correct[mask].mean()

        bin_confidence = confidence[mask].mean()

        gap = abs(
            bin_accuracy - bin_confidence
        )

        rows.append({
            "Bin Lower": lower,
            "Bin Upper": upper,
            "Count": count,
            "Accuracy": bin_accuracy,
            "Confidence": bin_confidence,
            "Calibration Gap": gap
        })

    return pd.DataFrame(rows)


def calculate_ece(labels, probabilities):

    bins = reliability_bins(
        labels,
        probabilities
    )

    return float(
        (
            bins["Count"]
            / len(labels)
            * bins["Calibration Gap"]
        ).sum()
    )


def calculate_brier_score(labels, probabilities):

    # Multiclass Brier score:
    # Mean sum of squared class probability errors.

    one_hot = np.eye(
        len(classes)
    )[labels]

    return float(
        np.mean(
            np.sum(
                (probabilities - one_hot) ** 2,
                axis=1
            )
        )
    )

# --------------------------------------------------
# 6. Evaluation function
# --------------------------------------------------

def evaluate(
    model_name,
    method,
    labels,
    probabilities,
    temperature
):

    predictions = np.argmax(
        probabilities,
        axis=1
    )

    confidence = np.max(
        probabilities,
        axis=1
    )

    incorrect = predictions != labels

    high_confidence = confidence >= 0.90

    accuracy = accuracy_score(
        labels,
        predictions
    )

    high_confidence_count = int(
        high_confidence.sum()
    )

    high_confidence_errors = int(
        np.sum(
            incorrect & high_confidence
        )
    )

    result = {
        "Model": model_name,
        "Method": method,
        "Temperature": temperature,

        "Accuracy": accuracy,

        "Macro F1": f1_score(
            labels,
            predictions,
            labels=classes,
            average="macro",
            zero_division=0
        ),

        "Top-3 Accuracy": top_k_accuracy_score(
            labels,
            probabilities,
            k=3,
            labels=classes
        ),

        "Log Loss": log_loss(
            labels,
            probabilities,
            labels=classes
        ),

        "Brier Score": calculate_brier_score(
            labels,
            probabilities
        ),

        "ECE": calculate_ece(
            labels,
            probabilities
        ),

        "Average Confidence":
            float(confidence.mean()),

        "Confidence Accuracy Gap":
            float(confidence.mean() - accuracy),

        "Incorrect Predictions":
            int(incorrect.sum()),

        "High Confidence Predictions":
            high_confidence_count,

        "High Confidence Errors":
            high_confidence_errors,

        "High Confidence Error Rate":
            (
                high_confidence_errors
                / high_confidence_count

                if high_confidence_count > 0

                else np.nan
            )
    }

    return result

# --------------------------------------------------
# 7. Calibrate each model
# --------------------------------------------------

results = []
calibration_config = {}

print("\n" + "=" * 60)
print("2. TEMPERATURE OPTIMIZATION")
print("=" * 60)

for model_name, probabilities in (
    model_probabilities.items()
):

    print("\n" + "-" * 60)
    print(model_name.upper())
    print("-" * 60)

    p_cal = probabilities[cal_indices]

    p_assess = probabilities[assess_indices]

    temperature = optimize_temperature(
        p_cal,
        y_cal
    )

    calibrated_cal = temperature_scale(
        p_cal,
        temperature
    )

    calibrated_assess = temperature_scale(
        p_assess,
        temperature
    )

    original_cal_loss = log_loss(
        y_cal,
        p_cal,
        labels=classes
    )

    calibrated_cal_loss = log_loss(
        y_cal,
        calibrated_cal,
        labels=classes
    )

    print(
        f"Optimal temperature: {temperature:.6f}"
    )

    print(
        f"Calibration log loss before: "
        f"{original_cal_loss:.6f}"
    )

    print(
        f"Calibration log loss after:  "
        f"{calibrated_cal_loss:.6f}"
    )

    before = evaluate(
        model_name,
        "Original",
        y_assess,
        p_assess,
        1.0
    )

    after = evaluate(
        model_name,
        "Calibrated",
        y_assess,
        calibrated_assess,
        temperature
    )

    results.extend(
        [before, after]
    )

    # Temperature scaling should preserve ranking.

    assert np.array_equal(
        np.argmax(p_assess, axis=1),
        np.argmax(calibrated_assess, axis=1)
    )

    print("\nAssessment subset results:")

    print(
        f'Accuracy: '
        f'{before["Accuracy"]:.4%} '
        f'-> {after["Accuracy"]:.4%}'
    )

    print(
        f'Log Loss: '
        f'{before["Log Loss"]:.6f} '
        f'-> {after["Log Loss"]:.6f}'
    )

    print(
        f'Brier Score: '
        f'{before["Brier Score"]:.6f} '
        f'-> {after["Brier Score"]:.6f}'
    )

    print(
        f'ECE: '
        f'{before["ECE"]:.4%} '
        f'-> {after["ECE"]:.4%}'
    )

    print(
        f'Average Confidence: '
        f'{before["Average Confidence"]:.4%} '
        f'-> {after["Average Confidence"]:.4%}'
    )

    print(
        f'High Confidence Errors: '
        f'{before["High Confidence Errors"]} '
        f'-> {after["High Confidence Errors"]}'
    )

    safe_name = (
        model_name.lower()
        .replace(" ", "_")
        .replace("-", "_")
    )

    calibration_config[model_name] = {
        "temperature": temperature,
        "method": "temperature_scaling",
        "input_scope": "full_available_evidence",
        "calibration_records": len(y_cal),
        "assessment_records": len(y_assess),
        "calibration_log_loss_before":
            original_cal_loss,
        "calibration_log_loss_after":
            calibrated_cal_loss
    }

    np.save(
        CALIBRATION_DIR /
        f"{safe_name}_calibrated_assessment.npy",
        calibrated_assess
    )

    # --------------------------------------------------
    # 8. Reliability diagrams
    # --------------------------------------------------

    before_bins = reliability_bins(
        y_assess,
        p_assess
    )

    after_bins = reliability_bins(
        y_assess,
        calibrated_assess
    )

    before_bins.to_csv(
        CALIBRATION_DIR /
        f"{safe_name}_original_bins.csv",
        index=False
    )

    after_bins.to_csv(
        CALIBRATION_DIR /
        f"{safe_name}_calibrated_bins.csv",
        index=False
    )

    plt.figure(figsize=(8, 7))

    plt.plot(
        [0, 1],
        [0, 1],
        linestyle="--",
        color="gray",
        label="Perfect calibration"
    )

    plt.plot(
        before_bins["Confidence"],
        before_bins["Accuracy"],
        marker="o",
        linewidth=2,
        label="Original"
    )

    plt.plot(
        after_bins["Confidence"],
        after_bins["Accuracy"],
        marker="s",
        linewidth=2,
        label="Calibrated"
    )

    plt.title(
        f"Reliability Diagram - {model_name}"
    )

    plt.xlabel("Mean Predicted Confidence")
    plt.ylabel("Observed Accuracy")

    plt.xlim(0, 1.02)
    plt.ylim(0, 1.02)

    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()

    plt.savefig(
        CALIBRATION_DIR /
        f"{safe_name}_reliability.png",
        dpi=300
    )

    plt.close()

# --------------------------------------------------
# 9. Save calibration results
# --------------------------------------------------

results_df = pd.DataFrame(results)

results_df.to_csv(
    CALIBRATION_DIR / "calibration_results.csv",
    index=False
)

config = {
    "method": "temperature_scaling",
    "random_state": RANDOM_STATE,
    "classes": disease_names.tolist(),
    "models": calibration_config
}

with open(
    MODEL_DIR / "calibration_config.json",
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        config,
        file,
        indent=4
    )

# --------------------------------------------------
# 10. Calculate calibration improvements
# --------------------------------------------------

improvements = []

for model_name in model_probabilities:

    subset = results_df[
        results_df["Model"] == model_name
    ]

    original = subset[
        subset["Method"] == "Original"
    ].iloc[0]

    calibrated = subset[
        subset["Method"] == "Calibrated"
    ].iloc[0]

    improvements.append({
        "Model": model_name,

        "Temperature":
            calibrated["Temperature"],

        "Original Log Loss":
            original["Log Loss"],

        "Calibrated Log Loss":
            calibrated["Log Loss"],

        "Log Loss Improvement":
            original["Log Loss"]
            - calibrated["Log Loss"],

        "Original ECE":
            original["ECE"],

        "Calibrated ECE":
            calibrated["ECE"],

        "ECE Improvement":
            original["ECE"]
            - calibrated["ECE"],

        "Brier Score Improvement":
            original["Brier Score"]
            - calibrated["Brier Score"],

        "High Confidence Errors Reduced":
            original["High Confidence Errors"]
            - calibrated["High Confidence Errors"]
    })

improvement_df = pd.DataFrame(
    improvements
)

improvement_df.to_csv(
    CALIBRATION_DIR /
    "calibration_improvements.csv",
    index=False
)

print("\n" + "=" * 60)
print("3. FINAL CALIBRATION COMPARISON")
print("=" * 60)

print(
    results_df[
        [
            "Model",
            "Method",
            "Temperature",
            "Accuracy",
            "Log Loss",
            "Brier Score",
            "ECE",
            "High Confidence Errors"
        ]
    ].round(6).to_string(index=False)
)

print("\n" + "=" * 60)
print("4. CALIBRATION IMPROVEMENTS")
print("=" * 60)

print(
    improvement_df.round(6)
    .to_string(index=False)
)

# --------------------------------------------------
# 11. Compare original and calibrated metrics
# --------------------------------------------------

for metric, filename in [
    ("Log Loss", "log_loss_comparison.png"),
    ("Brier Score", "brier_score_comparison.png"),
    ("ECE", "ece_comparison.png")
]:

    table = results_df.pivot(
        index="Model",
        columns="Method",
        values=metric
    )

    table = table[
        ["Original", "Calibrated"]
    ]

    ax = table.plot(
        kind="bar",
        figsize=(11, 6),
        rot=15
    )

    ax.set_title(
        f"{metric} Before and After Calibration"
    )

    ax.set_ylabel(metric)
    ax.set_xlabel("")
    ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()

    plt.savefig(
        CALIBRATION_DIR / filename,
        dpi=300
    )

    plt.close()

# --------------------------------------------------
# 12. Best calibrated candidates
# --------------------------------------------------

calibrated_results = results_df[
    results_df["Method"] == "Calibrated"
]

best_loss = calibrated_results.loc[
    calibrated_results["Log Loss"].idxmin()
]

best_ece = calibrated_results.loc[
    calibrated_results["ECE"].idxmin()
]

best_brier = calibrated_results.loc[
    calibrated_results["Brier Score"].idxmin()
]

print("\n" + "=" * 60)
print("5. BEST CALIBRATED CANDIDATES")
print("=" * 60)

print(
    "Lowest Log Loss:",
    best_loss["Model"],
    f'{best_loss["Log Loss"]:.6f}'
)

print(
    "Lowest ECE:",
    best_ece["Model"],
    f'{best_ece["ECE"]:.4%}'
)

print(
    "Lowest Brier Score:",
    best_brier["Model"],
    f'{best_brier["Brier Score"]:.6f}'
)

elapsed = time.perf_counter() - start_time

print("\n" + "=" * 60)
print("FINAL CALIBRATION SUMMARY")
print("=" * 60)

print("Models calibrated:", len(model_probabilities))
print("Calibration records:", len(y_cal))
print("Assessment records:", len(y_assess))
print(f"Execution time: {elapsed:.2f} seconds")

print("\nCalibration configuration saved.")
print("Calibration metrics saved.")
print("Reliability diagrams saved.")
print("Comparison visualizations saved.")

print("\nNOTE:")
print("Calibration uses full available evidence.")
print("Incomplete evidence calibration is still required.")
print("Independent test evaluation is still required.")
print("Clinical reliability has not been established.")

print("\n" + "=" * 60)
print("PROBABILITY CALIBRATION COMPLETED")
print("=" * 60)
