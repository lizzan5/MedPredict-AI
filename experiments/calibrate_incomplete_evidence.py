
import numpy as np
import pandas as pd
import joblib
import json
import re
import gc
import time

from pathlib import Path
from scipy.sparse import load_npz
from scipy.special import softmax
from scipy.optimize import minimize_scalar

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

RESULT_DIR = OUTPUT_DIR / "incomplete_calibration"

RESULT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

RANDOM_STATE = 42
N_BINS = 15

EVIDENCE_LEVELS = [100, 75, 50, 25, 10]

start_time = time.perf_counter()

print("=" * 60)
print("MEDPREDICT AI V2 - INCOMPLETE EVIDENCE CALIBRATION")
print("=" * 60)

# --------------------------------------------------
# 1. Load validation data
# --------------------------------------------------

X_val = load_npz(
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

feature_names = (
    vectorizer.get_feature_names_out().tolist()
)

disease_names = label_encoder.classes_

classes = np.arange(len(disease_names))

X_val.sum_duplicates()
X_val.eliminate_zeros()
X_val.sort_indices()

print("\nValidation records:", len(y_val))
print("Features:", X_val.shape[1])
print("Disease categories:", len(classes))

# --------------------------------------------------
# 2. Reuse calibration and assessment splits
# --------------------------------------------------

cal_indices = np.load(
    CALIBRATION_DIR / "calibration_indices.npy"
)

assess_indices = np.load(
    CALIBRATION_DIR / "assessment_indices.npy"
)

assert len(
    np.intersect1d(
        cal_indices,
        assess_indices
    )
) == 0

assert np.array_equal(
    np.sort(
        np.concatenate([
            cal_indices,
            assess_indices
        ])
    ),
    np.arange(len(y_val))
)

y_cal = y_val[cal_indices]
y_assess = y_val[assess_indices]

print("Calibration records:", len(y_cal))
print("Assessment records:", len(y_assess))

# --------------------------------------------------
# 3. Load existing calibration configurations
# --------------------------------------------------

with open(
    MODEL_DIR / "calibration_config.json",
    "r",
    encoding="utf-8"
) as file:

    full_config = json.load(file)

with open(
    MODEL_DIR / "best_ensemble_config.json",
    "r",
    encoding="utf-8"
) as file:

    ensemble_config = json.load(file)

assert full_config["classes"] == disease_names.tolist()

assert ensemble_config["classes"] == disease_names.tolist()

# --------------------------------------------------
# 4. Identify evidence groups
# --------------------------------------------------

feature_groups = {}

for index, feature in enumerate(feature_names):

    if feature == "AGE" or feature.startswith("SEX_"):
        continue

    match = re.match(
        r"^(E_\d+)(?:_|$)",
        feature
    )

    if match is None:

        raise ValueError(
            f"Unexpected feature: {feature}"
        )

    feature_groups[index] = match.group(1)

print(
    "\nUnique evidence groups:",
    len(set(feature_groups.values()))
)

# --------------------------------------------------
# 5. Reproduce previous evidence masking
# --------------------------------------------------

rng = np.random.default_rng(
    RANDOM_STATE
)

row_group_orders = []

for row in range(X_val.shape[0]):

    start = X_val.indptr[row]
    end = X_val.indptr[row + 1]

    columns = X_val.indices[start:end]

    groups = sorted({
        feature_groups[column]

        for column in columns

        if column in feature_groups
    })

    row_group_orders.append(
        rng.permutation(groups).tolist()
    )

def mask_evidence(X, fraction):

    X_masked = X.copy()

    retained_counts = []

    for row in range(X.shape[0]):

        groups = row_group_orders[row]

        if len(groups) == 0:

            retained_counts.append(0)
            continue

        keep_count = max(
            1,
            int(np.ceil(
                len(groups) * fraction
            ))
        )

        retained = set(
            groups[:keep_count]
        )

        retained_counts.append(
            keep_count
        )

        start = X_masked.indptr[row]
        end = X_masked.indptr[row + 1]

        for position in range(start, end):

            column = X_masked.indices[position]

            if column not in feature_groups:
                continue

            if feature_groups[column] not in retained:

                X_masked.data[position] = 0

    X_masked.eliminate_zeros()

    return X_masked, retained_counts

# --------------------------------------------------
# 6. Define required individual models
# --------------------------------------------------

model_files = {
    "Logistic Regression":
        "logistic_regression.pkl",

    "Tuned Logistic Regression":
        "tuned_logistic_regression.pkl",

    "Random Forest":
        "random_forest.pkl",

    "LightGBM":
        "lightgbm.pkl",

    "Tuned LightGBM":
        "tuned_lightgbm.pkl"
}

ensemble_configs = {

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

candidate_names = [
    "Logistic Regression",
    "Tuned Logistic Regression",
    "Two-Model Ensemble",
    "Five-Model Ensemble"
]

# --------------------------------------------------
# 7. Prepare model inputs
# --------------------------------------------------

def prepare_input(model_name, X):

    if model_name in [
        "LightGBM",
        "Tuned LightGBM"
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

    assert probabilities.shape == (
        len(y_val),
        len(classes)
    )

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

# --------------------------------------------------
# 8. Temperature scaling
# --------------------------------------------------

def temperature_scale(probabilities, temperature):

    if temperature <= 0:

        raise ValueError(
            "Temperature must be positive."
        )

    if temperature == 1.0:

        return probabilities.copy()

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

    if result.fun >= objective(1.0):

        return 1.0

    return float(result.x)

# --------------------------------------------------
# 9. Calibration metrics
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

        bin_accuracy = correct[mask].mean()

        bin_confidence = confidence[mask].mean()

        ece += (
            count / len(labels)
            * abs(
                bin_accuracy - bin_confidence
            )
        )

    return float(ece)

def calculate_brier(labels, probabilities):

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
# 10. Evaluation function
# --------------------------------------------------

def evaluate(
    model_name,
    level,
    method,
    temperature,
    labels,
    probabilities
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

    accuracy = accuracy_score(
        labels,
        predictions
    )

    return {

        "Model": model_name,

        "Evidence Level": level,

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

        "Confidence Accuracy Gap":
            float(confidence.mean() - accuracy),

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
            )
    }

# --------------------------------------------------
# 11. Generate probabilities and calibrate
# --------------------------------------------------

results = []

temperature_config = {
    name: {}
    for name in candidate_names
}

masking_summary = []

print("\n" + "=" * 60)
print("CALIBRATING DIFFERENT EVIDENCE LEVELS")
print("=" * 60)

for level in EVIDENCE_LEVELS:

    print("\n" + "=" * 60)
    print(f"EVIDENCE LEVEL: {level}%")
    print("=" * 60)

    X_masked, retained_counts = mask_evidence(
        X_val,
        level / 100
    )

    average_groups = float(
        np.mean(retained_counts)
    )

    print(
        f"Average retained groups: "
        f"{average_groups:.2f}"
    )

    masking_summary.append({
        "Evidence Level": level,
        "Average Evidence Groups": average_groups
    })

    individual_probabilities = {}

    # Generate individual model probabilities

    for model_name, filename in model_files.items():

        print(f"Predicting: {model_name}")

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

        X_input = prepare_input(
            model_name,
            X_masked
        )

        probabilities = model.predict_proba(
            X_input
        )

        individual_probabilities[
            model_name
        ] = validate_probabilities(
            probabilities
        )

        del model
        del X_input
        del probabilities

        gc.collect()

    # Construct ensemble probabilities

    candidate_probabilities = {

        "Logistic Regression":
            individual_probabilities[
                "Logistic Regression"
            ],

        "Tuned Logistic Regression":
            individual_probabilities[
                "Tuned Logistic Regression"
            ]
    }

    for name, config in ensemble_configs.items():

        weights = np.asarray(
            config["weights"],
            dtype=float
        )

        assert len(weights) == len(config["models"])
        assert np.all(weights >= 0)
        assert weights.sum() > 0

        weights = weights / weights.sum()

        combined = np.zeros(
            (len(y_val), len(classes)),
            dtype=np.float64
        )

        for model_name, weight in zip(
            config["models"],
            weights
        ):

            combined += (
                weight
                * individual_probabilities[
                    model_name
                ]
            )

        candidate_probabilities[name] = (
            validate_probabilities(combined)
        )

    # Calibrate four candidate models

    for name, probabilities in (
        candidate_probabilities.items()
    ):

        print("\n" + "-" * 60)
        print(name.upper())
        print("-" * 60)

        p_cal = probabilities[cal_indices]

        p_assess = probabilities[assess_indices]

        full_temperature = float(
            full_config["models"][name]["temperature"]
        )

        level_temperature = optimize_temperature(
            p_cal,
            y_cal
        )

        p_full = temperature_scale(
            p_assess,
            full_temperature
        )

        p_level = temperature_scale(
            p_assess,
            level_temperature
        )

        # Verify that predicted classes are unchanged

        assert np.array_equal(
            p_assess.argmax(axis=1),
            p_full.argmax(axis=1)
        )

        assert np.array_equal(
            p_assess.argmax(axis=1),
            p_level.argmax(axis=1)
        )

        original = evaluate(
            name,
            level,
            "Original",
            1.0,
            y_assess,
            p_assess
        )

        full_scaled = evaluate(
            name,
            level,
            "Full-Evidence Temperature",
            full_temperature,
            y_assess,
            p_full
        )

        level_scaled = evaluate(
            name,
            level,
            "Evidence-Specific Temperature",
            level_temperature,
            y_assess,
            p_level
        )

        results.extend([
            original,
            full_scaled,
            level_scaled
        ])

        temperature_config[name][str(level)] = {

            "temperature": level_temperature,

            "average_evidence_groups":
                average_groups,

            "calibration_records":
                len(y_cal),

            "assessment_records":
                len(y_assess)
        }

        print(
            f"Full-evidence temperature: "
            f"{full_temperature:.6f}"
        )

        print(
            f"Evidence-specific temperature: "
            f"{level_temperature:.6f}"
        )

        print(
            f'Accuracy: '
            f'{original["Accuracy"]:.4%}'
        )

        print(
            f'Log Loss: '
            f'{original["Log Loss"]:.6f} -> '
            f'{full_scaled["Log Loss"]:.6f} -> '
            f'{level_scaled["Log Loss"]:.6f}'
        )

        print(
            f'ECE: '
            f'{original["ECE"]:.4%} -> '
            f'{full_scaled["ECE"]:.4%} -> '
            f'{level_scaled["ECE"]:.4%}'
        )

        print(
            f'High Confidence Errors: '
            f'{original["High Confidence Errors"]} -> '
            f'{full_scaled["High Confidence Errors"]} -> '
            f'{level_scaled["High Confidence Errors"]}'
        )

    del individual_probabilities
    del candidate_probabilities
    del X_masked

    gc.collect()

# --------------------------------------------------
# 12. Save results
# --------------------------------------------------

results_df = pd.DataFrame(results)

results_df.to_csv(
    RESULT_DIR /
    "incomplete_calibration_results.csv",
    index=False
)

pd.DataFrame(masking_summary).to_csv(
    RESULT_DIR / "masking_summary.csv",
    index=False
)

config = {

    "method": "temperature_scaling",

    "input_scope": "simulated_evidence_levels",

    "random_state": RANDOM_STATE,

    "classes": disease_names.tolist(),

    "evidence_levels": EVIDENCE_LEVELS,

    "models": temperature_config,

    "deployment_ready": False
}

with open(
    MODEL_DIR /
    "incomplete_calibration_config.json",
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        config,
        file,
        indent=4
    )

# --------------------------------------------------
# 13. Temperature comparison
# --------------------------------------------------

specific_results = results_df[
    results_df["Method"] ==
    "Evidence-Specific Temperature"
]

temperature_table = specific_results.pivot(
    index="Model",
    columns="Evidence Level",
    values="Temperature"
)

temperature_table = temperature_table[
    EVIDENCE_LEVELS
]

temperature_table.to_csv(
    RESULT_DIR /
    "temperature_comparison.csv"
)

print("\n" + "=" * 60)
print("TEMPERATURE COMPARISON")
print("=" * 60)

print(
    temperature_table
    .round(6)
    .to_string()
)

# --------------------------------------------------
# 14. Calibration improvements
# --------------------------------------------------

improvements = []

for name in candidate_names:

    for level in EVIDENCE_LEVELS:

        subset = results_df[
            (results_df["Model"] == name)
            & (results_df["Evidence Level"] == level)
        ]

        original = subset[
            subset["Method"] == "Original"
        ].iloc[0]

        full = subset[
            subset["Method"] ==
            "Full-Evidence Temperature"
        ].iloc[0]

        specific = subset[
            subset["Method"] ==
            "Evidence-Specific Temperature"
        ].iloc[0]

        improvements.append({

            "Model": name,

            "Evidence Level": level,

            "Original Log Loss":
                original["Log Loss"],

            "Full Temperature Log Loss":
                full["Log Loss"],

            "Specific Temperature Log Loss":
                specific["Log Loss"],

            "Log Loss Improvement":
                original["Log Loss"]
                - specific["Log Loss"],

            "Original ECE":
                original["ECE"],

            "Specific ECE":
                specific["ECE"],

            "ECE Improvement":
                original["ECE"]
                - specific["ECE"],

            "Original High Confidence Errors":
                original["High Confidence Errors"],

            "Specific High Confidence Errors":
                specific["High Confidence Errors"],

            "Specific High Confidence Coverage":
                specific["High Confidence Coverage"],

            "Specific High Confidence Error Rate":
                specific["High Confidence Error Rate"]
        })

improvement_df = pd.DataFrame(
    improvements
)

improvement_df.to_csv(
    RESULT_DIR /
    "incomplete_calibration_improvements.csv",
    index=False
)

print("\n" + "=" * 60)
print("CALIBRATION IMPROVEMENTS")
print("=" * 60)

print(
    improvement_df[
        [
            "Model",
            "Evidence Level",
            "Original Log Loss",
            "Full Temperature Log Loss",
            "Specific Temperature Log Loss",
            "Original ECE",
            "Specific ECE"
        ]
    ].round(6).to_string(index=False)
)

# --------------------------------------------------
# 15. Best candidates at each evidence level
# --------------------------------------------------

print("\n" + "=" * 60)
print("BEST CALIBRATED CANDIDATES")
print("=" * 60)

for level in EVIDENCE_LEVELS:

    subset = specific_results[
        specific_results["Evidence Level"] == level
    ]

    best_accuracy = subset.loc[
        subset["Accuracy"].idxmax()
    ]

    best_loss = subset.loc[
        subset["Log Loss"].idxmin()
    ]

    best_ece = subset.loc[
        subset["ECE"].idxmin()
    ]

    print(f"\nEvidence level: {level}%")

    print(
        "Best Accuracy:",
        best_accuracy["Model"],
        f'{best_accuracy["Accuracy"]:.4%}'
    )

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

# --------------------------------------------------
# 16. Generate visualizations
# --------------------------------------------------

print("\nGenerating visualizations...")

for name in candidate_names:

    safe_name = (
        name.lower()
        .replace(" ", "_")
        .replace("-", "_")
    )

    subset = results_df[
        results_df["Model"] == name
    ]

    for metric, filename in [

        ("Log Loss", "log_loss"),

        ("ECE", "ece"),

        ("Average Confidence", "confidence"),

        ("High Confidence Error Rate", "error_rate")

    ]:

        plt.figure(figsize=(10, 6))

        for method in subset["Method"].unique():

            method_data = subset[
                subset["Method"] == method
            ].sort_values("Evidence Level")

            plt.plot(
                method_data["Evidence Level"],
                method_data[metric],
                marker="o",
                linewidth=2,
                label=method
            )

        plt.title(
            f"{name} - {metric}"
        )

        plt.xlabel("Evidence Level (%)")
        plt.ylabel(metric)

        plt.xticks(
            sorted(EVIDENCE_LEVELS)
        )

        plt.grid(alpha=0.3)
        plt.legend()
        plt.tight_layout()

        plt.savefig(
            RESULT_DIR /
            f"{safe_name}_{filename}.png",
            dpi=300
        )

        plt.close()

# --------------------------------------------------
# 17. Final summary
# --------------------------------------------------

elapsed = time.perf_counter() - start_time

print("\n" + "=" * 60)
print("FINAL INCOMPLETE CALIBRATION SUMMARY")
print("=" * 60)

print("Candidate models:", len(candidate_names))

print("Evidence levels:", len(EVIDENCE_LEVELS))

print(
    "Calibration experiments:",
    len(candidate_names) * len(EVIDENCE_LEVELS)
)

print("Total evaluations:", len(results_df))

print("Calibration records:", len(y_cal))

print("Assessment records:", len(y_assess))

print(f"Execution time: {elapsed:.2f} seconds")

print("\nTemperature configuration saved.")
print("Calibration results saved.")
print("Comparison tables saved.")
print("Visualizations saved.")

print("\nNOTE:")
print("Evidence availability is simulated.")
print("True evidence completeness is unknown at deployment.")
print("Temperatures are experimental, not deployment-ready.")
print("Independent test evaluation is still required.")

print("\n" + "=" * 60)
print("INCOMPLETE EVIDENCE CALIBRATION COMPLETED")
print("=" * 60)
