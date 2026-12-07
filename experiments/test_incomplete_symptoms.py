
import numpy as np
import pandas as pd
import joblib
import json
import re
import time
import gc

from pathlib import Path
from scipy.sparse import load_npz

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    top_k_accuracy_score,
    log_loss,
    classification_report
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

ROBUSTNESS_DIR = OUTPUT_DIR / "robustness"

ROBUSTNESS_DIR.mkdir(
    parents=True,
    exist_ok=True
)

RANDOM_STATE = 42

EVIDENCE_LEVELS = [
    1.00,
    0.75,
    0.50,
    0.25,
    0.10
]

print("=" * 60)
print("MEDPREDICT AI V2 - INCOMPLETE SYMPTOM TESTING")
print("=" * 60)

start_time = time.perf_counter()

# --------------------------------------------------
# 1. Load clean validation dataset
# --------------------------------------------------

print("\nLoading validation dataset...")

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

print("Validation records:", X_val.shape[0])
print("Features:", X_val.shape[1])
print("Disease categories:", len(classes))

# --------------------------------------------------
# 2. Identify evidence feature groups
# --------------------------------------------------

print("\n" + "=" * 60)
print("1. IDENTIFYING EVIDENCE GROUPS")
print("=" * 60)

feature_groups = {}

protected_features = []

for index, feature in enumerate(feature_names):

    if feature == "AGE" or feature.startswith("SEX_"):

        protected_features.append(index)
        continue

    match = re.match(
        r"^(E_\d+)(?:_|$)",
        feature
    )

    if match:

        feature_groups[index] = match.group(1)

    else:

        raise ValueError(
            f"Unexpected feature: {feature}"
        )

unique_groups = set(
    feature_groups.values()
)

print(
    "Protected features:",
    [
        feature_names[i]
        for i in protected_features
    ]
)

print(
    "Evidence feature columns:",
    len(feature_groups)
)

print(
    "Unique evidence groups:",
    len(unique_groups)
)

# --------------------------------------------------
# 3. Generate reproducible evidence ordering
# --------------------------------------------------

print("\nPreparing evidence masking...")

rng = np.random.default_rng(
    RANDOM_STATE
)

row_group_orders = []

original_group_counts = []

for row in range(X_val.shape[0]):

    start = X_val.indptr[row]
    end = X_val.indptr[row + 1]

    active_columns = X_val.indices[start:end]

    active_groups = sorted({
        feature_groups[column]

        for column in active_columns

        if column in feature_groups
    })

    shuffled_groups = rng.permutation(
        active_groups
    ).tolist()

    row_group_orders.append(
        shuffled_groups
    )

    original_group_counts.append(
        len(active_groups)
    )

print(
    "Average original evidence groups:",
    round(np.mean(original_group_counts), 2)
)

# --------------------------------------------------
# 4. Create incomplete evidence datasets
# --------------------------------------------------

def mask_evidence(X, fraction):

    X_masked = X.copy()

    retained_counts = []

    for row in range(X.shape[0]):

        groups = row_group_orders[row]

        total_groups = len(groups)

        if total_groups == 0:

            retained_counts.append(0)
            continue

        keep_count = max(
            1,
            int(np.ceil(total_groups * fraction))
        )

        retained_groups = set(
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

            group = feature_groups[column]

            if group not in retained_groups:

                X_masked.data[position] = 0

    X_masked.eliminate_zeros()

    return X_masked, retained_counts


masked_datasets = {}

masking_summary = []

print("\n" + "=" * 60)
print("2. GENERATING INCOMPLETE DATASETS")
print("=" * 60)

for fraction in EVIDENCE_LEVELS:

    level = int(round(fraction * 100))

    X_masked, retained_counts = mask_evidence(
        X_val,
        fraction
    )

    masked_datasets[level] = X_masked

    average_groups = float(
        np.mean(retained_counts)
    )

    actual_retained = (
        sum(retained_counts)
        / sum(original_group_counts)
    )

    masking_summary.append({
        "Evidence Level": level,
        "Average Evidence Groups": average_groups,
        "Actual Retained Fraction": actual_retained,
        "Nonzero Features": X_masked.nnz
    })

    print(f"\nEvidence level: {level}%")

    print(
        f"Average retained groups: "
        f"{average_groups:.2f}"
    )

    print(
        f"Actual retained evidence: "
        f"{actual_retained:.2%}"
    )

    print(
        "Dataset shape:",
        X_masked.shape
    )

pd.DataFrame(masking_summary).to_csv(
    ROBUSTNESS_DIR / "masking_summary.csv",
    index=False
)

# --------------------------------------------------
# 5. Define trained models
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

# --------------------------------------------------
# 6. Load ensemble configuration
# --------------------------------------------------

with open(
    MODEL_DIR / "best_ensemble_config.json",
    "r",
    encoding="utf-8"
) as file:

    best_config = json.load(file)

if best_config["classes"] != disease_names.tolist():

    raise ValueError(
        "Ensemble disease class mismatch."
    )

ensemble_configs = {
    "Five-Model Ensemble": {
        "models": best_config["models"],
        "weights": best_config["weights"]
    },

    "Two-Model Ensemble": {
        "models": [
            "Tuned Logistic Regression",
            "LightGBM"
        ],
        "weights": [0.5, 0.5]
    }
}

# --------------------------------------------------
# 7. Prepare model-specific input
# --------------------------------------------------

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

# --------------------------------------------------
# 8. Model evaluation function
# --------------------------------------------------

results = []

def evaluate(
    model_name,
    level,
    probabilities
):

    probabilities = np.asarray(
        probabilities,
        dtype=np.float64
    )

    if probabilities.shape != (
        len(y_val),
        len(classes)
    ):

        raise ValueError(
            f"Invalid probability shape: {model_name}"
        )

    if not np.isfinite(probabilities).all():

        raise ValueError(
            f"Invalid probabilities: {model_name}"
        )

    if np.any(probabilities < 0):

        raise ValueError(
            f"Negative probabilities: {model_name}"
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
            f"Probability sum mismatch: {model_name}"
        )

    probabilities = probabilities / row_sums

    predictions = classes[
        np.argmax(probabilities, axis=1)
    ]

    accuracy = accuracy_score(
        y_val,
        predictions
    )

    macro_precision = precision_score(
        y_val,
        predictions,
        labels=classes,
        average="macro",
        zero_division=0
    )

    macro_recall = recall_score(
        y_val,
        predictions,
        labels=classes,
        average="macro",
        zero_division=0
    )

    macro_f1 = f1_score(
        y_val,
        predictions,
        labels=classes,
        average="macro",
        zero_division=0
    )

    top3 = top_k_accuracy_score(
        y_val,
        probabilities,
        k=3,
        labels=classes
    )

    top5 = top_k_accuracy_score(
        y_val,
        probabilities,
        k=5,
        labels=classes
    )

    loss = log_loss(
        y_val,
        probabilities,
        labels=classes
    )

    confidence = np.max(
        probabilities,
        axis=1
    )

    incorrect_mask = predictions != y_val

    incorrect = int(
        incorrect_mask.sum()
    )

    high_confidence_errors = int(
        np.sum(
            incorrect_mask
            & (confidence >= 0.90)
        )
    )

    incorrect_confidence = (
        float(confidence[incorrect_mask].mean())

        if incorrect > 0

        else np.nan
    )

    result = {
        "Model": model_name,
        "Evidence Level": level,
        "Accuracy": accuracy,
        "Macro Precision": macro_precision,
        "Macro Recall": macro_recall,
        "Macro F1": macro_f1,
        "Top-3 Accuracy": top3,
        "Top-5 Accuracy": top5,
        "Log Loss": loss,
        "Average Confidence": confidence.mean(),
        "Average Incorrect Confidence":
            incorrect_confidence,
        "High Confidence Errors":
            high_confidence_errors,
        "Incorrect Predictions": incorrect
    }

    results.append(result)

    print(
        f"{level:3d}% evidence | "
        f"Accuracy: {accuracy:.4%} | "
        f"Top-3: {top3:.4%} | "
        f"Macro F1: {macro_f1:.4%}"
    )

    safe_name = (
        model_name.lower()
        .replace(" ", "_")
        .replace("-", "_")
    )

    report = classification_report(
        y_val,
        predictions,
        labels=classes,
        target_names=disease_names,
        output_dict=True,
        zero_division=0
    )

    pd.DataFrame(report).transpose().to_csv(
        ROBUSTNESS_DIR /
        f"{safe_name}_{level}_report.csv"
    )

    return probabilities

# --------------------------------------------------
# 9. Initialize ensemble accumulators
# --------------------------------------------------

ensemble_probabilities = {}

for ensemble_name in ensemble_configs:

    ensemble_probabilities[ensemble_name] = {}

    for level in masked_datasets:

        ensemble_probabilities[
            ensemble_name
        ][level] = np.zeros(
            (len(y_val), len(classes)),
            dtype=np.float64
        )

# --------------------------------------------------
# 10. Test individual models
# --------------------------------------------------

print("\n" + "=" * 60)
print("3. TESTING INDIVIDUAL MODELS")
print("=" * 60)

for model_name, filename in model_files.items():

    print("\n" + "-" * 60)
    print(model_name.upper())
    print("-" * 60)

    model = joblib.load(
        MODEL_DIR / filename
    )

    model_classes = np.asarray(
        model.classes_,
        dtype=int
    )

    if not np.array_equal(
        model_classes,
        classes
    ):

        raise ValueError(
            f"Class mismatch: {model_name}"
        )

    for level, X_masked in masked_datasets.items():

        X_input = prepare_input(
            model_name,
            X_masked
        )

        probabilities = model.predict_proba(
            X_input
        )

        probabilities = evaluate(
            model_name,
            level,
            probabilities
        )

        # Add weighted probabilities to ensembles
        for ensemble_name, config in (
            ensemble_configs.items()
        ):

            if model_name not in config["models"]:
                continue

            weights = np.asarray(
                config["weights"],
                dtype=float
            )

            weights /= weights.sum()

            index = config["models"].index(
                model_name
            )

            weight = weights[index]

            ensemble_probabilities[
                ensemble_name
            ][level] += (
                probabilities * weight
            )

        del X_input
        del probabilities

    del model

    gc.collect()

# --------------------------------------------------
# 11. Evaluate ensemble models
# --------------------------------------------------

print("\n" + "=" * 60)
print("4. TESTING ENSEMBLE MODELS")
print("=" * 60)

for ensemble_name, level_predictions in (
    ensemble_probabilities.items()
):

    print("\n" + ensemble_name.upper())

    for level, probabilities in (
        level_predictions.items()
    ):

        evaluate(
            ensemble_name,
            level,
            probabilities
        )

# --------------------------------------------------
# 12. Save robustness results
# --------------------------------------------------

results_df = pd.DataFrame(results)

results_df.to_csv(
    ROBUSTNESS_DIR /
    "incomplete_symptom_results.csv",
    index=False
)

accuracy_table = results_df.pivot(
    index="Model",
    columns="Evidence Level",
    values="Accuracy"
)

accuracy_table = accuracy_table[
    [100, 75, 50, 25, 10]
]

top3_table = results_df.pivot(
    index="Model",
    columns="Evidence Level",
    values="Top-3 Accuracy"
)

top3_table = top3_table[
    [100, 75, 50, 25, 10]
]

f1_table = results_df.pivot(
    index="Model",
    columns="Evidence Level",
    values="Macro F1"
)

f1_table = f1_table[
    [100, 75, 50, 25, 10]
]

accuracy_table.to_csv(
    ROBUSTNESS_DIR /
    "robustness_accuracy_comparison.csv"
)

top3_table.to_csv(
    ROBUSTNESS_DIR /
    "robustness_top3_comparison.csv"
)

f1_table.to_csv(
    ROBUSTNESS_DIR /
    "robustness_macro_f1_comparison.csv"
)

# --------------------------------------------------
# 13. Display final accuracy comparison
# --------------------------------------------------

print("\n" + "=" * 60)
print("5. ACCURACY WITH INCOMPLETE EVIDENCE")
print("=" * 60)

print(
    (accuracy_table * 100)
    .round(4)
    .to_string()
)

print("\n" + "=" * 60)
print("6. TOP-3 ACCURACY COMPARISON")
print("=" * 60)

print(
    (top3_table * 100)
    .round(4)
    .to_string()
)

print("\n" + "=" * 60)
print("7. MACRO F1 COMPARISON")
print("=" * 60)

print(
    (f1_table * 100)
    .round(4)
    .to_string()
)

# --------------------------------------------------
# 14. Calculate accuracy degradation
# --------------------------------------------------

degradation = pd.DataFrame({
    "Model": accuracy_table.index,
    "Full Accuracy": accuracy_table[100].values,
    "50% Evidence Accuracy":
        accuracy_table[50].values,
    "25% Evidence Accuracy":
        accuracy_table[25].values,
    "10% Evidence Accuracy":
        accuracy_table[10].values
})

degradation["50% Evidence Drop (pp)"] = (
    degradation["Full Accuracy"]
    - degradation["50% Evidence Accuracy"]
) * 100

degradation["25% Evidence Drop (pp)"] = (
    degradation["Full Accuracy"]
    - degradation["25% Evidence Accuracy"]
) * 100

degradation["10% Evidence Drop (pp)"] = (
    degradation["Full Accuracy"]
    - degradation["10% Evidence Accuracy"]
) * 100

degradation.to_csv(
    ROBUSTNESS_DIR /
    "accuracy_degradation.csv",
    index=False
)

print("\n" + "=" * 60)
print("8. ACCURACY DEGRADATION")
print("=" * 60)

print(
    degradation[
        [
            "Model",
            "50% Evidence Drop (pp)",
            "25% Evidence Drop (pp)",
            "10% Evidence Drop (pp)"
        ]
    ].round(4).to_string(index=False)
)

# --------------------------------------------------
# 15. Find strongest models at each evidence level
# --------------------------------------------------

print("\n" + "=" * 60)
print("9. BEST MODELS BY EVIDENCE LEVEL")
print("=" * 60)

for level in [100, 75, 50, 25, 10]:

    subset = results_df[
        results_df["Evidence Level"] == level
    ]

    best_accuracy = subset.loc[
        subset["Accuracy"].idxmax()
    ]

    best_top3 = subset.loc[
        subset["Top-3 Accuracy"].idxmax()
    ]

    best_f1 = subset.loc[
        subset["Macro F1"].idxmax()
    ]

    print(f"\nEvidence level: {level}%")

    print(
        "Best accuracy:",
        best_accuracy["Model"],
        f'{best_accuracy["Accuracy"]:.4%}'
    )

    print(
        "Best Top-3:",
        best_top3["Model"],
        f'{best_top3["Top-3 Accuracy"]:.4%}'
    )

    print(
        "Best Macro F1:",
        best_f1["Model"],
        f'{best_f1["Macro F1"]:.4%}'
    )

# --------------------------------------------------
# 16. Confidence reliability
# --------------------------------------------------

print("\n" + "=" * 60)
print("10. CONFIDENCE RELIABILITY")
print("=" * 60)

confidence_table = results_df[
    results_df["Model"].isin([
        "Tuned Logistic Regression",
        "Two-Model Ensemble",
        "Five-Model Ensemble"
    ])
][
    [
        "Model",
        "Evidence Level",
        "Accuracy",
        "Average Confidence",
        "Average Incorrect Confidence",
        "High Confidence Errors"
    ]
]

print(
    confidence_table
    .round(4)
    .to_string(index=False)
)

confidence_table.to_csv(
    ROBUSTNESS_DIR /
    "confidence_reliability.csv",
    index=False
)

# --------------------------------------------------
# 17. Generate visualizations
# --------------------------------------------------

print("\nGenerating visualizations...")

for metric, filename, title in [
    (
        "Accuracy",
        "robustness_accuracy.png",
        "Accuracy vs Available Evidence"
    ),
    (
        "Top-3 Accuracy",
        "robustness_top3.png",
        "Top-3 Accuracy vs Available Evidence"
    ),
    (
        "Macro F1",
        "robustness_macro_f1.png",
        "Macro F1 vs Available Evidence"
    )
]:

    plt.figure(figsize=(13, 7))

    for model_name in results_df["Model"].unique():

        subset = results_df[
            results_df["Model"] == model_name
        ].sort_values("Evidence Level")

        plt.plot(
            subset["Evidence Level"],
            subset[metric] * 100,
            marker="o",
            linewidth=2,
            label=model_name
        )

    plt.title(title)

    plt.xlabel("Available Evidence (%)")

    plt.ylabel(f"{metric} (%)")

    plt.xticks([10, 25, 50, 75, 100])

    plt.grid(alpha=0.3)

    plt.legend(
        bbox_to_anchor=(1.02, 1),
        loc="upper left"
    )

    plt.tight_layout()

    plt.savefig(
        ROBUSTNESS_DIR / filename,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

# --------------------------------------------------
# 18. Final summary
# --------------------------------------------------

elapsed = time.perf_counter() - start_time

print("\n" + "=" * 60)
print("FINAL ROBUSTNESS TEST SUMMARY")
print("=" * 60)

print("Individual models:", len(model_files))

print("Ensemble models:", len(ensemble_configs))

print("Evidence levels:", len(EVIDENCE_LEVELS))

print("Total evaluations:", len(results_df))

print("Validation records:", len(y_val))

print(
    f"Execution time: {elapsed:.2f} seconds"
)

print("\nResults saved to:")

print(ROBUSTNESS_DIR)

print("\nAccuracy comparison saved.")
print("Top-3 comparison saved.")
print("Macro F1 comparison saved.")
print("Confidence reliability saved.")
print("Disease-wise reports saved.")
print("Visualizations saved.")

print("\nNOTE:")
print("This is simulated evidence masking.")
print("Results do not establish clinical accuracy.")

print("\n" + "=" * 60)
print("INCOMPLETE SYMPTOM TESTING COMPLETED")
print("=" * 60)
