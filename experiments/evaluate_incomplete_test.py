
import re
import gc
import json
import time
import joblib
import numpy as np
import pandas as pd

from pathlib import Path
from scipy.sparse import load_npz
from sklearn.model_selection import train_test_split

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    log_loss,
    top_k_accuracy_score,
    classification_report
)

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

# --------------------------------------------------
# 1. Project configuration
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_DIR = BASE_DIR / "models_v2"

TEST_DIR = (
    BASE_DIR / "experiments" / "outputs" / "final_test"
)

RESULT_DIR = TEST_DIR / "incomplete_evaluation"

RESULT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

RANDOM_SEED = 42
SAMPLE_SIZE = 20000
BATCH_SIZE = 5000

EVIDENCE_LEVELS = [
    1.00,
    0.75,
    0.50,
    0.25,
    0.10
]

start_time = time.perf_counter()

print("=" * 60)
print("MEDPREDICT AI V2 - INCOMPLETE TEST EVALUATION")
print("=" * 60)

# --------------------------------------------------
# 2. Load clean independent test data
# --------------------------------------------------

X_full = load_npz(
    TEST_DIR / "X_test_clean.npz"
).tocsr()

y_full = np.load(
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

assert X_full.shape[0] == len(y_full)

assert X_full.shape[1] == len(feature_names)

# --------------------------------------------------
# 3. Select stratified test sample
# --------------------------------------------------

all_indices = np.arange(
    len(y_full)
)

if len(y_full) > SAMPLE_SIZE:

    sample_indices, _ = train_test_split(
        all_indices,
        train_size=SAMPLE_SIZE,
        stratify=y_full,
        random_state=RANDOM_SEED
    )

else:

    sample_indices = all_indices

sample_indices = np.sort(
    sample_indices
)

X_test = X_full[sample_indices].tocsr()

y_test = y_full[sample_indices]

assert len(np.unique(y_test)) == len(classes)

np.save(
    RESULT_DIR / "sample_indices.npy",
    sample_indices
)

del X_full
del y_full

print("\nSelected test records:", len(y_test))

print("Disease categories:", len(classes))

print("Input features:", len(feature_names))

# --------------------------------------------------
# 4. Group evidence features
# --------------------------------------------------

print("\n" + "=" * 60)
print("1. IDENTIFYING EVIDENCE GROUPS")
print("=" * 60)

evidence_groups = {}

for column, feature in enumerate(feature_names):

    match = re.match(
        r"^(E_\d+)(?:_|$)",
        feature
    )

    if match:

        evidence_id = match.group(1)

        evidence_groups.setdefault(
            evidence_id,
            []
        ).append(column)

    elif feature == "AGE" or feature.startswith("SEX_"):

        continue

    else:

        raise ValueError(
            f"Unexpected feature: {feature}"
        )

group_names = sorted(
    evidence_groups.keys()
)

group_lookup = {
    name: index
    for index, name in enumerate(group_names)
}

column_to_group = np.full(
    len(feature_names),
    -1,
    dtype=np.int32
)

for group_name, columns in evidence_groups.items():

    for column in columns:

        column_to_group[column] = (
            group_lookup[group_name]
        )

print("Evidence groups:", len(group_names))

print("Age and sex features will be preserved.")

# --------------------------------------------------
# 5. Generate reproducible evidence masks
# --------------------------------------------------

X_test.sum_duplicates()
X_test.eliminate_zeros()
X_test.sort_indices()

rng = np.random.default_rng(
    RANDOM_SEED
)

# A shared random priority for each record and group.
# Lower evidence levels are nested within higher levels.

priorities = rng.random(
    (
        len(y_test),
        len(group_names)
    ),
    dtype=np.float32
)

active_groups = []

for row in range(X_test.shape[0]):

    start = X_test.indptr[row]
    end = X_test.indptr[row + 1]

    columns = X_test.indices[start:end]

    groups = column_to_group[columns]

    groups = np.unique(
        groups[groups >= 0]
    )

    order = np.argsort(
        priorities[row, groups]
    )

    active_groups.append(
        groups[order]
    )

del priorities

# --------------------------------------------------
# 6. Incomplete evidence generator
# --------------------------------------------------

def mask_evidence(X, availability):

    if availability == 1.0:

        return X.copy(), 1.0

    masked = X.copy()

    total_groups = 0
    retained_groups = 0

    for row, groups in enumerate(active_groups):

        count = len(groups)

        total_groups += count

        keep_count = int(
            np.floor(
                count * availability + 0.5
            )
        )

        keep_count = min(
            count,
            keep_count
        )

        retained_groups += keep_count

        keep_groups = groups[:keep_count]

        start = masked.indptr[row]
        end = masked.indptr[row + 1]

        columns = masked.indices[start:end]

        row_groups = column_to_group[columns]

        remove = (
            (row_groups >= 0)
            & ~np.isin(
                row_groups,
                keep_groups
            )
        )

        masked.data[start:end][remove] = 0

    masked.eliminate_zeros()

    actual_availability = (
        retained_groups / total_groups
        if total_groups > 0
        else 0.0
    )

    return masked, actual_availability

# --------------------------------------------------
# 7. Load frozen model configurations
# --------------------------------------------------

with open(
    MODEL_DIR / "best_ensemble_config.json",
    "r",
    encoding="utf-8"
) as file:

    ensemble_config = json.load(file)

assert ensemble_config["classes"] == (
    disease_names.tolist()
)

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

candidate_names = [

    "Logistic Regression",

    "Tuned Logistic Regression",

    "Two-Model Ensemble",

    "Five-Model Ensemble"
]

# --------------------------------------------------
# 8. Prediction helper
# --------------------------------------------------

def predict_batches(model, model_name, X):

    assert np.array_equal(
        np.asarray(
            model.classes_,
            dtype=int
        ),
        classes
    )

    probabilities = np.empty(
        (X.shape[0], len(classes)),
        dtype=np.float64
    )

    for start in range(
        0,
        X.shape[0],
        BATCH_SIZE
    ):

        end = min(
            start + BATCH_SIZE,
            X.shape[0]
        )

        X_batch = X[start:end]

        if model_name in [
            "LightGBM",
            "Tuned LightGBM"
        ]:

            X_input = pd.DataFrame(
                X_batch.toarray(),
                columns=feature_names
            )

        else:

            X_input = X_batch

        probabilities[start:end] = (
            model.predict_proba(X_input)
        )

    assert np.isfinite(probabilities).all()

    assert np.all(probabilities >= 0)

    assert np.allclose(
        probabilities.sum(axis=1),
        1.0,
        atol=1e-5
    )

    probabilities /= probabilities.sum(
        axis=1,
        keepdims=True
    )

    return probabilities

# --------------------------------------------------
# 9. Expected Calibration Error
# --------------------------------------------------

def calculate_ece(labels, probabilities):

    confidence = probabilities.max(axis=1)

    predictions = probabilities.argmax(axis=1)

    correct = (
        predictions == labels
    ).astype(float)

    bin_ids = np.minimum(
        (confidence * 15).astype(int),
        14
    )

    ece = 0.0

    for bin_id in range(15):

        mask = bin_ids == bin_id

        if mask.any():

            ece += (
                mask.mean()
                * abs(
                    correct[mask].mean()
                    - confidence[mask].mean()
                )
            )

    return float(ece)

# --------------------------------------------------
# 10. Model evaluation
# --------------------------------------------------

results = []


def evaluate(
    name,
    probabilities,
    availability,
    actual_availability
):

    predictions = probabilities.argmax(axis=1)

    confidence = probabilities.max(axis=1)

    incorrect = predictions != y_test

    high_confidence = confidence >= 0.90

    high_count = int(
        high_confidence.sum()
    )

    high_errors = int(
        np.sum(
            incorrect & high_confidence
        )
    )

    brier = np.mean(
        np.sum(probabilities ** 2, axis=1)
        - 2 * probabilities[
            np.arange(len(y_test)),
            y_test
        ]
        + 1
    )

    result = {

        "Model": name,

        "Evidence Availability": availability,

        "Actual Evidence Availability":
            actual_availability,

        "Records": len(y_test),

        "Accuracy": accuracy_score(
            y_test,
            predictions
        ),

        "Macro Precision": precision_score(
            y_test,
            predictions,
            labels=classes,
            average="macro",
            zero_division=0
        ),

        "Macro Recall": recall_score(
            y_test,
            predictions,
            labels=classes,
            average="macro",
            zero_division=0
        ),

        "Macro F1": f1_score(
            y_test,
            predictions,
            labels=classes,
            average="macro",
            zero_division=0
        ),

        "Top-3 Accuracy": top_k_accuracy_score(
            y_test,
            probabilities,
            k=3,
            labels=classes
        ),

        "Top-5 Accuracy": top_k_accuracy_score(
            y_test,
            probabilities,
            k=5,
            labels=classes
        ),

        "Log Loss": log_loss(
            y_test,
            probabilities,
            labels=classes
        ),

        "Brier Score": float(brier),

        "ECE": calculate_ece(
            y_test,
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
            high_count / len(y_test),

        "High Confidence Error Rate": (
            high_errors / high_count
            if high_count > 0
            else np.nan
        )
    }

    results.append(result)

    print(f"\n{name}")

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
        f'ECE: {result["ECE"]:.4%}'
    )

    print(
        f'Incorrect Predictions: '
        f'{result["Incorrect Predictions"]}'
    )

    print(
        f"High Confidence Errors: {high_errors}"
    )

    safe_name = (
        name.lower()
        .replace(" ", "_")
        .replace("-", "_")
    )

    prefix = (
        f"{safe_name}_"
        f"{int(availability * 100)}"
    )

    report = classification_report(
        y_test,
        predictions,
        labels=classes,
        target_names=disease_names,
        output_dict=True,
        zero_division=0
    )

    pd.DataFrame(report).transpose().to_csv(
        RESULT_DIR /
        f"{prefix}_classification_report.csv"
    )

    np.save(
        RESULT_DIR /
        f"{prefix}_probabilities.npy",
        probabilities
    )

    np.save(
        RESULT_DIR /
        f"{prefix}_predictions.npy",
        predictions
    )

# --------------------------------------------------
# 11. Run independent robustness experiments
# --------------------------------------------------

print("\n" + "=" * 60)
print("2. INCOMPLETE EVIDENCE EXPERIMENTS")
print("=" * 60)

for availability in EVIDENCE_LEVELS:

    print("\n" + "=" * 60)

    print(
        f"EVIDENCE AVAILABILITY: "
        f"{availability:.0%}"
    )

    print("=" * 60)

    X_masked, actual_availability = mask_evidence(
        X_test,
        availability
    )

    print(
        f"Actual retained evidence: "
        f"{actual_availability:.4%}"
    )

    probability_cache = {}

    # Load one model at a time to reduce RAM usage.

    for model_name, filename in model_files.items():

        print(
            f"Generating probabilities: {model_name}"
        )

        model = joblib.load(
            MODEL_DIR / filename
        )

        probability_cache[model_name] = (
            predict_batches(
                model,
                model_name,
                X_masked
            )
        )

        del model

        gc.collect()

    # Soft voting ensembles

    for name, config in ensemble_models.items():

        weights = np.asarray(
            config["weights"],
            dtype=np.float64
        )

        assert len(weights) == len(config["models"])

        assert np.all(weights >= 0)

        assert weights.sum() > 0

        weights /= weights.sum()

        combined = np.zeros(
            (len(y_test), len(classes)),
            dtype=np.float64
        )

        for model_name, weight in zip(
            config["models"],
            weights
        ):

            combined += (
                probability_cache[model_name]
                * weight
            )

        combined /= combined.sum(
            axis=1,
            keepdims=True
        )

        probability_cache[name] = combined

    # Evaluate the four selected candidates.

    for name in candidate_names:

        evaluate(
            name,
            probability_cache[name],
            availability,
            actual_availability
        )

    del probability_cache
    del X_masked

    gc.collect()

# --------------------------------------------------
# 12. Save complete results
# --------------------------------------------------

results_df = pd.DataFrame(
    results
)

results_df.to_csv(
    RESULT_DIR /
    "incomplete_test_results.csv",
    index=False
)

print("\n" + "=" * 60)
print("3. FINAL ACCURACY COMPARISON")
print("=" * 60)

accuracy_table = results_df.pivot(
    index="Evidence Availability",
    columns="Model",
    values="Accuracy"
).sort_index(
    ascending=False
)

print(
    (accuracy_table * 100)
    .round(4)
    .to_string()
)

accuracy_table.to_csv(
    RESULT_DIR /
    "incomplete_test_accuracy_comparison.csv"
)

# --------------------------------------------------
# 13. Accuracy degradation
# --------------------------------------------------

print("\n" + "=" * 60)
print("4. ACCURACY DEGRADATION")
print("=" * 60)

degradation = []

for name in candidate_names:

    model_results = results_df[
        results_df["Model"] == name
    ]

    full_accuracy = model_results.loc[
        model_results["Evidence Availability"] == 1.0,
        "Accuracy"
    ].iloc[0]

    for _, row in model_results.iterrows():

        degradation.append({

            "Model": name,

            "Evidence Availability":
                row["Evidence Availability"],

            "Accuracy": row["Accuracy"],

            "Accuracy Drop (pp)": (
                full_accuracy
                - row["Accuracy"]
            ) * 100
        })

degradation_df = pd.DataFrame(
    degradation
)

degradation_df.to_csv(
    RESULT_DIR /
    "accuracy_degradation.csv",
    index=False
)

print(
    degradation_df.round(6)
    .to_string(index=False)
)

# --------------------------------------------------
# 14. Best observed model at each level
# --------------------------------------------------

print("\n" + "=" * 60)
print("5. BEST OBSERVED MODEL BY EVIDENCE LEVEL")
print("=" * 60)

best_rows = []

for availability in EVIDENCE_LEVELS:

    subset = results_df[
        results_df["Evidence Availability"]
        == availability
    ]

    best = subset.sort_values(
        ["Accuracy", "Macro F1"],
        ascending=False
    ).iloc[0]

    best_rows.append(best.to_dict())

    print(
        f"{availability:.0%} evidence: "
        f'{best["Model"]} - '
        f'{best["Accuracy"]:.4%}'
    )

pd.DataFrame(best_rows).to_csv(
    RESULT_DIR /
    "best_observed_models.csv",
    index=False
)

# --------------------------------------------------
# 15. Generate visualizations
# --------------------------------------------------

print("\nGenerating visualizations...")


def plot_metric(
    metric,
    title,
    ylabel,
    filename,
    percentage=False
):

    plt.figure(
        figsize=(11, 7)
    )

    for name in candidate_names:

        subset = results_df[
            results_df["Model"] == name
        ].sort_values(
            "Evidence Availability"
        )

        values = subset[metric]

        if percentage:

            values = values * 100

        plt.plot(
            subset["Evidence Availability"] * 100,
            values,
            marker="o",
            linewidth=2,
            label=name
        )

    plt.xlabel("Available Evidence (%)")

    plt.ylabel(ylabel)

    plt.title(title)

    plt.xticks(
        [10, 25, 50, 75, 100]
    )

    plt.grid(
        alpha=0.25
    )

    plt.legend()

    plt.tight_layout()

    plt.savefig(
        RESULT_DIR / filename,
        dpi=300
    )

    plt.close()


plot_metric(
    "Accuracy",
    "Independent Test - Incomplete Evidence Accuracy",
    "Accuracy (%)",
    "incomplete_test_accuracy.png",
    percentage=True
)

plot_metric(
    "Macro F1",
    "Independent Test - Macro F1",
    "Macro F1 (%)",
    "incomplete_test_macro_f1.png",
    percentage=True
)

plot_metric(
    "Top-3 Accuracy",
    "Independent Test - Top-3 Accuracy",
    "Top-3 Accuracy (%)",
    "incomplete_test_top3.png",
    percentage=True
)

plot_metric(
    "ECE",
    "Independent Test - Calibration Error",
    "ECE (%)",
    "incomplete_test_ece.png",
    percentage=True
)

plot_metric(
    "High Confidence Errors",
    "Independent Test - High Confidence Errors",
    "Incorrect Predictions with Confidence >= 90%",
    "incomplete_test_confidence_errors.png"
)

# --------------------------------------------------
# 16. Final summary
# --------------------------------------------------

elapsed = time.perf_counter() - start_time

print("\n" + "=" * 60)
print("FINAL INCOMPLETE TEST SUMMARY")
print("=" * 60)

print("Independent test sample:", len(y_test))

print("Disease categories:", len(classes))

print("Evidence groups:", len(group_names))

print("Candidate models:", len(candidate_names))

print("Evidence levels:", len(EVIDENCE_LEVELS))

print("Total evaluations:", len(results_df))

print(
    f"Execution time: {elapsed:.2f} seconds"
)

print("\nResults saved.")

print("Classification reports saved.")

print("Prediction probabilities saved.")

print("Accuracy degradation saved.")

print("Visualizations saved.")

print("\nResults directory:")

print(RESULT_DIR)

print("\nNOTE:")

print("No models were retrained.")

print("No model parameters were changed.")

print("All candidates used identical evidence masks.")

print("Age and sex features were preserved.")

print("Probabilities are uncalibrated in this experiment.")

print("Missing evidence was simulated.")

print("Test rankings are descriptive only.")

print("Clinical reliability is not established.")

print("\n" + "=" * 60)
print("INCOMPLETE TEST EVALUATION COMPLETED")
print("=" * 60)
