
import gc
import json
import re
import time
import joblib
import numpy as np
import pandas as pd

from pathlib import Path
from scipy.sparse import load_npz

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    log_loss
)


# --------------------------------------------------
# 1. Configuration
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = BASE_DIR / "experiments" / "outputs"

MODEL_DIR = (
    BASE_DIR / "backend" / "assets_v2" / "models"
)

OUTPUT_DIR = DATA_DIR / "optimized_reliability"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OPTIMIZED_RF = (
    DATA_DIR
    / "random_forest_optimization"
    / "random_forest_75.pkl"
)

EVIDENCE_LEVELS = [3, 5, 7, 10, "all"]

RANDOM_STATE = 42

BATCH_SIZE = 1000

# Current uncertainty policy
MIN_ACTIVE_EVIDENCE = 3
PREFERRED_ACTIVE_EVIDENCE = 5

MIN_TOP_SCORE = 0.60
MIN_SCORE_MARGIN = 0.20
MIN_MODEL_AGREEMENT = 0.80
MAX_NORMALIZED_ENTROPY = 0.50


# --------------------------------------------------
# 2. Load validation dataset
# --------------------------------------------------

print("=" * 70)
print("MEDPREDICT AI - OPTIMIZED RELIABILITY EVALUATION")
print("=" * 70)

X_val = load_npz(
    DATA_DIR / "X_val_clean.npz"
).tocsr().astype(np.float32)

X_val.eliminate_zeros()

y_val = np.load(
    DATA_DIR / "y_val_clean.npy"
)

vectorizer = joblib.load(
    MODEL_DIR / "vectorizer.pkl"
)

label_encoder = joblib.load(
    MODEL_DIR / "label_encoder.pkl"
)

feature_names = vectorizer.get_feature_names_out()

classes = np.arange(len(label_encoder.classes_))

N_CLASSES = len(classes)

N_RECORDS = X_val.shape[0]

print("\nValidation records:", N_RECORDS)
print("Encoded features:", X_val.shape[1])
print("Disease categories:", N_CLASSES)


# --------------------------------------------------
# 3. Ensemble configuration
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
        MODEL_DIR / "random_forest.pkl",

    "LightGBM":
        MODEL_DIR / "lightgbm.pkl",

    "Tuned LightGBM":
        MODEL_DIR / "tuned_lightgbm.pkl"
}

assert set(weights) == set(MODEL_FILES)

assert np.isclose(sum(weights.values()), 1.0)

print("\nOriginal Random Forest: 200 trees")
print("Optimized Random Forest: 75 trees")
print("Ensemble components: 5")
print("Calibration: DISABLED")


# --------------------------------------------------
# 4. Identify evidence feature groups
# --------------------------------------------------

feature_groups = {}

for index, name in enumerate(feature_names):

    match = re.match(
        r"^(E_\d+)(?:_|$)",
        str(name)
    )

    if match:

        feature_groups[index] = match.group(1)

print(
    "\nEncoded evidence groups:",
    len(set(feature_groups.values()))
)


# --------------------------------------------------
# 5. Generate reproducible evidence order
# --------------------------------------------------

rng = np.random.default_rng(RANDOM_STATE)

row_group_orders = []

for row_index in range(N_RECORDS):

    start = X_val.indptr[row_index]
    end = X_val.indptr[row_index + 1]

    indices = X_val.indices[start:end]

    groups = sorted({

        feature_groups[index]

        for index in indices

        if index in feature_groups
    })

    shuffled_groups = rng.permutation(
        groups
    ).tolist()

    row_group_orders.append(shuffled_groups)

print("Evidence masking order generated.")


# --------------------------------------------------
# 6. Create masked validation dataset
# --------------------------------------------------

def mask_evidence(level):

    X_masked = X_val.copy()

    active_counts = np.zeros(
        N_RECORDS,
        dtype=np.int32
    )

    for row_index in range(N_RECORDS):

        groups = row_group_orders[row_index]

        if level == "all":

            selected = set(groups)

        else:

            selected = set(groups[:level])

        active_counts[row_index] = len(selected)

        start = X_masked.indptr[row_index]
        end = X_masked.indptr[row_index + 1]

        for position in range(start, end):

            column = X_masked.indices[position]

            group = feature_groups.get(column)

            # Preserve demographic features.
            if group is None:
                continue

            if group not in selected:

                X_masked.data[position] = 0

    X_masked.eliminate_zeros()

    return X_masked, active_counts


# --------------------------------------------------
# 7. Probability prediction
# --------------------------------------------------

def predict_probabilities(model, name, X):

    if not np.array_equal(
        model.classes_,
        classes
    ):

        raise ValueError(
            f"Class mismatch: {name}"
        )

    outputs = []

    for start in range(
        0, X.shape[0], BATCH_SIZE
    ):

        batch = X[start:start + BATCH_SIZE]

        if "LightGBM" in name:

            batch = pd.DataFrame(
                batch.toarray().astype(np.float32),
                columns=feature_names
            )

        probabilities = model.predict_proba(batch)

        outputs.append(probabilities)

    probabilities = np.vstack(outputs)

    if not np.isfinite(probabilities).all():

        raise ValueError(
            f"Invalid probabilities: {name}"
        )

    if np.any(probabilities < 0):

        raise ValueError(
            f"Negative probabilities: {name}"
        )

    probabilities /= probabilities.sum(
        axis=1,
        keepdims=True
    )

    return probabilities


# --------------------------------------------------
# 8. Uncertainty and reliability metrics
# --------------------------------------------------

def evaluate(
    name,
    level,
    probabilities,
    component_predictions,
    active_counts
):

    predictions = np.argmax(
        probabilities,
        axis=1
    )

    sorted_probabilities = np.sort(
        probabilities,
        axis=1
    )

    top_scores = sorted_probabilities[:, -1]

    margins = (
        sorted_probabilities[:, -1]
        - sorted_probabilities[:, -2]
    )

    component_predictions = np.column_stack(
        component_predictions
    )

    agreement = np.mean(
        component_predictions
        == predictions[:, None],
        axis=1
    )

    entropy = -np.sum(

        probabilities * np.log(
            np.clip(probabilities, 1e-15, 1.0)
        ),

        axis=1

    ) / np.log(N_CLASSES)

    correct = predictions == y_val

    # Simulate current backend uncertainty policy.
    inference_eligible = (
        active_counts >= MIN_ACTIVE_EVIDENCE
    )

    accepted = (

        inference_eligible

        & (
            active_counts
            >= PREFERRED_ACTIVE_EVIDENCE
        )

        & (top_scores >= MIN_TOP_SCORE)

        & (margins >= MIN_SCORE_MARGIN)

        & (agreement >= MIN_MODEL_AGREEMENT)

        & (
            entropy
            <= MAX_NORMALIZED_ENTROPY
        )
    )

    accepted_count = int(accepted.sum())

    incorrect_accepted = int(
        np.sum(accepted & ~correct)
    )

    correct_accepted = int(
        np.sum(accepted & correct)
    )

    accepted_accuracy = (

        correct_accepted / accepted_count

        if accepted_count > 0

        else None
    )

    top3 = np.argsort(
        probabilities,
        axis=1
    )[:, -3:]

    top5 = np.argsort(
        probabilities,
        axis=1
    )[:, -5:]

    result = {

        "model": name,

        "evidence_level": str(level),

        "average_active_evidence": float(
            active_counts.mean()
        ),

        "raw_accuracy": accuracy_score(
            y_val,
            predictions
        ),

        "macro_f1": f1_score(
            y_val,
            predictions,
            average="macro",
            zero_division=0
        ),

        "top3_accuracy": float(
            np.mean(
                np.any(
                    top3 == y_val[:, None],
                    axis=1
                )
            )
        ),

        "top5_accuracy": float(
            np.mean(
                np.any(
                    top5 == y_val[:, None],
                    axis=1
                )
            )
        ),

        "log_loss": log_loss(
            y_val,
            probabilities,
            labels=classes
        ),

        "coverage": float(
            accepted.mean()
        ),

        "accepted_accuracy": accepted_accuracy,

        "accepted_predictions": accepted_count,

        "correct_accepted": correct_accepted,

        "incorrect_accepted": incorrect_accepted,

        "withheld_predictions": int(
            N_RECORDS - accepted_count
        ),

        "insufficient_evidence": int(
            np.sum(~inference_eligible)
        ),

        "average_model_agreement": float(
            agreement.mean()
        ),

        "average_entropy": float(
            entropy.mean()
        ),

        "high_confidence_errors": int(
            np.sum(
                (top_scores >= 0.90)
                & ~correct
            )
        )
    }

    return result


# --------------------------------------------------
# 9. Display evaluation results
# --------------------------------------------------

def print_result(result):

    print("\nModel:", result["model"])

    print(
        f"Raw accuracy: "
        f"{result['raw_accuracy']:.4%}"
    )

    print(
        f"Macro F1: "
        f"{result['macro_f1']:.4%}"
    )

    print(
        f"Top-3 accuracy: "
        f"{result['top3_accuracy']:.4%}"
    )

    print(
        f"Log loss: "
        f"{result['log_loss']:.6f}"
    )

    print(
        f"Coverage: "
        f"{result['coverage']:.4%}"
    )

    accepted_accuracy = result[
        "accepted_accuracy"
    ]

    if accepted_accuracy is None:

        print("Accepted accuracy: N/A")

    else:

        print(
            f"Accepted accuracy: "
            f"{accepted_accuracy:.4%}"
        )

    print(
        "Accepted predictions:",
        result["accepted_predictions"]
    )

    print(
        "Incorrect accepted:",
        result["incorrect_accepted"]
    )

    print(
        "Withheld predictions:",
        result["withheld_predictions"]
    )

    print(
        "High-confidence errors:",
        result["high_confidence_errors"]
    )


# --------------------------------------------------
# 10. Run comparison
# --------------------------------------------------

results = []

experiment_start = time.perf_counter()

for level in EVIDENCE_LEVELS:

    print("\n" + "=" * 70)
    print("EVIDENCE LEVEL:", level)
    print("=" * 70)

    X_masked, active_counts = mask_evidence(
        level
    )

    print(
        f"Average active evidence: "
        f"{active_counts.mean():.2f}"
    )

    base_probabilities = np.zeros(

        (N_RECORDS, N_CLASSES),

        dtype=np.float64
    )

    base_predictions = []

    # Evaluate the four unchanged models.

    for name, path in MODEL_FILES.items():

        if name == "Random Forest":
            continue

        print("Evaluating:", name)

        model = joblib.load(path)

        if hasattr(model, "n_jobs"):

            model.n_jobs = 1

        probabilities = predict_probabilities(
            model,
            name,
            X_masked
        )

        base_probabilities += (
            weights[name] * probabilities
        )

        base_predictions.append(
            np.argmax(
                probabilities,
                axis=1
            )
        )

        del model
        del probabilities

        gc.collect()

    # Compare original and optimized forests.

    candidates = [

        (
            "Original Ensemble (200 trees)",
            MODEL_FILES["Random Forest"],
            200
        ),

        (
            "Optimized Ensemble (75 trees)",
            OPTIMIZED_RF,
            75
        )
    ]

    for name, path, tree_count in candidates:

        print("\nEvaluating:", name)

        forest = joblib.load(path)

        forest.n_jobs = 1
        forest.verbose = 0

        assert len(
            forest.estimators_
        ) == tree_count

        rf_probabilities = predict_probabilities(

            forest,

            "Random Forest",

            X_masked
        )

        ensemble_probabilities = (

            base_probabilities

            + weights["Random Forest"]
            * rf_probabilities
        )

        ensemble_probabilities /= (
            ensemble_probabilities.sum(
                axis=1,
                keepdims=True
            )
        )

        component_predictions = (

            base_predictions

            + [
                np.argmax(
                    rf_probabilities,
                    axis=1
                )
            ]
        )

        result = evaluate(

            name,

            level,

            ensemble_probabilities,

            component_predictions,

            active_counts
        )

        results.append(result)

        print_result(result)

        del forest
        del rf_probabilities
        del ensemble_probabilities
        del component_predictions

        gc.collect()

    del X_masked
    del base_probabilities
    del base_predictions

    gc.collect()


# --------------------------------------------------
# 11. Save results
# --------------------------------------------------

comparison = pd.DataFrame(results)

comparison.to_csv(

    OUTPUT_DIR / "reliability_comparison.csv",

    index=False
)

with open(

    OUTPUT_DIR / "reliability_comparison.json",

    "w",

    encoding="utf-8"

) as file:

    json.dump(
        results,
        file,
        indent=4,
        allow_nan=False
    )


# --------------------------------------------------
# 12. Final comparison
# --------------------------------------------------

display = comparison.copy()

percentage_columns = [

    "raw_accuracy",

    "macro_f1",

    "coverage",

    "accepted_accuracy"
]

for column in percentage_columns:

    display[column] = display[column].map(

        lambda value:

        f"{value:.4%}"

        if pd.notna(value)

        else "N/A"
    )

columns = [

    "model",

    "evidence_level",

    "raw_accuracy",

    "macro_f1",

    "coverage",

    "accepted_accuracy",

    "incorrect_accepted",

    "log_loss"
]

print("\n" + "=" * 70)
print("FINAL OPTIMIZED RELIABILITY RESULTS")
print("=" * 70)

print(
    display[columns].to_string(index=False)
)

elapsed = time.perf_counter() - experiment_start

print(
    f"\nTotal evaluation time: "
    f"{elapsed:.2f} seconds"
)

print("\nResults saved to:", OUTPUT_DIR)

print("\nOriginal production model preserved.")
print("Final test dataset not used.")
print("Calibration disabled.")
print("Synthetic evidence masking only.")
print("Uncertainty thresholds are not clinically validated.")

print("\n" + "=" * 70)
print("RELIABILITY EVALUATION COMPLETED")
print("=" * 70)
