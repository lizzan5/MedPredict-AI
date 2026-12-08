
import copy
import gc
import time
import json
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

MODEL_DIR = (
    BASE_DIR / "backend" / "assets_v2" / "models"
)

DATA_DIR = (
    BASE_DIR / "experiments" / "outputs"
)

OUTPUT_DIR = DATA_DIR / "random_forest_optimization"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

TREE_COUNTS = [200, 150, 100, 75, 50, 25]

BATCH_SIZE = 1000

RANDOM_STATE = 42


# --------------------------------------------------
# 2. Load validation dataset
# --------------------------------------------------

print("=" * 65)
print("MEDPREDICT AI - RANDOM FOREST OPTIMIZATION")
print("=" * 65)

print("\nLoading clean validation dataset...")

X_val = load_npz(
    DATA_DIR / "X_val_clean.npz"
)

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

print("Validation records:", X_val.shape[0])
print("Features:", X_val.shape[1])
print("Disease categories:", len(classes))


# --------------------------------------------------
# 3. Load ensemble configuration
# --------------------------------------------------

with open(
    MODEL_DIR / "best_ensemble_config.json",
    "r",
    encoding="utf-8"
) as file:

    ensemble_config = json.load(file)

weights = dict(zip(
    ensemble_config["models"],
    ensemble_config["weights"]
))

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
        "tuned_lightgbm.pkl"
}

assert set(weights) == set(MODEL_FILES)
assert np.isclose(sum(weights.values()), 1.0)

print("\nEnsemble weights:")

for name, weight in weights.items():
    print(f"{name}: {weight:.2f}")


# --------------------------------------------------
# 4. Batched probability prediction
# --------------------------------------------------

def predict_probabilities(model, name):

    if not np.array_equal(model.classes_, classes):
        raise ValueError(
            f"Class mismatch: {name}"
        )

    predictions = []

    for start in range(
        0, X_val.shape[0], BATCH_SIZE
    ):

        end = start + BATCH_SIZE

        batch = X_val[start:end]

        if "LightGBM" in name:

            batch = pd.DataFrame(
                batch.toarray().astype(np.float32),
                columns=feature_names
            )

        probabilities = model.predict_proba(batch)

        predictions.append(probabilities)

    return np.vstack(predictions)


# --------------------------------------------------
# 5. Evaluate four unchanged ensemble models
# --------------------------------------------------

print("\nCalculating unchanged ensemble components...")

base_probabilities = np.zeros(
    (X_val.shape[0], len(classes)),
    dtype=np.float64
)

for name, filename in MODEL_FILES.items():

    if name == "Random Forest":
        continue

    print(f"\nLoading {name}...")

    model = joblib.load(
        MODEL_DIR / filename
    )

    if hasattr(model, "n_jobs"):
        model.n_jobs = 1

    probabilities = predict_probabilities(
        model, name
    )

    base_probabilities += (
        weights[name] * probabilities
    )

    print(f"{name}: completed")

    del model
    del probabilities

    gc.collect()


# --------------------------------------------------
# 6. Load original Random Forest
# --------------------------------------------------

print("\nLoading original Random Forest...")

original_model = joblib.load(
    MODEL_DIR / "random_forest.pkl"
)

original_model.n_jobs = 1
original_model.verbose = 0

original_trees = original_model.estimators_

print("Original trees:", len(original_trees))

assert max(TREE_COUNTS) <= len(original_trees)

rng = np.random.default_rng(RANDOM_STATE)

tree_order = rng.permutation(
    len(original_trees)
)

results = []


# --------------------------------------------------
# 7. Evaluate smaller Random Forest models
# --------------------------------------------------

for tree_count in TREE_COUNTS:

    print("\n" + "=" * 65)
    print(f"EVALUATING {tree_count} TREES")
    print("=" * 65)

    # Shallow copy avoids duplicating all tree data.
    candidate = copy.copy(original_model)

    if tree_count == len(original_trees):

        candidate.estimators_ = list(
            original_trees
        )

    else:

        selected_indices = sorted(
            tree_order[:tree_count]
        )

        candidate.estimators_ = [
            original_trees[i]
            for i in selected_indices
        ]

    candidate.n_estimators = tree_count
    candidate.n_jobs = 1
    candidate.verbose = 0

    # Random Forest probabilities
    start = time.perf_counter()

    rf_probabilities = predict_probabilities(
        candidate,
        "Random Forest"
    )

    inference_time = time.perf_counter() - start

    rf_predictions = np.argmax(
        rf_probabilities,
        axis=1
    )

    # Five-model ensemble probabilities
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

    ensemble_predictions = np.argmax(
        ensemble_probabilities,
        axis=1
    )

    # Save experimental model
    model_path = (
        OUTPUT_DIR
        / f"random_forest_{tree_count}.pkl"
    )

    joblib.dump(
        candidate,
        model_path,
        compress=3
    )

    file_size = (
        model_path.stat().st_size
        / (1024 ** 2)
    )

    # Calculate evaluation metrics
    result = {

        "trees": tree_count,

        "rf_accuracy": accuracy_score(
            y_val,
            rf_predictions
        ),

        "rf_macro_f1": f1_score(
            y_val,
            rf_predictions,
            average="macro",
            zero_division=0
        ),

        "ensemble_accuracy": accuracy_score(
            y_val,
            ensemble_predictions
        ),

        "ensemble_macro_f1": f1_score(
            y_val,
            ensemble_predictions,
            average="macro",
            zero_division=0
        ),

        "ensemble_log_loss": log_loss(
            y_val,
            ensemble_probabilities,
            labels=classes
        ),

        "ensemble_errors": int(
            np.sum(
                ensemble_predictions != y_val
            )
        ),

        "model_size_mib": file_size,

        "rf_inference_seconds": inference_time
    }

    results.append(result)

    print(
        f"RF accuracy: "
        f"{result['rf_accuracy']:.4%}"
    )

    print(
        f"RF macro F1: "
        f"{result['rf_macro_f1']:.4%}"
    )

    print(
        f"Ensemble accuracy: "
        f"{result['ensemble_accuracy']:.4%}"
    )

    print(
        f"Ensemble macro F1: "
        f"{result['ensemble_macro_f1']:.4%}"
    )

    print(
        f"Ensemble log loss: "
        f"{result['ensemble_log_loss']:.6f}"
    )

    print(
        f"Ensemble errors: "
        f"{result['ensemble_errors']}"
    )

    print(
        f"Model size: "
        f"{file_size:.2f} MiB"
    )

    print(
        f"RF validation inference time: "
        f"{inference_time:.2f} seconds"
    )

    del candidate
    del rf_probabilities
    del rf_predictions
    del ensemble_probabilities
    del ensemble_predictions

    gc.collect()


# --------------------------------------------------
# 8. Final comparison
# --------------------------------------------------

comparison = pd.DataFrame(results)

baseline_accuracy = comparison.loc[
    comparison["trees"] == 200,
    "ensemble_accuracy"
].iloc[0]

comparison["accuracy_change_pp"] = (
    comparison["ensemble_accuracy"]
    - baseline_accuracy
) * 100

comparison.to_csv(
    OUTPUT_DIR / "optimization_results.csv",
    index=False
)

display = comparison.copy()

for column in [
    "rf_accuracy",
    "rf_macro_f1",
    "ensemble_accuracy",
    "ensemble_macro_f1"
]:

    display[column] = display[column].map(
        lambda value: f"{value:.4%}"
    )

print("\n" + "=" * 65)
print("FINAL RANDOM FOREST OPTIMIZATION RESULTS")
print("=" * 65)

print(display.to_string(index=False))

print("\nResults saved to:")
print(OUTPUT_DIR)

print("\nOriginal production model preserved.")
print("No model retraining performed.")
print("Final test dataset not used.")
print("Peak RAM benchmarking still required.")

print("\n" + "=" * 65)
print("OPTIMIZATION EXPERIMENT COMPLETED")
print("=" * 65)
