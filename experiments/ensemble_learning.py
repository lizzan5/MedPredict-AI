
import numpy as np
import pandas as pd
import joblib
import json
import time

from pathlib import Path
from itertools import combinations

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    top_k_accuracy_score,
    classification_report,
    confusion_matrix,
    log_loss
)

# --------------------------------------------------
# Project paths
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent
OUTPUT_DIR = BASE_DIR / "experiments" / "outputs"
MODEL_DIR = BASE_DIR / "models_v2"

print("=" * 60)
print("MEDPREDICT AI V2 - ENSEMBLE LEARNING")
print("=" * 60)

start_time = time.perf_counter()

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

num_samples = len(y_val)
num_classes = len(classes)

print("\nValidation records:", num_samples)
print("Disease categories:", num_classes)

# --------------------------------------------------
# 2. Define available models
# --------------------------------------------------

model_files = {
    "Logistic Regression":
        "logistic_regression_clean_probabilities.npy",

    "Tuned Logistic Regression":
        "tuned_logistic_regression_clean_probabilities.npy",

    "Random Forest":
        "random_forest_clean_probabilities.npy",

    "XGBoost":
        "xgboost_clean_probabilities.npy",

    "LightGBM":
        "lightgbm_clean_probabilities.npy",

    "Tuned LightGBM":
        "tuned_lightgbm_clean_probabilities.npy",

    "CatBoost":
        "catboost_clean_probabilities.npy",

    "Neural Network":
        "neural_network_clean_probabilities.npy"
}

model_probabilities = {}

print("\n" + "=" * 60)
print("1. LOADING MODEL PROBABILITIES")
print("=" * 60)

for model_name, filename in model_files.items():

    path = OUTPUT_DIR / filename

    if not path.exists():

        raise FileNotFoundError(
            f"Missing probability file: {path}"
        )

    probabilities = np.load(path).astype(
        np.float64
    )

    expected_shape = (
        num_samples,
        num_classes
    )

    if probabilities.shape != expected_shape:

        raise ValueError(
            f"Invalid shape for {model_name}: "
            f"{probabilities.shape}"
        )

    if not np.isfinite(probabilities).all():

        raise ValueError(
            f"Invalid probability values: {model_name}"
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

    # Normalize small floating-point differences
    probabilities = probabilities / row_sums

    model_probabilities[model_name] = probabilities

    print(
        f"{model_name}: "
        f"{probabilities.shape} - Loaded"
    )

print(
    "\nTotal models loaded:",
    len(model_probabilities)
)

# --------------------------------------------------
# 3. Ensemble prediction function
# --------------------------------------------------

def ensemble_predict(model_names, weights=None):

    if weights is None:

        weights = np.ones(
            len(model_names),
            dtype=np.float64
        )

    weights = np.asarray(
        weights,
        dtype=np.float64
    )

    if len(weights) != len(model_names):
        raise ValueError("Weight count mismatch.")

    if not np.isfinite(weights).all():
        raise ValueError("Invalid weights.")

    if np.any(weights < 0) or weights.sum() <= 0:
        raise ValueError("Invalid ensemble weights.")

    weights = weights / weights.sum()

    combined = np.zeros(
        (num_samples, num_classes),
        dtype=np.float64
    )

    for model_name, weight in zip(
        model_names,
        weights
    ):

        combined += (
            model_probabilities[model_name]
            * weight
        )

    combined /= combined.sum(
        axis=1,
        keepdims=True
    )

    return combined


# --------------------------------------------------
# 4. Model evaluation function
# --------------------------------------------------

def evaluate(
    name,
    model_names,
    probabilities,
    weights,
    method
):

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

    weighted_f1 = f1_score(
        y_val,
        predictions,
        average="weighted",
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

    errors = int(
        np.sum(predictions != y_val)
    )

    weights = np.asarray(
        weights,
        dtype=float
    )

    weights = weights / weights.sum()

    return {
        "Ensemble": name,
        "Method": method,
        "Number of Models": len(model_names),
        "Models": json.dumps(list(model_names)),
        "Weights": json.dumps(weights.tolist()),
        "Clean Accuracy": accuracy,
        "Macro Precision": macro_precision,
        "Macro Recall": macro_recall,
        "Macro F1": macro_f1,
        "Weighted F1": weighted_f1,
        "Top-3 Accuracy": top3,
        "Top-5 Accuracy": top5,
        "Log Loss": loss,
        "Incorrect Predictions": errors
    }


# --------------------------------------------------
# 5. Predefined ensemble combinations
# --------------------------------------------------

print("\n" + "=" * 60)
print("2. PREDEFINED ENSEMBLE EXPERIMENTS")
print("=" * 60)

experiments = [
    (
        "Ensemble 1",
        [
            "Tuned Logistic Regression",
            "LightGBM"
        ],
        [1, 1]
    ),

    (
        "Ensemble 2",
        [
            "Tuned Logistic Regression",
            "Neural Network"
        ],
        [1, 1]
    ),

    (
        "Ensemble 3",
        [
            "LightGBM",
            "Neural Network"
        ],
        [1, 1]
    ),

    (
        "Ensemble 4",
        [
            "Tuned Logistic Regression",
            "LightGBM",
            "Neural Network"
        ],
        [1, 1, 1]
    ),

    (
        "Ensemble 5",
        [
            "Tuned Logistic Regression",
            "LightGBM",
            "XGBoost",
            "Neural Network"
        ],
        [1, 1, 1, 1]
    ),

    (
        "Ensemble 6",
        list(model_probabilities.keys()),
        [1] * len(model_probabilities)
    ),

    (
        "Ensemble 7 - Weighted",
        [
            "Tuned Logistic Regression",
            "LightGBM",
            "Neural Network"
        ],
        [0.40, 0.35, 0.25]
    ),

    (
        "Ensemble 8 - Weighted",
        [
            "Tuned Logistic Regression",
            "Logistic Regression",
            "LightGBM",
            "Tuned LightGBM",
            "Neural Network"
        ],
        [0.30, 0.20, 0.20, 0.15, 0.15]
    )
]

predefined_results = []

for name, model_names, weights in experiments:

    probabilities = ensemble_predict(
        model_names,
        weights
    )

    method = (
        "Weighted Soft Voting"
        if len(set(weights)) > 1
        else "Soft Voting"
    )

    result = evaluate(
        name,
        model_names,
        probabilities,
        weights,
        method
    )

    predefined_results.append(result)

    print("\n" + name)
    print("Models:", ", ".join(model_names))

    print(
        f"Accuracy: "
        f'{result["Clean Accuracy"]:.4%}'
    )

    print(
        f"Macro F1: "
        f'{result["Macro F1"]:.4%}'
    )

    print(
        f"Log Loss: "
        f'{result["Log Loss"]:.6f}'
    )

    print(
        "Incorrect predictions:",
        result["Incorrect Predictions"]
    )

predefined_df = pd.DataFrame(
    predefined_results
)

predefined_df.to_csv(
    OUTPUT_DIR / "predefined_ensemble_results.csv",
    index=False
)

# --------------------------------------------------
# 6. Automatic ensemble combination search
# --------------------------------------------------

print("\n" + "=" * 60)
print("3. AUTOMATIC ENSEMBLE SEARCH")
print("=" * 60)

available_models = list(
    model_probabilities.keys()
)

search_results = []
experiment_count = 0

total_combinations = (
    2 ** len(available_models)
    - len(available_models)
    - 1
)

print(
    "Total combinations to evaluate:",
    total_combinations
)

for size in range(
    2,
    len(available_models) + 1
):

    print(
        f"\nEvaluating ensembles with {size} models..."
    )

    for model_names in combinations(
        available_models,
        size
    ):

        experiment_count += 1

        weights = [1] * size

        probabilities = ensemble_predict(
            model_names,
            weights
        )

        result = evaluate(
            f"Auto Ensemble {experiment_count}",
            model_names,
            probabilities,
            weights,
            "Soft Voting"
        )

        search_results.append(result)

        if (
            experiment_count % 20 == 0
            or experiment_count == total_combinations
        ):

            print(
                f"Completed "
                f"{experiment_count}/"
                f"{total_combinations}"
            )

search_df = pd.DataFrame(
    search_results
)

search_df = search_df.sort_values(
    ["Clean Accuracy", "Macro F1", "Log Loss"],
    ascending=[False, False, True]
)

search_df.to_csv(
    OUTPUT_DIR / "ensemble_search_results.csv",
    index=False
)

# --------------------------------------------------
# 7. Combine ensemble results
# --------------------------------------------------

all_results = pd.concat(
    [predefined_df, search_df],
    ignore_index=True
)

# Remove repeated model/weight configurations
all_results = all_results.drop_duplicates(
    subset=["Models", "Weights"]
)

all_results = all_results.sort_values(
    ["Clean Accuracy", "Macro F1", "Log Loss"],
    ascending=[False, False, True]
).reset_index(drop=True)

all_results.to_csv(
    OUTPUT_DIR / "ensemble_model_comparison.csv",
    index=False
)

print("\n" + "=" * 60)
print("4. TOP 10 ENSEMBLE MODELS")
print("=" * 60)

display_columns = [
    "Ensemble",
    "Number of Models",
    "Clean Accuracy",
    "Macro F1",
    "Log Loss",
    "Incorrect Predictions"
]

print(
    all_results[display_columns]
    .head(10)
    .to_string(index=False)
)

# --------------------------------------------------
# 8. Select best ensemble candidate
# --------------------------------------------------

best = all_results.iloc[0]

best_models = json.loads(
    best["Models"]
)

best_weights = json.loads(
    best["Weights"]
)

best_probabilities = ensemble_predict(
    best_models,
    best_weights
)

best_predictions = classes[
    np.argmax(
        best_probabilities,
        axis=1
    )
]

print("\n" + "=" * 60)
print("5. BEST ENSEMBLE CANDIDATE")
print("=" * 60)

print("Ensemble:", best["Ensemble"])
print("Method:", best["Method"])

print("\nSelected models and weights:")

for model_name, weight in zip(
    best_models,
    best_weights
):

    print(
        f"{model_name}: {weight:.4%}"
    )

print(
    f'\nClean Accuracy: {best["Clean Accuracy"]:.4%}'
)

print(
    f'Macro Precision: {best["Macro Precision"]:.4%}'
)

print(
    f'Macro Recall: {best["Macro Recall"]:.4%}'
)

print(
    f'Macro F1: {best["Macro F1"]:.4%}'
)

print(
    f'Top-3 Accuracy: {best["Top-3 Accuracy"]:.4%}'
)

print(
    f'Top-5 Accuracy: {best["Top-5 Accuracy"]:.4%}'
)

print(
    f'Log Loss: {best["Log Loss"]:.6f}'
)

print(
    "Incorrect Predictions:",
    best["Incorrect Predictions"]
)

# --------------------------------------------------
# 9. Save ensemble configuration
# --------------------------------------------------

ensemble_config = {
    "ensemble_name": str(best["Ensemble"]),
    "method": str(best["Method"]),
    "models": best_models,
    "weights": best_weights,
    "classes": disease_names.tolist(),
    "validation_records": num_samples,
    "validation_accuracy":
        float(best["Clean Accuracy"]),
    "macro_f1":
        float(best["Macro F1"]),
    "log_loss":
        float(best["Log Loss"])
}

with open(
    MODEL_DIR / "best_ensemble_config.json",
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        ensemble_config,
        file,
        indent=4
    )

np.save(
    OUTPUT_DIR / "best_ensemble_probabilities.npy",
    best_probabilities
)

np.save(
    OUTPUT_DIR / "best_ensemble_predictions.npy",
    best_predictions
)

# --------------------------------------------------
# 10. Classification report
# --------------------------------------------------

report = classification_report(
    y_val,
    best_predictions,
    labels=classes,
    target_names=disease_names,
    zero_division=0,
    output_dict=True
)

report_df = pd.DataFrame(
    report
).transpose()

report_df.to_csv(
    OUTPUT_DIR / "best_ensemble_report.csv"
)

matrix = confusion_matrix(
    y_val,
    best_predictions,
    labels=classes
)

pd.DataFrame(
    matrix,
    index=disease_names,
    columns=disease_names
).to_csv(
    OUTPUT_DIR / "best_ensemble_confusion_matrix.csv"
)

print("\nFive weakest diseases:")

print(
    report_df.loc[disease_names]
    .sort_values("recall")
    .head(5)[
        ["precision", "recall", "f1-score", "support"]
    ].to_string()
)

# --------------------------------------------------
# 11. Compare with individual models
# --------------------------------------------------

individual_results = pd.read_csv(
    OUTPUT_DIR / "tuned_model_comparison.csv"
)

best_individual = individual_results.loc[
    individual_results["Clean Accuracy"].idxmax()
]

accuracy_improvement = (
    best["Clean Accuracy"]
    - best_individual["Clean Accuracy"]
) * 100

errors_reduced = (
    best_individual["Incorrect Predictions"]
    - best["Incorrect Predictions"]
)

print("\n" + "=" * 60)
print("6. INDIVIDUAL VS ENSEMBLE COMPARISON")
print("=" * 60)

print(
    "Best individual model:",
    best_individual["Model"]
)

print(
    f'Individual accuracy: '
    f'{best_individual["Clean Accuracy"]:.4%}'
)

print(
    f'Best ensemble accuracy: '
    f'{best["Clean Accuracy"]:.4%}'
)

print(
    f"Accuracy improvement: "
    f"{accuracy_improvement:+.6f} pp"
)

print(
    "Errors reduced:",
    int(errors_reduced)
)

if accuracy_improvement > 0:

    print(
        "\nEnsemble improved validation accuracy."
    )

elif accuracy_improvement == 0:

    print(
        "\nEnsemble matched individual accuracy."
    )

else:

    print(
        "\nIndividual model remains more accurate."
    )

# Compare Macro F1 and log loss separately
best_f1_ensemble = all_results.loc[
    all_results["Macro F1"].idxmax()
]

best_loss_ensemble = all_results.loc[
    all_results["Log Loss"].idxmin()
]

print("\nBest ensemble by Macro F1:")

print(
    best_f1_ensemble["Ensemble"],
    f'{best_f1_ensemble["Macro F1"]:.4%}'
)

print("\nBest ensemble by Log Loss:")

print(
    best_loss_ensemble["Ensemble"],
    f'{best_loss_ensemble["Log Loss"]:.6f}'
)

# --------------------------------------------------
# 12. Final summary
# --------------------------------------------------

elapsed_time = (
    time.perf_counter() - start_time
)

print("\n" + "=" * 60)
print("FINAL ENSEMBLE SUMMARY")
print("=" * 60)

print("Individual models:", len(available_models))
print("Predefined experiments:", len(experiments))
print("Automatic combinations:", experiment_count)

print(
    f"Total execution time: "
    f"{elapsed_time:.2f} seconds"
)

print("\nEnsemble configuration saved.")
print("Ensemble comparison saved.")
print("Classification report saved.")
print("Confusion matrix saved.")
print("Prediction probabilities saved.")

print("\nNOTE:")
print("Ensembles were selected using validation data.")
print("Independent test evaluation is still required.")

print("\n" + "=" * 60)
print("ENSEMBLE LEARNING COMPLETED")
print("=" * 60)
