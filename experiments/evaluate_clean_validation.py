
import numpy as np
import pandas as pd
import joblib
import hashlib
import time
import gc

from pathlib import Path
from scipy.sparse import load_npz, save_npz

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

# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent
OUTPUT_DIR = BASE_DIR / "experiments" / "outputs"
MODEL_DIR = BASE_DIR / "models_v2"

print("=" * 60)
print("CLEAN VALIDATION AND MODEL RE-EVALUATION")
print("=" * 60)

# Load original validation dataset
print("\nLoading validation dataset...")

X_val = load_npz(
    OUTPUT_DIR / "X_val.npz"
).tocsr()

y_val = np.load(
    OUTPUT_DIR / "y_val.npy"
)

unseen_indices = np.load(
    OUTPUT_DIR / "unseen_validation_indices.npy"
)

label_encoder = joblib.load(
    MODEL_DIR / "label_encoder.pkl"
)

vectorizer = joblib.load(
    MODEL_DIR / "vectorizer.pkl"
)

feature_names = (
    vectorizer.get_feature_names_out().tolist()
)

disease_names = label_encoder.classes_
classes = np.arange(len(disease_names))

original_count = X_val.shape[0]

print("Original validation records:", original_count)
print("Number of features:", X_val.shape[1])
print("Number of diseases:", len(classes))

# --------------------------------------------------
# 1. Remove training-validation overlap
# --------------------------------------------------

print("\n" + "=" * 60)
print("1. REMOVING OVERLAPPING RECORDS")
print("=" * 60)

X_unseen = X_val[unseen_indices].copy()
y_unseen = y_val[unseen_indices]

overlap_removed = original_count - len(unseen_indices)

print("Overlapping records removed:", overlap_removed)
print("Remaining records:", X_unseen.shape[0])

# Standardize sparse matrix
X_unseen.sum_duplicates()
X_unseen.eliminate_zeros()
X_unseen.sort_indices()

# --------------------------------------------------
# 2. Remove duplicate validation patterns
# --------------------------------------------------

print("\n" + "=" * 60)
print("2. REMOVING VALIDATION DUPLICATES")
print("=" * 60)

seen_patterns = set()
unique_indices = []

for row in range(X_unseen.shape[0]):

    start = X_unseen.indptr[row]
    end = X_unseen.indptr[row + 1]

    indices = X_unseen.indices[start:end].astype(
        np.int64
    )

    values = X_unseen.data[start:end].astype(
        np.float64
    )

    row_hash = hashlib.sha256()

    row_hash.update(indices.tobytes())
    row_hash.update(values.tobytes())

    pattern = row_hash.hexdigest()

    if pattern not in seen_patterns:

        seen_patterns.add(pattern)
        unique_indices.append(row)

unique_indices = np.array(
    unique_indices,
    dtype=np.int64
)

X_clean = X_unseen[unique_indices]
y_clean = y_unseen[unique_indices]

duplicates_removed = (
    X_unseen.shape[0] - X_clean.shape[0]
)

print("Additional duplicates removed:", duplicates_removed)
print("Final clean validation records:", X_clean.shape[0])

print(
    "Total records removed:",
    original_count - X_clean.shape[0]
)

# Check disease coverage
remaining_classes = np.unique(y_clean)

missing_classes = np.setdiff1d(
    classes,
    remaining_classes
)

print("Diseases remaining:", len(remaining_classes))

if len(missing_classes) > 0:

    print(
        "WARNING: Missing diseases:",
        label_encoder.inverse_transform(
            missing_classes
        ).tolist()
    )

else:

    print("All 49 disease classes are represented.")

# Save clean validation dataset
save_npz(
    OUTPUT_DIR / "X_val_clean.npz",
    X_clean
)

np.save(
    OUTPUT_DIR / "y_val_clean.npy",
    y_clean
)

np.save(
    OUTPUT_DIR / "clean_validation_indices.npy",
    unseen_indices[unique_indices]
)

print("\nClean validation dataset saved.")

# --------------------------------------------------
# 3. Define saved models
# --------------------------------------------------

model_files = {
    "Logistic Regression": "logistic_regression.pkl",
    "Random Forest": "random_forest.pkl",
    "XGBoost": "xgboost.pkl",
    "LightGBM": "lightgbm.pkl",
    "CatBoost": "catboost.pkl",
    "Neural Network": "neural_network.pkl"
}

# Load original model comparison
original_results = pd.read_csv(
    OUTPUT_DIR / "model_comparison_v2.csv"
)

# --------------------------------------------------
# 4. Prepare model-specific inputs
# --------------------------------------------------

def prepare_input(model_name, X):

    if model_name == "XGBoost":

        return X.toarray().astype(
            np.float32,
            copy=False
        )

    elif model_name in ["LightGBM", "CatBoost"]:

        return pd.DataFrame(
            X.toarray(),
            columns=feature_names
        )

    return X


# --------------------------------------------------
# 5. Re-evaluate all saved models
# --------------------------------------------------

results = []

for model_name, filename in model_files.items():

    print("\n" + "=" * 60)
    print("EVALUATING:", model_name.upper())
    print("=" * 60)

    model_path = MODEL_DIR / filename

    if not model_path.exists():

        print("Model file not found:", model_path)
        continue

    # Load saved model
    model = joblib.load(model_path)

    # Prepare correct input format
    X_input = prepare_input(
        model_name,
        X_clean
    )

    # Generate predictions
    start_time = time.perf_counter()

    y_proba = np.asarray(
        model.predict_proba(X_input)
    )

    inference_time = (
        time.perf_counter() - start_time
    )

    model_classes = np.asarray(
        model.classes_,
        dtype=int
    )

    # Ensure probability columns match label order
    if not np.array_equal(
        model_classes,
        classes
    ):

        raise ValueError(
            f"Class order mismatch: {model_name}"
        )

    y_pred = model_classes[
        np.argmax(y_proba, axis=1)
    ]

    # Calculate metrics
    accuracy = accuracy_score(
        y_clean,
        y_pred
    )

    precision = precision_score(
        y_clean,
        y_pred,
        labels=classes,
        average="macro",
        zero_division=0
    )

    recall = recall_score(
        y_clean,
        y_pred,
        labels=classes,
        average="macro",
        zero_division=0
    )

    macro_f1 = f1_score(
        y_clean,
        y_pred,
        labels=classes,
        average="macro",
        zero_division=0
    )

    weighted_f1 = f1_score(
        y_clean,
        y_pred,
        average="weighted",
        zero_division=0
    )

    top3 = top_k_accuracy_score(
        y_clean,
        y_proba,
        k=3,
        labels=classes
    )

    top5 = top_k_accuracy_score(
        y_clean,
        y_proba,
        k=5,
        labels=classes
    )

    loss = log_loss(
        y_clean,
        y_proba,
        labels=classes
    )

    # Compare original and clean accuracy
    original_accuracy = float(
        original_results.loc[
            original_results["Model"] == model_name,
            "Validation Accuracy"
        ].iloc[0]
    )

    accuracy_change = (
        accuracy - original_accuracy
    )

    incorrect = int(
        np.sum(y_clean != y_pred)
    )

    milliseconds_per_record = (
        inference_time / len(y_clean)
    ) * 1000

    # Display performance
    print(f"Original Accuracy:  {original_accuracy:.4%}")
    print(f"Clean Accuracy:     {accuracy:.4%}")
    print(
        f"Accuracy Change:    "
        f"{accuracy_change * 100:+.4f} pp"
    )

    print(f"Macro Precision:    {precision:.4%}")
    print(f"Macro Recall:       {recall:.4%}")
    print(f"Macro F1-Score:     {macro_f1:.4%}")
    print(f"Weighted F1-Score:  {weighted_f1:.4%}")
    print(f"Top-3 Accuracy:     {top3:.4%}")
    print(f"Top-5 Accuracy:     {top5:.4%}")
    print(f"Log Loss:           {loss:.6f}")

    print("Incorrect Predictions:", incorrect)

    print(
        f"Inference Time:     "
        f"{inference_time:.4f} seconds"
    )

    print(
        f"Time per Record:    "
        f"{milliseconds_per_record:.6f} ms"
    )

    safe_name = (
        model_name.lower().replace(" ", "_")
    )

    # Save classification report
    report = classification_report(
        y_clean,
        y_pred,
        labels=classes,
        target_names=disease_names,
        zero_division=0,
        output_dict=True
    )

    pd.DataFrame(report).transpose().to_csv(
        OUTPUT_DIR /
        f"{safe_name}_clean_report.csv"
    )

    # Save confusion matrix
    matrix = confusion_matrix(
        y_clean,
        y_pred,
        labels=classes
    )

    pd.DataFrame(
        matrix,
        index=disease_names,
        columns=disease_names
    ).to_csv(
        OUTPUT_DIR /
        f"{safe_name}_clean_confusion_matrix.csv"
    )

    # Save probabilities for ensemble experiments
    np.save(
        OUTPUT_DIR /
        f"{safe_name}_clean_probabilities.npy",
        y_proba
    )

    # Save predictions
    np.save(
        OUTPUT_DIR /
        f"{safe_name}_clean_predictions.npy",
        y_pred
    )

    # Identify weakest disease classes
    report_df = pd.DataFrame(
        report
    ).transpose()

    disease_report = report_df.loc[
        disease_names
    ]

    weakest = disease_report.sort_values(
        "recall"
    ).head(5)

    print("\nFive weakest diseases by recall:")

    print(
        weakest[
            ["precision", "recall", "f1-score", "support"]
        ].to_string()
    )

    # Store model results
    results.append({
        "Model": model_name,
        "Original Accuracy": original_accuracy,
        "Clean Accuracy": accuracy,
        "Accuracy Change": accuracy_change,
        "Macro Precision": precision,
        "Macro Recall": recall,
        "Macro F1": macro_f1,
        "Weighted F1": weighted_f1,
        "Top-3 Accuracy": top3,
        "Top-5 Accuracy": top5,
        "Log Loss": loss,
        "Incorrect Predictions": incorrect,
        "Inference Time": inference_time,
        "Milliseconds per Record":
            milliseconds_per_record
    })

    # Release memory
    del model
    del X_input
    del y_proba
    del y_pred

    gc.collect()

# --------------------------------------------------
# 6. Compare all six models
# --------------------------------------------------

comparison = pd.DataFrame(results)

if comparison.empty:

    raise RuntimeError(
        "No models were successfully evaluated."
    )

comparison = comparison.sort_values(
    ["Clean Accuracy", "Macro F1"],
    ascending=[False, False]
)

comparison.to_csv(
    OUTPUT_DIR / "clean_model_comparison.csv",
    index=False
)

print("\n" + "=" * 60)
print("FINAL CLEAN MODEL COMPARISON")
print("=" * 60)

print(
    comparison[
        [
            "Model",
            "Original Accuracy",
            "Clean Accuracy",
            "Accuracy Change",
            "Macro F1",
            "Top-3 Accuracy",
            "Log Loss",
            "Incorrect Predictions"
        ]
    ].to_string(index=False)
)

# --------------------------------------------------
# 7. Identify best-performing models
# --------------------------------------------------

best_accuracy = comparison.loc[
    comparison["Clean Accuracy"].idxmax()
]

best_f1 = comparison.loc[
    comparison["Macro F1"].idxmax()
]

best_loss = comparison.loc[
    comparison["Log Loss"].idxmin()
]

fastest_model = comparison.loc[
    comparison["Inference Time"].idxmin()
]

print("\n" + "=" * 60)
print("BEST MODEL SUMMARY")
print("=" * 60)

print(
    "Best Accuracy:",
    best_accuracy["Model"],
    f'{best_accuracy["Clean Accuracy"]:.4%}'
)

print(
    "Best Macro F1:",
    best_f1["Model"],
    f'{best_f1["Macro F1"]:.4%}'
)

print(
    "Lowest Log Loss:",
    best_loss["Model"],
    f'{best_loss["Log Loss"]:.6f}'
)

print(
    "Fastest Batch Inference:",
    fastest_model["Model"],
    f'{fastest_model["Inference Time"]:.4f}s'
)

print("\nClean model comparison saved.")
print("Classification reports saved.")
print("Confusion matrices saved.")
print("Prediction probabilities saved.")

print("\n" + "=" * 60)
print("CLEAN VALIDATION COMPLETED")
print("=" * 60)
