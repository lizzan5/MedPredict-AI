
import numpy as np
import pandas as pd
import joblib
import time
import gc

from pathlib import Path
from scipy.sparse import load_npz

from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

from sklearn.model_selection import (
    GridSearchCV,
    RandomizedSearchCV,
    StratifiedKFold
)

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    top_k_accuracy_score,
    classification_report,
    confusion_matrix,
    log_loss,
    make_scorer
)

from lightgbm import LGBMClassifier

# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent
OUTPUT_DIR = BASE_DIR / "experiments" / "outputs"
MODEL_DIR = BASE_DIR / "models_v2"

print("=" * 60)
print("HYPERPARAMETER TUNING")
print("=" * 60)

# Load datasets
print("\nLoading datasets...")

X_train = load_npz(
    OUTPUT_DIR / "X_train.npz"
).tocsr()

y_train = np.load(
    OUTPUT_DIR / "y_train.npy"
)

X_val = load_npz(
    OUTPUT_DIR / "X_val_clean.npz"
).tocsr()

y_val = np.load(
    OUTPUT_DIR / "y_val_clean.npy"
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

print("Training features:", X_train.shape)
print("Clean validation features:", X_val.shape)
print("Number of diseases:", len(classes))

# Cross-validation configuration
cv = StratifiedKFold(
    n_splits=3,
    shuffle=True,
    random_state=42
)

# Evaluation metrics for cross-validation
scoring = {
    "accuracy": "accuracy",
    "macro_f1": make_scorer(
        f1_score,
        average="macro",
        labels=classes,
        zero_division=0
    ),
    "neg_log_loss": "neg_log_loss"
}

results = []

# --------------------------------------------------
# Common model evaluation function
# --------------------------------------------------

def evaluate_model(
    model,
    model_name,
    X_input,
    tuning_time,
    best_cv_f1
):

    print("\n" + "=" * 60)
    print("EVALUATING:", model_name.upper())
    print("=" * 60)

    model_classes = np.asarray(
        model.classes_,
        dtype=int
    )

    if not np.array_equal(model_classes, classes):
        raise ValueError("Model class order mismatch.")

    start_time = time.perf_counter()

    y_proba = np.asarray(
        model.predict_proba(X_input)
    )

    inference_time = (
        time.perf_counter() - start_time
    )

    y_pred = classes[
        np.argmax(y_proba, axis=1)
    ]

    accuracy = accuracy_score(y_val, y_pred)

    precision = precision_score(
        y_val,
        y_pred,
        labels=classes,
        average="macro",
        zero_division=0
    )

    recall = recall_score(
        y_val,
        y_pred,
        labels=classes,
        average="macro",
        zero_division=0
    )

    macro_f1 = f1_score(
        y_val,
        y_pred,
        labels=classes,
        average="macro",
        zero_division=0
    )

    weighted_f1 = f1_score(
        y_val,
        y_pred,
        average="weighted",
        zero_division=0
    )

    top3 = top_k_accuracy_score(
        y_val,
        y_proba,
        k=3,
        labels=classes
    )

    top5 = top_k_accuracy_score(
        y_val,
        y_proba,
        k=5,
        labels=classes
    )

    loss = log_loss(
        y_val,
        y_proba,
        labels=classes
    )

    incorrect = int(
        np.sum(y_val != y_pred)
    )

    print(f"Best CV Macro F1:   {best_cv_f1:.4%}")
    print(f"Clean Accuracy:     {accuracy:.4%}")
    print(f"Macro Precision:    {precision:.4%}")
    print(f"Macro Recall:       {recall:.4%}")
    print(f"Macro F1-Score:     {macro_f1:.4%}")
    print(f"Weighted F1-Score:  {weighted_f1:.4%}")
    print(f"Top-3 Accuracy:     {top3:.4%}")
    print(f"Top-5 Accuracy:     {top5:.4%}")
    print(f"Log Loss:           {loss:.6f}")
    print("Incorrect Predictions:", incorrect)
    print(f"Tuning Time:        {tuning_time:.2f}s")
    print(f"Inference Time:     {inference_time:.4f}s")

    safe_name = model_name.lower().replace(" ", "_")

    # Classification report
    report = classification_report(
        y_val,
        y_pred,
        labels=classes,
        target_names=disease_names,
        zero_division=0,
        output_dict=True
    )

    report_df = pd.DataFrame(
        report
    ).transpose()

    report_df.to_csv(
        OUTPUT_DIR /
        f"{safe_name}_clean_report.csv"
    )

    # Display weakest diseases
    weakest = report_df.loc[
        disease_names
    ].sort_values("recall").head(5)

    print("\nFive weakest diseases:")

    print(
        weakest[
            ["precision", "recall", "f1-score", "support"]
        ].to_string()
    )

    # Save confusion matrix
    matrix = confusion_matrix(
        y_val,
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

    # Save probabilities and predictions
    np.save(
        OUTPUT_DIR /
        f"{safe_name}_clean_probabilities.npy",
        y_proba
    )

    np.save(
        OUTPUT_DIR /
        f"{safe_name}_clean_predictions.npy",
        y_pred
    )

    return {
        "Model": model_name,
        "Clean Accuracy": accuracy,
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
            inference_time / len(y_val) * 1000,
        "Best CV Macro F1": best_cv_f1,
        "Tuning Time": tuning_time
    }


# --------------------------------------------------
# 1. Logistic Regression tuning
# --------------------------------------------------

print("\n" + "=" * 60)
print("1. LOGISTIC REGRESSION TUNING")
print("=" * 60)

lr_pipeline = Pipeline([
    (
        "scaler",
        StandardScaler(with_mean=False)
    ),
    (
        "classifier",
        LogisticRegression(
            solver="lbfgs",
            max_iter=1000,
            random_state=42
        )
    )
])

lr_parameters = {
    "classifier__C": [
        0.01, 0.1, 0.5, 1.0,
        2.0, 5.0, 10.0
    ],
    "classifier__class_weight": [
        None,
        "balanced"
    ]
}

lr_search = GridSearchCV(
    estimator=lr_pipeline,
    param_grid=lr_parameters,
    scoring=scoring,
    refit="macro_f1",
    cv=cv,
    n_jobs=1,
    verbose=2,
    return_train_score=False,
    error_score="raise"
)

print("\nStarting Logistic Regression grid search...")

start_time = time.time()

lr_search.fit(
    X_train,
    y_train
)

lr_tuning_time = time.time() - start_time

print("\nBest Logistic Regression parameters:")
print(lr_search.best_params_)

print(
    f"Best CV Macro F1: "
    f"{lr_search.best_score_:.4%}"
)

# Save cross-validation results
pd.DataFrame(
    lr_search.cv_results_
).sort_values(
    "rank_test_macro_f1"
).to_csv(
    OUTPUT_DIR / "logistic_regression_tuning_results.csv",
    index=False
)

# Get best model
best_lr = lr_search.best_estimator_

# Save tuned model
joblib.dump(
    best_lr,
    MODEL_DIR / "tuned_logistic_regression.pkl",
    compress=3
)

joblib.dump(
    lr_search.best_params_,
    MODEL_DIR / "logistic_regression_best_params.pkl"
)

# Evaluate tuned model
lr_result = evaluate_model(
    best_lr,
    "Tuned Logistic Regression",
    X_val,
    lr_tuning_time,
    lr_search.best_score_
)

results.append(lr_result)

print("\nTuned Logistic Regression saved.")

del lr_search
del best_lr

gc.collect()

# --------------------------------------------------
# 2. LightGBM tuning
# --------------------------------------------------

print("\n" + "=" * 60)
print("2. LIGHTGBM TUNING")
print("=" * 60)

print("\nPreparing LightGBM input data...")

X_train_lgb = pd.DataFrame(
    X_train.toarray().astype(
        np.float32,
        copy=False
    ),
    columns=feature_names
)

X_val_lgb = pd.DataFrame(
    X_val.toarray().astype(
        np.float32,
        copy=False
    ),
    columns=feature_names
)

lgb_model = LGBMClassifier(
    objective="multiclass",
    num_class=len(classes),
    n_estimators=150,
    subsample=0.8,
    subsample_freq=1,
    colsample_bytree=0.8,
    zero_as_missing=False,
    random_state=42,
    n_jobs=4,
    verbosity=-1
)

lgb_parameters = {
    "learning_rate": [0.03, 0.05, 0.1],
    "num_leaves": [15, 31, 63],
    "max_depth": [4, 6, 8],
    "min_child_samples": [10, 20, 40],
    "reg_alpha": [0.0, 0.1, 0.5],
    "reg_lambda": [0.5, 1.0, 2.0],
    "class_weight": [None, "balanced"]
}

lgb_search = RandomizedSearchCV(
    estimator=lgb_model,
    param_distributions=lgb_parameters,
    n_iter=10,
    scoring=scoring,
    refit="macro_f1",
    cv=cv,
    random_state=42,
    n_jobs=1,
    verbose=2,
    return_train_score=False,
    error_score="raise"
)

print("\nStarting LightGBM randomized search...")

start_time = time.time()

lgb_search.fit(
    X_train_lgb,
    y_train
)

lgb_tuning_time = time.time() - start_time

print("\nBest LightGBM parameters:")
print(lgb_search.best_params_)

print(
    f"Best CV Macro F1: "
    f"{lgb_search.best_score_:.4%}"
)

# Save cross-validation results
pd.DataFrame(
    lgb_search.cv_results_
).sort_values(
    "rank_test_macro_f1"
).to_csv(
    OUTPUT_DIR / "lightgbm_tuning_results.csv",
    index=False
)

# Get best model
best_lgb = lgb_search.best_estimator_

# Save tuned model
joblib.dump(
    best_lgb,
    MODEL_DIR / "tuned_lightgbm.pkl",
    compress=3
)

joblib.dump(
    lgb_search.best_params_,
    MODEL_DIR / "lightgbm_best_params.pkl"
)

best_lgb.booster_.save_model(
    str(MODEL_DIR / "tuned_lightgbm.txt")
)

# Evaluate tuned model
lgb_result = evaluate_model(
    best_lgb,
    "Tuned LightGBM",
    X_val_lgb,
    lgb_tuning_time,
    lgb_search.best_score_
)

results.append(lgb_result)

print("\nTuned LightGBM saved.")

del lgb_search
del best_lgb
del X_train_lgb
del X_val_lgb

gc.collect()

# --------------------------------------------------
# 3. Save tuned model results
# --------------------------------------------------

tuned_results = pd.DataFrame(results)

tuned_results.to_csv(
    OUTPUT_DIR / "tuned_model_results.csv",
    index=False
)

# Load previous clean model results
original_results = pd.read_csv(
    OUTPUT_DIR / "clean_model_comparison.csv"
)

# Compare original and tuned models
comparison = pd.concat(
    [original_results, tuned_results],
    ignore_index=True
)

comparison = comparison.sort_values(
    ["Clean Accuracy", "Macro F1"],
    ascending=[False, False]
)

comparison.to_csv(
    OUTPUT_DIR / "tuned_model_comparison.csv",
    index=False
)

print("\n" + "=" * 60)
print("FINAL MODEL COMPARISON AFTER TUNING")
print("=" * 60)

print(
    comparison[
        [
            "Model",
            "Clean Accuracy",
            "Macro F1",
            "Top-3 Accuracy",
            "Log Loss",
            "Incorrect Predictions"
        ]
    ].to_string(index=False)
)

# --------------------------------------------------
# 4. Measure improvements
# --------------------------------------------------

print("\n" + "=" * 60)
print("HYPERPARAMETER TUNING IMPROVEMENTS")
print("=" * 60)

model_pairs = [
    (
        "Logistic Regression",
        "Tuned Logistic Regression"
    ),
    (
        "LightGBM",
        "Tuned LightGBM"
    )
]

for original_name, tuned_name in model_pairs:

    original = comparison.loc[
        comparison["Model"] == original_name
    ].iloc[0]

    tuned = comparison.loc[
        comparison["Model"] == tuned_name
    ].iloc[0]

    accuracy_change = (
        tuned["Clean Accuracy"]
        - original["Clean Accuracy"]
    ) * 100

    f1_change = (
        tuned["Macro F1"]
        - original["Macro F1"]
    ) * 100

    error_change = (
        original["Incorrect Predictions"]
        - tuned["Incorrect Predictions"]
    )

    print(f"\n{original_name}:")

    print(
        f"Accuracy improvement: "
        f"{accuracy_change:+.6f} pp"
    )

    print(
        f"Macro F1 improvement: "
        f"{f1_change:+.6f} pp"
    )

    print(
        "Errors reduced:",
        int(error_change)
    )

# --------------------------------------------------
# 5. Best model summary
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

print("\nTuned models saved.")
print("Best hyperparameters saved.")
print("Cross-validation results saved.")
print("Prediction probabilities saved.")
print("Model comparison saved.")

print("\n" + "=" * 60)
print("HYPERPARAMETER TUNING COMPLETED")
print("=" * 60)
