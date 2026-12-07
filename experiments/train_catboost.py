
import numpy as np
import pandas as pd
import joblib
import time

from pathlib import Path
from scipy.sparse import load_npz
from catboost import CatBoostClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    top_k_accuracy_score,
    classification_report,
    log_loss
)

# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent
OUTPUT_DIR = BASE_DIR / "experiments" / "outputs"
MODEL_DIR = BASE_DIR / "models_v2"

print("=" * 60)
print("CATBOOST MODEL TRAINING")
print("=" * 60)

# Load processed datasets
print("\nLoading processed datasets...")

X_train = load_npz(OUTPUT_DIR / "X_train.npz")
X_val = load_npz(OUTPUT_DIR / "X_val.npz")

y_train = np.load(OUTPUT_DIR / "y_train.npy")
y_val = np.load(OUTPUT_DIR / "y_val.npy")

label_encoder = joblib.load(
    MODEL_DIR / "label_encoder.pkl"
)

vectorizer = joblib.load(
    MODEL_DIR / "vectorizer.pkl"
)

num_classes = len(label_encoder.classes_)

print("Training features:", X_train.shape)
print("Validation features:", X_val.shape)
print("Number of diseases:", num_classes)

# Get feature names
feature_names = (
    vectorizer.get_feature_names_out().tolist()
)

# Convert sparse matrices into DataFrames
X_train = pd.DataFrame(
    X_train.toarray(),
    columns=feature_names
)

X_val = pd.DataFrame(
    X_val.toarray(),
    columns=feature_names
)

# Create CatBoost model
model = CatBoostClassifier(
    iterations=300,
    depth=6,
    learning_rate=0.1,
    loss_function="MultiClass",
    eval_metric="MultiClass",
    l2_leaf_reg=3.0,
    random_seed=42,
    thread_count=4,
    task_type="CPU",
    early_stopping_rounds=20,
    use_best_model=True,
    allow_writing_files=False,
    verbose=10
)

# Train model
print("\nTraining CatBoost...")

start_time = time.time()

model.fit(
    X_train,
    y_train,
    eval_set=(X_val, y_val)
)

training_time = time.time() - start_time

print("\nTraining completed.")
print(f"Training time: {training_time:.2f} seconds")

print("Best iteration:", model.get_best_iteration())
print("Number of retained trees:", model.tree_count_)

print(
    "Best validation log loss:",
    model.get_best_score()["validation"]["MultiClass"]
)

# Generate predictions
print("\nEvaluating model...")

y_train_pred = model.predict(X_train).ravel()
y_pred = model.predict(X_val).ravel()

y_proba = model.predict_proba(X_val)

classes = model.classes_

# Calculate evaluation metrics
train_accuracy = accuracy_score(
    y_train, y_train_pred
)

val_accuracy = accuracy_score(
    y_val, y_pred
)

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

f1 = f1_score(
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

# Display model performance
print("\n" + "=" * 60)
print("MODEL PERFORMANCE")
print("=" * 60)

print(f"Training Accuracy:   {train_accuracy:.4%}")
print(f"Validation Accuracy: {val_accuracy:.4%}")
print(f"Macro Precision:     {precision:.4%}")
print(f"Macro Recall:        {recall:.4%}")
print(f"Macro F1-Score:      {f1:.4%}")
print(f"Weighted F1-Score:   {weighted_f1:.4%}")
print(f"Top-3 Accuracy:      {top3:.4%}")
print(f"Top-5 Accuracy:      {top5:.4%}")
print(f"Log Loss:            {loss:.4f}")

gap = train_accuracy - val_accuracy

print(f"\nGeneralization Gap: {gap:.4%}")

# Classification report
print("\n" + "=" * 60)
print("CLASSIFICATION REPORT")
print("=" * 60)

target_names = label_encoder.inverse_transform(
    classes.astype(int)
)

print(
    classification_report(
        y_val,
        y_pred,
        labels=classes,
        target_names=target_names,
        zero_division=0
    )
)

report = classification_report(
    y_val,
    y_pred,
    labels=classes,
    target_names=target_names,
    zero_division=0,
    output_dict=True
)

pd.DataFrame(report).transpose().to_csv(
    OUTPUT_DIR / "catboost_classification_report.csv"
)

# Feature importance
print("\n" + "=" * 60)
print("TOP 20 IMPORTANT FEATURES")
print("=" * 60)

feature_importance = pd.DataFrame({
    "Feature": feature_names,
    "Importance": model.get_feature_importance()
})

feature_importance = feature_importance.sort_values(
    "Importance",
    ascending=False
)

print(
    feature_importance.head(20).to_string(
        index=False
    )
)

feature_importance.to_csv(
    OUTPUT_DIR / "catboost_feature_importance.csv",
    index=False
)

# Save training history
history = model.get_evals_result()

history_df = pd.DataFrame({
    "Iteration": range(
        len(history["validation"]["MultiClass"])
    ),
    "Training Log Loss":
        history["learn"]["MultiClass"],
    "Validation Log Loss":
        history["validation"]["MultiClass"]
})

history_df.to_csv(
    OUTPUT_DIR / "catboost_training_history.csv",
    index=False
)

# Save performance results
results = pd.DataFrame([{
    "Model": "CatBoost",
    "Training Accuracy": train_accuracy,
    "Validation Accuracy": val_accuracy,
    "Macro Precision": precision,
    "Macro Recall": recall,
    "Macro F1": f1,
    "Weighted F1": weighted_f1,
    "Top-3 Accuracy": top3,
    "Top-5 Accuracy": top5,
    "Log Loss": loss,
    "Training Time": training_time
}])

results.to_csv(
    OUTPUT_DIR / "catboost_results.csv",
    index=False
)

# Load previous model results
baseline = pd.read_csv(
    OUTPUT_DIR / "baseline_results.csv"
)

random_forest = pd.read_csv(
    OUTPUT_DIR / "random_forest_results.csv"
)

xgboost = pd.read_csv(
    OUTPUT_DIR / "xgboost_results.csv"
)

lightgbm = pd.read_csv(
    OUTPUT_DIR / "lightgbm_results.csv"
)

# Compare all five models
comparison = pd.concat(
    [
        baseline,
        random_forest,
        xgboost,
        lightgbm,
        results
    ],
    ignore_index=True
)

comparison = comparison.sort_values(
    "Validation Accuracy",
    ascending=False
)

comparison.to_csv(
    OUTPUT_DIR / "model_comparison_v2.csv",
    index=False
)

print("\n" + "=" * 60)
print("MODEL COMPARISON")
print("=" * 60)

print(
    comparison[
        [
            "Model",
            "Validation Accuracy",
            "Macro F1",
            "Top-3 Accuracy",
            "Log Loss",
            "Training Time"
        ]
    ].to_string(index=False)
)

# Save trained model
joblib.dump(
    model,
    MODEL_DIR / "catboost.pkl",
    compress=3
)

# Save native CatBoost model
model.save_model(
    str(MODEL_DIR / "catboost.cbm")
)

print("\nCatBoost model saved successfully.")
print("Native CatBoost model saved.")
print("Classification report saved.")
print("Feature importance saved.")
print("Training history saved.")
print("Model comparison saved.")

print("\n" + "=" * 60)
print("CATBOOST TRAINING COMPLETED")
print("=" * 60)
