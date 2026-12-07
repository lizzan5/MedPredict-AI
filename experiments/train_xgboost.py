
import numpy as np
import pandas as pd
import joblib
import time

from pathlib import Path
from scipy.sparse import load_npz
from xgboost import XGBClassifier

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
print("XGBOOST MODEL TRAINING")
print("=" * 60)

# Load processed datasets
print("\nLoading processed datasets...")

X_train = load_npz(
    OUTPUT_DIR / "X_train.npz"
)

X_val = load_npz(
    OUTPUT_DIR / "X_val.npz"
)

y_train = np.load(
    OUTPUT_DIR / "y_train.npy"
)

y_val = np.load(
    OUTPUT_DIR / "y_val.npy"
)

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

# Convert sparse matrices to dense arrays
# Preserve zero-valued features explicitly
X_train = X_train.toarray().astype(
    np.float32, copy=False
)

X_val = X_val.toarray().astype(
    np.float32, copy=False
)

# Create XGBoost model
model = XGBClassifier(
    objective="multi:softprob",
    num_class=num_classes,
    n_estimators=300,
    max_depth=6,
    learning_rate=0.1,
    subsample=0.8,
    colsample_bytree=0.8,
    min_child_weight=1,
    reg_alpha=0.1,
    reg_lambda=1.0,
    tree_method="hist",
    eval_metric="mlogloss",
    early_stopping_rounds=20,
    random_state=42,
    n_jobs=4
)

# Train model
print("\nTraining XGBoost...")

start_time = time.time()

model.fit(
    X_train,
    y_train,
    eval_set=[(X_val, y_val)],
    verbose=10
)

training_time = time.time() - start_time

print("\nTraining completed.")
print(f"Training time: {training_time:.2f} seconds")

print("Best iteration:", model.best_iteration)
print("Best validation log loss:", model.best_score)

# Generate predictions
print("\nEvaluating model...")

y_train_pred = model.predict(X_train)
y_pred = model.predict(X_val)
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

# Display results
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

print(
    classification_report(
        y_val,
        y_pred,
        labels=classes,
        target_names=label_encoder.inverse_transform(
            classes
        ),
        zero_division=0
    )
)

report = classification_report(
    y_val,
    y_pred,
    labels=classes,
    target_names=label_encoder.inverse_transform(
        classes
    ),
    zero_division=0,
    output_dict=True
)

pd.DataFrame(report).transpose().to_csv(
    OUTPUT_DIR / "xgboost_classification_report.csv"
)

# Feature importance
print("\n" + "=" * 60)
print("TOP 20 IMPORTANT FEATURES")
print("=" * 60)

feature_importance = pd.DataFrame({
    "Feature": vectorizer.get_feature_names_out(),
    "Importance": model.feature_importances_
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
    OUTPUT_DIR / "xgboost_feature_importance.csv",
    index=False
)

# Save training history
history = model.evals_result()

history_df = pd.DataFrame({
    "Iteration": range(
        len(history["validation_0"]["mlogloss"])
    ),
    "Validation Log Loss":
        history["validation_0"]["mlogloss"]
})

history_df.to_csv(
    OUTPUT_DIR / "xgboost_training_history.csv",
    index=False
)

# Save performance results
results = pd.DataFrame([{
    "Model": "XGBoost",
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
    OUTPUT_DIR / "xgboost_results.csv",
    index=False
)

# Load previous model results
baseline = pd.read_csv(
    OUTPUT_DIR / "baseline_results.csv"
)

random_forest = pd.read_csv(
    OUTPUT_DIR / "random_forest_results.csv"
)

# Compare all three models
comparison = pd.concat(
    [baseline, random_forest, results],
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
    MODEL_DIR / "xgboost.pkl",
    compress=3
)

# Save native XGBoost model
model.save_model(
    str(MODEL_DIR / "xgboost.json")
)

print("\nXGBoost model saved successfully.")
print("Native XGBoost model saved.")
print("Classification report saved.")
print("Feature importance saved.")
print("Training history saved.")
print("Model comparison saved.")

print("\n" + "=" * 60)
print("XGBOOST TRAINING COMPLETED")
print("=" * 60)
