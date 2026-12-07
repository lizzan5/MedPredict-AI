
import numpy as np
import pandas as pd
import joblib
import time

from pathlib import Path
from scipy.sparse import load_npz
from sklearn.ensemble import RandomForestClassifier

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
print("RANDOM FOREST MODEL TRAINING")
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

print("Training features:", X_train.shape)
print("Validation features:", X_val.shape)
print("Number of diseases:", len(label_encoder.classes_))

# Create Random Forest model
model = RandomForestClassifier(
    n_estimators=200,
    max_depth=30,
    min_samples_split=2,
    min_samples_leaf=1,
    max_features="sqrt",
    class_weight="balanced_subsample",
    random_state=42,
    n_jobs=-1,
    verbose=1
)

# Train model
print("\nTraining Random Forest...")

start_time = time.time()

model.fit(X_train, y_train)

training_time = time.time() - start_time

print("\nTraining completed.")
print(f"Training time: {training_time:.2f} seconds")

# Generate predictions
print("\nEvaluating model...")

y_train_pred = model.predict(X_train)
y_pred = model.predict(X_val)
y_proba = model.predict_proba(X_val)

classes = model.classes_

# Calculate metrics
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
        target_names=label_encoder.inverse_transform(classes),
        zero_division=0
    )
)

report = classification_report(
    y_val,
    y_pred,
    labels=classes,
    target_names=label_encoder.inverse_transform(classes),
    zero_division=0,
    output_dict=True
)

pd.DataFrame(report).transpose().to_csv(
    OUTPUT_DIR / "random_forest_classification_report.csv"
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

print(feature_importance.head(20).to_string(index=False))

feature_importance.to_csv(
    OUTPUT_DIR / "random_forest_feature_importance.csv",
    index=False
)

# Save performance results
results = pd.DataFrame([{
    "Model": "Random Forest",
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
    OUTPUT_DIR / "random_forest_results.csv",
    index=False
)

# Compare with Logistic Regression
baseline = pd.read_csv(
    OUTPUT_DIR / "baseline_results.csv"
)

comparison = pd.concat(
    [baseline, results],
    ignore_index=True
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
    MODEL_DIR / "random_forest.pkl",
    compress=3
)

print("\nRandom Forest model saved successfully.")
print("Classification report saved.")
print("Feature importance saved.")
print("Model comparison saved.")

print("\n" + "=" * 60)
print("RANDOM FOREST TRAINING COMPLETED")
print("=" * 60)
