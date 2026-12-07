
import numpy as np
import pandas as pd
import joblib
import time

from pathlib import Path
from scipy.sparse import load_npz

from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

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
print("LOGISTIC REGRESSION BASELINE")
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

print("Training features:", X_train.shape)
print("Validation features:", X_val.shape)
print("Number of diseases:", len(label_encoder.classes_))

# Check dataset consistency
assert X_train.shape[0] == len(y_train)
assert X_val.shape[0] == len(y_val)
assert X_train.shape[1] == X_val.shape[1]

# Create model pipeline
model = Pipeline([
    (
        "scaler",
        StandardScaler(with_mean=False)
    ),
    (
        "classifier",
        LogisticRegression(
            max_iter=1000,
            solver="lbfgs",
            C=1.0,
            random_state=42
        )
    )
])

# Train the model
print("\nTraining Logistic Regression...")

start_time = time.time()

model.fit(X_train, y_train)

training_time = time.time() - start_time

print("Training completed.")
print(f"Training time: {training_time:.2f} seconds")

# Make predictions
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

# Check generalization gap
gap = train_accuracy - val_accuracy

print(f"\nGeneralization Gap: {gap:.4%}")

# Disease-wise performance
print("\n" + "=" * 60)
print("CLASSIFICATION REPORT")
print("=" * 60)

report = classification_report(
    y_val,
    y_pred,
    labels=classes,
    target_names=label_encoder.inverse_transform(classes),
    zero_division=0
)

print(report)

report_dict = classification_report(
    y_val,
    y_pred,
    labels=classes,
    target_names=label_encoder.inverse_transform(classes),
    zero_division=0,
    output_dict=True
)

report_df = pd.DataFrame(report_dict).transpose()

report_df.to_csv(
    OUTPUT_DIR / "baseline_classification_report.csv"
)

# Save model performance
results = pd.DataFrame([{
    "Model": "Logistic Regression",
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
    OUTPUT_DIR / "baseline_results.csv",
    index=False
)

# Save trained model
joblib.dump(
    model,
    MODEL_DIR / "logistic_regression.pkl"
)

print("\nModel saved successfully.")
print("Classification report saved.")
print("Performance results saved.")

print("\n" + "=" * 60)
print("BASELINE TRAINING COMPLETED")
print("=" * 60)
