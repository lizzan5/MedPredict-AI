
import numpy as np
import pandas as pd
import joblib
import time
import copy

from pathlib import Path
from scipy.sparse import load_npz

from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import MaxAbsScaler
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
print("ARTIFICIAL NEURAL NETWORK TRAINING")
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

num_classes = len(label_encoder.classes_)
classes = np.arange(num_classes)

print("Training features:", X_train.shape)
print("Validation features:", X_val.shape)
print("Number of diseases:", num_classes)

# Scale input features
print("\nScaling features...")

scaler = MaxAbsScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_val_scaled = scaler.transform(X_val)

# Neural network configuration
model = MLPClassifier(
    hidden_layer_sizes=(256, 128, 64),
    activation="relu",
    solver="adam",
    alpha=0.0001,
    batch_size=256,
    learning_rate_init=0.001,
    random_state=42,
    shuffle=True,
    max_iter=1,
    early_stopping=False
)

# Training settings
MAX_EPOCHS = 100
PATIENCE = 10
MIN_DELTA = 0.00001

best_loss = float("inf")
best_model = None
best_epoch = 0
wait = 0

history = []

print("\nTraining Artificial Neural Network...")

start_time = time.time()

# Train one epoch at a time
for epoch in range(1, MAX_EPOCHS + 1):

    model.partial_fit(
        X_train_scaled,
        y_train,
        classes=classes
    )

    # Validation predictions
    val_proba = model.predict_proba(
        X_val_scaled
    )

    val_pred = model.predict(
        X_val_scaled
    )

    # Epoch metrics
    val_loss = log_loss(
        y_val,
        val_proba,
        labels=classes
    )

    val_acc = accuracy_score(
        y_val,
        val_pred
    )

    train_loss = model.loss_

    history.append({
        "Epoch": epoch,
        "Training Loss": train_loss,
        "Validation Log Loss": val_loss,
        "Validation Accuracy": val_acc
    })

    print(
        f"Epoch {epoch:03d}/{MAX_EPOCHS} | "
        f"Train Loss: {train_loss:.6f} | "
        f"Val Loss: {val_loss:.6f} | "
        f"Val Accuracy: {val_acc:.4%}"
    )

    # Save best model and monitor improvement
    if val_loss < best_loss:

        improvement = best_loss - val_loss

        best_loss = val_loss
        best_epoch = epoch
        best_model = copy.deepcopy(model)

        if improvement > MIN_DELTA:
            wait = 0
        else:
            wait += 1

    else:
        wait += 1

    # Early stopping
    if wait >= PATIENCE:
        print(
            f"\nEarly stopping at epoch {epoch}"
        )
        break

training_time = time.time() - start_time

# Restore best model
model = best_model

print("\nTraining completed.")
print(f"Training time: {training_time:.2f} seconds")
print("Best epoch:", best_epoch)
print(f"Best validation log loss: {best_loss:.6f}")

# Combine scaler and trained neural network
pipeline = Pipeline([
    ("scaler", scaler),
    ("classifier", model)
])

# Generate predictions
print("\nEvaluating model...")

y_train_pred = pipeline.predict(X_train)
y_pred = pipeline.predict(X_val)
y_proba = pipeline.predict_proba(X_val)

classes = pipeline.classes_

# Calculate performance metrics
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

# Display performance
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

# Neural network information
print("\n" + "=" * 60)
print("NEURAL NETWORK ARCHITECTURE")
print("=" * 60)

print("Input features:", X_train.shape[1])
print("Hidden layers:", model.hidden_layer_sizes)
print("Output classes:", model.n_outputs_)
print("Total layers:", model.n_layers_)

total_parameters = (
    sum(w.size for w in model.coefs_)
    + sum(b.size for b in model.intercepts_)
)

print("Trainable parameters:", total_parameters)

# Classification report
print("\n" + "=" * 60)
print("CLASSIFICATION REPORT")
print("=" * 60)

target_names = label_encoder.inverse_transform(
    classes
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
    OUTPUT_DIR / "neural_network_classification_report.csv"
)

# Save training history
pd.DataFrame(history).to_csv(
    OUTPUT_DIR / "neural_network_training_history.csv",
    index=False
)

# Save model performance
results = pd.DataFrame([{
    "Model": "Neural Network",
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
    OUTPUT_DIR / "neural_network_results.csv",
    index=False
)

# Load previous model results
previous_files = [
    "baseline_results.csv",
    "random_forest_results.csv",
    "xgboost_results.csv",
    "lightgbm_results.csv",
    "catboost_results.csv"
]

previous_results = [
    pd.read_csv(OUTPUT_DIR / filename)
    for filename in previous_files
]

# Compare all six models
comparison = pd.concat(
    previous_results + [results],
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

# Save neural network and scaler together
joblib.dump(
    pipeline,
    MODEL_DIR / "neural_network.pkl",
    compress=3
)

print("\nNeural Network saved successfully.")
print("Scaler included in model pipeline.")
print("Classification report saved.")
print("Training history saved.")
print("Model comparison saved.")

print("\n" + "=" * 60)
print("NEURAL NETWORK TRAINING COMPLETED")
print("=" * 60)
