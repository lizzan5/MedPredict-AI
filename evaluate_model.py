
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix

# Load cleaned dataset
df = pd.read_csv("dataset/cleaned_training.csv")

# Load trained model
model = joblib.load("models/disease_model.pkl")

# Load symptom names
symptoms = joblib.load("models/symptoms.pkl")

# Separate features and target
X = df[symptoms]
y = df["prognosis"]

# Recreate the original train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Generate predictions
y_pred = model.predict(X_test)

# Get disease labels
labels = model.classes_

# Create confusion matrix
cm = confusion_matrix(
    y_test,
    y_pred,
    labels=labels
)

# Create visualization folder
Path("visualizations").mkdir(exist_ok=True)

# 1. Confusion matrix
plt.figure(figsize=(22, 20))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=labels,
    yticklabels=labels
)

plt.title("Logistic Regression - Confusion Matrix")
plt.xlabel("Predicted Disease")
plt.ylabel("Actual Disease")

plt.xticks(rotation=90)
plt.yticks(rotation=0)

plt.tight_layout()

plt.savefig(
    "visualizations/confusion_matrix.png",
    dpi=200
)

plt.show()

# 2. Load model comparison results
results = pd.read_csv("models/model_comparison.csv")

# Convert scores into percentages
metrics = ["Accuracy", "Precision", "Recall", "F1 Score"]

results[metrics] = results[metrics] * 100

# Plot model comparison
results.set_index("Model")[metrics].plot(
    kind="bar",
    figsize=(12, 7)
)

plt.title("Machine Learning Model Comparison")
plt.xlabel("Algorithms")
plt.ylabel("Score (%)")
plt.ylim(0, 110)
plt.xticks(rotation=20)
plt.legend(loc="lower right")
plt.tight_layout()

plt.savefig(
    "visualizations/model_comparison.png",
    dpi=200
)

plt.show()

print("Correct predictions:", (y_test == y_pred).sum())
print("Incorrect predictions:", (y_test != y_pred).sum())

print("\nModel evaluation completed successfully!")
