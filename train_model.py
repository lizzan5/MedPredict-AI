
import pandas as pd
import joblib
from sklearn.metrics import make_scorer
import time
from pathlib import Path

from sklearn.model_selection import (
    train_test_split,
    StratifiedKFold,
    cross_validate
)

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import BernoulliNB

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report
)

# 1. Load cleaned dataset
df = pd.read_csv("dataset/cleaned_training.csv")

# 2. Separate features and target
X = df.drop(columns=["prognosis"])
y = df["prognosis"]

# 3. Split the dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("Training data:", X_train.shape)
print("Testing data:", X_test.shape)

# Verify no overlapping symptom patterns
overlap = X_test.merge(
    X_train.drop_duplicates(),
    on=X.columns.tolist(),
    how="inner"
)

print("Overlapping records:", len(overlap))

if len(overlap) > 0:
    raise ValueError("Data leakage detected!")

# 4. Define Machine Learning models
models = {
    "Logistic Regression": LogisticRegression(
        max_iter=1000
    ),

    "Decision Tree": DecisionTreeClassifier(
        random_state=42
    ),

    "Random Forest": RandomForestClassifier(
        n_estimators=100,
        random_state=42
    ),

    "KNN": KNeighborsClassifier(
        n_neighbors=3
    ),

    "Naive Bayes": BernoulliNB()
}

# 5. Define cross-validation
cv = StratifiedKFold(
    n_splits=4,
    shuffle=True,
    random_state=42
)

scoring = {
    "accuracy": "accuracy",

    "precision": make_scorer(
        precision_score,
        average="macro",
        zero_division=0
    ),

    "recall": make_scorer(
        recall_score,
        average="macro",
        zero_division=0
    ),

    "f1": make_scorer(
        f1_score,
        average="macro",
        zero_division=0
    )
}

results = []

# 6. Train and compare models
for name, model in models.items():

    print(f"\nEvaluating {name}...")

    start_time = time.time()

    scores = cross_validate(
        model,
        X_train,
        y_train,
        cv=cv,
        scoring=scoring
    )

    elapsed_time = time.time() - start_time

    results.append({
        "Model": name,
        "Accuracy": scores["test_accuracy"].mean(),
        "Precision": scores["test_precision"].mean(),
        "Recall": scores["test_recall"].mean(),
        "F1 Score": scores["test_f1"].mean(),
        "Time": elapsed_time
    })

# 7. Compare model performance
results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    by="F1 Score",
    ascending=False
)

print("\nModel Comparison:")
print(results_df.to_string(index=False))

# 8. Select best model
best_model_name = results_df.iloc[0]["Model"]
best_model = models[best_model_name]

print("\nBest Model:", best_model_name)

# 9. Train selected model
best_model.fit(X_train, y_train)

# 10. Make predictions on held-out test data
y_pred = best_model.predict(X_test)

# 11. Final evaluation
print("\nFinal Test Results:")

print("Accuracy:",
      accuracy_score(y_test, y_pred))

print("Precision:",
      precision_score(
          y_test, y_pred,
          average="macro",
          zero_division=0
      ))

print("Recall:",
      recall_score(
          y_test, y_pred,
          average="macro",
          zero_division=0
      ))

print("F1 Score:",
      f1_score(
          y_test, y_pred,
          average="macro",
          zero_division=0
      ))

print("\nClassification Report:")
print(classification_report(
    y_test,
    y_pred,
    zero_division=0
))

# 12. Save model and feature names
Path("models").mkdir(exist_ok=True)

joblib.dump(
    best_model,
    "models/disease_model.pkl"
)

joblib.dump(
    X.columns.tolist(),
    "models/symptoms.pkl"
)

results_df.to_csv(
    "models/model_comparison.csv",
    index=False
)

print("\nModel saved successfully!")
