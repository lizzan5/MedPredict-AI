
import json
import shutil
import joblib
import numpy as np
import pandas as pd

from pathlib import Path
from datetime import datetime, timezone

# --------------------------------------------------
# 1. Project paths
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_DIR = BASE_DIR / "models_v2"

OUTPUT_DIR = BASE_DIR / "experiments" / "outputs"

TEST_DIR = OUTPUT_DIR / "final_test"

EVALUATION_DIR = TEST_DIR / "evaluation"

INCOMPLETE_DIR = TEST_DIR / "incomplete_evaluation"

REPORT_DIR = OUTPUT_DIR / "final_report"

REPORT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

PRIMARY_MODEL = "Five-Model Ensemble"

ALTERNATIVE_MODEL = "Tuned Logistic Regression"

print("=" * 60)
print("MEDPREDICT AI V2 - FINAL MODEL REPORT")
print("=" * 60)

# --------------------------------------------------
# 2. Load evaluation results
# --------------------------------------------------

print("\n1. LOADING EXPERIMENT RESULTS")

official_results = pd.read_csv(
    EVALUATION_DIR /
    "official_test_model_comparison.csv"
)

clean_results = pd.read_csv(
    EVALUATION_DIR /
    "clean_test_model_comparison.csv"
)

calibration_results = pd.read_csv(
    EVALUATION_DIR /
    "test_calibration_comparison.csv"
)

robustness_results = pd.read_csv(
    INCOMPLETE_DIR /
    "incomplete_test_results.csv"
)

generalization_results = pd.read_csv(
    EVALUATION_DIR /
    "validation_vs_test.csv"
)

weakest_diseases = pd.read_csv(
    EVALUATION_DIR /
    "primary_model_weakest_diseases.csv",
    index_col=0
)

label_encoder = joblib.load(
    MODEL_DIR / "label_encoder.pkl"
)

vectorizer = joblib.load(
    MODEL_DIR / "vectorizer.pkl"
)

with open(
    MODEL_DIR / "best_ensemble_config.json",
    encoding="utf-8"
) as file:

    ensemble_config = json.load(file)

with open(
    MODEL_DIR / "calibration_config.json",
    encoding="utf-8"
) as file:

    calibration_config = json.load(file)

print("All required experiment results loaded.")

# --------------------------------------------------
# 3. Validate configurations
# --------------------------------------------------

print("\n2. VALIDATING MODEL CONFIGURATIONS")

disease_names = label_encoder.classes_.tolist()

feature_names = (
    vectorizer.get_feature_names_out().tolist()
)

assert len(disease_names) == 49

assert len(feature_names) == 509

assert ensemble_config["classes"] == disease_names

assert calibration_config["classes"] == disease_names

assert len(ensemble_config["models"]) == 5

assert np.isclose(
    sum(ensemble_config["weights"]),
    1.0
)

assert len(clean_results) == 10

assert len(robustness_results) == 20

print("Disease categories:", len(disease_names))

print("Encoded features:", len(feature_names))

print("Evaluated models:", len(clean_results))

print("Robustness evaluations:", len(robustness_results))

# --------------------------------------------------
# 4. Extract primary model results
# --------------------------------------------------

print("\n3. PRIMARY MODEL PERFORMANCE")

primary = clean_results.loc[
    clean_results["Model"] == PRIMARY_MODEL
].iloc[0]

official_primary = official_results.loc[
    official_results["Model"] == PRIMARY_MODEL
].iloc[0]

primary_original = calibration_results.loc[
    (calibration_results["Model"] == PRIMARY_MODEL)
    & (calibration_results["Method"] == "Original")
].iloc[0]

primary_calibrated = calibration_results.loc[
    (calibration_results["Model"] == PRIMARY_MODEL)
    & (calibration_results["Method"] == "Calibrated")
].iloc[0]

primary_generalization = generalization_results.loc[
    generalization_results["Model"] == PRIMARY_MODEL
].iloc[0]

test_records = int(primary["Records"])

incorrect_predictions = int(
    primary["Incorrect Predictions"]
)

correct_predictions = (
    test_records - incorrect_predictions
)

print("Primary model:", PRIMARY_MODEL)

print("Clean test records:", test_records)

print("Correct predictions:", correct_predictions)

print("Incorrect predictions:", incorrect_predictions)

print(
    f'Accuracy: {primary["Accuracy"]:.4%}'
)

print(
    f'Macro F1: {primary["Macro F1"]:.4%}'
)

print(
    f'Top-3 Accuracy: {primary["Top-3 Accuracy"]:.4%}'
)

print(
    f'Top-5 Accuracy: {primary["Top-5 Accuracy"]:.4%}'
)

# --------------------------------------------------
# 5. Create model comparison data
# --------------------------------------------------

print("\n4. CREATING MODEL COMPARISON")

comparison = []

for _, row in clean_results.iterrows():

    comparison.append({

        "model": row["Model"],

        "accuracy": float(row["Accuracy"]),

        "macro_precision": float(
            row["Macro Precision"]
        ),

        "macro_recall": float(
            row["Macro Recall"]
        ),

        "macro_f1": float(row["Macro F1"]),

        "weighted_f1": float(
            row["Weighted F1"]
        ),

        "top3_accuracy": float(
            row["Top-3 Accuracy"]
        ),

        "top5_accuracy": float(
            row["Top-5 Accuracy"]
        ),

        "log_loss": float(row["Log Loss"]),

        "incorrect_predictions": int(
            row["Incorrect Predictions"]
        )
    })

print("Model comparison records:", len(comparison))

# --------------------------------------------------
# 6. Create robustness summary
# --------------------------------------------------

print("\n5. CREATING ROBUSTNESS SUMMARY")

robustness = []

for _, row in robustness_results.iterrows():

    robustness.append({

        "model": row["Model"],

        "evidence_availability": float(
            row["Evidence Availability"]
        ),

        "actual_evidence_availability": float(
            row["Actual Evidence Availability"]
        ),

        "accuracy": float(row["Accuracy"]),

        "macro_f1": float(row["Macro F1"]),

        "top3_accuracy": float(
            row["Top-3 Accuracy"]
        ),

        "top5_accuracy": float(
            row["Top-5 Accuracy"]
        ),

        "ece": float(row["ECE"]),

        "incorrect_predictions": int(
            row["Incorrect Predictions"]
        ),

        "high_confidence_errors": int(
            row["High Confidence Errors"]
        )
    })

print("Robustness records:", len(robustness))

# --------------------------------------------------
# 7. Weakest disease categories
# --------------------------------------------------

weakest = []

for disease, row in weakest_diseases.iterrows():

    weakest.append({

        "disease": disease,

        "precision": float(row["precision"]),

        "recall": float(row["recall"]),

        "f1_score": float(row["f1-score"]),

        "support": int(row["support"])
    })

# --------------------------------------------------
# 8. Generate final project report
# --------------------------------------------------

print("\n6. GENERATING FINAL REPORT")

report = {

    "project_name": "MedPredict AI",

    "version": "2.0",

    "generated_at": datetime.now(
        timezone.utc
    ).isoformat(),

    "project_type": (
        "Educational disease classification prototype"
    ),

    "dataset": {

        "name": "DDXPlus",

        "data_type": "Simulated patient records",

        "training_records": 99266,

        "clean_validation_records": 19887,

        "official_test_records": int(
            official_primary["Records"]
        ),

        "clean_test_records": test_records,

        "robustness_test_records": int(
            robustness_results["Records"].iloc[0]
        ),

        "disease_categories": len(disease_names),

        "evidence_categories": 223,

        "encoded_features": len(feature_names)
    },

    "primary_model": {

        "name": PRIMARY_MODEL,

        "method": "Weighted soft voting",

        "components": ensemble_config["models"],

        "weights": ensemble_config["weights"],

        "selection_basis": "Validation performance"
    },

    "alternative_model": {

        "name": ALTERNATIVE_MODEL,

        "purpose": "Lightweight research alternative"
    },

    "performance": {

        "validation_accuracy": float(
            primary_generalization[
                "Clean Validation Accuracy"
            ]
        ),

        "official_test_accuracy": float(
            official_primary["Accuracy"]
        ),

        "clean_test_accuracy": float(
            primary["Accuracy"]
        ),

        "macro_precision": float(
            primary["Macro Precision"]
        ),

        "macro_recall": float(
            primary["Macro Recall"]
        ),

        "macro_f1": float(primary["Macro F1"]),

        "weighted_f1": float(
            primary["Weighted F1"]
        ),

        "top3_accuracy": float(
            primary["Top-3 Accuracy"]
        ),

        "top5_accuracy": float(
            primary["Top-5 Accuracy"]
        ),

        "correct_predictions": correct_predictions,

        "incorrect_predictions": incorrect_predictions
    },

    "calibration": {

        "method": "Temperature scaling",

        "scope": "Full available evidence",

        "temperature": float(
            primary_calibrated["Temperature"]
        ),

        "original_log_loss": float(
            primary_original["Log Loss"]
        ),

        "calibrated_log_loss": float(
            primary_calibrated["Log Loss"]
        ),

        "original_ece": float(
            primary_original["ECE"]
        ),

        "calibrated_ece": float(
            primary_calibrated["ECE"]
        ),

        "original_brier_score": float(
            primary_original["Brier Score"]
        ),

        "calibrated_brier_score": float(
            primary_calibrated["Brier Score"]
        ),

        "original_high_confidence_errors": int(
            primary_original["High Confidence Errors"]
        ),

        "calibrated_high_confidence_errors": int(
            primary_calibrated["High Confidence Errors"]
        )
    },

    "model_comparison": comparison,

    "robustness_results": robustness,

    "weakest_diseases": weakest,

    "supported_diseases": disease_names,

    "limitations": [

        "DDXPlus contains simulated patient records.",

        "Clinical diagnostic accuracy is not established.",

        "Performance decreases with incomplete evidence.",

        "Confidence scores do not establish medical certainty.",

        "Missing and absent evidence are not fully distinguished.",

        "Incomplete evidence was simulated using random masking.",

        "Independent incomplete evidence calibration is not verified.",

        "One unseen encoded test feature was ignored.",

        "The model supports only its predefined disease categories.",

        "Test results must not be used for further model tuning."
    ],

    "medical_disclaimer": (
        "MedPredict AI is an educational research prototype. "
        "It is not a medical diagnostic device and must not "
        "replace professional medical advice."
    )
}

# --------------------------------------------------
# 9. Save JSON report
# --------------------------------------------------

report_path = REPORT_DIR / "model_report.json"

with open(
    report_path,
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        report,
        file,
        indent=4,
        ensure_ascii=False,
        allow_nan=False
    )

print("JSON report saved:", report_path.name)

# --------------------------------------------------
# 10. Generate readable Markdown report
# --------------------------------------------------

performance = report["performance"]

calibration = report["calibration"]

lines = [

    "# MedPredict AI V2 - Final Evaluation Report",

    "",

    "## Project Overview",

    "",

    "MedPredict AI is an educational machine learning "
    "prototype evaluated using the DDXPlus simulated dataset.",

    "",

    "## Dataset",

    "",

    "| Metric | Value |",

    "|---|---:|"
]

for key, value in report["dataset"].items():

    label = key.replace("_", " ").title()

    lines.append(f"| {label} | {value} |")

lines.extend([

    "",

    "## Primary Model",

    "",

    PRIMARY_MODEL,

    "",

    "| Component | Weight |",

    "|---|---:|"
])

for model, weight in zip(
    ensemble_config["models"],
    ensemble_config["weights"]
):

    lines.append(
        f"| {model} | {weight:.0%} |"
    )

lines.extend([

    "",

    "## Independent Test Performance",

    "",

    "| Metric | Value |",

    "|---|---:|",

    f'| Clean test accuracy | '
    f'{performance["clean_test_accuracy"]:.4%} |',

    f'| Macro precision | '
    f'{performance["macro_precision"]:.4%} |',

    f'| Macro recall | '
    f'{performance["macro_recall"]:.4%} |',

    f'| Macro F1 | '
    f'{performance["macro_f1"]:.4%} |',

    f'| Top-3 accuracy | '
    f'{performance["top3_accuracy"]:.4%} |',

    f'| Top-5 accuracy | '
    f'{performance["top5_accuracy"]:.4%} |',

    f'| Correct predictions | '
    f'{correct_predictions:,} |',

    f'| Incorrect predictions | '
    f'{incorrect_predictions:,} |',

    "",

    "## Model Comparison",

    "",

    "| Model | Accuracy | Macro F1 | Errors |",

    "|---|---:|---:|---:|"
])

for row in comparison:

    lines.append(

        f'| {row["model"]} | '

        f'{row["accuracy"]:.4%} | '

        f'{row["macro_f1"]:.4%} | '

        f'{row["incorrect_predictions"]} |'
    )

lines.extend([

    "",

    "## Probability Calibration",

    "",

    "| Metric | Original | Calibrated |",

    "|---|---:|---:|",

    f'| Log loss | '
    f'{calibration["original_log_loss"]:.6f} | '
    f'{calibration["calibrated_log_loss"]:.6f} |',

    f'| ECE | '
    f'{calibration["original_ece"]:.4%} | '
    f'{calibration["calibrated_ece"]:.4%} |',

    f'| High-confidence errors | '
    f'{calibration["original_high_confidence_errors"]} | '
    f'{calibration["calibrated_high_confidence_errors"]} |',

    "",

    "## Incomplete Evidence Performance",

    "",

    "| Evidence | Accuracy | Top-3 | Top-5 |",

    "|---|---:|---:|---:|"
])

for row in robustness:

    if row["model"] == PRIMARY_MODEL:

        lines.append(

            f'| {row["evidence_availability"]:.0%} | '

            f'{row["accuracy"]:.4%} | '

            f'{row["top3_accuracy"]:.4%} | '

            f'{row["top5_accuracy"]:.4%} |'
        )

lines.extend([

    "",

    "## Weakest Disease Categories",

    "",

    "| Disease | Recall | Support |",

    "|---|---:|---:|"
])

for row in weakest:

    lines.append(

        f'| {row["disease"]} | '

        f'{row["recall"]:.4%} | '

        f'{row["support"]} |'
    )

lines.extend([

    "",

    "## Limitations",

    ""
])

for limitation in report["limitations"]:

    lines.append(f"- {limitation}")

lines.extend([

    "",

    "## Medical Disclaimer",

    "",

    report["medical_disclaimer"]
])

markdown_path = REPORT_DIR / "FINAL_MODEL_REPORT.md"

markdown_path.write_text(
    "\n".join(lines),
    encoding="utf-8"
)

print("Markdown report saved:", markdown_path.name)

# --------------------------------------------------
# 11. Collect final visualizations
# --------------------------------------------------

print("\n7. COLLECTING FINAL VISUALIZATIONS")

VISUAL_DIR = REPORT_DIR / "visualizations"

VISUAL_DIR.mkdir(
    parents=True,
    exist_ok=True
)

copied_images = 0

for directory in [
    EVALUATION_DIR,
    INCOMPLETE_DIR
]:

    for image in directory.glob("*.png"):

        shutil.copy2(
            image,
            VISUAL_DIR / image.name
        )

        copied_images += 1

print("Visualizations copied:", copied_images)

# --------------------------------------------------
# 12. Save comparison CSV files
# --------------------------------------------------

pd.DataFrame(comparison).to_csv(
    REPORT_DIR / "final_model_comparison.csv",
    index=False
)

pd.DataFrame(robustness).to_csv(
    REPORT_DIR / "final_robustness_results.csv",
    index=False
)

# --------------------------------------------------
# 13. Final summary
# --------------------------------------------------

print("\n" + "=" * 60)
print("FINAL PROJECT SUMMARY")
print("=" * 60)

print("Project: MedPredict AI V2")

print("Dataset: DDXPlus")

print("Primary model:", PRIMARY_MODEL)

print("Individual and ensemble models:", len(comparison))

print("Supported diseases:", len(disease_names))

print("Encoded features:", len(feature_names))

print("Independent clean test records:", test_records)

print(
    f'Final benchmark accuracy: '
    f'{performance["clean_test_accuracy"]:.4%}'
)

print(
    f'Final macro F1: '
    f'{performance["macro_f1"]:.4%}'
)

print(
    f'Top-3 accuracy: '
    f'{performance["top3_accuracy"]:.4%}'
)

print("Correct predictions:", correct_predictions)

print("Incorrect predictions:", incorrect_predictions)

print("Robustness evaluations:", len(robustness))

print("\nGenerated files:")

for file in REPORT_DIR.iterdir():

    print("-", file.name)

print("\nReport directory:")

print(REPORT_DIR)

print("\nNOTE:")

print("No models were retrained.")

print("No test parameters were optimized.")

print("Results describe a simulated dataset benchmark.")

print("Clinical reliability is not established.")

print("\n" + "=" * 60)
print("FINAL MODEL REPORT COMPLETED")
print("=" * 60)
