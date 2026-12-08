
import json
import os
import joblib
import hashlib

from pathlib import Path
from datetime import datetime, timezone

BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_DIR = (
    BASE_DIR / "backend" / "assets_v2" / "models"
)

OUTPUT_DIR = BASE_DIR / "experiments" / "outputs"

ENSEMBLE_PATH = (
    MODEL_DIR / "best_ensemble_config.json"
)

CALIBRATION_PATH = (
    MODEL_DIR / "calibration_config.json"
)

RF_PATH = MODEL_DIR / "random_forest.pkl"

TEST_REPORT_PATH = (
    OUTPUT_DIR
    / "optimized_final_test"
    / "optimized_test_report.json"
)

RELIABILITY_PATH = (
    OUTPUT_DIR
    / "optimized_reliability"
    / "reliability_comparison.json"
)

print("=" * 65)
print("MEDPREDICT AI - CONFIGURATION UPDATE")
print("=" * 65)


# --------------------------------------------------
# 1. Verify backend configuration
# --------------------------------------------------

from sys import path

path.insert(0, str(BASE_DIR))

from backend.config_v2 import (
    MODEL_VERSION,
    ENABLE_CALIBRATION
)

assert MODEL_VERSION == "2.1.0", (
    "Update MODEL_VERSION in config_v2.py first."
)

assert ENABLE_CALIBRATION is False

print("\nModel version:", MODEL_VERSION)
print("Calibration: DISABLED")


# --------------------------------------------------
# 2. Verify production model
# --------------------------------------------------

forest = joblib.load(RF_PATH)

assert len(forest.estimators_) == 75

assert forest.n_features_in_ == 509

assert len(forest.classes_) == 49

print("\nProduction Random Forest: 75 trees")
print("Model compatibility: VERIFIED")

del forest


# --------------------------------------------------
# 3. Load existing configuration
# --------------------------------------------------

def read_json(file_path):

    with open(
        file_path,
        "r",
        encoding="utf-8"
    ) as file:

        return json.load(file)


ensemble = read_json(ENSEMBLE_PATH)

calibration = read_json(CALIBRATION_PATH)

test_report = read_json(TEST_REPORT_PATH)

reliability = read_json(RELIABILITY_PATH)

assert test_report["random_forest_trees"] == 75

assert test_report["calibrated"] is False

assert len(ensemble["models"]) == 5

assert len(ensemble["weights"]) == 5

assert all(
    abs(weight - 0.20) < 1e-8
    for weight in ensemble["weights"]
)


# --------------------------------------------------
# 4. Extract optimized validation results
# --------------------------------------------------

validation_result = next(

    result

    for result in reliability

    if result["model"]
    == "Optimized Ensemble (75 trees)"

    and result["evidence_level"] == "all"
)

validation_accuracy = validation_result[
    "raw_accuracy"
]

validation_f1 = validation_result[
    "macro_f1"
]

validation_log_loss = validation_result[
    "log_loss"
]

print(
    "\nValidation accuracy:",
    f"{validation_accuracy:.4%}"
)

print(
    "Validation macro F1:",
    f"{validation_f1:.4%}"
)


# --------------------------------------------------
# 5. Calculate production model fingerprint
# --------------------------------------------------

def calculate_hash(file_path):

    sha256 = hashlib.sha256()

    with open(file_path, "rb") as file:

        for chunk in iter(

            lambda: file.read(1024 * 1024),

            b""
        ):

            sha256.update(chunk)

    return sha256.hexdigest()


rf_hash = calculate_hash(RF_PATH)

timestamp = datetime.now(
    timezone.utc
).isoformat()


# --------------------------------------------------
# 6. Update ensemble configuration
# --------------------------------------------------

ensemble.update({

    "model_version": "2.1.0",

    "random_forest_trees": 75,

    "original_random_forest_trees": 200,

    "optimized": True,

    "optimization_method":
        "Random Forest estimator subset selection",

    "validation_records": 19887,

    "validation_accuracy":
        validation_accuracy,

    "macro_f1":
        validation_f1,

    "log_loss":
        validation_log_loss,

    "calibration_enabled": False,

    "random_forest_sha256": rf_hash,

    "updated_at": timestamp,

    "selection_basis":
        "Validation performance and local memory usage"
})

# Preserve model names, weights and class order.


# --------------------------------------------------
# 7. Disable legacy calibration metadata
# --------------------------------------------------

calibration.update({

    "enabled": False,

    "deployment_ready": False,

    "historical_only": True,

    "calibration_model_version": "2.0.0",

    "current_model_version": "2.1.0",

    "reason": (
        "Existing temperature scaling parameters "
        "were estimated before Random Forest "
        "optimization. They must not be applied "
        "to the optimized ensemble."
    ),

    "updated_at": timestamp
})


# --------------------------------------------------
# 8. Save configuration files
# --------------------------------------------------

def write_json(file_path, data):

    temporary_path = file_path.with_suffix(
        ".json.tmp"
    )

    with open(

        temporary_path,

        "w",

        encoding="utf-8"

    ) as file:

        json.dump(

            data,

            file,

            indent=4,

            allow_nan=False
        )

    os.replace(
        temporary_path,
        file_path
    )


write_json(
    ENSEMBLE_PATH,
    ensemble
)

write_json(
    CALIBRATION_PATH,
    calibration
)


# --------------------------------------------------
# 9. Verify updated files
# --------------------------------------------------

updated_ensemble = read_json(
    ENSEMBLE_PATH
)

updated_calibration = read_json(
    CALIBRATION_PATH
)

assert updated_ensemble[
    "random_forest_trees"
] == 75

assert updated_ensemble[
    "model_version"
] == "2.1.0"

assert updated_ensemble[
    "calibration_enabled"
] is False

assert updated_calibration[
    "deployment_ready"
] is False

assert updated_ensemble[
    "random_forest_sha256"
] == calculate_hash(RF_PATH)


# --------------------------------------------------
# 10. Final summary
# --------------------------------------------------

print("\n" + "=" * 65)
print("OPTIMIZED CONFIGURATION SUMMARY")
print("=" * 65)

print("Model version: 2.1.0")
print("Ensemble components: 5")
print("Random Forest trees: 75")

print("\nModel weights:")

for name, weight in zip(

    updated_ensemble["models"],

    updated_ensemble["weights"]
):

    print(f"{name}: {weight:.0%}")

print(
    "\nValidation accuracy:",
    f"{validation_accuracy:.4%}"
)

print(
    "Validation macro F1:",
    f"{validation_f1:.4%}"
)

print(
    "Validation log loss:",
    f"{validation_log_loss:.6f}"
)

print(
    "Clean test accuracy:",
    f'{test_report["accuracy"]:.4%}'
)

print("\nCalibration enabled: False")
print("Legacy calibration: HISTORICAL ONLY")
print("Model fingerprint: VERIFIED")
print("Configuration files: UPDATED")
print("Performance report: PENDING")

print("\n" + "=" * 65)
print("CONFIGURATION UPDATE COMPLETED")
print("=" * 65)
