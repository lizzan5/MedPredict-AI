
import os
import json
import shutil
import hashlib
import joblib
import numpy as np

from pathlib import Path
from datetime import datetime

BASE_DIR = Path(__file__).resolve().parent.parent

OUTPUT_DIR = BASE_DIR / "experiments" / "outputs"

MODEL_DIR = (
    BASE_DIR / "backend" / "assets_v2" / "models"
)

REPORT_DIR = (
    BASE_DIR / "backend" / "assets_v2" / "reports"
)

ORIGINAL_RF = MODEL_DIR / "random_forest.pkl"

OPTIMIZED_RF = (
    OUTPUT_DIR
    / "random_forest_optimization"
    / "random_forest_75.pkl"
)

TEST_REPORT = (
    OUTPUT_DIR
    / "optimized_final_test"
    / "optimized_test_report.json"
)

ENSEMBLE_CONFIG = (
    MODEL_DIR / "best_ensemble_config.json"
)

BACKUP_DIR = (
    OUTPUT_DIR
    / "production_backup"
    / datetime.now().strftime("%Y%m%d_%H%M%S")
)

print("=" * 65)
print("MEDPREDICT AI - OPTIMIZED MODEL INTEGRATION")
print("=" * 65)


# --------------------------------------------------
# 1. Verify required files
# --------------------------------------------------

required_files = [
    ORIGINAL_RF,
    OPTIMIZED_RF,
    TEST_REPORT,
    ENSEMBLE_CONFIG,
    MODEL_DIR / "calibration_config.json",
    MODEL_DIR / "label_encoder.pkl",
    REPORT_DIR / "model_report.json",
    BASE_DIR / "backend" / "config_v2.py"
]

for path in required_files:

    if not path.is_file():

        raise FileNotFoundError(path)

print("\nRequired files: VERIFIED")


# --------------------------------------------------
# 2. Verify original Random Forest
# --------------------------------------------------

original_model = joblib.load(ORIGINAL_RF)

original_trees = len(
    original_model.estimators_
)

print("Original trees:", original_trees)

if original_trees != 200:

    raise ValueError(
        "Expected the original 200-tree model. "
        "Integration stopped."
    )

del original_model


# --------------------------------------------------
# 3. Verify optimized Random Forest
# --------------------------------------------------

optimized_model = joblib.load(
    OPTIMIZED_RF
)

label_encoder = joblib.load(
    MODEL_DIR / "label_encoder.pkl"
)

assert len(
    optimized_model.estimators_
) == 75

assert optimized_model.n_estimators == 75

assert optimized_model.n_features_in_ == 509

assert np.array_equal(

    optimized_model.classes_,

    np.arange(len(label_encoder.classes_))
)

print("\nOptimized model verification:")

print("Trees: 75")
print("Features: 509")
print("Classes: 49")
print("Model compatibility: PASSED")

del optimized_model


# --------------------------------------------------
# 4. Verify final test report
# --------------------------------------------------

with open(
    TEST_REPORT,
    "r",
    encoding="utf-8"
) as file:

    report = json.load(file)

assert report["random_forest_trees"] == 75

assert report["ensemble_components"] == 5

assert report["test_records"] == 133437

assert report["calibrated"] is False

assert report["incorrect_predictions"] == 354

print(
    "\nOptimized test accuracy:",
    f'{report["accuracy"]:.4%}'
)

print(
    "Optimized macro F1:",
    f'{report["macro_f1"]:.4%}'
)


# --------------------------------------------------
# 5. Create production backup
# --------------------------------------------------

BACKUP_DIR.mkdir(
    parents=True,
    exist_ok=False
)

backup_files = {

    ORIGINAL_RF:
        "random_forest_200.pkl",

    ENSEMBLE_CONFIG:
        "best_ensemble_config.json",

    MODEL_DIR / "calibration_config.json":
        "calibration_config.json",

    REPORT_DIR / "model_report.json":
        "model_report.json",

    BASE_DIR / "backend" / "config_v2.py":
        "config_v2.py"
}

for source, filename in backup_files.items():

    shutil.copy2(

        source,

        BACKUP_DIR / filename
    )

    print("Backed up:", filename)


# --------------------------------------------------
# 6. File integrity verification
# --------------------------------------------------

def calculate_hash(path):

    sha256 = hashlib.sha256()

    with open(path, "rb") as file:

        for chunk in iter(

            lambda: file.read(1024 * 1024),

            b""
        ):

            sha256.update(chunk)

    return sha256.hexdigest()


for source, filename in backup_files.items():

    assert calculate_hash(source) == calculate_hash(
        BACKUP_DIR / filename
    )

print("\nBackup integrity: VERIFIED")


# --------------------------------------------------
# 7. Replace production Random Forest
# --------------------------------------------------

original_size = (
    ORIGINAL_RF.stat().st_size
    / (1024 ** 2)
)

temporary_path = MODEL_DIR / "random_forest.tmp"

try:

    shutil.copy2(
        OPTIMIZED_RF,
        temporary_path
    )

    assert calculate_hash(
        OPTIMIZED_RF
    ) == calculate_hash(
        temporary_path
    )

    os.replace(
        temporary_path,
        ORIGINAL_RF
    )

    assert calculate_hash(
        ORIGINAL_RF
    ) == calculate_hash(
        OPTIMIZED_RF
    )

except Exception:

    shutil.copy2(

        BACKUP_DIR / "random_forest_200.pkl",

        ORIGINAL_RF
    )

    raise

finally:

    if temporary_path.exists():

        temporary_path.unlink()


# --------------------------------------------------
# 8. Verify integrated model
# --------------------------------------------------

try:

    production_model = joblib.load(
        ORIGINAL_RF
    )

    assert len(
        production_model.estimators_
    ) == 75

    assert production_model.n_features_in_ == 509

    assert len(production_model.classes_) == 49

except Exception:

    shutil.copy2(

        BACKUP_DIR / "random_forest_200.pkl",

        ORIGINAL_RF
    )

    raise

optimized_size = (
    ORIGINAL_RF.stat().st_size
    / (1024 ** 2)
)

reduction = (

    1 - optimized_size / original_size

) * 100


# --------------------------------------------------
# 9. Final summary
# --------------------------------------------------

print("\n" + "=" * 65)
print("PRODUCTION MODEL INTEGRATION SUMMARY")
print("=" * 65)

print("Original Random Forest: 200 trees")
print("Production Random Forest: 75 trees")

print(
    f"Original model size: "
    f"{original_size:.2f} MiB"
)

print(
    f"Optimized model size: "
    f"{optimized_size:.2f} MiB"
)

print(
    f"Model size reduction: "
    f"{reduction:.2f}%"
)

print("Encoded features: 509")
print("Disease categories: 49")
print("File integrity: VERIFIED")
print("Original model backup: VERIFIED")

print("\nBackup location:")
print(BACKUP_DIR)

print("\nConfiguration update: PENDING")
print("Performance report update: PENDING")
print("Calibration: Must remain disabled")

print("\n" + "=" * 65)
print("MODEL INTEGRATION COMPLETED")
print("=" * 65)
