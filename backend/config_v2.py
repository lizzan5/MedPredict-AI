
import os
from pathlib import Path

# --------------------------------------------------
# Project information
# --------------------------------------------------

PROJECT_NAME = "MedPredict AI"

MODEL_VERSION = "2.0.0"

DATASET_NAME = "DDXPlus"

PRIMARY_MODEL = "Five-Model Ensemble"

# --------------------------------------------------
# Directory configuration
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent

BACKEND_DIR = BASE_DIR / "backend"

ASSET_DIR = BACKEND_DIR / "assets_v2"

MODEL_DIR = ASSET_DIR / "models"

METADATA_DIR = ASSET_DIR / "metadata"

REPORT_DIR = ASSET_DIR / "reports"

# --------------------------------------------------
# Model files
# --------------------------------------------------

MODEL_FILES = {
    "Logistic Regression":
        MODEL_DIR / "logistic_regression.pkl",

    "Tuned Logistic Regression":
        MODEL_DIR / "tuned_logistic_regression.pkl",

    "Random Forest":
        MODEL_DIR / "random_forest.pkl",

    "LightGBM":
        MODEL_DIR / "lightgbm.pkl",

    "Tuned LightGBM":
        MODEL_DIR / "tuned_lightgbm.pkl"
}

# --------------------------------------------------
# Encoder files
# --------------------------------------------------

VECTORIZER_PATH = MODEL_DIR / "vectorizer.pkl"

LABEL_ENCODER_PATH = MODEL_DIR / "label_encoder.pkl"

# --------------------------------------------------
# Configuration files
# --------------------------------------------------

ENSEMBLE_CONFIG_PATH = (
    MODEL_DIR / "best_ensemble_config.json"
)

CALIBRATION_CONFIG_PATH = (
    MODEL_DIR / "calibration_config.json"
)

# --------------------------------------------------
# Metadata files
# --------------------------------------------------

EVIDENCE_METADATA_PATH = (
    METADATA_DIR / "release_evidences.json"
)

CONDITION_METADATA_PATH = (
    METADATA_DIR / "release_conditions.json"
)

MODEL_REPORT_PATH = (
    REPORT_DIR / "model_report.json"
)

# --------------------------------------------------
# Prediction configuration
# --------------------------------------------------

EXPECTED_FEATURES = 509

EXPECTED_DISEASES = 49

EXPECTED_EVIDENCE_GROUPS = 223

DEFAULT_TOP_K = 5

MIN_AGE = 0

MAX_AGE = 120

# Calibration remains disabled for general inputs.
# Full-evidence calibration is not verified for
# arbitrary incomplete user inputs.

ENABLE_CALIBRATION = False

PUBLIC_DEMO = (
    os.getenv("PUBLIC_DEMO", "false").lower()
    == "true"
)

# --------------------------------------------------
# Medical limitations
# --------------------------------------------------

MEDICAL_DISCLAIMER = (
    "MedPredict AI is an educational research prototype "
    "trained on simulated patient records. "
    "Its outputs are not medical diagnoses and must "
    "not replace professional medical advice."
)

EVIDENCE_WARNING = (
    "Incomplete or inaccurate evidence may significantly "
    "reduce model performance. Model scores do not "
    "represent clinically validated disease probabilities."
)

# --------------------------------------------------
# Asset verification
# --------------------------------------------------

def validate_assets():

    required_files = [
        *MODEL_FILES.values(),
        VECTORIZER_PATH,
        LABEL_ENCODER_PATH,
        ENSEMBLE_CONFIG_PATH,
        CALIBRATION_CONFIG_PATH,
        EVIDENCE_METADATA_PATH,
        CONDITION_METADATA_PATH,
        MODEL_REPORT_PATH
    ]

    missing_files = [
        str(path)
        for path in required_files
        if not path.is_file()
    ]

    if missing_files:

        raise FileNotFoundError(
            "Missing V2 assets:\n"
            + "\n".join(missing_files)
        )

    total_size = sum(
        path.stat().st_size
        for path in required_files
    )

    return {
        "status": "ready",
        "required_files": len(required_files),
        "models": len(MODEL_FILES),
        "total_size_mb": round(
            total_size / (1024 ** 2),
            2
        )
    }


if __name__ == "__main__":

    print("=" * 60)
    print("MEDPREDICT AI V2 - BACKEND CONFIGURATION")
    print("=" * 60)

    result = validate_assets()

    print("\nProject:", PROJECT_NAME)
    print("Version:", MODEL_VERSION)
    print("Dataset:", DATASET_NAME)
    print("Primary model:", PRIMARY_MODEL)

    print("\nAsset verification:")

    for key, value in result.items():

        print(f"{key}: {value}")

    print("\nExpected features:", EXPECTED_FEATURES)

    print("Expected diseases:", EXPECTED_DISEASES)

    print("Evidence groups:", EXPECTED_EVIDENCE_GROUPS)

    print("Calibration enabled:", ENABLE_CALIBRATION)

    print("\n" + "=" * 60)
    print("BACKEND CONFIGURATION COMPLETED")
    print("=" * 60)
