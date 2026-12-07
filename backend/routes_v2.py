import json
import logging
import os

from pathlib import Path
from functools import lru_cache

from fastapi import APIRouter, HTTPException

from backend.config_v2 import (
    MODEL_REPORT_PATH,
    MODEL_VERSION,
    PRIMARY_MODEL
)

from backend.evidence_v2 import (
    get_available_evidences,
    encode_evidence
)

from backend.predict_v2 import (
    initialize_prediction_engine,
    get_supported_diseases
)

from backend.uncertainty_v2 import (
    guarded_predict_v2,
    get_uncertainty_thresholds
)

from backend.schemas_v2 import (
    PredictionRequestV2,
    PredictionResponseV2,
    EvidenceCatalogResponseV2,
    DiseaseCatalogResponseV2,
    HealthResponseV2
)


# --------------------------------------------------
# 1. Router configuration
# --------------------------------------------------

router = APIRouter(

    prefix="/api/v2",

    tags=["MedPredict AI V2"]
)

logger = logging.getLogger(__name__)

PUBLIC_DEMO = os.getenv("PUBLIC_DEMO", "false").strip().lower() == "true"

# Fixed fictional inputs; never accept patient details on the demo route.
DEMO_CASES = {
    "insufficient": {
        "title": "Insufficient evidence demonstration",
        "age": 25, "sex": "M",
        "evidences": {"E_91": True}, "top_k": 5,
    },
    "three-evidence": {
        "title": "Three-evidence demonstration",
        "age": 25, "sex": "M",
        "evidences": {"E_91": True, "E_201": True, "E_97": True},
        "top_k": 5,
    },
    "five-evidence": {
        "title": "Five-evidence uncertainty demonstration",
        "age": 25, "sex": "M",
        "evidences": {
            "E_91": True, "E_201": True, "E_97": True,
            "E_59": 4, "E_55": ["V_89", "V_108"],
        }, "top_k": 5,
    },
    "successful-ensemble": {
        "title": "Successful ensemble classification",
        "age": 75,
        "sex": "F",
        "evidences": {
            "E_1": True,
            "E_53": True,
            "E_54": ["V_161"],
            "E_55": ["V_129", "V_130"],
            "E_56": 4,
            "E_57": ["V_123"],
            "E_58": 10,
            "E_59": 2,
            "E_114": True,
            "E_201": True,
            "E_204": "V_10",
        },
        "top_k": 5,
    },
}

@router.get("/demo-cases")
def demo_cases_v2():
    return {
        "public_demo": PUBLIC_DEMO,
        "cases": [
            {"id": case_id, **case}
            for case_id, case in DEMO_CASES.items()
        ],
        "disclaimer": "Fictional examples only. Not a medical diagnosis.",
    }

@router.post("/demo-cases/{case_id}/predict", response_model=PredictionResponseV2)
def predict_demo_case_v2(case_id: str):
    case = DEMO_CASES.get(case_id)
    if case is None:
        raise HTTPException(status_code=404, detail="Unknown demo case.")
    request = PredictionRequestV2.model_validate({
        key: value for key, value in case.items() if key != "title"
    })
    return _run_prediction(request)


BASE_DIR = Path(__file__).resolve().parent.parent

REPORT_CANDIDATES = [
    MODEL_REPORT_PATH,
]


# --------------------------------------------------
# 2. Load final benchmark report
# --------------------------------------------------

@lru_cache(maxsize=1)
def load_model_report():

    for path in REPORT_CANDIDATES:

        if path.is_file():

            with open(
                path,
                "r",
                encoding="utf-8"
            ) as file:

                report = json.load(file)

            required_keys = {

                "dataset",

                "primary_model",

                "performance",

                "model_comparison",

                "robustness_results",

                "limitations"
            }

            if not required_keys.issubset(
                report
            ):

                raise ValueError(
                    "Invalid model report structure."
                )

            return report

    raise FileNotFoundError(
        "V2 model report not found."
    )


# --------------------------------------------------
# 3. Health endpoint
# --------------------------------------------------

@router.get(

    "/health",

    response_model=HealthResponseV2
)
def health_v2():

    try:

        information = (
            initialize_prediction_engine()
        )

        return HealthResponseV2(

            status="ready",

            model_version=MODEL_VERSION,

            primary_model=PRIMARY_MODEL,

            loaded_models=information[
                "loaded_models"
            ],

            features=information[
                "features"
            ],

            diseases=information[
                "diseases"
            ],

            calibration_enabled=False,

            thresholds_validated=False
        )

    except Exception as error:

        logger.error(
            "V2 model initialization failed: %s",
            type(error).__name__
        )

        raise HTTPException(

            status_code=503,

            detail=(
                "V2 prediction engine "
                "is unavailable."
            )
        )


# --------------------------------------------------
# 4. Evidence catalog endpoint
# --------------------------------------------------

@router.get(

    "/evidences",

    response_model=EvidenceCatalogResponseV2
)
def evidences_v2():

    try:

        evidences = get_available_evidences()

        return EvidenceCatalogResponseV2(

            total=len(evidences),

            evidences=evidences
        )

    except Exception as error:

        logger.error(
            "Evidence catalog failed: %s",
            type(error).__name__
        )

        raise HTTPException(

            status_code=503,

            detail="Evidence catalog unavailable."
        )


# --------------------------------------------------
# 5. Disease catalog endpoint
# --------------------------------------------------

@router.get(

    "/diseases",

    response_model=DiseaseCatalogResponseV2
)
def diseases_v2():

    try:

        diseases = get_supported_diseases()

        return DiseaseCatalogResponseV2(

            total=len(diseases),

            diseases=diseases
        )

    except Exception as error:

        logger.error(
            "Disease catalog failed: %s",
            type(error).__name__
        )

        raise HTTPException(

            status_code=503,

            detail="Disease catalog unavailable."
        )


# --------------------------------------------------
# 6. Performance endpoint
# --------------------------------------------------

@router.get("/performance")
def performance_v2():

    try:

        report = load_model_report()

        return report

    except FileNotFoundError:

        raise HTTPException(

            status_code=404,

            detail="V2 model report not found."
        )

    except Exception as error:

        logger.error(
            "Performance report failed: %s",
            type(error).__name__
        )

        raise HTTPException(

            status_code=500,

            detail="Unable to load model report."
        )


# --------------------------------------------------
# 7. Uncertainty thresholds endpoint
# --------------------------------------------------

@router.get("/thresholds")
def thresholds_v2():

    return get_uncertainty_thresholds()


# --------------------------------------------------
# 8. Guarded prediction endpoint
# --------------------------------------------------

@router.post(

    "/predict",

    response_model=PredictionResponseV2
)
def predict_v2(request: PredictionRequestV2):
    if PUBLIC_DEMO:
        raise HTTPException(
            status_code=403,
            detail="Custom predictions are disabled. Select a fictional demo case."
        )
    return _run_prediction(request)


def _run_prediction(request: PredictionRequestV2):

    # Validate evidence-specific input.

    try:

        encode_evidence(

            age=request.age,

            sex=request.sex,

            evidences=request.evidences
        )

    except ValueError:

        raise HTTPException(

            status_code=400,

            detail=(
                "Invalid evidence identifier "
                "or evidence value."
            )
        )

    except Exception as error:

        logger.error(
            "Evidence encoder failed: %s",
            type(error).__name__
        )

        raise HTTPException(

            status_code=503,

            detail="Evidence encoder unavailable."
        )

    # Run guarded prediction.

    try:

        result = guarded_predict_v2(

            age=request.age,

            sex=request.sex,

            evidences=request.evidences,

            top_k=request.top_k
        )

        return PredictionResponseV2.model_validate(
            result
        )

    except FileNotFoundError:

        raise HTTPException(

            status_code=503,

            detail="Prediction assets unavailable."
        )

    except Exception as error:

        logger.error(
            "V2 prediction failed: %s",
            type(error).__name__
        )

        raise HTTPException(

            status_code=500,

            detail="Unable to process prediction."
        )


# --------------------------------------------------
# 9. Standalone router tests
# --------------------------------------------------

if __name__ == "__main__":

    if PUBLIC_DEMO:
        raise SystemExit("Run standalone local tests with PUBLIC_DEMO=false.")

    print("=" * 60)
    print("MEDPREDICT AI V2 - API ROUTES")
    print("=" * 60)

    # ----------------------------------------------
    # Test 1: Route registration
    # ----------------------------------------------

    print("\n1. REGISTERED ROUTES")

    registered = set()

    for route in router.routes:

        for method in sorted(route.methods):

            print(
                f"{method:6} {route.path}"
            )

            registered.add(
                (method, route.path)
            )

    expected = {

        ("GET", "/api/v2/health"),

        ("GET", "/api/v2/evidences"),

        ("GET", "/api/v2/diseases"),

        ("GET", "/api/v2/performance"),

        ("GET", "/api/v2/thresholds"),

        ("POST", "/api/v2/predict"),
        ("GET", "/api/v2/demo-cases"),
        ("POST", "/api/v2/demo-cases/{case_id}/predict")
    }

    assert registered == expected

    print("\nRoute registration: PASSED")

    # ----------------------------------------------
    # Test 2: Health endpoint
    # ----------------------------------------------

    print("\n2. HEALTH ENDPOINT TEST")

    health = health_v2()

    print(
        health.model_dump_json(indent=2)
    )

    assert health.status == "ready"

    assert health.loaded_models == 5

    assert health.features == 509

    assert health.diseases == 49

    print("Health endpoint: PASSED")

    # ----------------------------------------------
    # Test 3: Evidence endpoint
    # ----------------------------------------------

    print("\n3. EVIDENCE ENDPOINT TEST")

    evidence_catalog = evidences_v2()

    assert evidence_catalog.total == 223

    print(
        "Evidence categories:",
        evidence_catalog.total
    )

    print("Evidence endpoint: PASSED")

    # ----------------------------------------------
    # Test 4: Disease endpoint
    # ----------------------------------------------

    print("\n4. DISEASE ENDPOINT TEST")

    disease_catalog = diseases_v2()

    assert disease_catalog.total == 49

    print(
        "Disease categories:",
        disease_catalog.total
    )

    print("Disease endpoint: PASSED")

    # ----------------------------------------------
    # Test 5: Performance endpoint
    # ----------------------------------------------

    print("\n5. PERFORMANCE ENDPOINT TEST")

    report = performance_v2()

    print(

        "Project:",

        report.get("project_name")
    )

    print(

        "Dataset:",

        report["dataset"]["name"]
    )

    print(

        "Clean test accuracy:",

        f'{report["performance"]["clean_test_accuracy"]:.4%}'
    )

    print(

        "Evaluated models:",

        len(report["model_comparison"])
    )

    assert len(
        report["model_comparison"]
    ) == 10

    assert len(
        report["robustness_results"]
    ) == 20

    print("Performance endpoint: PASSED")

    # ----------------------------------------------
    # Test 6: Threshold endpoint
    # ----------------------------------------------

    print("\n6. THRESHOLD ENDPOINT TEST")

    thresholds = thresholds_v2()

    print(
        json.dumps(
            thresholds,
            indent=2
        )
    )

    assert thresholds["validated"] is False

    print("Threshold endpoint: PASSED")

    # ----------------------------------------------
    # Test 7: Empty prediction request
    # ----------------------------------------------

    print("\n7. INSUFFICIENT EVIDENCE TEST")

    empty_request = PredictionRequestV2(

        age=25,

        sex="M",

        evidences={}
    )

    empty_result = predict_v2(
        empty_request
    )

    assert empty_result.status == (
        "insufficient_evidence"
    )

    assert empty_result.prediction is None

    assert not empty_result.inference_performed

    print(
        "Status:",
        empty_result.status
    )

    print(
        "Insufficient evidence test: PASSED"
    )

    # ----------------------------------------------
    # Test 8: Actual model request
    # ----------------------------------------------

    print("\n8. ACTUAL PREDICTION TEST")

    request = PredictionRequestV2(

        age=25,

        sex="M",

        evidences={

            "E_91": True,

            "E_201": True,

            "E_97": True,

            "E_59": 4,

            "E_55": [
                "V_89",
                "V_108"
            ]
        },

        top_k=5
    )

    result = predict_v2(request)

    print(
        result.model_dump_json(indent=2)
    )

    assert result.status == "uncertain"

    assert result.prediction is None

    assert result.top_predictions == []

    assert result.inference_performed

    print("\nActual prediction test: PASSED")

    # ----------------------------------------------
    # Test 9: Invalid evidence
    # ----------------------------------------------

    print("\n9. INVALID EVIDENCE TEST")

    invalid_request = PredictionRequestV2(

        age=25,

        sex="M",

        evidences={

            "E_9999": True
        }
    )

    try:

        predict_v2(invalid_request)

    except HTTPException as error:

        assert error.status_code == 400

        print(
            "HTTP status:",
            error.status_code
        )

        print(
            "Invalid evidence test: PASSED"
        )

    else:

        raise AssertionError(
            "Invalid evidence was accepted."
        )

    # ----------------------------------------------
    # Final summary
    # ----------------------------------------------

    print("\n" + "=" * 60)
    print("FINAL API ROUTES SUMMARY")
    print("=" * 60)

    print("Registered endpoints: 8")

    print("Route registration: PASSED")

    print("Health endpoint: PASSED")

    print("Evidence endpoint: PASSED")

    print("Disease endpoint: PASSED")

    print("Performance endpoint: PASSED")

    print("Threshold endpoint: PASSED")

    print("Insufficient evidence test: PASSED")

    print("Actual prediction test: PASSED")

    print("Invalid evidence test: PASSED")

    print("\nTotal tests: 9/9 passed")

    print("Prediction abstention: ENABLED")

    print("Prediction history: DISABLED")

    print("V1 API: managed separately in main.py")

    print("FastAPI integration: configured in main.py")

    print("\n" + "=" * 60)
    print("API ROUTES COMPLETED")
    print("=" * 60)
