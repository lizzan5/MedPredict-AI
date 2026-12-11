
import json
import logging
import asyncio

from pathlib import Path
from functools import lru_cache

from fastapi import (
    APIRouter,
    HTTPException,
    Request
)

from pydantic import ValidationError

from starlette.concurrency import run_in_threadpool

from backend.config_v2 import (
    MODEL_REPORT_PATH,
    MODEL_VERSION,
    PRIMARY_MODEL,
    PUBLIC_DEMO,
    ENABLE_CUSTOM_SIMULATION,
    SIMULATION_REQUIRE_ACKNOWLEDGEMENT,
    SIMULATION_DISCLAIMER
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
    HealthResponseV2,
    SimulationRequestV2,
    SimulationConfigResponseV2
)

from backend.simulation_security import (
    simulation_rate_limiter,
    simulation_concurrency_limiter,
    ensure_simulation_enabled,
    read_simulation_body,
    get_simulation_security_config
)


# --------------------------------------------------
# 1. Router configuration
# --------------------------------------------------

router = APIRouter(
    prefix="/api/v2",
    tags=["MedPredict AI V2"]
)

logger = logging.getLogger(__name__)

BASE_DIR = Path(__file__).resolve().parent.parent

REPORT_CANDIDATES = [
    MODEL_REPORT_PATH
]


# --------------------------------------------------
# 2. Fixed fictional demonstration cases
# --------------------------------------------------

DEMO_CASES = {

    "insufficient": {
        "title": "Insufficient evidence demonstration",
        "age": 25,
        "sex": "M",
        "evidences": {
            "E_91": True
        },
        "top_k": 5
    },

    "three-evidence": {
        "title": "Three-evidence demonstration",
        "age": 25,
        "sex": "M",
        "evidences": {
            "E_91": True,
            "E_201": True,
            "E_97": True
        },
        "top_k": 5
    },

    "five-evidence": {
        "title": "Five-evidence uncertainty demonstration",
        "age": 25,
        "sex": "M",
        "evidences": {
            "E_91": True,
            "E_201": True,
            "E_97": True,
            "E_59": 4,
            "E_55": [
                "V_89",
                "V_108"
            ]
        },
        "top_k": 5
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
            "E_204": "V_10"
        },
        "top_k": 5
    }
}


# --------------------------------------------------
# 3. Load final benchmark report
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

            if not required_keys.issubset(report):

                raise ValueError(
                    "Invalid model report structure."
                )

            return report

    raise FileNotFoundError(
        "V2 model report not found."
    )


# --------------------------------------------------
# 4. Health endpoint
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
            loaded_models=information["loaded_models"],
            features=information["features"],
            diseases=information["diseases"],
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
# 5. Evidence catalog endpoint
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
# 6. Disease catalog endpoint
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
# 7. Performance endpoint
# --------------------------------------------------

@router.get("/performance")
def performance_v2():

    try:

        return load_model_report()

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
# 8. Uncertainty thresholds endpoint
# --------------------------------------------------

@router.get("/thresholds")
def thresholds_v2():

    return get_uncertainty_thresholds()


# --------------------------------------------------
# 9. Shared guarded prediction function
# --------------------------------------------------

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

    # Run guarded ensemble prediction.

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
# 10. Original guarded prediction endpoint
# --------------------------------------------------

@router.post(
    "/predict",
    response_model=PredictionResponseV2
)
def predict_v2(request: PredictionRequestV2):

    if PUBLIC_DEMO:

        raise HTTPException(
            status_code=403,
            detail=(
                "Custom predictions are disabled. "
                "Select a fictional demo case."
            )
        )

    return _run_prediction(request)


# --------------------------------------------------
# 11. Fixed demonstration catalog
# --------------------------------------------------

@router.get("/demo-cases")
def demo_cases_v2():

    return {
        "public_demo": PUBLIC_DEMO,

        "cases": [
            {
                "id": case_id,
                **case
            }
            for case_id, case in DEMO_CASES.items()
        ],

        "disclaimer": (
            "Fictional examples only. "
            "Not a medical diagnosis."
        )
    }


# --------------------------------------------------
# 12. Fixed demonstration prediction
# --------------------------------------------------

@router.post(
    "/demo-cases/{case_id}/predict",
    response_model=PredictionResponseV2
)
def predict_demo_case_v2(case_id: str):

    case = DEMO_CASES.get(case_id)

    if case is None:

        raise HTTPException(
            status_code=404,
            detail="Unknown demo case."
        )

    request = PredictionRequestV2.model_validate({
        key: value
        for key, value in case.items()
        if key != "title"
    })

    return _run_prediction(request)


# --------------------------------------------------
# 13. Custom simulation configuration endpoint
# --------------------------------------------------

@router.get(
    "/simulation/config",
    response_model=SimulationConfigResponseV2
)
def simulation_config_v2():

    security = get_simulation_security_config()

    return SimulationConfigResponseV2(

        enabled=(
            ENABLE_CUSTOM_SIMULATION
            and not PUBLIC_DEMO
        ),

        public_demo=PUBLIC_DEMO,

        acknowledgement_required=(
            SIMULATION_REQUIRE_ACKNOWLEDGEMENT
        ),

        rate_limit=security["rate_limit"],

        rate_window_seconds=(
            security["rate_window_seconds"]
        ),

        max_concurrent_requests=(
            security["max_concurrent_requests"]
        ),

        max_request_bytes=(
            security["max_request_bytes"]
        ),

        max_top_k=5,

        history_enabled=False,

        calibration_enabled=False,

        fictional_inputs_only=True,

        disclaimer=SIMULATION_DISCLAIMER
    )


# --------------------------------------------------
# 14. Protected simulation execution
# --------------------------------------------------

def _execute_simulation(
    request: SimulationRequestV2
):

    prediction_request = (
        request.to_prediction_request()
    )

    # Acquire the simulation slot inside the worker.
    # Release it only after inference completes.

    with simulation_concurrency_limiter.acquire():

        result = _run_prediction(
            prediction_request
        )

        result.disclaimer = SIMULATION_DISCLAIMER

        return result


# --------------------------------------------------
# 15. Custom simulation prediction endpoint
# --------------------------------------------------

@router.post(
    "/simulation/predict",
    response_model=PredictionResponseV2
)
async def predict_simulation_v2(
    request: Request
):

    # Keep arbitrary inputs disabled in public mode.

    if PUBLIC_DEMO:

        raise HTTPException(
            status_code=403,
            detail=(
                "Custom simulation is available only "
                "in the controlled research environment."
            )
        )

    # Check whether simulation is enabled.

    ensure_simulation_enabled()

    # Enforce request rate before reading the body.

    simulation_rate_limiter.check()

    # Read the request with a bounded body size
    # and a maximum body-reading time.

    try:

        body = await asyncio.wait_for(
            read_simulation_body(request),
            timeout=10
        )

    except TimeoutError:

        raise HTTPException(
            status_code=408,
            detail="Simulation request timed out."
        )

    # Validate JSON and simulation acknowledgement.
    # Do not echo raw user inputs in error responses.

    try:

        simulation_request = (
            SimulationRequestV2.model_validate_json(
                body
            )
        )

    except ValidationError:

        raise HTTPException(
            status_code=422,
            detail=(
                "Invalid simulation request. "
                "Check the input fields and "
                "fictional simulation acknowledgement."
            )
        )

    # Run synchronous ML inference outside
    # the asynchronous event loop.

    return await run_in_threadpool(
        _execute_simulation,
        simulation_request
    )


# --------------------------------------------------
# 16. Standalone router tests
# --------------------------------------------------

if __name__ == "__main__":

    if PUBLIC_DEMO:

        raise SystemExit(
            "Run standalone local tests "
            "with PUBLIC_DEMO=false."
        )

    print("=" * 60)
    print("MEDPREDICT AI V2 - API ROUTES")
    print("=" * 60)

    passed = 0
    failed = 0

    def check(name, condition):

        global passed, failed

        if condition:

            print(f"[PASS] {name}")
            passed += 1

        else:

            print(f"[FAIL] {name}")
            failed += 1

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
        (
            "POST",
            "/api/v2/demo-cases/{case_id}/predict"
        ),
        ("GET", "/api/v2/simulation/config"),
        ("POST", "/api/v2/simulation/predict")
    }

    check(
        "All ten endpoints registered",
        registered == expected
    )

    # ----------------------------------------------
    # Test 2: Health endpoint
    # ----------------------------------------------

    print("\n2. HEALTH ENDPOINT")

    health = health_v2()

    print(
        health.model_dump_json(indent=2)
    )

    check(
        "Prediction engine ready",
        health.status == "ready"
    )

    check(
        "Five ensemble models loaded",
        health.loaded_models == 5
    )

    check(
        "509 encoded features",
        health.features == 509
    )

    check(
        "49 disease categories",
        health.diseases == 49
    )

    # ----------------------------------------------
    # Test 3: Evidence catalog
    # ----------------------------------------------

    print("\n3. EVIDENCE CATALOG")

    evidence_catalog = evidences_v2()

    check(
        "223 evidence categories available",
        evidence_catalog.total == 223
    )

    # ----------------------------------------------
    # Test 4: Disease catalog
    # ----------------------------------------------

    print("\n4. DISEASE CATALOG")

    disease_catalog = diseases_v2()

    check(
        "49 supported disease categories",
        disease_catalog.total == 49
    )

    # ----------------------------------------------
    # Test 5: Performance report
    # ----------------------------------------------

    print("\n5. PERFORMANCE REPORT")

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

    check(
        "Performance report available",
        "performance" in report
    )

    check(
        "Model comparison available",
        len(report["model_comparison"]) > 0
    )

    check(
        "Robustness results available",
        len(report["robustness_results"]) > 0
    )

    # ----------------------------------------------
    # Test 6: Uncertainty thresholds
    # ----------------------------------------------

    print("\n6. UNCERTAINTY THRESHOLDS")

    thresholds = thresholds_v2()

    check(
        "Experimental threshold status preserved",
        thresholds["validated"] is False
    )

    # ----------------------------------------------
    # Test 7: Insufficient evidence
    # ----------------------------------------------

    print("\n7. INSUFFICIENT EVIDENCE")

    empty_request = PredictionRequestV2(
        age=25,
        sex="M",
        evidences={}
    )

    empty_result = predict_v2(
        empty_request
    )

    check(
        "Insufficient evidence detected",
        empty_result.status
        == "insufficient_evidence"
    )

    check(
        "Insufficient prediction withheld",
        empty_result.prediction is None
    )

    check(
        "Insufficient inference skipped",
        not empty_result.inference_performed
    )

    # ----------------------------------------------
    # Test 8: Actual guarded prediction
    # ----------------------------------------------

    print("\n8. GUARDED PREDICTION")

    prediction_request = PredictionRequestV2(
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

    result = predict_v2(
        prediction_request
    )

    check(
        "Actual inference performed",
        result.inference_performed
    )

    check(
        "Uncertain result detected",
        result.status == "uncertain"
    )

    check(
        "Uncertain classification withheld",
        result.prediction is None
    )

    check(
        "Uncertain rankings withheld",
        result.top_predictions == []
    )

    # ----------------------------------------------
    # Test 9: Invalid evidence
    # ----------------------------------------------

    print("\n9. INVALID EVIDENCE")

    invalid_request = PredictionRequestV2(
        age=25,
        sex="M",
        evidences={
            "E_9999": True
        }
    )

    try:

        predict_v2(invalid_request)

        check(
            "Invalid evidence rejected",
            False
        )

    except HTTPException as error:

        check(
            "Invalid evidence rejected",
            error.status_code == 400
        )

    # ----------------------------------------------
    # Test 10: Existing demo cases
    # ----------------------------------------------

    print("\n10. FIXED DEMONSTRATION CASES")

    catalog = demo_cases_v2()

    check(
        "Four demonstration cases retained",
        len(catalog["cases"]) == 4
    )

    insufficient_demo = predict_demo_case_v2(
        "insufficient"
    )

    check(
        "Insufficient demo case works",
        insufficient_demo.status
        == "insufficient_evidence"
    )

    three_demo = predict_demo_case_v2(
        "three-evidence"
    )

    check(
        "Three-evidence demo withholds classification",
        not three_demo.display_predictions
    )

    five_demo = predict_demo_case_v2(
        "five-evidence"
    )

    check(
        "Five-evidence demo works",
        five_demo.status == "uncertain"
    )

    successful_demo = predict_demo_case_v2(
        "successful-ensemble"
    )

    check(
        "Successful ensemble demo works",
        successful_demo.status == "thresholds_met"
    )

    check(
        "Successful demo returns five rankings",
        len(successful_demo.top_predictions) == 5
    )

    try:

        predict_demo_case_v2("unknown-case")

        check(
            "Unknown demo case rejected",
            False
        )

    except HTTPException as error:

        check(
            "Unknown demo case rejected",
            error.status_code == 404
        )

    # ----------------------------------------------
    # Test 11: Simulation configuration
    # ----------------------------------------------

    print("\n11. SIMULATION CONFIGURATION")

    configuration = simulation_config_v2()

    print(
        configuration.model_dump_json(indent=2)
    )

    check(
        "Simulation enabled state correct",
        configuration.enabled
        == ENABLE_CUSTOM_SIMULATION
    )

    check(
        "Simulation history disabled",
        configuration.history_enabled is False
    )

    check(
        "Simulation calibration disabled",
        configuration.calibration_enabled is False
    )

    check(
        "Simulation ranking limit correct",
        configuration.max_top_k == 5
    )

    check(
        "Simulation rate limit correct",
        configuration.rate_limit == 10
    )

    check(
        "Simulation request size correct",
        configuration.max_request_bytes == 32768
    )

    # ----------------------------------------------
    # Test 12: Simulation execution
    # ----------------------------------------------

    print("\n12. SIMULATION EXECUTION")

    if ENABLE_CUSTOM_SIMULATION:

        simulation_request = (
            SimulationRequestV2.model_validate({
                **prediction_request.model_dump(),
                "acknowledge_simulation": True
            })
        )

        simulation_result = _execute_simulation(
            simulation_request
        )

        check(
            "Simulation inference performed",
            simulation_result.inference_performed
        )

        check(
            "Simulation safeguards retained",
            simulation_result.status
            == result.status
        )

        check(
            "Simulation disclaimer included",
            simulation_result.disclaimer
            == SIMULATION_DISCLAIMER
        )

        check(
            "Simulation rankings safely withheld",
            not simulation_result.display_predictions
            and simulation_result.top_predictions == []
        )

    else:

        print(
            "Simulation execution skipped: "
            "feature disabled."
        )

    # ----------------------------------------------
    # Final summary
    # ----------------------------------------------

    total = passed + failed

    print("\n" + "=" * 60)
    print("FINAL API ROUTES SUMMARY")
    print("=" * 60)

    print(
        "Registered endpoints:",
        len(registered)
    )

    print(f"Total tests : {total}")
    print(f"Passed      : {passed}")
    print(f"Failed      : {failed}")

    print(
        f"Success rate: "
        f"{passed / total * 100:.2f}%"
    )

    print(
        "\nCustom simulation enabled:",
        configuration.enabled
    )

    print("Prediction abstention: ENABLED")

    print("Simulation history: DISABLED")

    print("Calibration: DISABLED")

    print("Existing demo cases: RETAINED")

    print("=" * 60)

    if failed == 0:

        print("ALL API ROUTE TESTS PASSED")

    else:

        print("API ROUTE TESTS FAILED")

        raise SystemExit(1)

    print("=" * 60)
