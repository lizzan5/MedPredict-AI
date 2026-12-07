
import json
import time
import requests

from backend.schemas_v2 import (
    PredictionResponseV2,
    EvidenceCatalogResponseV2,
    DiseaseCatalogResponseV2,
    HealthResponseV2
)


# --------------------------------------------------
# 1. Test configuration
# --------------------------------------------------

BASE_URL = "http://127.0.0.1:8000"

TIMEOUT = 60

session = requests.Session()

test_results = []


SAMPLE_REQUEST = {
    "age": 25,
    "sex": "M",
    "evidences": {
        "E_91": True,
        "E_201": True,
        "E_97": True,
        "E_59": 4,
        "E_55": ["V_89", "V_108"]
    },
    "top_k": 5
}


# --------------------------------------------------
# 2. HTTP request helper
# --------------------------------------------------

def send_request(
    method,
    endpoint,
    expected_status=200,
    payload=None
):

    start = time.perf_counter()

    response = session.request(
        method=method,
        url=f"{BASE_URL}{endpoint}",
        json=payload,
        timeout=TIMEOUT
    )

    elapsed = (
        time.perf_counter() - start
    ) * 1000

    assert response.status_code == expected_status, (
        f"Expected HTTP {expected_status}, "
        f"received HTTP {response.status_code}. "
        f"Response: {response.text[:500]}"
    )

    print("HTTP status:", response.status_code)

    print(f"Response time: {elapsed:.3f} ms")

    return response.json()


# --------------------------------------------------
# 3. Test execution helper
# --------------------------------------------------

def run_test(name, function):

    print("\n" + "-" * 60)
    print(name)
    print("-" * 60)

    start = time.perf_counter()

    try:

        function()

        status = "PASSED"

        error_message = None

    except Exception as error:

        status = "FAILED"

        error_message = str(error)

        print("Error:", error_message)

    elapsed = (
        time.perf_counter() - start
    ) * 1000

    test_results.append({
        "test": name,
        "status": status,
        "duration_ms": round(elapsed, 3),
        "error": error_message
    })

    print("Result:", status)


# --------------------------------------------------
# 4. Root endpoint
# --------------------------------------------------

def test_root():

    data = send_request("GET", "/")

    assert data["status"] == "online"

    assert data["version"] == "2.0.0"

    assert "v1" in data["supported_versions"]

    assert "v2" in data["supported_versions"]


# --------------------------------------------------
# 5. OpenAPI documentation
# --------------------------------------------------

def test_openapi():

    data = send_request(
        "GET",
        "/openapi.json"
    )

    expected_paths = [
        "/api/v2/health",
        "/api/v2/evidences",
        "/api/v2/diseases",
        "/api/v2/performance",
        "/api/v2/thresholds",
        "/api/v2/predict"
    ]

    for path in expected_paths:

        assert path in data["paths"], (
            f"Missing route: {path}"
        )

    print("V2 routes documented: 6")


# --------------------------------------------------
# 6. V2 health
# --------------------------------------------------

def test_health():

    data = send_request(
        "GET",
        "/api/v2/health"
    )

    health = HealthResponseV2.model_validate(
        data
    )

    assert health.status == "ready"

    assert health.loaded_models == 5

    assert health.features == 509

    assert health.diseases == 49

    assert health.calibration_enabled is False

    print("Loaded models:", health.loaded_models)


# --------------------------------------------------
# 7. Evidence catalog
# --------------------------------------------------

def test_evidences():

    data = send_request(
        "GET",
        "/api/v2/evidences"
    )

    catalog = (
        EvidenceCatalogResponseV2.model_validate(
            data
        )
    )

    assert catalog.total == 223

    ids = [
        evidence.id
        for evidence in catalog.evidences
    ]

    assert len(set(ids)) == 223

    counts = {
        "B": 0,
        "C": 0,
        "M": 0
    }

    for evidence in catalog.evidences:

        counts[evidence.type] += 1

    assert counts == {
        "B": 208,
        "C": 10,
        "M": 5
    }

    print("Evidence categories:", catalog.total)

    print("Evidence types:", counts)


# --------------------------------------------------
# 8. Disease catalog
# --------------------------------------------------

def test_diseases():

    data = send_request(
        "GET",
        "/api/v2/diseases"
    )

    catalog = (
        DiseaseCatalogResponseV2.model_validate(
            data
        )
    )

    assert catalog.total == 49

    assert len(set(catalog.diseases)) == 49

    print("Disease categories:", catalog.total)


# --------------------------------------------------
# 9. Performance report
# --------------------------------------------------

def test_performance():

    data = send_request(
        "GET",
        "/api/v2/performance"
    )

    assert data["dataset"]["name"] == "DDXPlus"

    assert (
        data["dataset"]["clean_test_records"]
        == 133437
    )

    assert len(data["model_comparison"]) == 10

    assert len(data["robustness_results"]) == 20

    performance = data["performance"]

    assert performance["incorrect_predictions"] == 352

    assert performance["correct_predictions"] == 133085

    print(
        "Clean test accuracy:",
        f'{performance["clean_test_accuracy"]:.4%}'
    )

    print("Evaluated models:", 10)


# --------------------------------------------------
# 10. Uncertainty thresholds
# --------------------------------------------------

def test_thresholds():

    data = send_request(
        "GET",
        "/api/v2/thresholds"
    )

    assert data["validated"] is False

    assert data["minimum_active_evidence"] == 5

    assert data["preferred_active_evidence"] == 10

    assert data["minimum_top_score"] == 60.0

    assert data["minimum_score_margin"] == 20.0

    assert data["minimum_model_agreement"] == 80.0

    assert data["maximum_normalized_entropy"] == 0.5


# --------------------------------------------------
# 11. Valid prediction request
# --------------------------------------------------

def test_prediction():

    data = send_request(
        "POST",
        "/api/v2/predict",
        payload=SAMPLE_REQUEST
    )

    result = (
        PredictionResponseV2.model_validate(
            data
        )
    )

    assert result.status == "uncertain"

    assert result.inference_performed is True

    assert result.display_predictions is False

    assert result.prediction is None

    assert result.top_predictions == []

    assert (
        result.uncertainty_assessment.passed_checks
        == 2
    )

    print("Prediction status:", result.status)

    print(
        "Inference time:",
        result.inference_time_ms,
        "ms"
    )


# --------------------------------------------------
# 12. Empty evidence
# --------------------------------------------------

def test_empty_evidence():

    data = send_request(
        "POST",
        "/api/v2/predict",
        payload={
            "age": 25,
            "sex": "M",
            "evidences": {}
        }
    )

    result = (
        PredictionResponseV2.model_validate(
            data
        )
    )

    assert result.status == "insufficient_evidence"

    assert result.inference_performed is False

    assert result.prediction is None

    assert result.top_predictions == []


# --------------------------------------------------
# 13. Negative evidence only
# --------------------------------------------------

def test_negative_evidence():

    data = send_request(
        "POST",
        "/api/v2/predict",
        payload={
            "age": 25,
            "sex": "M",
            "evidences": {
                "E_91": False,
                "E_201": False
            }
        }
    )

    result = (
        PredictionResponseV2.model_validate(
            data
        )
    )

    assert result.status == "insufficient_evidence"

    assert result.inference_performed is False

    assert (
        result.evidence_assessment
        .negative_binary_answers == 2
    )


# --------------------------------------------------
# 14. Invalid evidence tests
# --------------------------------------------------

def test_unknown_evidence():

    send_request(
        "POST",
        "/api/v2/predict",
        expected_status=400,
        payload={
            "age": 25,
            "sex": "M",
            "evidences": {
                "E_9999": True
            }
        }
    )


def test_invalid_binary():

    send_request(
        "POST",
        "/api/v2/predict",
        expected_status=400,
        payload={
            "age": 25,
            "sex": "M",
            "evidences": {
                "E_91": 1
            }
        }
    )


def test_invalid_category():

    send_request(
        "POST",
        "/api/v2/predict",
        expected_status=400,
        payload={
            "age": 25,
            "sex": "M",
            "evidences": {
                "E_59": 99
            }
        }
    )


def test_invalid_multiple_choice():

    send_request(
        "POST",
        "/api/v2/predict",
        expected_status=400,
        payload={
            "age": 25,
            "sex": "M",
            "evidences": {
                "E_55": ["INVALID"]
            }
        }
    )


# --------------------------------------------------
# 15. Invalid request schemas
# --------------------------------------------------

def test_invalid_age():

    send_request(
        "POST",
        "/api/v2/predict",
        expected_status=422,
        payload={
            **SAMPLE_REQUEST,
            "age": -5
        }
    )


def test_invalid_sex():

    send_request(
        "POST",
        "/api/v2/predict",
        expected_status=422,
        payload={
            **SAMPLE_REQUEST,
            "sex": "INVALID"
        }
    )


def test_invalid_top_k():

    send_request(
        "POST",
        "/api/v2/predict",
        expected_status=422,
        payload={
            **SAMPLE_REQUEST,
            "top_k": 100
        }
    )


def test_missing_field():

    send_request(
        "POST",
        "/api/v2/predict",
        expected_status=422,
        payload={
            "sex": "M",
            "evidences": {}
        }
    )


def test_unexpected_field():

    send_request(
        "POST",
        "/api/v2/predict",
        expected_status=422,
        payload={
            **SAMPLE_REQUEST,
            "save_history": True
        }
    )


# --------------------------------------------------
# 16. Prediction repeatability
# --------------------------------------------------

def test_repeatability():

    first = send_request(
        "POST",
        "/api/v2/predict",
        payload=SAMPLE_REQUEST
    )

    second = send_request(
        "POST",
        "/api/v2/predict",
        payload=SAMPLE_REQUEST
    )

    assert first["status"] == second["status"]

    assert (
        first["top_predictions"]
        == second["top_predictions"]
    )

    assert (
        first["uncertainty_assessment"]
        == second["uncertainty_assessment"]
    )

    print("Repeated guarded responses are consistent.")


# --------------------------------------------------
# 17. Existing V1 compatibility
# --------------------------------------------------

def test_v1_stats():

    data = send_request(
        "GET",
        "/api/stats"
    )

    assert data["diseases"] == 41

    assert data["symptoms"] == 132

    assert data["records"] == 304

    print("V1 diseases:", data["diseases"])


def test_v1_symptoms():

    data = send_request(
        "GET",
        "/api/symptoms"
    )

    assert len(data["symptoms"]) == 132


def test_v1_performance():

    data = send_request(
        "GET",
        "/api/performance"
    )

    assert isinstance(data, list)

    assert len(data) > 0


def test_v1_prediction():

    data = send_request(
        "POST",
        "/api/predict",
        payload={
            "symptoms": [
                "itching",
                "skin_rash",
                "nodal_skin_eruptions"
            ],
            "save_history": False
        }
    )

    assert "prediction" in data

    assert len(data["top_predictions"]) > 0

    assert data["saved"] is False

    print("V1 prediction endpoint remains functional.")


def test_v1_history():

    send_request(
        "GET",
        "/api/history",
        expected_status=403
    )


# --------------------------------------------------
# 18. CORS configuration
# --------------------------------------------------

def test_cors():

    response = session.options(
        f"{BASE_URL}/api/v2/predict",
        headers={
            "Origin": "http://localhost:5173",
            "Access-Control-Request-Method": "POST",
            "Access-Control-Request-Headers":
                "content-type"
        },
        timeout=TIMEOUT
    )

    assert response.status_code == 200

    assert (
        response.headers.get(
            "access-control-allow-origin"
        )
        == "http://localhost:5173"
    )

    print("React frontend origin allowed.")


# --------------------------------------------------
# 19. Unknown route
# --------------------------------------------------

def test_unknown_route():

    send_request(
        "GET",
        "/api/v2/nonexistent",
        expected_status=404
    )


# --------------------------------------------------
# 20. Run all tests
# --------------------------------------------------

def main():

    print("=" * 60)
    print("MEDPREDICT AI V2 - AUTOMATED HTTP TESTS")
    print("=" * 60)

    print("Server:", BASE_URL)

    try:

        response = session.get(
            BASE_URL,
            timeout=10
        )

        response.raise_for_status()

    except requests.RequestException as error:

        print("\nBackend server is unavailable.")

        print(error)

        print(
            "\nStart the FastAPI server before "
            "running these tests."
        )

        raise SystemExit(1)

    tests = [

        ("01. Root endpoint", test_root),

        ("02. OpenAPI documentation", test_openapi),

        ("03. V2 health", test_health),

        ("04. Evidence catalog", test_evidences),

        ("05. Disease catalog", test_diseases),

        ("06. Performance report", test_performance),

        ("07. Uncertainty thresholds", test_thresholds),

        ("08. Guarded prediction", test_prediction),

        ("09. Empty evidence", test_empty_evidence),

        ("10. Negative evidence", test_negative_evidence),

        ("11. Unknown evidence", test_unknown_evidence),

        ("12. Invalid binary", test_invalid_binary),

        ("13. Invalid category", test_invalid_category),

        ("14. Invalid multiple choice",
         test_invalid_multiple_choice),

        ("15. Invalid age", test_invalid_age),

        ("16. Invalid sex", test_invalid_sex),

        ("17. Invalid top_k", test_invalid_top_k),

        ("18. Missing request field", test_missing_field),

        ("19. Unexpected request field",
         test_unexpected_field),

        ("20. Response repeatability", test_repeatability),

        ("21. V1 statistics", test_v1_stats),

        ("22. V1 symptoms", test_v1_symptoms),

        ("23. V1 performance", test_v1_performance),

        ("24. V1 prediction", test_v1_prediction),

        ("25. V1 history protection", test_v1_history),

        ("26. React CORS configuration", test_cors),

        ("27. Unknown route", test_unknown_route)
    ]

    start = time.perf_counter()

    for name, function in tests:

        run_test(name, function)

    total_time = time.perf_counter() - start

    passed = sum(
        result["status"] == "PASSED"
        for result in test_results
    )

    failed = len(test_results) - passed

    print("\n" + "=" * 60)
    print("FINAL HTTP TEST SUMMARY")
    print("=" * 60)

    for result in test_results:

        print(
            f'{result["test"]:40}'
            f'{result["status"]}'
        )

    print("\nTotal tests:", len(test_results))

    print("Passed:", passed)

    print("Failed:", failed)

    print(
        f"Success rate: "
        f"{passed / len(test_results):.2%}"
    )

    print(
        f"Total testing time: "
        f"{total_time:.3f} seconds"
    )

    if failed:

        print("\nFAILED TEST DETAILS")

        for result in test_results:

            if result["status"] == "FAILED":

                print(
                    result["test"],
                    result["error"]
                )

    print("\n" + "=" * 60)

    if failed == 0:

        print("ALL HTTP TESTS PASSED")

    else:

        print("SOME HTTP TESTS FAILED")

    print("=" * 60)

    session.close()

    if failed:

        raise SystemExit(1)


if __name__ == "__main__":

    main()
