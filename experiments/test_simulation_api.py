
import json
import time

from urllib.request import Request, urlopen
from urllib.error import HTTPError, URLError


BASE_URL = "http://127.0.0.1:8000/api/v2"

passed = 0
failed = 0


# --------------------------------------------------
# 1. HTTP request helper
# --------------------------------------------------

def send_request(
    endpoint,
    method="GET",
    payload=None,
    raw_body=None,
    content_type="application/json"
):

    headers = {
        "Content-Type": content_type
    }

    if raw_body is not None:

        body = raw_body

    elif payload is not None:

        body = json.dumps(payload).encode("utf-8")

    else:

        body = None

    request = Request(
        url=BASE_URL + endpoint,
        data=body,
        headers=headers,
        method=method
    )

    try:

        with urlopen(
            request,
            timeout=60
        ) as response:

            return (
                response.status,
                json.loads(response.read()),
                dict(response.headers)
            )

    except HTTPError as error:

        raw = error.read()

        try:

            data = json.loads(raw)

        except Exception:

            data = {}

        return (
            error.code,
            data,
            dict(error.headers)
        )

    except URLError as error:

        print(
            "\nUnable to connect to backend:",
            error.reason
        )

        raise SystemExit(1)


# --------------------------------------------------
# 2. Test helper
# --------------------------------------------------

def check(name, condition):

    global passed, failed

    if condition:

        print(f"[PASS] {name}")
        passed += 1

    else:

        print(f"[FAIL] {name}")
        failed += 1


print("=" * 60)
print("MEDPREDICT AI - SIMULATION API TEST")
print("=" * 60)


# --------------------------------------------------
# 3. Backend health
# --------------------------------------------------

print("\n1. BACKEND HEALTH")

status, data, headers = send_request(
    "/health"
)

check(
    "Backend online",
    status == 200
)

check(
    "Prediction engine ready",
    data.get("status") == "ready"
)

check(
    "Five ensemble models loaded",
    data.get("loaded_models") == 5
)

check(
    "509 encoded features",
    data.get("features") == 509
)

check(
    "49 supported disease categories",
    data.get("diseases") == 49
)


# --------------------------------------------------
# 4. Simulation configuration
# --------------------------------------------------

print("\n2. SIMULATION CONFIGURATION")

status, config, headers = send_request(
    "/simulation/config"
)

check(
    "Configuration endpoint available",
    status == 200
)

check(
    "Simulation enabled",
    config.get("enabled") is True
)

check(
    "Local research mode",
    config.get("public_demo") is False
)

check(
    "Acknowledgement required",
    config.get("acknowledgement_required") is True
)

check(
    "History disabled",
    config.get("history_enabled") is False
)

check(
    "Calibration disabled",
    config.get("calibration_enabled") is False
)

if not config.get("enabled"):

    print(
        "\nSimulation is disabled. "
        "Check the backend environment variables."
    )

    raise SystemExit(1)


# --------------------------------------------------
# 5. Sample fictional inputs
# --------------------------------------------------

sample = {
    "age": 25,
    "sex": "M",
    "evidences": {
        "E_91": True,
        "E_201": True,
        "E_97": True
    },
    "top_k": 5,
    "acknowledge_simulation": True
}


# --------------------------------------------------
# 6. Insufficient evidence
# --------------------------------------------------

print("\n3. INSUFFICIENT EVIDENCE")

status, data, headers = send_request(
    "/simulation/predict",
    method="POST",
    payload={
        **sample,
        "evidences": {
            "E_91": True
        }
    }
)

check(
    "Insufficient request accepted",
    status == 200
)

check(
    "Insufficient evidence detected",
    data.get("status") == "insufficient_evidence"
)

check(
    "Inference skipped",
    data.get("inference_performed") is False
)

check(
    "Classification withheld",
    data.get("prediction") is None
    and data.get("top_predictions") == []
)


# --------------------------------------------------
# 7. Three-evidence simulation
# --------------------------------------------------

print("\n4. THREE-EVIDENCE SIMULATION")

status, data, headers = send_request(
    "/simulation/predict",
    method="POST",
    payload=sample
)

check(
    "Simulation request accepted",
    status == 200
)

check(
    "Model inference performed",
    data.get("inference_performed") is True
)

check(
    "Uncertainty detected",
    data.get("status") == "uncertain"
)

check(
    "Uncertain rankings withheld",
    data.get("display_predictions") is False
    and data.get("top_predictions") == []
)


# --------------------------------------------------
# 8. Successful fictional simulation
# --------------------------------------------------

print("\n5. SUCCESSFUL ENSEMBLE SIMULATION")

successful_sample = {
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
    "top_k": 5,
    "acknowledge_simulation": True
}

status, data, headers = send_request(
    "/simulation/predict",
    method="POST",
    payload=successful_sample
)

check(
    "Successful simulation accepted",
    status == 200
)

check(
    "Experimental thresholds met",
    data.get("status") == "thresholds_met"
)

check(
    "Classification displayed",
    data.get("display_predictions") is True
)

check(
    "Expected synthetic classification",
    data.get("prediction") == "Acute otitis media"
)

check(
    "Five ranked classifications returned",
    len(data.get("top_predictions", [])) == 5
)

check(
    "Uncalibrated score correctly identified",
    data.get("calibrated") is False
)

check(
    "Simulation disclaimer included",
    data.get("disclaimer") == config.get("disclaimer")
)

print("\nSimulation response:")

print(
    json.dumps(
        data,
        indent=2
    )
)


# --------------------------------------------------
# 9. Invalid simulation requests
# --------------------------------------------------

print("\n6. INVALID REQUEST PROTECTION")

invalid_cases = [

    (
        "False acknowledgement rejected",
        {"acknowledge_simulation": False},
        422
    ),

    (
        "Invalid age rejected",
        {"age": 150},
        422
    ),

    (
        "Unexpected patient name rejected",
        {"patient_name": "Example"},
        422
    ),

    (
        "Excessive ranking count rejected",
        {"top_k": 10},
        422
    ),

    (
        "Unknown evidence rejected",
        {"evidences": {"E_9999": True}},
        400
    )
]

for name, changes, expected_status in invalid_cases:

    status, data, headers = send_request(
        "/simulation/predict",
        method="POST",
        payload={
            **sample,
            **changes
        }
    )

    check(
        name,
        status == expected_status
    )


# --------------------------------------------------
# 10. Oversized request
# --------------------------------------------------

print("\n7. REQUEST SIZE PROTECTION")

oversized = b"x" * (
    config["max_request_bytes"] + 1
)

status, data, headers = send_request(
    "/simulation/predict",
    method="POST",
    raw_body=oversized
)

check(
    "Oversized request rejected",
    status == 413
)


# --------------------------------------------------
# 11. Unsupported content type
# --------------------------------------------------

print("\n8. CONTENT TYPE PROTECTION")

status, data, headers = send_request(
    "/simulation/predict",
    method="POST",
    raw_body=b"example",
    content_type="text/plain"
)

check(
    "Unsupported content type rejected",
    status == 415
)


# --------------------------------------------------
# 12. Rate limiting
# --------------------------------------------------

print("\n9. RATE LIMIT PROTECTION")

rate_limit_detected = False

for _ in range(config["rate_limit"] + 1):

    status, data, headers = send_request(
        "/simulation/predict",
        method="POST",
        payload={
            **sample,
            "evidences": {}
        }
    )

    if status == 429:

        rate_limit_detected = True

        normalized_headers = {
            key.lower(): value
            for key, value in headers.items()
        }

        check(
            "Retry-After header provided",
            "retry-after" in normalized_headers
        )

        break

check(
    "Excessive simulation requests blocked",
    rate_limit_detected
)


# --------------------------------------------------
# 13. Existing demo compatibility
# --------------------------------------------------

print("\n10. EXISTING DEMO COMPATIBILITY")

status, data, headers = send_request(
    "/demo-cases"
)

check(
    "Existing demo catalog available",
    status == 200
)

check(
    "All four demo cases retained",
    len(data.get("cases", [])) == 4
)

status, data, headers = send_request(
    "/demo-cases/insufficient/predict",
    method="POST"
)

check(
    "Existing demo prediction works",
    status == 200
    and data.get("status") == "insufficient_evidence"
)


# --------------------------------------------------
# 14. Final summary
# --------------------------------------------------

total = passed + failed

print("\n" + "=" * 60)
print("SIMULATION HTTP API TEST SUMMARY")
print("=" * 60)

print(f"Total tests : {total}")
print(f"Passed      : {passed}")
print(f"Failed      : {failed}")

print(
    f"Success rate: "
    f"{passed / total * 100:.2f}%"
)

print("=" * 60)

if failed == 0:

    print("ALL SIMULATION HTTP TESTS PASSED")

else:

    print("SIMULATION HTTP TESTS FAILED")

    raise SystemExit(1)

print("=" * 60)
