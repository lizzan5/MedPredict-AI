
import json
from urllib.request import Request, urlopen
from urllib.error import HTTPError

BASE_URL = "http://127.0.0.1:8000"

passed = 0
failed = 0


def request(path, payload=None):

    data = (
        json.dumps(payload).encode("utf-8")
        if payload is not None
        else None
    )

    req = Request(
        BASE_URL + path,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST" if payload is not None else "GET",
    )

    try:
        with urlopen(req, timeout=60) as response:
            return response.status, json.loads(response.read())

    except HTTPError as error:
        return error.code, json.loads(error.read())


def check(name, condition):

    global passed, failed

    if condition:
        passed += 1
        print(f"[PASS] {name}")

    else:
        failed += 1
        print(f"[FAIL] {name}")


print("=" * 60)
print("MEDPREDICT AI V2 - FINAL SYSTEM TEST")
print("=" * 60)


# 1. Backend health

status, health = request("/api/v2/health")

check(
    "Backend health",
    status == 200 and health.get("status") == "ready"
)

check(
    "Five models loaded",
    health.get("loaded_models") == 5
)

check(
    "509 encoded features",
    health.get("features") == 509
)

check(
    "49 disease categories",
    health.get("diseases") == 49
)


# 2. Evidence catalog

status, evidence = request("/api/v2/evidences")

check(
    "Evidence catalog",
    status == 200 and evidence.get("total") == 223
)


# 3. Disease catalog

status, diseases = request("/api/v2/diseases")

check(
    "Disease catalog",
    status == 200 and diseases.get("total") == 49
)


# 4. Performance report

status, report = request("/api/v2/performance")

check(
    "Performance report available",
    status == 200 and "performance" in report
)

check(
    "Clean test dataset",
    report.get("dataset", {}).get(
        "clean_test_records"
    ) == 133437
)


# 5. Uncertainty thresholds

status, thresholds = request("/api/v2/thresholds")

check(
    "Minimum evidence threshold",
    thresholds.get("minimum_active_evidence") == 3
)

check(
    "Preferred evidence threshold",
    thresholds.get("preferred_active_evidence") == 5
)


# 6. Insufficient evidence

payload = {
    "age": 25,
    "sex": "M",
    "evidences": {
        "E_91": True,
        "E_201": True
    },
    "top_k": 5
}

status, result = request("/api/v2/predict", payload)

check(
    "Insufficient evidence detected",
    status == 200 and
    result.get("status") == "insufficient_evidence"
)

check(
    "Insufficient result hides predictions",
    result.get("prediction") is None and
    result.get("top_predictions") == [] and
    result.get("display_predictions") is False
)

check(
    "Insufficient evidence skips inference",
    result.get("inference_performed") is False
)


# 7. Prediction with three evidence groups

payload["evidences"]["E_97"] = True

status, result = request("/api/v2/predict", payload)

check(
    "Three-evidence prediction request",
    status == 200
)

check(
    "Model inference performed",
    result.get("inference_performed") is True
)

check(
    "Calibration remains disabled",
    result.get("calibrated") is False
)

if result.get("status") == "thresholds_met":

    check(
        "Accepted prediction contains rankings",
        result.get("display_predictions") is True and
        bool(result.get("prediction")) and
        bool(result.get("top_predictions"))
    )

elif result.get("status") == "uncertain":

    check(
        "Uncertain prediction correctly withheld",
        result.get("display_predictions") is False and
        result.get("prediction") is None and
        result.get("top_predictions") == []
    )

else:

    check("Valid prediction status", False)


# 8. Invalid requests

invalid_cases = [
    ("Negative age", {"age": -1}),
    ("Age above maximum", {"age": 150}),
    ("Invalid sex", {"sex": "invalid"}),
    ("Invalid top_k", {"top_k": 0}),
    ("Unknown evidence", {"evidences": {"E_99999": True}}),
    ("Invalid binary value", {"evidences": {"E_91": "yes"}}),
]

for name, changes in invalid_cases:

    invalid_payload = {
        **payload,
        **changes
    }

    status, result = request(
        "/api/v2/predict",
        invalid_payload
    )

    check(
        name + " rejected",
        status in (400, 422)
    )


# 9. Public demo privacy

status, result = request("/api/history")

check(
    "Public prediction history disabled",
    status == 403
)


# Final summary

print("\n" + "=" * 60)
print(f"Total tests : {passed + failed}")
print(f"Passed      : {passed}")
print(f"Failed      : {failed}")

if passed + failed:
    print(
        f"Success rate: "
        f"{passed / (passed + failed) * 100:.2f}%"
    )

print("=" * 60)

if failed == 0:
    print("ALL SYSTEM TESTS PASSED")
else:
    print("SYSTEM TESTING FAILED - REVIEW ERRORS")
    raise SystemExit(1)
