
import json
from urllib.request import Request, urlopen
from urllib.error import HTTPError

BASE_URL = "http://127.0.0.1:8000"

passed = 0
failed = 0


def request(path, method="GET", payload=None):

    data = (
        json.dumps(payload).encode("utf-8")
        if payload is not None
        else None
    )

    req = Request(
        BASE_URL + path,
        data=data,
        method=method,
        headers={"Content-Type": "application/json"}
    )

    try:
        with urlopen(req, timeout=120) as response:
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
print("MEDPREDICT AI V2 - PUBLIC DEMO TEST")
print("=" * 60)


# 1. Backend health

status, data = request("/api/v2/health")

check(
    "Backend ready",
    status == 200 and data.get("status") == "ready"
)


# 2. Synthetic case catalog

status, data = request("/api/v2/demo-cases")

check("Demo catalog available", status == 200)

check(
    "Public demo mode enabled",
    data.get("public_demo") is True
)

check(
    "Four synthetic cases available",
    len(data.get("cases", [])) == 4
)


# 3. Block custom V2 predictions

status, data = request(
    "/api/v2/predict",
    "POST",
    {
        "age": 25,
        "sex": "M",
        "evidences": {
            "E_91": True,
            "E_201": True,
            "E_97": True
        },
        "top_k": 5
    }
)

check("Custom V2 predictions blocked", status == 403)


# 4. Block V1 predictions

status, data = request(
    "/api/predict",
    "POST",
    {
        "symptoms": ["itching"],
        "save_history": False
    }
)

check("V1 predictions blocked", status == 403)


# 5. Insufficient evidence case

status, data = request(
    "/api/v2/demo-cases/insufficient/predict",
    "POST"
)

check("Insufficient case available", status == 200)

check(
    "Insufficient evidence detected",
    data.get("status") == "insufficient_evidence"
)

check(
    "Insufficient case hides predictions",
    data.get("prediction") is None
    and data.get("top_predictions") == []
)

check(
    "Insufficient case skips inference",
    data.get("inference_performed") is False
)


# 6. Three-evidence case

status, data = request(
    "/api/v2/demo-cases/three-evidence/predict",
    "POST"
)

check("Three-evidence case available", status == 200)

check(
    "Three-evidence inference performed",
    data.get("inference_performed") is True
)

check(
    "Calibration remains disabled",
    data.get("calibrated") is False
)

print("Three-evidence status:", data.get("status"))


# 7. Five-evidence case

status, data = request(
    "/api/v2/demo-cases/five-evidence/predict",
    "POST"
)

check("Five-evidence case available", status == 200)

check(
    "Five-evidence inference performed",
    data.get("inference_performed") is True
)

check(
    "Valid guarded prediction status",
    data.get("status") in [
        "uncertain",
        "thresholds_met"
    ]
)

check(
    "Prediction visibility respects guard",
    (
        data.get("status") == "uncertain"
        and data.get("prediction") is None
        and data.get("top_predictions") == []
        and data.get("display_predictions") is False
    )
    or (
        data.get("status") == "thresholds_met"
        and bool(data.get("prediction"))
        and data.get("display_predictions") is True
    )
)

print("Five-evidence status:", data.get("status"))


# 8. Reject unknown demo cases

status, data = request(
    "/api/v2/demo-cases/invalid-case/predict",
    "POST"
)

check("Unknown demo case rejected", status == 404)


# 9. History protection

status, data = request("/api/history")

check("Public history blocked", status == 403)

status, data = request("/api/history", "DELETE")

check("Public history deletion blocked", status == 403)


# 10. Dashboard availability

for endpoint in [
    "performance",
    "evidences",
    "diseases",
    "thresholds"
]:

    status, data = request(f"/api/v2/{endpoint}")

    check(f"{endpoint.capitalize()} endpoint available", status == 200)

# 11. Successful ensemble demonstration

status, data = request(
    "/api/v2/demo-cases/successful-ensemble/predict",
    "POST"
)

check(
    "Successful case available",
    status == 200
)

check(
    "All uncertainty thresholds met",
    data.get("status") == "thresholds_met"
)

check(
    "Expected synthetic classification",
    data.get("prediction") == "Acute otitis media"
)

check(
    "Five disease rankings available",
    len(data.get("top_predictions", [])) == 5
)

check(
    "Prediction visibility enabled",
    data.get("display_predictions") is True
)

check(
    "All five uncertainty checks passed",
    (data.get("uncertainty_assessment") or {})
    .get("passed_checks") == 5
)
# Final summary

total = passed + failed

print("\n" + "=" * 60)
print("PUBLIC DEMO TEST SUMMARY")
print("=" * 60)

print(f"Total tests : {total}")
print(f"Passed      : {passed}")
print(f"Failed      : {failed}")
print(f"Success rate: {passed / total * 100:.2f}%")

print("=" * 60)

if failed == 0:
    print("ALL PUBLIC DEMO TESTS PASSED")
else:
    print("PUBLIC DEMO TESTING FAILED")

raise SystemExit(1 if failed else 0)
