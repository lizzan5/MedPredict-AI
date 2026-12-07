
import json
from urllib.request import Request, urlopen

BASE_URL = "http://127.0.0.1:8000/api/v2"

passed = 0
failed = 0

def check(name, condition):
    global passed, failed

    if condition:
        passed += 1
        print(f"[PASS] {name}")
    else:
        failed += 1
        print(f"[FAIL] {name}")

def get_json(endpoint):
    with urlopen(
        BASE_URL + endpoint,
        timeout=120
    ) as response:
        return json.load(response)

def predict(evidences):
    payload = {
        "age": 25,
        "sex": "M",
        "evidences": evidences,
        "top_k": 5
    }

    request = Request(
        BASE_URL + "/predict",
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json"
        },
        method="POST"
    )

    with urlopen(
        request,
        timeout=120
    ) as response:
        return json.load(response)

print("=" * 60)
print("MEDPREDICT AI V2 - EVIDENCE THRESHOLD TEST")
print("=" * 60)

# TEST 1: THRESHOLD CONFIGURATION

thresholds = get_json("/thresholds")

check(
    "Minimum evidence is 3",
    thresholds["minimum_active_evidence"] == 3
)

check(
    "Preferred evidence is 5",
    thresholds["preferred_active_evidence"] == 5
)

check(
    "Uncertainty thresholds unchanged",
    thresholds["minimum_top_score"] == 60
    and thresholds["minimum_score_margin"] == 20
    and thresholds["minimum_model_agreement"] == 80
    and thresholds["maximum_normalized_entropy"] == 0.50
)

check(
    "Thresholds remain marked as unvalidated",
    thresholds["validated"] is False
)

# TEST 2: ZERO ACTIVE EVIDENCE

result = predict({})

check(
    "Zero evidence is blocked",
    result["status"] == "insufficient_evidence"
    and result["inference_performed"] is False
)

# TEST 3: ONE ACTIVE EVIDENCE

result = predict({
    "E_91": True
})

check(
    "One active evidence is blocked",
    result["status"] == "insufficient_evidence"
    and result["inference_performed"] is False
)

# TEST 4: TWO ACTIVE EVIDENCES

result = predict({
    "E_91": True,
    "E_201": True
})

check(
    "Two active evidences are blocked",
    result["status"] == "insufficient_evidence"
    and result["inference_performed"] is False
)

# TEST 5: NEGATIVE ANSWERS

result = predict({
    "E_91": True,
    "E_201": True,
    "E_97": False
})

check(
    "Negative answers do not count as active",
    result["status"] == "insufficient_evidence"
    and result["inference_performed"] is False
)

# TEST 6: THREE ACTIVE EVIDENCES

result = predict({
    "E_91": True,
    "E_201": True,
    "E_97": True
})

check(
    "Three active evidences allow inference",
    result["inference_performed"] is True
)

check(
    "Three active evidences have limited status",
    result["evidence_assessment"]["status"] == "limited"
)

check(
    "Uncertainty assessment is performed",
    result["uncertainty_assessment"] is not None
)

check(
    "Prediction visibility safeguards remain active",
    result["display_predictions"] ==
    (
        result["status"] == "thresholds_met"
        and result["uncertainty_assessment"]["passed_checks"]
        == result["uncertainty_assessment"]["total_checks"]
    )
)

check(
    "Withheld results contain no disease rankings",
    result["display_predictions"]
    or (
        result["prediction"] is None
        and result["top_predictions"] == []
    )
)

check(
    "Calibration remains disabled",
    result["calibrated"] is False
)

print("\nThree-evidence analysis:")
print("Status:", result["status"])
print("Inference performed:", result["inference_performed"])
print("Predictions displayed:", result["display_predictions"])

# FINAL SUMMARY

print("\n" + "=" * 60)
print("FINAL TEST SUMMARY")
print("=" * 60)

print(f"Passed: {passed}")
print(f"Failed: {failed}")
print(f"Total:  {passed + failed}")

if failed == 0:
    print("\nALL FUNCTIONAL TESTS PASSED")
else:
    print("\nSOME TESTS FAILED")

raise SystemExit(1 if failed else 0)