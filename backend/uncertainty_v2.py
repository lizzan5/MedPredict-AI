
import json
import math

from backend.config_v2 import (
    DEFAULT_TOP_K,
    EXPECTED_DISEASES,
    MODEL_VERSION,
    PRIMARY_MODEL,
    MEDICAL_DISCLAIMER,
    EVIDENCE_WARNING
)

from backend.evidence_v2 import encode_evidence

from backend.predict_v2 import (
    predict_disease_v2,
    initialize_prediction_engine
)


# --------------------------------------------------
# 1. Provisional research thresholds
# --------------------------------------------------

MIN_ACTIVE_EVIDENCE = 3

PREFERRED_ACTIVE_EVIDENCE = 5

MIN_TOP_SCORE = 60.0

MIN_SCORE_MARGIN = 20.0

MIN_MODEL_AGREEMENT = 80.0

MAX_NORMALIZED_ENTROPY = 0.50


# --------------------------------------------------
# 2. Return threshold configuration
# --------------------------------------------------

def get_uncertainty_thresholds():

    return {

        "minimum_active_evidence":
            MIN_ACTIVE_EVIDENCE,

        "preferred_active_evidence":
            PREFERRED_ACTIVE_EVIDENCE,

        "minimum_top_score":
            MIN_TOP_SCORE,

        "minimum_score_margin":
            MIN_SCORE_MARGIN,

        "minimum_model_agreement":
            MIN_MODEL_AGREEMENT,

        "maximum_normalized_entropy":
            MAX_NORMALIZED_ENTROPY,

        "validated": False,

        "purpose":
            "Provisional educational research thresholds"
    }


# --------------------------------------------------
# 3. Assess evidence quantity
# --------------------------------------------------

def assess_evidence(information):

    active = information[
        "active_evidence_groups"
    ]

    answered = information[
        "answered_evidences"
    ]

    if active < MIN_ACTIVE_EVIDENCE:

        status = "insufficient"

        message = (
            "Too few active evidence groups "
            "for this prototype to display results."
        )

    elif active < PREFERRED_ACTIVE_EVIDENCE:

        status = "limited"

        message = (
            "Limited evidence was provided. "
            "Model performance may be reduced."
        )

    else:

        status = "quantity_threshold_met"

        message = (
            "The prototype evidence-count threshold "
            "has been met. Evidence completeness "
            "and clinical sufficiency remain unknown."
        )

    return {

        "status": status,

        "active_evidence_groups": active,

        "answered_evidences": answered,

        "negative_binary_answers":
            information["negative_binary_answers"],

        "minimum_additional_groups": max(

            0,

            MIN_ACTIVE_EVIDENCE - active
        ),

        "preferred_additional_groups": max(

            0,

            PREFERRED_ACTIVE_EVIDENCE - active
        ),

        "message": message
    }


# --------------------------------------------------
# 4. Assess model uncertainty
# --------------------------------------------------

def assess_uncertainty(result):

    top_score = float(

        result["top_predictions"][0]["score"]
    )

    margin = float(

        result["uncertainty"][
            "top_score_margin"
        ]
    )

    entropy = float(

        result["uncertainty"][
            "normalized_entropy"
        ]
    )

    agreement = float(

        result["model_agreement"][
            "agreement_percentage"
        ]
    )

    active = result[
        "evidence_information"
    ][
        "active_evidence_groups"
    ]

    values = [
        top_score,
        margin,
        entropy,
        agreement
    ]

    if not all(
        math.isfinite(value)
        for value in values
    ):

        raise ValueError(
            "Invalid uncertainty indicators."
        )

    checks = {

        "evidence_quantity": {

            "value": active,

            "threshold":
                PREFERRED_ACTIVE_EVIDENCE,

            "passed":
                active >= PREFERRED_ACTIVE_EVIDENCE
        },

        "top_model_score": {

            "value": top_score,

            "threshold": MIN_TOP_SCORE,

            "passed":
                top_score >= MIN_TOP_SCORE
        },

        "score_margin": {

            "value": margin,

            "threshold": MIN_SCORE_MARGIN,

            "passed":
                margin >= MIN_SCORE_MARGIN
        },

        "model_agreement": {

            "value": agreement,

            "threshold": MIN_MODEL_AGREEMENT,

            "passed":
                agreement >= MIN_MODEL_AGREEMENT
        },

        "normalized_entropy": {

            "value": entropy,

            "threshold": MAX_NORMALIZED_ENTROPY,

            "passed":
                entropy <= MAX_NORMALIZED_ENTROPY
        }
    }

    reasons = []

    if not checks["evidence_quantity"]["passed"]:

        reasons.append(
            "Limited active evidence."
        )

    if not checks["top_model_score"]["passed"]:

        reasons.append(
            "The leading model score is below "
            "the prototype threshold."
        )

    if not checks["score_margin"]["passed"]:

        reasons.append(
            "The two leading model scores "
            "are too close."
        )

    if not checks["model_agreement"]["passed"]:

        reasons.append(
            "The individual models disagree."
        )

    if not checks["normalized_entropy"]["passed"]:

        reasons.append(
            "Model scores are widely distributed "
            "across disease categories."
        )

    passed_checks = sum(

        check["passed"]

        for check in checks.values()
    )

    if active < MIN_ACTIVE_EVIDENCE:

        status = "insufficient_evidence"

        display_predictions = False

    elif reasons:

        status = "uncertain"

        display_predictions = False

    else:

        status = "thresholds_met"

        display_predictions = True

    return {

        "status": status,

        "display_predictions":
            display_predictions,

        "passed_checks": passed_checks,

        "total_checks": len(checks),

        "checks": checks,

        "reasons": reasons,

        "thresholds_validated": False,

        "message": (

            "Prototype thresholds have been met. "
            "This does not establish medical reliability."

            if display_predictions

            else

            "Ranked predictions have been withheld "
            "because the prototype uncertainty "
            "requirements were not met."
        )
    }


# --------------------------------------------------
# 5. Main guarded prediction function
# --------------------------------------------------

def guarded_predict_v2(
    age,
    sex,
    evidences,
    top_k=DEFAULT_TOP_K
):

    if (
        type(top_k) is not int
        or not 1 <= top_k <= EXPECTED_DISEASES
    ):

        raise ValueError(
            "Invalid top_k value."
        )

    # Validate and inspect evidence before inference.

    _, information = encode_evidence(
        age,
        sex,
        evidences
    )

    evidence_assessment = assess_evidence(
        information
    )

    # Skip inference if evidence is insufficient.

    if evidence_assessment["status"] == "insufficient":

        return {

            "status": "insufficient_evidence",

            "model_version": MODEL_VERSION,

            "model": PRIMARY_MODEL,

            "prediction": None,

            "top_predictions": [],

            "display_predictions": False,

            "inference_performed": False,

            "calibrated": False,

            "evidence_assessment":
                evidence_assessment,

            "uncertainty_assessment": None,

            "message":
                evidence_assessment["message"],

            "warning": EVIDENCE_WARNING,

            "disclaimer": MEDICAL_DISCLAIMER
        }

    # Run the existing prediction engine.

    result = predict_disease_v2(

        age,

        sex,

        evidences,

        top_k
    )

    uncertainty_assessment = assess_uncertainty(
        result
    )

    display = uncertainty_assessment[
        "display_predictions"
    ]

    # Do not expose withheld disease rankings
    # through the public response.

    return {

        "status":
            uncertainty_assessment["status"],

        "model_version": MODEL_VERSION,

        "model": PRIMARY_MODEL,

        "prediction": (

            result["prediction"]

            if display

            else None
        ),

        "top_predictions": (

            result["top_predictions"]

            if display

            else []
        ),

        "display_predictions": display,

        "inference_performed": True,

        "calibrated": False,

        "score_type":
            result["score_type"],

        "evidence_assessment":
            evidence_assessment,

        "uncertainty_assessment":
            uncertainty_assessment,

        "inference_time_ms":
            result["inference_time_ms"],

        "message":
            uncertainty_assessment["message"],

        "warning": EVIDENCE_WARNING,

        "disclaimer": MEDICAL_DISCLAIMER
    }


# --------------------------------------------------
# 6. Testing
# --------------------------------------------------

if __name__ == "__main__":

    print("=" * 60)
    print("MEDPREDICT AI V2 - UNCERTAINTY HANDLING")
    print("=" * 60)

    print("\n1. THRESHOLD CONFIGURATION")

    print(

        json.dumps(

            get_uncertainty_thresholds(),

            indent=2
        )
    )

    # ----------------------------------------------
    # Test 1: Empty evidence
    # ----------------------------------------------

    print("\n2. EMPTY EVIDENCE TEST")

    result = guarded_predict_v2(

        age=25,

        sex="M",

        evidences={}
    )

    assert result["status"] == (
        "insufficient_evidence"
    )

    assert result["inference_performed"] is False

    assert result["prediction"] is None

    assert result["top_predictions"] == []

    print("Status:", result["status"])

    print("Inference performed:", result[
        "inference_performed"
    ])

    print("Empty evidence test: PASSED")

    # ----------------------------------------------
    # Test 2: Limited evidence
    # ----------------------------------------------

    print("\n3. LIMITED EVIDENCE TEST")

    result = guarded_predict_v2(

        age=25,

        sex="M",

        evidences={

            "E_91": True,

            "E_201": True
        }
    )

    assert result["status"] == (
        "insufficient_evidence"
    )

    assert result["display_predictions"] is False

    print(

        json.dumps(

            result["evidence_assessment"],

            indent=2
        )
    )

    print("Limited evidence test: PASSED")

    # ----------------------------------------------
    # Initialize models
    # ----------------------------------------------

    print("\n4. INITIALIZING MODELS")

    initialize_prediction_engine()

    print("Models ready.")

    # ----------------------------------------------
    # Test 3: Actual ensemble uncertainty
    # ----------------------------------------------

    print("\n5. SAMPLE PREDICTION ASSESSMENT")

    sample_evidences = {

        "E_91": True,

        "E_201": True,

        "E_97": True,

        "E_59": 4,

        "E_55": [

            "V_89",

            "V_108"
        ]
    }

    result = guarded_predict_v2(

        age=25,

        sex="M",

        evidences=sample_evidences
    )

    print(

        json.dumps(

            result,

            indent=2
        )
    )

    assert result["status"] == "uncertain"

    assert result["inference_performed"] is True

    assert result["display_predictions"] is False

    assert result["prediction"] is None

    assert result["top_predictions"] == []

    print("\nSample uncertainty test: PASSED")

    # ----------------------------------------------
    # Test 4: Mock threshold-passing result
    # ----------------------------------------------

    print("\n6. THRESHOLD PASSING TEST")

    mock_result = {

        "top_predictions": [

            {

                "disease": "Example category",

                "score": 95.0
            }
        ],

        "uncertainty": {

            "top_score_margin": 80.0,

            "normalized_entropy": 0.10
        },

        "model_agreement": {

            "agreement_percentage": 100.0
        },

        "evidence_information": {

            "active_evidence_groups": 15
        }
    }

    assessment = assess_uncertainty(
        mock_result
    )

    assert assessment["status"] == "thresholds_met"

    assert assessment["display_predictions"] is True

    assert assessment["passed_checks"] == 5

    print("Status:", assessment["status"])

    print("Passed checks:", assessment[
        "passed_checks"
    ])

    print("Threshold passing test: PASSED")

    # ----------------------------------------------
    # Test 5: Mock model disagreement
    # ----------------------------------------------

    print("\n7. MODEL DISAGREEMENT TEST")

    mock_result["model_agreement"][
        "agreement_percentage"
    ] = 40.0

    assessment = assess_uncertainty(
        mock_result
    )

    assert assessment["status"] == "uncertain"

    assert assessment["display_predictions"] is False

    print("Reasons:", assessment["reasons"])

    print("Model disagreement test: PASSED")

    # ----------------------------------------------
    # Test 6: Mock high entropy
    # ----------------------------------------------

    print("\n8. HIGH ENTROPY TEST")

    mock_result["model_agreement"][
        "agreement_percentage"
    ] = 100.0

    mock_result["uncertainty"][
        "normalized_entropy"
    ] = 0.85

    assessment = assess_uncertainty(
        mock_result
    )

    assert assessment["status"] == "uncertain"

    assert assessment["display_predictions"] is False

    print("Reasons:", assessment["reasons"])

    print("High entropy test: PASSED")

    # ----------------------------------------------
    # Final summary
    # ----------------------------------------------

    print("\n" + "=" * 60)
    print("FINAL UNCERTAINTY HANDLING SUMMARY")
    print("=" * 60)

    print("Empty evidence test: PASSED")

    print("Limited evidence test: PASSED")

    print("Sample uncertainty test: PASSED")

    print("Threshold passing test: PASSED")

    print("Model disagreement test: PASSED")

    print("High entropy test: PASSED")

    print("\nTotal tests: 6/6 passed")

    print("Prediction abstention: ENABLED")

    print("Threshold validation: PENDING")

    print("Calibration: DISABLED")

    print("Clinical reliability: NOT ESTABLISHED")

    print("\n" + "=" * 60)
    print("UNCERTAINTY HANDLING COMPLETED")
    print("=" * 60)
