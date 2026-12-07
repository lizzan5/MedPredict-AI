
import json

from typing import Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StrictBool,
    StrictInt,
    StrictStr,
    ValidationError,
    field_validator,
    model_validator
)

from backend.config_v2 import (
    MIN_AGE,
    MAX_AGE,
    DEFAULT_TOP_K,
    EXPECTED_DISEASES,
    EXPECTED_EVIDENCE_GROUPS
)


# --------------------------------------------------
# 1. Common schema configuration
# --------------------------------------------------

class StrictSchema(BaseModel):

    model_config = ConfigDict(
        extra="forbid",
        allow_inf_nan=False
    )


# --------------------------------------------------
# 2. Supported evidence value types
# --------------------------------------------------

EvidenceValue = (
    StrictBool
    | StrictInt
    | StrictStr
    | list[StrictInt | StrictStr]
    | None
)


# --------------------------------------------------
# 3. Prediction request schema
# --------------------------------------------------

class PredictionRequestV2(StrictSchema):

    age: float = Field(
        ...,
        ge=MIN_AGE,
        le=MAX_AGE,
        description="Age in years"
    )

    sex: Literal["M", "F"] = Field(
        ...,
        description="Dataset sex category"
    )

    evidences: dict[str, EvidenceValue] = Field(
        ...,
        max_length=EXPECTED_EVIDENCE_GROUPS,
        description="Evidence identifiers and answers"
    )

    top_k: StrictInt = Field(
        default=DEFAULT_TOP_K,
        ge=1,
        le=EXPECTED_DISEASES
    )

    @field_validator("age", mode="before")
    @classmethod
    def validate_age_type(cls, value):

        if type(value) not in (int, float):

            raise ValueError(
                "Age must be a number."
            )

        return value

    @field_validator("evidences")
    @classmethod
    def validate_evidence_keys(cls, value):

        for evidence_id, answer in value.items():

            if (
                not evidence_id.startswith("E_")
                or not evidence_id[2:].isdigit()
                or len(evidence_id) > 10
            ):

                raise ValueError(
                    f"Invalid evidence identifier: "
                    f"{evidence_id}"
                )

            if isinstance(answer, list):

                if len(answer) > 223:

                    raise ValueError(
                        "Too many selected values."
                    )

            values = (
                answer
                if isinstance(answer, list)
                else [answer]
            )

            for item in values:

                if (
                    isinstance(item, str)
                    and len(item) > 100
                ):

                    raise ValueError(
                        "Evidence value is too long."
                    )

        return value

    model_config = ConfigDict(

        extra="forbid",

        allow_inf_nan=False,

        json_schema_extra={

            "examples": [

                {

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
                }
            ]
        }
    )


# --------------------------------------------------
# 4. Individual prediction schema
# --------------------------------------------------

class RankedPredictionV2(StrictSchema):

    rank: int = Field(
        ge=1,
        le=EXPECTED_DISEASES
    )

    disease: str

    score: float = Field(
        ge=0,
        le=100
    )


# --------------------------------------------------
# 5. Evidence assessment schema
# --------------------------------------------------

class EvidenceAssessmentV2(StrictSchema):

    status: Literal[
        "insufficient",
        "limited",
        "quantity_threshold_met"
    ]

    active_evidence_groups: int = Field(
        ge=0,
        le=EXPECTED_EVIDENCE_GROUPS
    )

    answered_evidences: int = Field(
        ge=0,
        le=EXPECTED_EVIDENCE_GROUPS
    )

    negative_binary_answers: int = Field(
        ge=0
    )

    minimum_additional_groups: int = Field(
        ge=0
    )

    preferred_additional_groups: int = Field(
        ge=0
    )

    message: str


# --------------------------------------------------
# 6. Individual uncertainty check
# --------------------------------------------------

class UncertaintyCheckV2(StrictSchema):

    value: float

    threshold: float

    passed: bool


# --------------------------------------------------
# 7. Uncertainty assessment schema
# --------------------------------------------------

class UncertaintyAssessmentV2(StrictSchema):

    status: Literal[
        "insufficient_evidence",
        "uncertain",
        "thresholds_met"
    ]

    display_predictions: bool

    passed_checks: int = Field(
        ge=0,
        le=5
    )

    total_checks: Literal[5]

    checks: dict[str, UncertaintyCheckV2]

    reasons: list[str]

    thresholds_validated: Literal[False]

    message: str

    @model_validator(mode="after")
    def validate_checks(self):

        expected = {

            "evidence_quantity",

            "top_model_score",

            "score_margin",

            "model_agreement",

            "normalized_entropy"
        }

        if set(self.checks) != expected:

            raise ValueError(
                "Unexpected uncertainty checks."
            )

        actual_passed = sum(
            check.passed
            for check in self.checks.values()
        )

        if actual_passed != self.passed_checks:

            raise ValueError(
                "Uncertainty check count mismatch."
            )

        if self.display_predictions != (
            self.status == "thresholds_met"
        ):

            raise ValueError(
                "Invalid uncertainty display status."
            )

        if self.display_predictions and (
            actual_passed != self.total_checks
        ):

            raise ValueError(
                "Cannot display failed assessments."
            )

        return self


# --------------------------------------------------
# 8. Prediction response schema
# --------------------------------------------------

class PredictionResponseV2(StrictSchema):

    status: Literal[
        "insufficient_evidence",
        "uncertain",
        "thresholds_met"
    ]

    model_version: str

    model: str

    prediction: str | None = None

    top_predictions: list[
        RankedPredictionV2
    ] = Field(default_factory=list)

    display_predictions: bool

    inference_performed: bool

    calibrated: Literal[False]

    score_type: Literal[
        "Uncalibrated model score"
    ] | None = None

    evidence_assessment: EvidenceAssessmentV2

    uncertainty_assessment: (
        UncertaintyAssessmentV2 | None
    ) = None

    inference_time_ms: float | None = Field(
        default=None,
        ge=0
    )

    message: str

    warning: str

    disclaimer: str

    @model_validator(mode="after")
    def validate_prediction_response(self):

        # Withheld predictions must never expose
        # disease rankings.

        if not self.display_predictions:

            if self.prediction is not None:

                raise ValueError(
                    "Withheld prediction must be null."
                )

            if self.top_predictions:

                raise ValueError(
                    "Withheld rankings must be empty."
                )

        # Displayed predictions must contain
        # valid ranked results.

        else:

            if self.status != "thresholds_met":

                raise ValueError(
                    "Invalid display status."
                )

            if not self.prediction:

                raise ValueError(
                    "Missing primary prediction."
                )

            if not self.top_predictions:

                raise ValueError(
                    "Missing ranked predictions."
                )

            if (
                self.prediction
                != self.top_predictions[0].disease
            ):

                raise ValueError(
                    "Primary prediction mismatch."
                )

            ranks = [
                item.rank
                for item in self.top_predictions
            ]

            if ranks != list(
                range(1, len(ranks) + 1)
            ):

                raise ValueError(
                    "Invalid prediction ranks."
                )

            scores = [
                item.score
                for item in self.top_predictions
            ]

            if scores != sorted(
                scores,
                reverse=True
            ):

                raise ValueError(
                    "Prediction scores are not ranked."
                )

        # Check inference consistency.

        if self.inference_performed:

            if self.uncertainty_assessment is None:

                raise ValueError(
                    "Missing uncertainty assessment."
                )

            if self.inference_time_ms is None:

                raise ValueError(
                    "Missing inference time."
                )

            if self.score_type is None:

                raise ValueError(
                    "Missing model score type."
                )

            if (
                self.uncertainty_assessment.status
                != self.status
            ):

                raise ValueError(
                    "Assessment status mismatch."
                )

            if (
                self.uncertainty_assessment
                .display_predictions
                != self.display_predictions
            ):

                raise ValueError(
                    "Assessment display mismatch."
                )

        else:

            if self.status != "insufficient_evidence":

                raise ValueError(
                    "Invalid non-inference status."
                )

            if self.uncertainty_assessment is not None:

                raise ValueError(
                    "Unexpected uncertainty assessment."
                )

            if self.inference_time_ms is not None:

                raise ValueError(
                    "Unexpected inference time."
                )

            if self.display_predictions:

                raise ValueError(
                    "Cannot display without inference."
                )

        return self


# --------------------------------------------------
# 9. Evidence option schema
# --------------------------------------------------

class EvidenceOptionV2(StrictSchema):

    value: StrictBool | StrictInt | StrictStr

    label: str

    supported: bool


# --------------------------------------------------
# 10. Evidence question schema
# --------------------------------------------------

class EvidenceQuestionV2(StrictSchema):

    id: str

    question: str

    type: Literal["B", "C", "M"]

    code_question: str | int | None = None

    is_antecedent: bool

    default_value: EvidenceValue = None

    options: list[EvidenceOptionV2]

    supported: bool


# --------------------------------------------------
# 11. Evidence catalog response
# --------------------------------------------------

class EvidenceCatalogResponseV2(StrictSchema):

    total: int = Field(ge=0)

    evidences: list[EvidenceQuestionV2]

    @model_validator(mode="after")
    def validate_total(self):

        if self.total != len(self.evidences):

            raise ValueError(
                "Evidence count mismatch."
            )

        return self


# --------------------------------------------------
# 12. Disease catalog response
# --------------------------------------------------

class DiseaseCatalogResponseV2(StrictSchema):

    total: int = Field(ge=0)

    diseases: list[str]

    @model_validator(mode="after")
    def validate_total(self):

        if self.total != len(self.diseases):

            raise ValueError(
                "Disease count mismatch."
            )

        return self


# --------------------------------------------------
# 13. Health response schema
# --------------------------------------------------

class HealthResponseV2(StrictSchema):

    status: Literal["ready", "unavailable"]

    model_version: str

    primary_model: str

    loaded_models: int = Field(ge=0)

    features: int = Field(ge=0)

    diseases: int = Field(ge=0)

    calibration_enabled: Literal[False]

    thresholds_validated: Literal[False]


# --------------------------------------------------
# 14. Schema tests
# --------------------------------------------------

if __name__ == "__main__":

    from backend.evidence_v2 import (
        get_available_evidences
    )

    from backend.predict_v2 import (
        get_supported_diseases
    )

    from backend.uncertainty_v2 import (
        guarded_predict_v2
    )

    print("=" * 60)
    print("MEDPREDICT AI V2 - API SCHEMAS")
    print("=" * 60)

    # ----------------------------------------------
    # Test 1: Valid request
    # ----------------------------------------------

    print("\n1. VALID REQUEST TEST")

    sample = {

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
    }

    request = PredictionRequestV2.model_validate(
        sample
    )

    assert type(
        request.evidences["E_91"]
    ) is bool

    assert type(
        request.evidences["E_59"]
    ) is int

    print(request.model_dump_json(indent=2))

    print("Valid request: PASSED")

    # ----------------------------------------------
    # Test 2: Invalid requests
    # ----------------------------------------------

    print("\n2. INVALID REQUEST TESTS")

    invalid_cases = [

        (
            "Negative age",
            {"age": -5}
        ),

        (
            "Excessive age",
            {"age": 150}
        ),

        (
            "Boolean age",
            {"age": True}
        ),

        (
            "String age",
            {"age": "25"}
        ),

        (
            "Invalid sex",
            {"sex": "INVALID"}
        ),

        (
            "Invalid top_k",
            {"top_k": 100}
        ),

        (
            "String top_k",
            {"top_k": "5"}
        ),

        (
            "Invalid evidence structure",
            {"evidences": ["E_91"]}
        ),

        (
            "Invalid evidence identifier",
            {"evidences": {"fever": True}}
        ),

        (
            "Invalid evidence value type",
            {"evidences": {"E_91": 2.5}}
        ),

        (
            "Unexpected request field",
            {"save_history": True}
        )
    ]

    passed = 0

    for name, changes in invalid_cases:

        invalid = {
            **sample,
            **changes
        }

        try:

            PredictionRequestV2.model_validate(
                invalid
            )

        except ValidationError:

            print(f"{name}: PASSED")

            passed += 1

        else:

            raise AssertionError(
                f"{name}: FAILED"
            )

    # ----------------------------------------------
    # Test 3: Insufficient evidence response
    # ----------------------------------------------

    print("\n3. INSUFFICIENT EVIDENCE RESPONSE")

    raw_empty = guarded_predict_v2(

        age=25,

        sex="M",

        evidences={}
    )

    empty_response = (
        PredictionResponseV2.model_validate(
            raw_empty
        )
    )

    assert (
        empty_response.status
        == "insufficient_evidence"
    )

    assert not empty_response.display_predictions

    assert not empty_response.inference_performed

    print(
        "Insufficient evidence response: PASSED"
    )

    # ----------------------------------------------
    # Test 4: Actual model response
    # ----------------------------------------------

    print("\n4. ACTUAL MODEL RESPONSE TEST")

    raw_result = guarded_predict_v2(
        **request.model_dump()
    )

    response = (
        PredictionResponseV2.model_validate(
            raw_result
        )
    )

    print(response.model_dump_json(indent=2))

    assert response.status == "uncertain"

    assert response.prediction is None

    assert response.top_predictions == []

    print("Actual model response: PASSED")

    # ----------------------------------------------
    # Test 5: Prevent withheld prediction leakage
    # ----------------------------------------------

    print("\n5. PREDICTION LEAKAGE TEST")

    invalid_response = {

        **raw_result,

        "prediction": "Example category",

        "top_predictions": [

            {

                "rank": 1,

                "disease": "Example category",

                "score": 95.0
            }
        ]
    }

    try:

        PredictionResponseV2.model_validate(
            invalid_response
        )

    except ValidationError:

        print("Prediction leakage test: PASSED")

    else:

        raise AssertionError(
            "Prediction leakage test: FAILED"
        )

    # ----------------------------------------------
    # Test 6: Evidence catalog
    # ----------------------------------------------

    print("\n6. EVIDENCE CATALOG TEST")

    evidences = get_available_evidences()

    catalog = EvidenceCatalogResponseV2(

        total=len(evidences),

        evidences=evidences
    )

    assert catalog.total == (
        EXPECTED_EVIDENCE_GROUPS
    )

    print("Evidence categories:", catalog.total)

    print("Evidence catalog: PASSED")

    # ----------------------------------------------
    # Test 7: Disease catalog
    # ----------------------------------------------

    print("\n7. DISEASE CATALOG TEST")

    diseases = get_supported_diseases()

    disease_catalog = DiseaseCatalogResponseV2(

        total=len(diseases),

        diseases=diseases
    )

    assert disease_catalog.total == (
        EXPECTED_DISEASES
    )

    print(
        "Disease categories:",
        disease_catalog.total
    )

    print("Disease catalog: PASSED")

    # ----------------------------------------------
    # Test 8: Mock displayed response
    # ----------------------------------------------

    print("\n8. DISPLAYED RESPONSE TEST")

    displayed = json.loads(
        response.model_dump_json()
    )

    displayed["status"] = "thresholds_met"

    displayed["display_predictions"] = True

    displayed["prediction"] = "Example category"

    displayed["top_predictions"] = [

        {

            "rank": 1,

            "disease": "Example category",

            "score": 95.0
        }
    ]

    displayed["evidence_assessment"].update({

        "status": "quantity_threshold_met",

        "active_evidence_groups": 15,

        "answered_evidences": 15,

        "preferred_additional_groups": 0,

        "message": "Mock evidence assessment."
    })

    assessment = displayed[
        "uncertainty_assessment"
    ]

    assessment.update({

        "status": "thresholds_met",

        "display_predictions": True,

        "passed_checks": 5,

        "reasons": [],

        "message": "Mock thresholds met."
    })

    for name, value in {

        "evidence_quantity": 15,

        "top_model_score": 95,

        "score_margin": 80,

        "model_agreement": 100,

        "normalized_entropy": 0.10

    }.items():

        assessment["checks"][name].update({

            "value": value,

            "passed": True
        })

    displayed["message"] = "Mock response."

    validated = (
        PredictionResponseV2.model_validate(
            displayed
        )
    )

    assert validated.display_predictions

    assert len(validated.top_predictions) == 1

    print("Displayed response: PASSED")

    # ----------------------------------------------
    # Final summary
    # ----------------------------------------------

    print("\n" + "=" * 60)
    print("FINAL API SCHEMA SUMMARY")
    print("=" * 60)

    print("Valid request: PASSED")

    print(
        f"Invalid request tests: "
        f"{passed}/{len(invalid_cases)} passed"
    )

    print("Insufficient evidence response: PASSED")

    print("Actual model response: PASSED")

    print("Prediction leakage test: PASSED")

    print("Evidence catalog: PASSED")

    print("Disease catalog: PASSED")

    print("Displayed response: PASSED")

    print(
        f"\nTotal tests: "
        f"{passed + 7}/{len(invalid_cases) + 7}"
        " passed"
    )

    print("\nPydantic schema validation: ENABLED")

    print("Prediction history storage: NOT INCLUDED")

    print("Existing V1 API: UNCHANGED")

    print("\n" + "=" * 60)
    print("API SCHEMAS COMPLETED")
    print("=" * 60)
