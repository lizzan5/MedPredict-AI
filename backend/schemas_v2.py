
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
    EXPECTED_EVIDENCE_GROUPS,
    SIMULATION_REQUIRE_ACKNOWLEDGEMENT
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
# 3A. Custom simulation request schema
# --------------------------------------------------

class SimulationRequestV2(PredictionRequestV2):

    top_k: StrictInt = Field(
        default=DEFAULT_TOP_K,
        ge=1,
        le=5,
        description="Maximum ranked classifications"
    )

    acknowledge_simulation: StrictBool = Field(
        ...,
        description=(
            "Confirmation that all inputs are fictional "
            "and outputs will not be used for medical decisions."
        )
    )

    @field_validator("acknowledge_simulation")
    @classmethod
    def validate_acknowledgement(cls, value):

        if (
            SIMULATION_REQUIRE_ACKNOWLEDGEMENT
            and not value
        ):

            raise ValueError(
                "You must acknowledge the fictional "
                "simulation requirements before continuing."
            )

        return value

    def to_prediction_request(self):

        return PredictionRequestV2.model_validate(
            self.model_dump(
                exclude={"acknowledge_simulation"}
            )
        )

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
                        "E_97": True
                    },
                    "top_k": 5,
                    "acknowledge_simulation": True
                }
            ]
        }
    )


# --------------------------------------------------
# 3B. Custom simulation configuration response
# --------------------------------------------------

class SimulationConfigResponseV2(StrictSchema):

    enabled: bool

    public_demo: bool

    acknowledgement_required: bool

    rate_limit: int = Field(ge=1)

    rate_window_seconds: int = Field(ge=1)

    max_concurrent_requests: int = Field(ge=1)

    max_request_bytes: int = Field(ge=1)

    max_top_k: Literal[5] = 5

    history_enabled: Literal[False] = False

    calibration_enabled: Literal[False] = False

    fictional_inputs_only: Literal[True] = True

    disclaimer: str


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

    from backend.config_v2 import (
        PUBLIC_DEMO,
        ENABLE_CUSTOM_SIMULATION,
        SIMULATION_RATE_LIMIT,
        SIMULATION_RATE_WINDOW_SECONDS,
        SIMULATION_MAX_CONCURRENT_REQUESTS,
        SIMULATION_MAX_REQUEST_BYTES,
        SIMULATION_DISCLAIMER
    )

    print("=" * 60)
    print("MEDPREDICT AI V2 - API SCHEMAS")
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

    def check_invalid(name, schema, payload):

        try:

            schema.model_validate(payload)

            check(name, False)

        except ValidationError:

            check(name, True)

    # ----------------------------------------------
    # Test 1: Valid prediction request
    # ----------------------------------------------

    print("\n1. VALID PREDICTION REQUEST")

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

    check(
        "Valid prediction request",
        request.age == 25
        and request.sex == "M"
    )

    check(
        "Boolean evidence preserved",
        type(request.evidences["E_91"]) is bool
    )

    check(
        "Integer evidence preserved",
        type(request.evidences["E_59"]) is int
    )

    # ----------------------------------------------
    # Test 2: Invalid prediction requests
    # ----------------------------------------------

    print("\n2. INVALID PREDICTION REQUESTS")

    invalid_cases = [

        (
            "Negative age rejected",
            {"age": -5}
        ),

        (
            "Excessive age rejected",
            {"age": 150}
        ),

        (
            "Boolean age rejected",
            {"age": True}
        ),

        (
            "String age rejected",
            {"age": "25"}
        ),

        (
            "Invalid sex rejected",
            {"sex": "INVALID"}
        ),

        (
            "Invalid top_k rejected",
            {"top_k": 100}
        ),

        (
            "String top_k rejected",
            {"top_k": "5"}
        ),

        (
            "Invalid evidence structure rejected",
            {"evidences": ["E_91"]}
        ),

        (
            "Invalid evidence identifier rejected",
            {"evidences": {"fever": True}}
        ),

        (
            "Invalid evidence value rejected",
            {"evidences": {"E_91": 2.5}}
        ),

        (
            "Unexpected field rejected",
            {"save_history": True}
        )
    ]

    for name, changes in invalid_cases:

        check_invalid(
            name,
            PredictionRequestV2,
            {
                **sample,
                **changes
            }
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

    check(
        "Insufficient evidence detected",
        empty_response.status
        == "insufficient_evidence"
    )

    check(
        "Insufficient evidence hides predictions",
        not empty_response.display_predictions
    )

    check(
        "Insufficient evidence skips inference",
        not empty_response.inference_performed
    )

    # ----------------------------------------------
    # Test 4: Actual model response
    # ----------------------------------------------

    print("\n4. ACTUAL MODEL RESPONSE")

    raw_result = guarded_predict_v2(
        **request.model_dump()
    )

    response = (
        PredictionResponseV2.model_validate(
            raw_result
        )
    )

    check(
        "Actual model response validated",
        response.inference_performed
    )

    check(
        "Uncertain result detected",
        response.status == "uncertain"
    )

    check(
        "Uncertain prediction withheld",
        response.prediction is None
    )

    check(
        "Uncertain rankings withheld",
        response.top_predictions == []
    )

    # ----------------------------------------------
    # Test 5: Prediction leakage protection
    # ----------------------------------------------

    print("\n5. PREDICTION LEAKAGE PROTECTION")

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

    check_invalid(
        "Withheld prediction leakage rejected",
        PredictionResponseV2,
        invalid_response
    )

    # ----------------------------------------------
    # Test 6: Evidence catalog
    # ----------------------------------------------

    print("\n6. EVIDENCE CATALOG")

    evidences = get_available_evidences()

    catalog = EvidenceCatalogResponseV2(
        total=len(evidences),
        evidences=evidences
    )

    check(
        "Evidence catalog validated",
        catalog.total == EXPECTED_EVIDENCE_GROUPS
    )

    # ----------------------------------------------
    # Test 7: Disease catalog
    # ----------------------------------------------

    print("\n7. DISEASE CATALOG")

    diseases = get_supported_diseases()

    disease_catalog = DiseaseCatalogResponseV2(
        total=len(diseases),
        diseases=diseases
    )

    check(
        "Disease catalog validated",
        disease_catalog.total == EXPECTED_DISEASES
    )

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

    check(
        "Displayed response validated",
        validated.display_predictions
        and len(validated.top_predictions) == 1
    )

    # ----------------------------------------------
    # Test 9: Valid simulation request
    # ----------------------------------------------

    print("\n9. VALID SIMULATION REQUEST")

    simulation_sample = {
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

    simulation = (
        SimulationRequestV2.model_validate(
            simulation_sample
        )
    )

    check(
        "Valid simulation request",
        simulation.age == 25
        and simulation.acknowledge_simulation
    )

    # ----------------------------------------------
    # Test 10: Prediction compatibility
    # ----------------------------------------------

    print("\n10. SIMULATION COMPATIBILITY")

    converted = simulation.to_prediction_request()

    check(
        "Compatible with prediction request",
        isinstance(
            converted,
            PredictionRequestV2
        )
    )

    check(
        "Acknowledgement excluded from model input",
        "acknowledge_simulation"
        not in converted.model_dump()
    )

    check(
        "Simulation evidence preserved",
        converted.evidences
        == simulation_sample["evidences"]
    )

    original_extended = (
        PredictionRequestV2.model_validate({
            **converted.model_dump(),
            "top_k": 10
        })
    )

    check(
        "Original ranking limit unchanged",
        original_extended.top_k == 10
    )

    # ----------------------------------------------
    # Test 11: Invalid simulation requests
    # ----------------------------------------------

    print("\n11. INVALID SIMULATION REQUESTS")

    simulation_invalid_cases = [

        (
            "Simulation negative age rejected",
            {"age": -1}
        ),

        (
            "Simulation excessive age rejected",
            {"age": 150}
        ),

        (
            "Simulation boolean age rejected",
            {"age": True}
        ),

        (
            "Simulation string age rejected",
            {"age": "25"}
        ),

        (
            "Simulation invalid sex rejected",
            {"sex": "INVALID"}
        ),

        (
            "More than five rankings rejected",
            {"top_k": 6}
        ),

        (
            "Zero rankings rejected",
            {"top_k": 0}
        ),

        (
            "Simulation string top_k rejected",
            {"top_k": "5"}
        ),

        (
            "Simulation invalid evidence ID rejected",
            {"evidences": {"fever": True}}
        ),

        (
            "Simulation invalid evidence value rejected",
            {"evidences": {"E_91": 2.5}}
        ),

        (
            "Simulation invalid evidence structure rejected",
            {"evidences": ["E_91"]}
        ),

        (
            "String acknowledgement rejected",
            {"acknowledge_simulation": "true"}
        ),

        (
            "Numeric acknowledgement rejected",
            {"acknowledge_simulation": 1}
        ),

        (
            "Patient name field rejected",
            {"patient_name": "Example"}
        ),

        (
            "Email field rejected",
            {"email": "example@example.com"}
        ),

        (
            "Phone number field rejected",
            {"phone": "0000000000"}
        ),

        (
            "History storage request rejected",
            {"save_history": True}
        )
    ]

    if SIMULATION_REQUIRE_ACKNOWLEDGEMENT:

        simulation_invalid_cases.append(
            (
                "False acknowledgement rejected",
                {"acknowledge_simulation": False}
            )
        )

    for name, changes in simulation_invalid_cases:

        check_invalid(
            name,
            SimulationRequestV2,
            {
                **simulation_sample,
                **changes
            }
        )

    missing_acknowledgement = (
        simulation_sample.copy()
    )

    missing_acknowledgement.pop(
        "acknowledge_simulation"
    )

    check_invalid(
        "Missing acknowledgement rejected",
        SimulationRequestV2,
        missing_acknowledgement
    )

    # ----------------------------------------------
    # Test 12: Simulation configuration response
    # ----------------------------------------------

    print("\n12. SIMULATION CONFIGURATION")

    configuration = SimulationConfigResponseV2(
        enabled=ENABLE_CUSTOM_SIMULATION,
        public_demo=PUBLIC_DEMO,
        acknowledgement_required=(
            SIMULATION_REQUIRE_ACKNOWLEDGEMENT
        ),
        rate_limit=SIMULATION_RATE_LIMIT,
        rate_window_seconds=(
            SIMULATION_RATE_WINDOW_SECONDS
        ),
        max_concurrent_requests=(
            SIMULATION_MAX_CONCURRENT_REQUESTS
        ),
        max_request_bytes=(
            SIMULATION_MAX_REQUEST_BYTES
        ),
        disclaimer=SIMULATION_DISCLAIMER
    )

    check(
        "Simulation configuration validated",
        configuration.max_top_k == 5
    )

    check(
        "History storage disabled",
        configuration.history_enabled is False
    )

    check(
        "Calibration disabled",
        configuration.calibration_enabled is False
    )

    check(
        "Fictional input policy enabled",
        configuration.fictional_inputs_only is True
    )

    check(
        "Acknowledgement policy enabled",
        configuration.acknowledgement_required
        is True
    )

    print(
        "\nSimulation configuration:"
    )

    print(
        configuration.model_dump_json(
            indent=2
        )
    )

    # ----------------------------------------------
    # Final summary
    # ----------------------------------------------

    total = passed + failed

    success_rate = (
        passed / total * 100
        if total else 0
    )

    print("\n" + "=" * 60)
    print("FINAL API SCHEMA TEST SUMMARY")
    print("=" * 60)

    print(f"Total tests : {total}")
    print(f"Passed      : {passed}")
    print(f"Failed      : {failed}")
    print(f"Success rate: {success_rate:.2f}%")

    print("\nPydantic schema validation: ENABLED")

    print(
        "Custom simulation enabled:",
        ENABLE_CUSTOM_SIMULATION
    )

    print(
        "Prediction history storage: NOT INCLUDED"
    )

    print("Existing V1 API: UNCHANGED")

    print("=" * 60)

    if failed == 0:

        print("ALL API SCHEMA TESTS PASSED")

    else:

        print("SOME API SCHEMA TESTS FAILED")

        raise SystemExit(1)

    print("=" * 60)
