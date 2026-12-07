
import json
import time
import joblib
import numpy as np
import pandas as pd

from functools import lru_cache
from threading import Lock

from backend.config_v2 import (
    MODEL_FILES,
    LABEL_ENCODER_PATH,
    ENSEMBLE_CONFIG_PATH,
    EXPECTED_FEATURES,
    EXPECTED_DISEASES,
    DEFAULT_TOP_K,
    MODEL_VERSION,
    PRIMARY_MODEL,
    MEDICAL_DISCLAIMER,
    EVIDENCE_WARNING,
    validate_assets
)

from backend.evidence_v2 import (
    encode_evidence,
    load_vectorizer
)


# --------------------------------------------------
# 1. Prediction engine lock
# --------------------------------------------------

prediction_lock = Lock()


# --------------------------------------------------
# 2. Load label encoder
# --------------------------------------------------

@lru_cache(maxsize=1)
def load_label_encoder():

    encoder = joblib.load(
        LABEL_ENCODER_PATH
    )

    if len(encoder.classes_) != EXPECTED_DISEASES:

        raise ValueError(
            "Unexpected disease category count."
        )

    return encoder


# --------------------------------------------------
# 3. Load ensemble configuration
# --------------------------------------------------

@lru_cache(maxsize=1)
def load_ensemble_config():

    with open(
        ENSEMBLE_CONFIG_PATH,
        "r",
        encoding="utf-8"
    ) as file:

        config = json.load(file)

    model_names = config["models"]

    weights = np.asarray(
        config["weights"],
        dtype=np.float64
    )

    if len(model_names) != 5:

        raise ValueError(
            "Expected five ensemble models."
        )

    if len(set(model_names)) != len(model_names):

        raise ValueError(
            "Duplicate ensemble models."
        )

    if len(model_names) != len(weights):

        raise ValueError(
            "Model and weight counts do not match."
        )

    if not np.isfinite(weights).all():

        raise ValueError(
            "Invalid ensemble weights."
        )

    if np.any(weights < 0):

        raise ValueError(
            "Negative ensemble weights."
        )

    if not np.isclose(weights.sum(), 1.0):

        raise ValueError(
            "Ensemble weights must sum to 1."
        )

    for model_name in model_names:

        if model_name not in MODEL_FILES:

            raise ValueError(
                f"Unknown ensemble model: "
                f"{model_name}"
            )

    encoder = load_label_encoder()

    if config["classes"] != encoder.classes_.tolist():

        raise ValueError(
            "Ensemble disease ordering mismatch."
        )

    return config


# --------------------------------------------------
# 4. Load trained models
# --------------------------------------------------

@lru_cache(maxsize=1)
def load_models():

    validate_assets()

    config = load_ensemble_config()

    expected_classes = np.arange(
        EXPECTED_DISEASES
    )

    models = {}

    for model_name in config["models"]:

        model_path = MODEL_FILES[model_name]

        model = joblib.load(
            model_path
        )

        if not hasattr(
            model,
            "predict_proba"
        ):

            raise ValueError(
                f"{model_name} does not support "
                "probability prediction."
            )

        if not np.array_equal(
            model.classes_,
            expected_classes
        ):

            raise ValueError(
                f"Class ordering mismatch: "
                f"{model_name}"
            )

        if getattr(
            model,
            "n_features_in_",
            None
        ) != EXPECTED_FEATURES:

            raise ValueError(
                f"Feature count mismatch: "
                f"{model_name}"
            )

        # Limit inference threads for deployment.
        if hasattr(model, "n_jobs"):

            model.set_params(n_jobs=1)

        models[model_name] = model

    return models


# --------------------------------------------------
# 5. Initialize prediction engine
# --------------------------------------------------

def initialize_prediction_engine():

    start_time = time.perf_counter()

    with prediction_lock:

        vectorizer = load_vectorizer()

        encoder = load_label_encoder()

        config = load_ensemble_config()

        models = load_models()

    return {

        "status": "ready",

        "model_version": MODEL_VERSION,

        "primary_model": PRIMARY_MODEL,

        "loaded_models": len(models),

        "model_names": config["models"],

        "weights": config["weights"],

        "features": len(
            vectorizer.get_feature_names_out()
        ),

        "diseases": len(
            encoder.classes_
        ),

        "initialization_time_ms": round(
            (
                time.perf_counter()
                - start_time
            ) * 1000,
            3
        )
    }


# --------------------------------------------------
# 6. Prepare model-specific input
# --------------------------------------------------

def prepare_model_input(model_name, X):

    if model_name in [

        "LightGBM",

        "Tuned LightGBM"

    ]:

        feature_names = (
            load_vectorizer()
            .get_feature_names_out()
        )

        return pd.DataFrame(

            X.toarray().astype(
                np.float32,
                copy=False
            ),

            columns=feature_names
        )

    # Logistic Regression and Random Forest
    # accept the sparse feature matrix.

    return X


# --------------------------------------------------
# 7. Validate model probabilities
# --------------------------------------------------

def validate_probabilities(
    probabilities,
    expected_rows
):

    probabilities = np.asarray(

        probabilities,

        dtype=np.float64
    )

    expected_shape = (

        expected_rows,

        EXPECTED_DISEASES
    )

    if probabilities.shape != expected_shape:

        raise ValueError(
            "Unexpected probability shape: "
            f"{probabilities.shape}"
        )

    if not np.isfinite(
        probabilities
    ).all():

        raise ValueError(
            "Non-finite model probabilities."
        )

    if np.any(probabilities < 0):

        raise ValueError(
            "Negative model probabilities."
        )

    row_sums = probabilities.sum(

        axis=1,

        keepdims=True
    )

    if not np.allclose(
        row_sums,
        1.0,
        atol=1e-6
    ):

        raise ValueError(
            "Model probabilities do not sum to 1."
        )

    return probabilities / row_sums


# --------------------------------------------------
# 8. Generate ensemble probabilities
# --------------------------------------------------

def predict_ensemble_probabilities(X):

    if X.shape[1] != EXPECTED_FEATURES:

        raise ValueError(
            "Incorrect input feature count."
        )

    start_time = time.perf_counter()

    with prediction_lock:

        models = load_models()

        config = load_ensemble_config()

        combined = np.zeros(

            (
                X.shape[0],
                EXPECTED_DISEASES
            ),

            dtype=np.float64
        )

        individual_predictions = {}

        for model_name, weight in zip(

            config["models"],

            config["weights"]
        ):

            model = models[model_name]

            model_input = prepare_model_input(

                model_name,

                X
            )

            probabilities = model.predict_proba(

                model_input
            )

            probabilities = validate_probabilities(

                probabilities,

                X.shape[0]
            )

            combined += (

                float(weight) * probabilities
            )

            individual_predictions[
                model_name
            ] = probabilities

        combined = validate_probabilities(

            combined,

            X.shape[0]
        )

    inference_time_ms = (

        time.perf_counter() - start_time

    ) * 1000

    return (

        combined,

        individual_predictions,

        inference_time_ms
    )


# --------------------------------------------------
# 9. Generate ranked predictions
# --------------------------------------------------

def get_ranked_predictions(
    probabilities,
    top_k=DEFAULT_TOP_K
):

    if type(top_k) is not int:

        raise ValueError(
            "top_k must be an integer."
        )

    if not 1 <= top_k <= EXPECTED_DISEASES:

        raise ValueError(
            f"top_k must be between "
            f"1 and {EXPECTED_DISEASES}."
        )

    probabilities = np.asarray(

        probabilities,

        dtype=np.float64
    )

    if probabilities.shape != (
        EXPECTED_DISEASES,
    ):

        raise ValueError(
            "Invalid prediction score dimensions."
        )

    encoder = load_label_encoder()

    ranked_indices = np.argsort(

        -probabilities,

        kind="stable"

    )[:top_k]

    predictions = []

    for rank, index in enumerate(

        ranked_indices,

        start=1
    ):

        predictions.append({

            "rank": rank,

            "disease": str(
                encoder.classes_[index]
            ),

            "score": round(

                float(probabilities[index]) * 100,

                4
            )
        })

    return predictions


# --------------------------------------------------
# 10. Calculate model agreement
# --------------------------------------------------

def calculate_model_agreement(
    ensemble_probabilities,
    individual_predictions
):

    encoder = load_label_encoder()

    ensemble_index = int(

        np.argmax(
            ensemble_probabilities[0]
        )
    )

    model_predictions = []

    agreeing_models = 0

    for name, probabilities in (

        individual_predictions.items()
    ):

        predicted_index = int(

            np.argmax(probabilities[0])
        )

        agrees = (

            predicted_index == ensemble_index
        )

        if agrees:

            agreeing_models += 1

        model_predictions.append({

            "model": name,

            "prediction": str(

                encoder.classes_[
                    predicted_index
                ]
            ),

            "score": round(

                float(
                    probabilities[0][
                        predicted_index
                    ]
                ) * 100,

                4
            ),

            "agrees_with_ensemble": agrees
        })

    total_models = len(
        individual_predictions
    )

    return {

        "agreeing_models": agreeing_models,

        "total_models": total_models,

        "agreement_percentage": round(

            agreeing_models / total_models * 100,

            2
        ),

        "individual_predictions":
            model_predictions
    }


# --------------------------------------------------
# 11. Main prediction function
# --------------------------------------------------

def predict_disease_v2(
    age,
    sex,
    evidences,
    top_k=DEFAULT_TOP_K
):

    start_time = time.perf_counter()

    if type(top_k) is not int:

        raise ValueError(
            "top_k must be an integer."
        )

    if not 1 <= top_k <= EXPECTED_DISEASES:

        raise ValueError(
            "Invalid top_k value."
        )

    # Encode user evidence.

    X, evidence_information = encode_evidence(

        age,

        sex,

        evidences
    )

    # Prevent prediction using demographics alone.

    if evidence_information[
        "active_evidence_groups"
    ] == 0:

        raise ValueError(
            "No active evidence was provided. "
            "Age and sex alone are insufficient."
        )

    # Generate ensemble probabilities.

    (
        probabilities,
        individual_predictions,
        inference_time_ms

    ) = predict_ensemble_probabilities(X)

    # Calibration intentionally disabled.

    ranked_predictions = get_ranked_predictions(

        probabilities[0],

        top_k
    )

    agreement = calculate_model_agreement(

        probabilities,

        individual_predictions
    )

    sorted_scores = np.sort(

        probabilities[0]

    )[::-1]

    score_margin = float(

        sorted_scores[0] - sorted_scores[1]
    )

    entropy = -np.sum(

        probabilities[0]

        * np.log(

            np.clip(
                probabilities[0],
                1e-15,
                1.0
            )
        )
    )

    normalized_entropy = float(

        entropy / np.log(
            EXPECTED_DISEASES
        )
    )

    total_time_ms = (

        time.perf_counter() - start_time

    ) * 1000

    return {

        "model_version": MODEL_VERSION,

        "model": PRIMARY_MODEL,

        "prediction":
            ranked_predictions[0]["disease"],

        "top_predictions":
            ranked_predictions,

        "score_type":
            "Uncalibrated model score",

        "calibrated": False,

        "evidence_information":
            evidence_information,

        "model_agreement":
            agreement,

        "uncertainty": {

            "top_score_margin": round(

                score_margin * 100,

                4
            ),

            "normalized_entropy": round(

                normalized_entropy,

                6
            )
        },

        "inference_time_ms": round(

            inference_time_ms,

            3
        ),

        "total_time_ms": round(

            total_time_ms,

            3
        ),

        "warning": EVIDENCE_WARNING,

        "disclaimer": MEDICAL_DISCLAIMER
    }


# --------------------------------------------------
# 12. Supported disease categories
# --------------------------------------------------

def get_supported_diseases():

    return [

        str(disease)

        for disease in
        load_label_encoder().classes_
    ]


# --------------------------------------------------
# 13. Test prediction engine
# --------------------------------------------------

if __name__ == "__main__":

    print("=" * 60)
    print("MEDPREDICT AI V2 - PREDICTION ENGINE")
    print("=" * 60)

    # ----------------------------------------------
    # Initialize models
    # ----------------------------------------------

    print("\n1. INITIALIZING ENSEMBLE MODELS")

    initialization = (

        initialize_prediction_engine()
    )

    print(

        json.dumps(

            initialization,

            indent=2
        )
    )

    print("\nModel loading: PASSED")

    # ----------------------------------------------
    # Generate a sample prediction
    # ----------------------------------------------

    print("\n2. SAMPLE PREDICTION TEST")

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

    result = predict_disease_v2(

        age=25,

        sex="M",

        evidences=sample_evidences,

        top_k=5
    )

    print("\nPrediction:")

    print(result["prediction"])

    print("\nTop-5 model predictions:")

    for prediction in result[
        "top_predictions"
    ]:

        print(

            f'{prediction["rank"]}. '

            f'{prediction["disease"]}: '

            f'{prediction["score"]:.4f}%'
        )

    print("\nIndividual model predictions:")

    for item in result[
        "model_agreement"
    ][
        "individual_predictions"
    ]:

        print(

            f'{item["model"]}: '

            f'{item["prediction"]} '

            f'({item["score"]:.4f}%)'
        )

    print(

        "\nModel agreement:",

        result["model_agreement"][
            "agreement_percentage"
        ],

        "%"
    )

    print("\nUncertainty indicators:")

    print(

        json.dumps(

            result["uncertainty"],

            indent=2
        )
    )

    print(

        "\nInference time:",

        result["inference_time_ms"],

        "ms"
    )

    print(

        "Total prediction time:",

        result["total_time_ms"],

        "ms"
    )

    assert len(
        result["top_predictions"]
    ) == 5

    assert result["prediction"] == result[
        "top_predictions"
    ][0]["disease"]

    print("\nSample prediction: PASSED")

    # ----------------------------------------------
    # Validate probability distribution
    # ----------------------------------------------

    print("\n3. PROBABILITY VALIDATION")

    X, _ = encode_evidence(

        25,

        "M",

        sample_evidences
    )

    probabilities, individual, _ = (

        predict_ensemble_probabilities(X)
    )

    print(

        "Probability shape:",

        probabilities.shape
    )

    print(

        "Probability sum:",

        probabilities.sum()
    )

    print(

        "Minimum probability:",

        probabilities.min()
    )

    print(

        "Maximum probability:",

        probabilities.max()
    )

    assert probabilities.shape == (1, 49)

    assert np.isclose(
        probabilities.sum(),
        1.0
    )

    assert len(individual) == 5

    print("\nProbability validation: PASSED")

    # ----------------------------------------------
    # Verify repeatability
    # ----------------------------------------------

    print("\n4. REPEATABILITY TEST")

    repeated, _, _ = (

        predict_ensemble_probabilities(X)
    )

    assert np.allclose(

        probabilities,

        repeated,

        rtol=1e-7,

        atol=1e-9
    )

    print("Repeatability test: PASSED")

    # ----------------------------------------------
    # Invalid prediction inputs
    # ----------------------------------------------

    print("\n5. INVALID INPUT TESTS")

    invalid_cases = [

        (
            "Empty evidence",
            25,
            "M",
            {},
            5
        ),

        (
            "Negative evidence only",
            25,
            "M",
            {"E_91": False},
            5
        ),

        (
            "Invalid age",
            -10,
            "M",
            {"E_91": True},
            5
        ),

        (
            "Invalid top_k",
            25,
            "M",
            {"E_91": True},
            100
        ),

        (
            "Unknown evidence",
            25,
            "M",
            {"E_9999": True},
            5
        )
    ]

    passed = 0

    for name, age, sex, evidences, top_k in (

        invalid_cases
    ):

        try:

            predict_disease_v2(

                age,

                sex,

                evidences,

                top_k
            )

        except ValueError as error:

            print(f"{name}: PASSED")

            print(f"  Reason: {error}")

            passed += 1

        else:

            raise AssertionError(

                f"{name}: FAILED"
            )

    # ----------------------------------------------
    # Final summary
    # ----------------------------------------------

    print("\n" + "=" * 60)
    print("FINAL PREDICTION ENGINE SUMMARY")
    print("=" * 60)

    print("Models loaded:", len(load_models()))

    print(

        "Supported diseases:",

        len(get_supported_diseases())
    )

    print("Encoded features:", EXPECTED_FEATURES)

    print("Model loading: PASSED")

    print("Sample prediction: PASSED")

    print("Probability validation: PASSED")

    print("Repeatability test: PASSED")

    print(

        f"Invalid input tests: "

        f"{passed}/{len(invalid_cases)} passed"
    )

    print("\nCalibration enabled: False")

    print("No models were retrained.")

    print("No predictions were saved to the database.")

    print("Clinical reliability is not established.")

    print("\n" + "=" * 60)
    print("PREDICTION ENGINE COMPLETED")
    print("=" * 60)
