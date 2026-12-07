
import json
import math
import joblib
import numpy as np

from functools import lru_cache

from backend.config_v2 import (
    EVIDENCE_METADATA_PATH,
    VECTORIZER_PATH,
    EXPECTED_FEATURES,
    EXPECTED_EVIDENCE_GROUPS,
    MIN_AGE,
    MAX_AGE
)


# --------------------------------------------------
# 1. Load evidence metadata
# --------------------------------------------------

@lru_cache(maxsize=1)
def load_evidence_metadata():

    with open(
        EVIDENCE_METADATA_PATH,
        "r",
        encoding="utf-8"
    ) as file:

        metadata = json.load(file)

    if len(metadata) != EXPECTED_EVIDENCE_GROUPS:

        raise ValueError(
            "Unexpected evidence category count."
        )

    return metadata


# --------------------------------------------------
# 2. Load existing fitted vectorizer
# --------------------------------------------------

@lru_cache(maxsize=1)
def load_vectorizer():

    vectorizer = joblib.load(
        VECTORIZER_PATH
    )

    feature_names = (
        vectorizer.get_feature_names_out()
    )

    if len(feature_names) != EXPECTED_FEATURES:

        raise ValueError(
            "Unexpected feature count."
        )

    return vectorizer


@lru_cache(maxsize=1)
def get_feature_names():

    return frozenset(
        load_vectorizer()
        .get_feature_names_out()
        .tolist()
    )


# --------------------------------------------------
# 3. Convert metadata into frontend-friendly format
# --------------------------------------------------

def get_available_evidences():

    metadata = load_evidence_metadata()

    feature_names = get_feature_names()

    evidence_list = []

    for evidence_id, details in metadata.items():

        evidence_type = details["data_type"]

        if evidence_type not in ["B", "C", "M"]:

            raise ValueError(
                f"Unsupported type: {evidence_type}"
            )

        options = []

        value_meanings = (
            details.get("value_meaning") or {}
        )

        if evidence_type == "B":

            options = [

                {
                    "value": True,
                    "label": "Yes",
                    "supported": (
                        evidence_id in feature_names
                    )
                },

                {
                    "value": False,
                    "label": "No",
                    "supported": True
                }
            ]

        else:

            for value in details.get(
                "possible-values", []
            ):

                meaning = value_meanings.get(
                    str(value), {}
                )

                label = (
                    meaning.get("en")
                    or str(value)
                )

                feature = (
                    f"{evidence_id}_{value}"
                )

                options.append({

                    "value": value,

                    "label": label,

                    "supported": (
                        feature in feature_names
                    )
                })

        evidence_list.append({

            "id": evidence_id,

            "question": (
                details.get("question_en")
                or evidence_id
            ),

            "type": evidence_type,

            "code_question": details.get(
                "code_question",
                evidence_id
            ),

            "is_antecedent": bool(
                details.get(
                    "is_antecedent",
                    False
                )
            ),

            "default_value": details.get(
                "default_value"
            ),

            "options": options,

            "supported": any(
                option["supported"]
                for option in options
                if option["value"] is not False
            )
        })

    return sorted(

        evidence_list,

        key=lambda item: (
            item["is_antecedent"],
            item["question"].lower()
        )
    )


# --------------------------------------------------
# 4. Validate age
# --------------------------------------------------

def validate_age(age):

    if isinstance(age, bool):

        raise ValueError(
            "Age must be a number."
        )

    try:

        age = float(age)

    except (TypeError, ValueError):

        raise ValueError(
            "Age must be a valid number."
        )

    if not math.isfinite(age):

        raise ValueError(
            "Age must be finite."
        )

    if not MIN_AGE <= age <= MAX_AGE:

        raise ValueError(
            f"Age must be between "
            f"{MIN_AGE} and {MAX_AGE}."
        )

    return age


# --------------------------------------------------
# 5. Validate sex
# --------------------------------------------------

def validate_sex(sex):

    if not isinstance(sex, str):

        raise ValueError(
            "Sex must be M or F."
        )

    sex = sex.strip().upper()

    aliases = {

        "M": "M",

        "MALE": "M",

        "F": "F",

        "FEMALE": "F"
    }

    if sex not in aliases:

        raise ValueError(
            "The dataset supports M and F "
            "sex categories only."
        )

    return aliases[sex]


# --------------------------------------------------
# 6. Validate categorical values
# --------------------------------------------------

def normalize_value(
    evidence_id,
    value,
    details
):

    if type(value) not in (str, int):

        raise ValueError(
            f"Invalid value type for {evidence_id}."
        )

    allowed_values = {

        str(item): item

        for item in details.get(
            "possible-values", []
        )
    }

    value_key = str(value).strip()

    if value_key not in allowed_values:

        raise ValueError(
            f"Invalid value '{value}' "
            f"for {evidence_id}."
        )

    return allowed_values[value_key]


# --------------------------------------------------
# 7. Encode user evidence
# --------------------------------------------------

def encode_evidence(age, sex, evidences):

    age = validate_age(age)

    sex = validate_sex(sex)

    if not isinstance(evidences, dict):

        raise ValueError(
            "Evidences must be a dictionary."
        )

    metadata = load_evidence_metadata()

    feature_names = get_feature_names()

    features = {

        "AGE": age,

        f"SEX_{sex}": 1.0
    }

    if f"SEX_{sex}" not in feature_names:

        raise ValueError(
            "Unsupported sex feature."
        )

    answered_count = 0

    active_evidence_count = 0

    negative_binary_count = 0

    active_evidence_ids = []

    unsupported_features = []

    def add_feature(feature):

        if feature not in feature_names:

            unsupported_features.append(
                feature
            )

            return False

        features[feature] = 1.0

        return True

    for evidence_id, value in evidences.items():

        # Validate evidence identifier.

        if evidence_id not in metadata:

            raise ValueError(
                f"Unknown evidence: {evidence_id}"
            )

        # Null represents unanswered evidence.

        if value is None:

            continue

        details = metadata[evidence_id]

        evidence_type = details["data_type"]

        # ------------------------------------------
        # Binary evidence
        # ------------------------------------------

        if evidence_type == "B":

            if type(value) is not bool:

                raise ValueError(
                    f"{evidence_id} requires "
                    "True or False."
                )

            answered_count += 1

            if value:

                if add_feature(evidence_id):

                    active_evidence_count += 1

                    active_evidence_ids.append(
                        evidence_id
                    )

            else:

                negative_binary_count += 1

        # ------------------------------------------
        # Categorical evidence
        # ------------------------------------------

        elif evidence_type == "C":

            normalized = normalize_value(
                evidence_id,
                value,
                details
            )

            answered_count += 1

            feature = (
                f"{evidence_id}_{normalized}"
            )

            if add_feature(feature):

                active_evidence_count += 1

                active_evidence_ids.append(
                    evidence_id
                )

        # ------------------------------------------
        # Multiple-choice evidence
        # ------------------------------------------

        elif evidence_type == "M":

            if not isinstance(value, list):

                raise ValueError(
                    f"{evidence_id} requires "
                    "a list of selected values."
                )

            if not value:

                continue

            normalized_values = [

                normalize_value(
                    evidence_id,
                    item,
                    details
                )

                for item in value
            ]

            # Remove duplicate selections.

            normalized_values = list(
                dict.fromkeys(
                    normalized_values
                )
            )

            # Prevent contradictory pain locations.

            if (
                evidence_id == "E_55"
                and "V_123" in normalized_values
                and len(normalized_values) > 1
            ):

                raise ValueError(
                    "Cannot select 'nowhere' "
                    "with other pain locations."
                )

            answered_count += 1

            group_encoded = False

            for item in normalized_values:

                feature = (
                    f"{evidence_id}_{item}"
                )

                if add_feature(feature):

                    group_encoded = True

            if group_encoded:

                active_evidence_count += 1

                active_evidence_ids.append(
                    evidence_id
                )

        else:

            raise ValueError(
                f"Unsupported evidence type: "
                f"{evidence_type}"
            )

    # Do not silently discard unsupported selections.

    if unsupported_features:

        raise ValueError(

            "Selected evidence values were not "
            "represented in the training features: "

            + ", ".join(
                sorted(set(unsupported_features))
            )
        )

    # ----------------------------------------------
    # Generate model input matrix
    # ----------------------------------------------

    vectorizer = load_vectorizer()

    X = vectorizer.transform(
        [features]
    ).astype(
        np.float32
    ).tocsr()

    X.eliminate_zeros()

    if X.shape != (1, EXPECTED_FEATURES):

        raise ValueError(
            f"Unexpected matrix shape: {X.shape}"
        )

    if not np.isfinite(X.data).all():

        raise ValueError(
            "Encoded features contain "
            "invalid numerical values."
        )

    information = {

        "age": age,

        "sex": sex,

        "answered_evidences": answered_count,

        "active_evidence_groups":
            active_evidence_count,

        "negative_binary_answers":
            negative_binary_count,

        "active_evidence_ids":
            active_evidence_ids,

        "encoded_features":
            EXPECTED_FEATURES,

        "nonzero_features":
            int(X.nnz),

        "unsupported_features":
            unsupported_features
    }

    return X, information


# --------------------------------------------------
# 8. Get readable encoded features for debugging
# --------------------------------------------------

def get_encoded_feature_values(X):

    feature_names = (
        load_vectorizer()
        .get_feature_names_out()
    )

    X = X.tocsr()

    return {

        str(feature_names[index]): float(value)

        for index, value in zip(
            X.indices,
            X.data
        )
    }


# --------------------------------------------------
# 9. Test the evidence encoder
# --------------------------------------------------

if __name__ == "__main__":

    print("=" * 60)
    print("MEDPREDICT AI V2 - EVIDENCE ENCODER")
    print("=" * 60)

    evidence_list = get_available_evidences()

    print("\n1. METADATA SUMMARY")

    print(
        "Total evidence categories:",
        len(evidence_list)
    )

    for evidence_type in ["B", "C", "M"]:

        count = sum(

            item["type"] == evidence_type

            for item in evidence_list
        )

        print(
            f"Type {evidence_type}: {count}"
        )

    print(
        "Symptoms:",
        sum(
            not item["is_antecedent"]
            for item in evidence_list
        )
    )

    print(
        "Antecedents:",
        sum(
            item["is_antecedent"]
            for item in evidence_list
        )
    )

    print("\n2. VALID ENCODING TEST")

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

    X, information = encode_evidence(

        age=25,

        sex="M",

        evidences=sample_evidences
    )

    print("\nInput evidence:")

    print(
        json.dumps(
            sample_evidences,
            indent=2
        )
    )

    print("\nEncoding information:")

    print(
        json.dumps(
            information,
            indent=2
        )
    )

    print("\nEncoded feature values:")

    encoded = get_encoded_feature_values(X)

    for name, value in encoded.items():

        print(f"{name}: {value}")

    print("\nMatrix shape:", X.shape)

    print("Matrix dtype:", X.dtype)

    print("Nonzero features:", X.nnz)

    expected = {

        "AGE": 25.0,

        "SEX_M": 1.0,

        "E_91": 1.0,

        "E_201": 1.0,

        "E_97": 1.0,

        "E_59_4": 1.0,

        "E_55_V_89": 1.0,

        "E_55_V_108": 1.0
    }

    assert encoded == expected

    assert information[
        "active_evidence_groups"
    ] == 5

    print("\nValid encoding test: PASSED")

    # ----------------------------------------------
    # Test negative and unanswered evidence
    # ----------------------------------------------

    print("\n3. NEGATIVE AND UNKNOWN EVIDENCE TEST")

    X_negative, negative_info = encode_evidence(

        age=25,

        sex="F",

        evidences={

            "E_91": False,

            "E_201": None
        }
    )

    negative_features = (
        get_encoded_feature_values(
            X_negative
        )
    )

    assert "E_91" not in negative_features

    assert "E_201" not in negative_features

    assert negative_info[
        "answered_evidences"
    ] == 1

    assert negative_info[
        "negative_binary_answers"
    ] == 1

    print(
        "Negative and unknown evidence: PASSED"
    )

    # ----------------------------------------------
    # Test invalid inputs
    # ----------------------------------------------

    print("\n4. INPUT VALIDATION TESTS")

    invalid_cases = [

        (
            "Invalid age",
            -5,
            "M",
            {"E_91": True}
        ),

        (
            "Invalid sex",
            25,
            "INVALID",
            {"E_91": True}
        ),

        (
            "Unknown evidence",
            25,
            "M",
            {"E_9999": True}
        ),

        (
            "Invalid binary value",
            25,
            "M",
            {"E_91": "maybe"}
        ),

        (
            "Invalid categorical value",
            25,
            "M",
            {"E_59": 99}
        ),

        (
            "Invalid multiple-choice value",
            25,
            "M",
            {"E_55": ["INVALID"]}
        ),

        (
            "Invalid multiple-choice format",
            25,
            "M",
            {"E_55": "V_89"}
        ),

        (
            "Contradictory pain locations",
            25,
            "M",
            {"E_55": ["V_123", "V_89"]}
        )
    ]

    passed = 0

    for name, age, sex, evidences in invalid_cases:

        try:

            encode_evidence(
                age,
                sex,
                evidences
            )

        except ValueError as error:

            print(
                f"{name}: PASSED"
            )

            print(
                f"  Reason: {error}"
            )

            passed += 1

        else:

            raise AssertionError(
                f"{name}: FAILED"
            )

    print("\n" + "=" * 60)
    print("FINAL EVIDENCE ENCODER SUMMARY")
    print("=" * 60)

    print(
        "Evidence categories:",
        len(evidence_list)
    )

    print(
        "Encoded features:",
        X.shape[1]
    )

    print(
        "Valid encoding test: PASSED"
    )

    print(
        "Negative and unknown test: PASSED"
    )

    print(
        f"Invalid input tests: "
        f"{passed}/{len(invalid_cases)} passed"
    )

    print("\nExisting vectorizer reused.")

    print("No model retraining performed.")

    print("No automatic default values inserted.")

    print("\n" + "=" * 60)
    print("EVIDENCE ENCODER COMPLETED")
    print("=" * 60)
