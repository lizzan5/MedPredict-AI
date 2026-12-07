
import ast
import json
import urllib.request
from pathlib import Path

import pandas as pd


BASE_DIR = Path(__file__).resolve().parents[1]

DATASET_DIR = BASE_DIR / "dataset" / "ddxplus"

API_URL = "http://127.0.0.1:8000/api/v2/predict"


# Load validation records

df = pd.read_csv(
    DATASET_DIR / "release_validate_patients.csv",
    nrows=20000
)

with open(
    DATASET_DIR / "release_evidences.json",
    encoding="utf-8"
) as file:
    metadata = json.load(file)


def convert_evidences(raw_evidences):

    evidences = {}

    for item in ast.literal_eval(raw_evidences):

        evidence_id, separator, raw_value = (
            item.partition("_@_")
        )

        info = metadata.get(evidence_id)

        if info is None:
            continue

        evidence_type = info["data_type"]

        if evidence_type == "B":
            evidences[evidence_id] = True
            continue

        if not separator:
            continue

        possible_values = info.get(
            "possible-values", []
        )

        value = next(
            (
                option
                for option in possible_values
                if str(option) == raw_value
            ),
            None
        )

        if value is None:
            continue

        if evidence_type == "C":
            evidences[evidence_id] = value

        elif evidence_type == "M":
            values = evidences.setdefault(
                evidence_id, []
            )

            if value not in values:
                values.append(value)

    return evidences


def run_prediction(payload):

    request = urllib.request.Request(
        API_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json"
        },
        method="POST"
    )

    with urllib.request.urlopen(
        request,
        timeout=60
    ) as response:

        return json.loads(response.read())


print("=" * 65)
print("MEDPREDICT AI V2 - ACCEPTED RESULT TEST")
print("=" * 65)


found = False

sample = df.sample(
    n=min(100, len(df)),
    random_state=42
)


for index, row in sample.iterrows():

    try:

        evidences = convert_evidences(
            row["EVIDENCES"]
        )

        payload = {
            "age": int(row["AGE"]),
            "sex": str(row["SEX"]),
            "evidences": evidences,
            "top_k": 5
        }

        response = run_prediction(payload)

        if (
            response.get("status") != "thresholds_met"
            or response.get("display_predictions") is not True
            or response.get("inference_performed") is not True
            or not response.get("top_predictions")
        ):
            continue

        print("\nACCEPTED TEST CASE FOUND")
        print("-" * 65)

        print("Dataset row:", index)
        print("Age:", payload["age"])
        print("Sex:", payload["sex"])
        print("Dataset pathology:", row["PATHOLOGY"])
        print("Model prediction:", response["prediction"])

        print("\nEVIDENCE TO ENTER IN THE FRONTEND")
        print("-" * 65)

        for evidence_id, value in evidences.items():

            info = metadata[evidence_id]

            question = info.get(
                "question_en", evidence_id
            )

            meanings = info.get(
                "value_meaning", {}
            )

            def get_label(option):

                meaning = meanings.get(
                    str(option), {}
                )

                if isinstance(meaning, dict):
                    return meaning.get(
                        "en", str(option)
                    )

                return str(option)

            if isinstance(value, list):

                display_value = ", ".join(
                    get_label(option)
                    for option in value
                )

            elif value is True:
                display_value = "Yes"

            else:
                display_value = get_label(value)

            print(
                f"{evidence_id}: "
                f"{question} -> {display_value}"
            )

        print("\nTOP PREDICTIONS")
        print("-" * 65)

        for item in response["top_predictions"]:

            print(
                f"{item['rank']}. "
                f"{item['disease']} - "
                f"{item['score']:.2f}%"
            )

        print("\nUNCERTAINTY ASSESSMENT")
        print("-" * 65)

        assessment = response.get(
            "uncertainty_assessment", {}
        ) or {}

        for name, check in assessment.get(
            "checks", {}
        ).items():

            status = (
                "PASS"
                if check["passed"]
                else "FAIL"
            )

            print(
                f"{name}: "
                f"{check['value']} "
                f"[{status}]"
            )

        output_dir = (
            BASE_DIR
            / "experiments"
            / "outputs"
            / "frontend_testing"
        )

        output_dir.mkdir(
            parents=True,
            exist_ok=True
        )

        with open(
            output_dir / "accepted_test_case.json",
            "w",
            encoding="utf-8"
        ) as file:

            json.dump(
                {
                    "payload": payload,
                    "response": response,
                    "expected_pathology": str(
                        row["PATHOLOGY"]
                    )
                },
                file,
                indent=4
            )

        print("\nTest case saved successfully.")

        found = True

        break

    except Exception as error:

        print(
            f"Skipped row {index}: {error}"
        )


if not found:

    print(
        "\nNo accepted test case was found "
        "in the sampled records."
    )


print("\n" + "=" * 65)
print("TEST COMPLETED")
print("=" * 65)
