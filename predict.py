
import pandas as pd
import joblib
from pathlib import Path

# Set model folder path
MODEL_DIR = Path(__file__).resolve().parent / "models"

# Load trained model and symptoms
model = joblib.load(MODEL_DIR / "disease_model.pkl")
symptoms = joblib.load(MODEL_DIR / "symptoms.pkl")


# Normalize symptom names
def normalize(text):
    return "_".join(
        text.lower().replace("_", " ").split()
    )


# Map normalized names to original symptom names
symptom_map = {
    normalize(symptom): symptom
    for symptom in symptoms
}


# Disease prediction function
def predict_disease(selected_symptoms):

    selected_symptoms = [
        symptom_map.get(normalize(symptom), normalize(symptom))
        for symptom in selected_symptoms
        if symptom.strip()
    ]

    # Check empty input
    if not selected_symptoms:
        raise ValueError("Enter at least one symptom.")

    # Check invalid symptoms
    invalid_symptoms = [
        symptom for symptom in selected_symptoms
        if symptom not in symptoms
    ]

    if invalid_symptoms:
        raise ValueError(
            f"Invalid symptoms: {invalid_symptoms}"
        )

    # Convert symptoms into binary values
    input_data = [
        1 if symptom in selected_symptoms else 0
        for symptom in symptoms
    ]

    # Create DataFrame
    input_df = pd.DataFrame(
        [input_data],
        columns=symptoms
    )

    # Predict disease
    prediction = model.predict(input_df)[0]

    # Get probability scores
    probabilities = model.predict_proba(input_df)[0]

    # Select top 3 predictions
    top_indices = probabilities.argsort()[-3:][::-1]

    top_predictions = []

    for index in top_indices:
        top_predictions.append({
            "disease": model.classes_[index],
            "score": round(
                float(probabilities[index]) * 100, 2
            )
        })

    return prediction, top_predictions


# Main program
if __name__ == "__main__":

    print("MULTIPLE DISEASE PREDICTION SYSTEM")

    print("\nAvailable symptoms:\n")

    for symptom in symptoms:
        print(symptom.replace("_", " "))

    user_input = input(
        "\nEnter symptoms separated by commas: "
    )

    selected_symptoms = user_input.split(",")

    try:
        prediction, top_predictions = predict_disease(
            selected_symptoms
        )

        print("\nPredicted disease:", prediction)

        print("\nTop 3 model predictions:")

        for result in top_predictions:
            print(
                f"{result['disease']}: "
                f"{result['score']}%"
            )

        print("\nEducational demonstration only.")
        print("Model scores are not clinical probabilities.")
        print("This system cannot provide a medical diagnosis.")

    except ValueError as error:
        print("Error:", error)
