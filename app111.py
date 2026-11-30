
import streamlit as st
import pandas as pd
from pathlib import Path

from predict import predict_disease, symptoms

from database import (
    initialize_database,
    save_prediction,
    get_history,
    clear_history
)

# Project directory
BASE_DIR = Path(__file__).resolve().parent

# Page configuration
st.set_page_config(
    page_title="AI Disease Prediction",
    page_icon="🩺",
    layout="wide"
)

# Initialize database
initialize_database()

# Sidebar
st.sidebar.title("🩺 Disease Prediction")

st.sidebar.caption(
    "AI-Powered Multiple Disease Prediction System"
)

page = st.sidebar.radio(
    "Navigation",
    [
        "Disease Prediction",
        "Prediction History",
        "Model Performance",
        "About Project"
    ]
)

st.sidebar.divider()

st.sidebar.info(
    "Educational project only. "
    "Not intended for medical diagnosis."
)

# PAGE 1: DISEASE PREDICTION
if page == "Disease Prediction":

    st.title("🩺 AI Disease Prediction System")

    st.write(
        "Select symptoms to explore predictions "
        "from the trained Machine Learning model."
    )

    st.warning(
        "Use fictional demonstration data only. "
        "This application cannot diagnose medical conditions."
    )

    col1, col2, col3 = st.columns(3)

    col1.metric("Available Symptoms", len(symptoms))
    col2.metric("Disease Classes", 41)
    col3.metric("Selected Model", "Logistic Regression")

    st.divider()

    selected_symptoms = st.multiselect(
        "Select symptoms",
        options=symptoms,
        format_func=lambda x: x.replace("_", " ").title(),
        placeholder="Search and select symptoms..."
    )

    st.write(
        f"Selected symptoms: {len(selected_symptoms)}"
    )

    save_to_history = st.checkbox(
        "Save this demonstration to prediction history"
    )

    if st.button(
        "Predict Disease",
        type="primary",
        use_container_width=True
    ):

        if not selected_symptoms:

            st.error("Please select at least one symptom.")

        else:

            try:

                with st.spinner("Analyzing symptoms..."):

                    prediction, top_predictions = predict_disease(
                        selected_symptoms
                    )

                st.subheader("Model Prediction")

                st.info(f"Predicted class: {prediction}")

                st.subheader("Top 3 Model Predictions")

                for result in top_predictions:

                    disease = result["disease"]
                    score = result["score"]

                    st.write(f"**{disease} — {score:.2f}%**")

                    st.progress(
                        min(max(score / 100, 0.0), 1.0)
                    )

                st.caption(
                    "These scores are model outputs, "
                    "not clinically validated probabilities."
                )

                # Save only when requested
                if save_to_history:

                    save_prediction(
                        selected_symptoms,
                        prediction,
                        top_predictions[0]["score"]
                    )

                    st.success(
                        "Demonstration saved to history."
                    )

            except ValueError as error:

                st.error(str(error))


# PAGE 2: PREDICTION HISTORY
elif page == "Prediction History":

    st.title("📋 Prediction History")

    records = get_history()

    if records:

        history_df = pd.DataFrame(
            records,
            columns=[
                "ID",
                "Symptoms",
                "Predicted Disease",
                "Model Score (%)",
                "Date and Time"
            ]
        )

        st.metric(
            "Total Predictions",
            len(history_df)
        )

        st.dataframe(
            history_df,
            use_container_width=True,
            hide_index=True
        )

        # Download history
        csv = history_df.to_csv(
            index=False
        ).encode("utf-8")

        st.download_button(
            label="Download History",
            data=csv,
            file_name="prediction_history.csv",
            mime="text/csv"
        )

        st.divider()

        confirm_delete = st.checkbox(
            "Confirm deletion of all prediction history"
        )

        if st.button(
            "Clear History",
            disabled=not confirm_delete
        ):

            clear_history()

            st.rerun()

    else:

        st.info("No prediction history available.")


# PAGE 3: MODEL PERFORMANCE
elif page == "Model Performance":

    st.title("📊 Model Performance Dashboard")

    st.write(
        "Comparison of five Machine Learning algorithms "
        "using stratified cross-validation."
    )

    comparison_path = (
        BASE_DIR / "models" / "model_comparison.csv"
    )

    if comparison_path.exists():

        results = pd.read_csv(comparison_path)

        best = results.iloc[0]

        st.subheader(
            f"Selected Model: {best['Model']}"
        )

        col1, col2, col3, col4 = st.columns(4)

        col1.metric(
            "CV Accuracy",
            f"{best['Accuracy'] * 100:.2f}%"
        )

        col2.metric(
            "CV Precision",
            f"{best['Precision'] * 100:.2f}%"
        )

        col3.metric(
            "CV Recall",
            f"{best['Recall'] * 100:.2f}%"
        )

        col4.metric(
            "CV F1 Score",
            f"{best['F1 Score'] * 100:.2f}%"
        )

        st.subheader("Algorithm Comparison")

        display_df = results.copy()

        metrics = [
            "Accuracy",
            "Precision",
            "Recall",
            "F1 Score"
        ]

        display_df[metrics] *= 100

        st.dataframe(
            display_df.round(2),
            use_container_width=True,
            hide_index=True
        )

        st.bar_chart(
            display_df.set_index("Model")[metrics]
        )

    else:

        st.error("Model comparison file not found.")

    st.divider()

    st.subheader("Confusion Matrix")

    matrix_path = (
        BASE_DIR / "visualizations" / "confusion_matrix.png"
    )

    if matrix_path.exists():

        st.image(
            str(matrix_path),
            use_container_width=True
        )

    else:

        st.info("Run evaluate_model.py to generate the matrix.")

    st.warning(
        "High scores on this small dataset do not "
        "establish real-world medical accuracy."
    )


# PAGE 4: ABOUT PROJECT
elif page == "About Project":

    st.title("ℹ️ About the Project")

    st.subheader(
        "AI-Powered Multiple Disease Prediction System"
    )

    st.write("""
        This project demonstrates how Machine Learning
        can classify disease categories based on
        binary symptom patterns.
    """)

    st.subheader("Technologies Used")

    st.markdown("""
    - Python
    - Pandas
    - NumPy
    - Matplotlib
    - Seaborn
    - Scikit-learn
    - Streamlit
    - SQLite
    - Joblib
    """)

    st.subheader("Dataset Information")

    st.write("Original training records: 4,920")
    st.write("Unique training records: 304")
    st.write("Number of symptoms: 132")
    st.write("Number of disease classes: 41")
    st.write("Training samples: 243")
    st.write("Testing samples: 61")

    st.subheader("Machine Learning Algorithms")

    st.markdown("""
    - Logistic Regression
    - Random Forest
    - Decision Tree
    - K-Nearest Neighbors
    - Bernoulli Naive Bayes
    """)

    st.subheader("Project Limitations")

    st.write("""
        The dataset contains limited and highly similar
        symptom patterns. The model has not been
        clinically validated and must not be used
        for medical decisions.
    """)

    st.info("Developed for Machine Learning education.")


# Footer
st.divider()

st.caption(
    "AI-Powered Multiple Disease Prediction System | "
    "Machine Learning Project"
)
