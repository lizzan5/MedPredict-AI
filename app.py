
import streamlit as st
import pandas as pd
from pathlib import Path

from predict import predict_disease, symptoms, model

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

# Custom CSS
st.markdown(
    """
    <style>

    .block-container {
        padding-top: 2rem;
        padding-bottom: 2rem;
    }

    [data-testid="stMetric"] {
        background-color: #FFFFFF;
        color: #0F172A;
        padding: 20px;
        border-radius: 12px;
        border: 1px solid #CBD5E1;
        box-shadow: 0 4px 12px rgba(0, 0, 0, 0.05);
    }

    [data-testid="stMetric"] label {
        color: #0F172A;
    }

    [data-testid="stMetricValue"] {
        color: #0F172A;
    }

    .stButton > button {
        border-radius: 10px;
        min-height: 48px;
        font-weight: 600;
    }

    [data-testid="stSidebar"] {
        border-right: 1px solid #CBD5E1;
    }

    </style>
    """,
    unsafe_allow_html=True
)

# Initialize database
initialize_database()

# Sidebar navigation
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


# ==========================================
# PAGE 1: DISEASE PREDICTION
# ==========================================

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

    # Information cards
    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Available Symptoms",
        len(symptoms)
    )

    col2.metric(
        "Disease Classes",
        len(model.classes_)
    )

    with col3:
        st.markdown("Selected Model")
        st.subheader("Logistic Regression")

    st.divider()

    # Symptom selection
    selected_symptoms = st.multiselect(
        "Select symptoms",
        options=sorted(symptoms),
        format_func=lambda x: " ".join(
            x.replace("_", " ").split()
        ).title(),
        placeholder="Search and select symptoms..."
    )

    st.caption(
        f"Selected symptoms: {len(selected_symptoms)}"
    )

    save_to_history = st.checkbox(
        "Save this demonstration to prediction history"
    )

    # Prediction button
    if st.button(
        "Predict Disease",
        type="primary",
        use_container_width=True
    ):

        if not selected_symptoms:

            st.error(
                "Please select at least one symptom."
            )

        else:

            try:

                with st.spinner("Analyzing symptoms..."):

                    prediction, top_predictions = (
                        predict_disease(selected_symptoms)
                    )

                st.divider()

                st.subheader("Model Prediction")

                st.info(
                    f"Predicted class: {prediction}"
                )

                st.subheader("Top 3 Model Predictions")

                for result in top_predictions:

                    disease = result["disease"]
                    score = result["score"]

                    st.markdown(
                        f"**{disease} — {score:.2f}%**"
                    )

                    st.progress(
                        min(max(score / 100, 0.0), 1.0)
                    )

                st.caption(
                    "These scores are model outputs, "
                    "not clinically validated probabilities."
                )

                # Save prediction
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


# ==========================================
# PAGE 2: PREDICTION HISTORY
# ==========================================

elif page == "Prediction History":

    st.title("📋 Prediction History")

    st.write(
        "View previously saved demonstration results."
    )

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

        st.subheader("Manage History")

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

        st.info(
            "No prediction history available."
        )


# ==========================================
# PAGE 3: MODEL PERFORMANCE
# ==========================================

elif page == "Model Performance":

    st.title("📊 Model Performance Dashboard")

    st.write(
        "Comparison of five Machine Learning algorithms "
        "using four-fold stratified cross-validation."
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

        st.divider()

        st.subheader("Algorithm Comparison")

        display_df = results.copy()

        metrics = [
            "Accuracy",
            "Precision",
            "Recall",
            "F1 Score"
        ]

        display_df[metrics] = (
            display_df[metrics] * 100
        )

        st.dataframe(
            display_df.round(2),
            use_container_width=True,
            hide_index=True
        )

        st.bar_chart(
            display_df.set_index("Model")[metrics]
        )

    else:

        st.error(
            "Model comparison file not found."
        )

    st.divider()

    # Confusion matrix
    st.subheader("Confusion Matrix")

    matrix_path = (
        BASE_DIR
        / "visualizations"
        / "confusion_matrix.png"
    )

    if matrix_path.exists():

        st.image(
            str(matrix_path),
            use_container_width=True
        )

    else:

        st.info(
            "Run evaluate_model.py to generate "
            "the confusion matrix."
        )

    st.divider()

    # Exploratory Data Analysis
    st.subheader("Exploratory Data Analysis")

    graphs = {
        "Disease Distribution": "disease_distribution.png",
        "Top Symptoms": "top_symptoms.png",
        "Symptom Correlation": "correlation.png",
        "Symptom Count": "symptom_count.png"
    }

    graph = st.selectbox(
        "Select visualization",
        list(graphs.keys())
    )

    graph_path = (
        BASE_DIR / "visualizations" / graphs[graph]
    )

    if graph_path.exists():

        st.image(
            str(graph_path),
            use_container_width=True
        )

    else:

        st.info(
            "Run eda.py to generate this visualization."
        )

    st.warning(
        "High scores on this small dataset do not "
        "establish real-world medical accuracy."
    )


# ==========================================
# PAGE 4: ABOUT PROJECT
# ==========================================

elif page == "About Project":

    st.title("ℹ️ About the Project")

    st.subheader(
        "AI-Powered Multiple Disease Prediction System"
    )

    st.write(
        "This project demonstrates how Machine Learning "
        "can classify disease categories based on "
        "binary symptom patterns."
    )

    st.divider()

    st.subheader("Project Objectives")

    st.markdown("""
    - Perform data cleaning and preprocessing.
    - Identify and reduce data leakage.
    - Analyze data using statistical visualizations.
    - Compare Machine Learning algorithms.
    - Develop an interactive prediction interface.
    - Store demonstration history using SQLite.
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

    st.divider()

    st.subheader("Dataset Information")

    col1, col2, col3 = st.columns(3)

    col1.metric("Original Records", "4,920")
    col2.metric("Unique Records", 304)
    col3.metric("Duplicates Removed", "4,616")

    col4, col5, col6 = st.columns(3)

    col4.metric("Symptoms", 132)
    col5.metric("Disease Classes", 41)
    col6.metric("Test Records", 61)

    st.write("Training samples: 243")
    st.write("Original testing overlap: 97.62%")
    st.write("New train-test exact overlap: 0%")

    st.divider()

    st.subheader("Machine Learning Algorithms")

    st.markdown("""
    - Logistic Regression
    - Random Forest
    - Decision Tree
    - K-Nearest Neighbors
    - Bernoulli Naive Bayes
    """)

    st.subheader("Selected Model")

    st.write("Logistic Regression")

    st.subheader("Project Limitations")

    st.write(
        "The dataset contains limited and highly similar "
        "symptom patterns. The model has not been clinically "
        "validated and must not be used for medical decisions."
    )

    st.info(
        "Developed for Machine Learning education."
    )


# ==========================================
# FOOTER
# ==========================================

st.divider()

st.caption(
    "AI-Powered Multiple Disease Prediction System | "
    "Python • Machine Learning • Streamlit"
)
