
import streamlit as st
import pandas as pd
import numpy as np
import joblib


st.set_page_config(
    page_title="Indian Credit Risk Predictor",
    page_icon="🏦",
    layout="wide"
)


@st.cache_resource
def load_model():
    return joblib.load("model.pkl")


try:
    model = load_model()
    preprocessor = model.named_steps["preprocessor"]
except Exception as e:
    st.error("Unable to load the trained model.")
    st.exception(e)
    st.stop()



def get_input_schema():

    schema = {}

    for name, transformer, columns in preprocessor.transformers_:

        if name == "remainder" or transformer == "drop":
            continue

        columns = list(columns)

        steps = transformer.named_steps if hasattr(
            transformer, "named_steps"
        ) else {}

        imputer = steps.get("imputer", transformer)

        statistics = getattr(imputer, "statistics_", [])

        encoder = steps.get("encoder")

        categories = getattr(encoder, "categories_", None)

        for i, column in enumerate(columns):

            default = (
                statistics[i]
                if len(statistics) > i
                else None
            )

            if categories is not None:
                options = [
                    str(x) for x in categories[i]
                    if not pd.isna(x)
                ]

                schema[column] = {
                    "type": "categorical",
                    "options": options
                }

            else:
                try:
                    default = float(default)
                except (TypeError, ValueError):
                    default = 0.0

                schema[column] = {
                    "type": "numerical",
                    "default": default
                }

    return schema


input_schema = get_input_schema()




st.sidebar.title("🏦 Credit Risk AI")

st.sidebar.markdown(
    """
    ### Navigation

    Indian Credit Risk Prediction

    This application uses a trained
    Random Forest machine learning
    pipeline to estimate loan default risk.
    """
)

page = st.sidebar.radio(
    "Select a page",
    [
        "Home",
        "Risk Prediction",
        "Model Performance"
    ]
)



if page == "Home":

    st.title("🇮🇳 Indian Credit Risk Predictor")

    st.subheader(
        "Machine Learning Based Loan Default Risk Analysis"
    )

    st.write(
        """
        This project uses machine learning to estimate
        the probability of loan default based on
        applicant financial and demographic information.
        """
    )

    st.divider()

    col1, col2, col3 = st.columns(3)

    col1.metric("Dataset Size", "25,000")
    col2.metric("Models Evaluated", "3")
    col3.metric("Selected Model", "Random Forest")

    st.divider()

    st.subheader("Project Overview")

    st.write(
        """
        The application analyses information such as:

        - Applicant income
        - Existing loans and EMI burden
        - CIBIL score
        - Credit utilisation
        - Previous late payments
        - Loan amount and tenure
        - Employment and demographic information

        It then estimates the probability of loan default.
        """
    )

    st.info(
        "This project uses synthetic educational data. "
        "Predictions must not be used for real lending decisions."
    )




elif page == "Risk Prediction":

    st.title("Loan Default Risk Prediction")

    st.write(
        "Enter applicant information to estimate "
        "the probability of loan default."
    )

    user_input = {}

    with st.form("prediction_form"):

        st.subheader("Applicant Information")

        col1, col2 = st.columns(2)

        for index, (feature, details) in enumerate(
            input_schema.items()
        ):

            target_col = col1 if index % 2 == 0 else col2

            with target_col:

                if details["type"] == "categorical":

                    options = details["options"]

                    if not options:
                        continue

                    user_input[feature] = st.selectbox(
                        feature.replace("_", " ").title(),
                        options
                    )

                else:

                    default = details["default"]

                    user_input[feature] = st.number_input(
                        feature.replace("_", " ").title(),
                        value=float(default),
                        format="%.2f"
                    )

        submitted = st.form_submit_button(
            "Predict Default Risk",
            type="primary",
            use_container_width=True
        )

    if submitted:

        try:

            input_df = pd.DataFrame(
                [user_input],
                columns=list(input_schema.keys())
            )

            probabilities = model.predict_proba(input_df)[0]

            classes = list(model.classes_)

            default_index = classes.index(1)

            default_probability = probabilities[default_index]
            safe_probability = 1 - default_probability

            st.divider()

            st.subheader("Prediction Results")

            col1, col2 = st.columns(2)

            col1.metric(
                "Default Probability",
                f"{default_probability * 100:.2f}%"
            )

            col2.metric(
                "Non-Default Probability",
                f"{safe_probability * 100:.2f}%"
            )

            st.progress(float(default_probability))

            if default_probability >= 0.5:

                st.error(
                    "Higher Estimated Default Risk"
                )

            else:

                st.success(
                    "Lower Estimated Default Risk"
                )

            st.caption(
                "Classification uses a probability threshold of 0.50. "
                "The probability is a model estimate, not a guarantee."
            )

        except Exception as e:

            st.error("Prediction failed.")
            st.exception(e)



elif page == "Model Performance":

    st.title("Model Performance")

    st.write(
        "Evaluation results of the tuned Random Forest model "
        "on the test dataset."
    )

    col1, col2, col3 = st.columns(3)

    col1.metric("Accuracy", "81.62%")
    col2.metric("Precision", "21.72%")
    col3.metric("Recall", "76.55%")

    col4, col5, col6 = st.columns(3)

    col4.metric("F1 Score", "33.84%")
    col5.metric("ROC-AUC", "87.48%")
    col6.metric("PR-AUC", "35.22%")

    st.divider()

    st.subheader("Understanding the Metrics")

    st.write(
        """
        **Accuracy:** Overall proportion of correct predictions.

        **Precision:** Proportion of predicted defaults that
        were actual defaults.

        **Recall:** Proportion of actual defaults identified
        by the model.

        **F1 Score:** Balance between precision and recall.

        **ROC-AUC:** Measures how well the model separates
        defaulters from non-defaulters across thresholds.

        **PR-AUC:** Summarises precision and recall performance.
        """
    )

    st.info(
        "The model prioritises identifying potential defaulters. "
        "This comes with a trade-off in precision and false positives."
    )

    st.divider()

    st.subheader("Model Information")

    st.write("Algorithm: Random Forest Classifier")
    st.write("Dataset: Synthetic Indian Personal Loan Dataset")
    st.write("Training approach: Supervised Machine Learning")
    st.write("Model type: Complete preprocessing and prediction pipeline")

    st.warning(
        "Educational project only. This model is not validated "
        "for actual financial or lending decisions."
    )
