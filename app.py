import streamlit as st
import pandas as pd
import io
import os
import joblib
import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score,
    roc_auc_score,
    precision_score,
    recall_score,
    f1_score,
    matthews_corrcoef,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)


# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Dry Bean Classifier",
    page_icon="🌱",
    layout="wide"
)


# ============================================================
# PAGE TITLE
# ============================================================

st.title("🌱 Dry Bean Classification")

st.write(
    "An interactive machine learning application for "
    "classifying Dry Bean varieties using trained classification models."
)

st.info(
    "Upload labelled test data, select a machine learning model, "
    "and evaluate its performance using Accuracy, AUC, Precision, "
    "Recall, F1 Score and MCC."
)


# ============================================================
# MODEL DIRECTORY
# ============================================================

MODEL_DIR = "model"


# ============================================================
# MODEL FILE MAPPING
# ============================================================

model_files = {

    "Logistic Regression":
        "logistic_regression.pkl",

    "Decision Tree":
        "decision_tree.pkl",

    "kNN":
        "knn.pkl",

    "Naive Bayes":
        "naive_bayes.pkl",

    "Random Forest":
        "random_forest.pkl"
}


# ============================================================
# CSV FILE UPLOAD
# ============================================================

st.subheader("📂 Upload Test Data")

uploaded_file = st.file_uploader(
    "Upload a CSV file containing test data",
    type=["csv"]
)


if uploaded_file is not None:

    try:

        # ====================================================
        # READ UPLOADED CSV
        # ====================================================

        file_bytes = uploaded_file.getvalue()

        test_data = pd.read_csv(
            io.BytesIO(file_bytes)
        )

        st.success(
            "Test data uploaded successfully!"
        )


        # ====================================================
        # DISPLAY UPLOADED DATA
        # ====================================================

        st.write("### Uploaded Data Preview")

        st.dataframe(
            test_data.head(),
            use_container_width=True
        )

        st.write(
            f"**Rows:** {test_data.shape[0]}  |  "
            f"**Columns:** {test_data.shape[1]}"
        )


        # ====================================================
        # MODEL SELECTION
        # ====================================================

        st.subheader(
            "🤖 Step 1 — Select a Machine Learning Model"
        )

        selected_model = st.selectbox(
            "Choose a model for evaluation:",
            list(model_files.keys())
        )

        st.write(
            f"**Selected Model:** {selected_model}"
        )


        # ====================================================
        # LOAD SELECTED MODEL
        # ====================================================

        model_path = os.path.join(
            MODEL_DIR,
            model_files[selected_model]
        )

        model = joblib.load(
            model_path
        )

        st.success(
            f"✅ {selected_model} loaded successfully!"
        )


        # ====================================================
        # EVALUATE SELECTED MODEL
        # ====================================================

        if st.button("🚀 Evaluate Model"):

            # ------------------------------------------------
            # Separate features and target
            # ------------------------------------------------

            X_uploaded = test_data.drop(
                columns=["Class"]
            )

            y_actual = test_data["Class"]


            # ------------------------------------------------
            # Load scaler
            # ------------------------------------------------

            scaler = joblib.load(
                os.path.join(
                    MODEL_DIR,
                    "scaler.pkl"
                )
            )


            # ------------------------------------------------
            # Scale features
            # ------------------------------------------------

            X_scaled = scaler.transform(
                X_uploaded
            )


            # ------------------------------------------------
            # Generate predictions
            # ------------------------------------------------

            y_pred_encoded = model.predict(
                X_scaled
            )


            # ------------------------------------------------
            # Load label encoder
            # ------------------------------------------------

            label_encoder = joblib.load(
                os.path.join(
                    MODEL_DIR,
                    "label_encoder.pkl"
                )
            )


            # ------------------------------------------------
            # Encode actual labels
            # ------------------------------------------------

            y_actual_encoded = label_encoder.transform(
                y_actual
            )


            # ------------------------------------------------
            # Convert predictions to class names
            # ------------------------------------------------

            y_pred = label_encoder.inverse_transform(
                y_pred_encoded
            )


            # ------------------------------------------------
            # Probability predictions
            # ------------------------------------------------

            y_probability = model.predict_proba(
                X_scaled
            )


            # =================================================
            # CALCULATE METRICS
            # =================================================

            accuracy = accuracy_score(
                y_actual,
                y_pred
            )

            auc = roc_auc_score(
                y_actual_encoded,
                y_probability,
                multi_class="ovr",
                average="weighted"
            )

            precision = precision_score(
                y_actual,
                y_pred,
                average="weighted",
                zero_division=0
            )

            recall = recall_score(
                y_actual,
                y_pred,
                average="weighted",
                zero_division=0
            )

            f1 = f1_score(
                y_actual,
                y_pred,
                average="weighted",
                zero_division=0
            )

            mcc = matthews_corrcoef(
                y_actual,
                y_pred
            )


            # =================================================
            # SUCCESS MESSAGE
            # =================================================

            st.success(
                "✅ Predictions and evaluation metrics "
                "generated successfully!"
            )


            # =================================================
            # MODEL PERFORMANCE
            # =================================================

            st.subheader(
                "📊 Step 2 — Model Performance"
            )

            col1, col2, col3 = st.columns(3)

            col4, col5, col6 = st.columns(3)

            col1.metric(
                "Accuracy",
                f"{accuracy:.4f}"
            )

            col2.metric(
                "AUC",
                f"{auc:.4f}"
            )

            col3.metric(
                "Precision",
                f"{precision:.4f}"
            )

            col4.metric(
                "Recall",
                f"{recall:.4f}"
            )

            col5.metric(
                "F1 Score",
                f"{f1:.4f}"
            )

            col6.metric(
                "MCC",
                f"{mcc:.4f}"
            )


            # =================================================
            # METRIC EXPLANATIONS
            # =================================================

            with st.expander(
                "ℹ️ What do these metrics mean?"
            ):

                st.write(
                    "**Accuracy:** Proportion of correctly "
                    "classified observations."
                )

                st.write(
                    "**AUC:** Measures the model's ability "
                    "to distinguish between classes."
                )

                st.write(
                    "**Precision:** Proportion of predicted "
                    "classifications that are actually correct."
                )

                st.write(
                    "**Recall:** Proportion of actual "
                    "classifications that are correctly identified."
                )

                st.write(
                    "**F1 Score:** Harmonic mean of Precision "
                    "and Recall."
                )

                st.write(
                    "**MCC:** A balanced classification metric "
                    "ranging from -1 to +1, where higher values "
                    "indicate better predictions."
                )


            # =================================================
            # PREDICTION PREVIEW
            # =================================================

            st.subheader(
                "🔍 Step 3 — Prediction Preview"
            )

            prediction_results = pd.DataFrame({

                "Actual Class":
                    y_actual.values,

                "Predicted Class":
                    y_pred

            })

            st.dataframe(
                prediction_results.head(10),
                use_container_width=True
            )


            # =================================================
            # CLASSIFICATION REPORT
            # =================================================

            st.subheader(
                "📋 Step 4 — Classification Report"
            )

            report = classification_report(
                y_actual,
                y_pred,
                zero_division=0
            )

            st.text(report)


            # =================================================
            # CONFUSION MATRIX
            # =================================================

            st.subheader(
                "🔲 Step 5 — Confusion Matrix"
            )

            cm = confusion_matrix(
                y_actual,
                y_pred,
                labels=label_encoder.classes_
            )


            fig, ax = plt.subplots(
                figsize=(9, 7)
            )


            display = ConfusionMatrixDisplay(
                confusion_matrix=cm,
                display_labels=label_encoder.classes_
            )


            display.plot(
                ax=ax,
                xticks_rotation=45,
                colorbar=False
            )


            ax.set_title(
                f"Confusion Matrix - {selected_model}"
            )

            ax.set_xlabel(
                "Predicted Class"
            )

            ax.set_ylabel(
                "Actual Class"
            )

            plt.tight_layout()

            st.pyplot(
                fig,
                use_container_width=False
            )

            plt.close(fig)


        # ====================================================
        # MODEL COMPARISON
        # ====================================================

        st.divider()

        st.subheader(
            "🏆 Step 6 — Compare All Machine Learning Models"
        )

        st.write(
            "Evaluate all five trained models on the same "
            "test dataset and compare their classification "
            "performance."
        )


        if st.button(
            "📊 Compare All Models"
        ):

            # =================================================
            # PREPARE DATA
            # =================================================

            X_uploaded = test_data.drop(
                columns=["Class"]
            )

            y_actual = test_data["Class"]


            # =================================================
            # LOAD PREPROCESSING OBJECTS
            # =================================================

            scaler = joblib.load(
                os.path.join(
                    MODEL_DIR,
                    "scaler.pkl"
                )
            )

            label_encoder = joblib.load(
                os.path.join(
                    MODEL_DIR,
                    "label_encoder.pkl"
                )
            )


            # =================================================
            # SCALE FEATURES
            # =================================================

            X_scaled = scaler.transform(
                X_uploaded
            )

            y_actual_encoded = label_encoder.transform(
                y_actual
            )


            # =================================================
            # STORE RESULTS
            # =================================================

            comparison_results = []


            # =================================================
            # EVALUATE EVERY MODEL
            # =================================================

            for model_name, filename in model_files.items():

                model_path = os.path.join(
                    MODEL_DIR,
                    filename
                )

                comparison_model = joblib.load(
                    model_path
                )


                # ------------------------------------------------
                # Predictions
                # ------------------------------------------------

                predictions_encoded = (
                    comparison_model.predict(
                        X_scaled
                    )
                )


                predictions = (
                    label_encoder.inverse_transform(
                        predictions_encoded
                    )
                )


                # ------------------------------------------------
                # Probability predictions
                # ------------------------------------------------

                probabilities = (
                    comparison_model.predict_proba(
                        X_scaled
                    )
                )


                # ------------------------------------------------
                # Metrics
                # ------------------------------------------------

                model_accuracy = accuracy_score(
                    y_actual,
                    predictions
                )

                model_auc = roc_auc_score(
                    y_actual_encoded,
                    probabilities,
                    multi_class="ovr",
                    average="weighted"
                )

                model_precision = precision_score(
                    y_actual,
                    predictions,
                    average="weighted",
                    zero_division=0
                )

                model_recall = recall_score(
                    y_actual,
                    predictions,
                    average="weighted",
                    zero_division=0
                )

                model_f1 = f1_score(
                    y_actual,
                    predictions,
                    average="weighted",
                    zero_division=0
                )

                model_mcc = matthews_corrcoef(
                    y_actual,
                    predictions
                )


                # ------------------------------------------------
                # Store results
                # ------------------------------------------------

                comparison_results.append({

                    "Model":
                        model_name,

                    "Accuracy":
                        model_accuracy,

                    "AUC":
                        model_auc,

                    "Precision":
                        model_precision,

                    "Recall":
                        model_recall,

                    "F1 Score":
                        model_f1,

                    "MCC":
                        model_mcc

                })


            # =================================================
            # CREATE COMPARISON DATAFRAME
            # =================================================

            comparison_df = pd.DataFrame(
                comparison_results
            )


            # =================================================
            # DISPLAY COMPARISON TABLE
            # =================================================

            st.write(
                "### Model Performance Comparison"
            )

            st.dataframe(
                comparison_df.style.format({
                    "Accuracy": "{:.4f}",
                    "AUC": "{:.4f}",
                    "Precision": "{:.4f}",
                    "Recall": "{:.4f}",
                    "F1 Score": "{:.4f}",
                    "MCC": "{:.4f}"
                }),
                use_container_width=True
            )


            # =================================================
            # F1 SCORE COMPARISON CHART
            # =================================================

            st.write(
                "### 📈 F1 Score Comparison"
            )


            # Sort models from lowest to highest
            # so the highest appears at the top
            chart_df = comparison_df.sort_values(
                by="F1 Score",
                ascending=True
            )


            fig, ax = plt.subplots(
                figsize=(9, 5)
            )


            ax.barh(
                chart_df["Model"],
                chart_df["F1 Score"]
            )


            ax.set_xlabel(
                "F1 Score"
            )

            ax.set_ylabel(
                "Model"
            )

            ax.set_title(
                "F1 Score Comparison Across Models"
            )

            ax.set_xlim(
                0,
                1
            )


            # ------------------------------------------------
            # Display F1 values
            # ------------------------------------------------

            for index, value in enumerate(
                chart_df["F1 Score"]
            ):

                ax.text(
                    value + 0.01,
                    index,
                    f"{value:.4f}",
                    va="center"
                )


            plt.tight_layout()

            st.pyplot(
                fig,
                use_container_width=False
            )

            plt.close(fig)


            # =================================================
            # BEST MODEL
            # =================================================

            best_model_row = comparison_df.loc[
                comparison_df["F1 Score"].idxmax()
            ]


            st.write(
                "### 🏆 Recommended Model"
            )


            st.success(
                f"🏆 Best Model based on F1 Score: "
                f"{best_model_row['Model']} "
                f"({best_model_row['F1 Score']:.4f})"
            )


    # ========================================================
    # ERROR HANDLING
    # ========================================================

    except Exception as e:

        st.error(
            f"Unable to process the uploaded data: {e}"
        )