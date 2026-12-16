
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px

from sklearn.model_selection import (
    cross_validate,
    StratifiedKFold,
    KFold
)

from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_curve,
    roc_auc_score
)


# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Model Evaluation Studio",
    page_icon="📊",
    layout="wide"
)

st.title("📊 Model Evaluation Studio")

st.write(
    "Evaluate trained machine learning models using "
    "cross-validation, classification metrics, and diagnostic plots."
)

st.divider()


# --------------------------------------------------
# CHECK REQUIRED DATA
# --------------------------------------------------

required_keys = [
    "X_train",
    "X_test",
    "y_train",
    "y_test",
    "task_type",
    "trained_models"
]

missing_keys = [
    key for key in required_keys
    if key not in st.session_state
]

if missing_keys:
    st.error(
        "Required training data or trained models are missing. "
        "Please complete Preprocessing Studio and Model Training first."
    )
    st.stop()


X_train = st.session_state.X_train
X_test = st.session_state.X_test

y_train = st.session_state.y_train
y_test = st.session_state.y_test

task_type = st.session_state.task_type

trained_models = st.session_state.trained_models


if not trained_models:
    st.warning("No trained models are available.")
    st.stop()


# --------------------------------------------------
# DATASET OVERVIEW
# --------------------------------------------------

st.subheader("Dataset Overview")

c1, c2, c3, c4 = st.columns(4)

c1.metric("Training Samples", f"{len(X_train):,}")
c2.metric("Testing Samples", f"{len(X_test):,}")
c3.metric("Features", X_train.shape[1])
c4.metric("Task Type", task_type)


# --------------------------------------------------
# SELECT MODEL
# --------------------------------------------------

st.divider()

st.subheader("Select Model")

model_names = list(trained_models.keys())

selected_model_name = st.selectbox(
    "Choose a trained model",
    options=model_names,
    key="evaluation_model_selection"
)

selected_model = trained_models[selected_model_name]["model"]

predictions = trained_models[selected_model_name]["predictions"]


# --------------------------------------------------
# CROSS VALIDATION
# --------------------------------------------------

st.divider()

st.subheader("1. Cross Validation")

st.write(
    "Cross-validation evaluates model stability using "
    "different training and validation folds."
)

cv_folds = st.selectbox(
    "Number of folds",
    options=[3, 5, 10],
    index=0,
    key="evaluation_cv_folds"
)

if task_type == "Classification":

    min_class_count = int(
        pd.Series(y_train).value_counts().min()
    )

    if min_class_count < cv_folds:
        st.warning(
            f"The smallest class has only {min_class_count} samples. "
            "Choose fewer folds."
        )
        st.stop()

    cv = StratifiedKFold(
        n_splits=cv_folds,
        shuffle=True,
        random_state=42
    )

    scoring = {
        "accuracy": "accuracy",
        "precision": "precision_weighted",
        "recall": "recall_weighted",
        "f1": "f1_weighted"
    }

else:

    cv = KFold(
        n_splits=cv_folds,
        shuffle=True,
        random_state=42
    )

    scoring = {
        "r2": "r2",
        "mae": "neg_mean_absolute_error",
        "rmse": "neg_root_mean_squared_error"
    }


if st.button(
    "Run Cross Validation",
    type="primary",
    key="run_cross_validation"
):

    with st.spinner("Running cross-validation..."):

        try:

            cv_results = cross_validate(
                selected_model,
                X_train,
                y_train,
                cv=cv,
                scoring=scoring,
                return_train_score=True,
                n_jobs=1
            )

            cv_summary = {}

            for metric in scoring:

                train_values = cv_results[
                    f"train_{metric}"
                ]

                test_values = cv_results[
                    f"test_{metric}"
                ]

                # Convert negative error scores to positive values
                if metric in ["mae", "rmse"]:
                    train_values = -train_values
                    test_values = -test_values

                cv_summary[metric] = {
                    "Training Mean": float(np.mean(train_values)),
                    "Validation Mean": float(np.mean(test_values)),
                    "Validation Std": float(np.std(test_values))
                }

            st.session_state.cv_summary = cv_summary

            st.session_state.cv_model_name = selected_model_name

            st.success("Cross-validation completed!")

        except Exception as error:

            st.error(f"Cross-validation failed: {error}")


# --------------------------------------------------
# DISPLAY CV RESULTS
# --------------------------------------------------

if (
    "cv_summary" in st.session_state
    and st.session_state.cv_model_name == selected_model_name
):

    cv_summary = st.session_state.cv_summary

    st.subheader("Cross Validation Results")

    cv_df = pd.DataFrame(cv_summary).T

    st.dataframe(
        cv_df,
        use_container_width=True
    )

    chart_df = cv_df.reset_index().rename(
        columns={"index": "Metric"}
    )

    fig = px.bar(
        chart_df,
        x="Metric",
        y=["Training Mean", "Validation Mean"],
        barmode="group",
        title="Training vs Validation Performance"
    )

    st.plotly_chart(
        fig,
        use_container_width=True,
        key="cv_training_validation_chart"
    )


# --------------------------------------------------
# CLASSIFICATION EVALUATION
# --------------------------------------------------

if task_type == "Classification":

    st.divider()

    st.subheader("2. Classification Report")

    report = classification_report(
        y_test,
        predictions,
        output_dict=True,
        zero_division=0
    )

    report_df = pd.DataFrame(report).T

    st.dataframe(
        report_df.round(4),
        use_container_width=True
    )

    # ----------------------------------------------
    # CONFUSION MATRIX
    # ----------------------------------------------

    st.subheader("3. Confusion Matrix")

    labels = np.unique(
        np.concatenate([
            np.asarray(y_test),
            np.asarray(predictions)
        ])
    )

    matrix = confusion_matrix(
        y_test,
        predictions,
        labels=labels
    )

    fig = px.imshow(
        matrix,
        text_auto=True,
        aspect="auto",
        x=[str(x) for x in labels],
        y=[str(x) for x in labels],
        color_continuous_scale="Blues",
        title="Confusion Matrix",
        labels={
            "x": "Predicted Label",
            "y": "Actual Label"
        }
    )

    st.plotly_chart(
        fig,
        use_container_width=True,
        key="evaluation_confusion_matrix"
    )

    # ----------------------------------------------
    # ROC CURVE
    # ----------------------------------------------

    st.subheader("4. ROC Curve and AUC")

    if len(labels) == 2:

        try:

            if hasattr(selected_model, "predict_proba"):

                positive_scores = selected_model.predict_proba(
                    X_test
                )[:, 1]

            elif hasattr(selected_model, "decision_function"):

                positive_scores = selected_model.decision_function(
                    X_test
                )

            else:
                positive_scores = None

            if positive_scores is not None:

                positive_label = selected_model.classes_[1]

                binary_y = (
                    np.asarray(y_test) == positive_label
                ).astype(int)

                fpr, tpr, thresholds = roc_curve(
                    binary_y,
                    positive_scores
                )

                auc_score = roc_auc_score(
                    binary_y,
                    positive_scores
                )

                st.metric(
                    "ROC-AUC Score",
                    f"{auc_score:.4f}"
                )

                roc_df = pd.DataFrame({
                    "False Positive Rate": fpr,
                    "True Positive Rate": tpr
                })

                fig = px.line(
                    roc_df,
                    x="False Positive Rate",
                    y="True Positive Rate",
                    title="ROC Curve"
                )

                fig.add_shape(
                    type="line",
                    x0=0,
                    y0=0,
                    x1=1,
                    y1=1,
                    line=dict(dash="dash")
                )

                st.plotly_chart(
                    fig,
                    use_container_width=True,
                    key="evaluation_roc_curve"
                )

            else:

                st.info(
                    "This model does not provide probability "
                    "or decision scores for ROC analysis."
                )

        except Exception as error:

            st.warning(f"ROC analysis unavailable: {error}")

    else:

        st.info(
            "This ROC visualization currently supports binary "
            "classification. Multiclass ROC can be added later."
        )


# --------------------------------------------------
# REGRESSION EVALUATION
# --------------------------------------------------

else:

    st.divider()

    st.subheader("2. Actual vs Predicted")

    regression_df = pd.DataFrame({
        "Actual": np.asarray(y_test),
        "Predicted": np.asarray(predictions)
    })

    fig = px.scatter(
        regression_df,
        x="Actual",
        y="Predicted",
        title="Actual vs Predicted Values"
    )

    st.plotly_chart(
        fig,
        use_container_width=True,
        key="actual_vs_predicted_chart"
    )

    # ----------------------------------------------
    # RESIDUAL ANALYSIS
    # ----------------------------------------------

    st.subheader("3. Residual Analysis")

    regression_df["Residual"] = (
        regression_df["Actual"]
        - regression_df["Predicted"]
    )

    c1, c2 = st.columns(2)

    with c1:

        fig = px.scatter(
            regression_df,
            x="Predicted",
            y="Residual",
            title="Residuals vs Predicted"
        )

        fig.add_hline(
            y=0,
            line_dash="dash"
        )

        st.plotly_chart(
            fig,
            use_container_width=True,
            key="residual_scatter_chart"
        )

    with c2:

        fig = px.histogram(
            regression_df,
            x="Residual",
            title="Residual Distribution"
        )

        st.plotly_chart(
            fig,
            use_container_width=True,
            key="residual_histogram_chart"
        )


# --------------------------------------------------
# OVERFITTING ANALYSIS
# --------------------------------------------------

st.divider()

st.subheader("5. Overfitting and Underfitting Analysis")

if (
    "cv_summary" in st.session_state
    and st.session_state.cv_model_name == selected_model_name
):

    cv_summary = st.session_state.cv_summary

    if task_type == "Classification":

        train_score = cv_summary["f1"]["Training Mean"]
        validation_score = cv_summary["f1"]["Validation Mean"]

    else:

        train_score = cv_summary["r2"]["Training Mean"]
        validation_score = cv_summary["r2"]["Validation Mean"]

    difference = abs(train_score - validation_score)

    c1, c2, c3 = st.columns(3)

    c1.metric("Training CV Score", f"{train_score:.4f}")
    c2.metric("Validation CV Score", f"{validation_score:.4f}")
    c3.metric("Score Difference", f"{difference:.4f}")

    if difference > 0.10:

        st.warning(
            "Possible overfitting: training performance is "
            "noticeably better than validation performance."
        )

    elif train_score < 0.60 and validation_score < 0.60:

        st.warning(
            "Possible underfitting: both training and "
            "validation performance are relatively low."
        )

    else:

        st.success(
            "Training and validation scores are reasonably close. "
            "Check the actual metric values and your problem requirements."
        )

else:

    st.info(
        "Run cross-validation to view overfitting and underfitting analysis."
    )
