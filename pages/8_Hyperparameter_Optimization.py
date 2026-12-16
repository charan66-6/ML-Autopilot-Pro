
import streamlit as st
import pandas as pd
import plotly.express as px

from src.optimization.optimizer import (
    optimize_model
)

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    r2_score,
    mean_absolute_error,
    mean_squared_error
)

import numpy as np


# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Hyperparameter Optimization",
    page_icon="⚙️",
    layout="wide"
)

st.title("⚙️ Hyperparameter Optimization Studio")

st.write(
    "Optimize machine learning models using "
    "GridSearchCV and RandomizedSearchCV."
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
    "target_column"
]

missing_keys = [
    key for key in required_keys
    if key not in st.session_state
]

if missing_keys:

    st.error(
        "Please complete Preprocessing Studio first."
    )

    st.stop()


X_train = st.session_state.X_train
X_test = st.session_state.X_test

y_train = st.session_state.y_train
y_test = st.session_state.y_test

task_type = st.session_state.task_type
target_column = st.session_state.target_column


# --------------------------------------------------
# DATASET INFORMATION
# --------------------------------------------------

st.subheader("Dataset Information")

c1, c2, c3 = st.columns(3)

c1.metric("Training Rows", f"{len(X_train):,}")
c2.metric("Testing Rows", f"{len(X_test):,}")
c3.metric("Task Type", task_type)


# --------------------------------------------------
# MODEL SELECTION
# --------------------------------------------------

st.divider()

st.subheader("Select Model")

if task_type == "Classification":

    available_models = [
        "Logistic Regression",
        "Decision Tree",
        "Random Forest"
    ]

else:

    available_models = [
        "Ridge Regression",
        "Decision Tree",
        "Random Forest"
    ]


model_name = st.selectbox(
    "Choose model",
    available_models,
    key="optimization_model_selection"
)


# --------------------------------------------------
# SEARCH METHOD
# --------------------------------------------------

search_type = st.radio(
    "Optimization method",
    [
        "GridSearchCV",
        "RandomizedSearchCV"
    ],
    horizontal=True,
    key="optimization_search_method"
)


# --------------------------------------------------
# CROSS VALIDATION SETTINGS
# --------------------------------------------------

cv_folds = st.selectbox(
    "Cross-validation folds",
    [3, 5],
    index=0,
    key="optimization_cv_folds"
)


if search_type == "RandomizedSearchCV":

    n_iter = st.slider(
        "Number of random combinations",
        min_value=5,
        max_value=30,
        value=10,
        step=5,
        key="optimization_n_iter"
    )

else:

    n_iter = 10


if task_type == "Classification":

    scoring = st.selectbox(
        "Scoring metric",
        [
            "f1_weighted",
            "accuracy",
            "precision_weighted",
            "recall_weighted"
        ],
        key="optimization_scoring"
    )

else:

    scoring = st.selectbox(
        "Scoring metric",
        [
            "r2",
            "neg_mean_absolute_error",
            "neg_root_mean_squared_error"
        ],
        key="optimization_scoring"
    )


# --------------------------------------------------
# RUN OPTIMIZATION
# --------------------------------------------------

st.divider()

if st.button(
    "🚀 Start Optimization",
    type="primary",
    key="start_optimization"
):

    min_samples = (
        pd.Series(y_train).value_counts().min()
        if task_type == "Classification"
        else len(y_train)
    )

    if cv_folds > min_samples:

        st.error(
            "Number of CV folds cannot exceed "
            "the smallest class count or training sample count."
        )

    else:

        with st.spinner(
            "Optimizing model... This may take some time."
        ):

            try:

                result = optimize_model(
                    model_name=model_name,
                    task_type=task_type,
                    X_train=X_train,
                    y_train=y_train,
                    search_type=search_type,
                    cv_folds=cv_folds,
                    scoring=scoring,
                    n_iter=n_iter
                )

                st.session_state.optimization_result = result

                st.session_state.optimized_model_name = model_name

                st.session_state.optimization_task_type = task_type

                st.success(
                    "Hyperparameter optimization completed!"
                )

            except Exception as error:

                st.error(
                    f"Optimization failed: {error}"
                )


# --------------------------------------------------
# DISPLAY RESULTS
# --------------------------------------------------

if (
    "optimization_result" in st.session_state
    and st.session_state.optimized_model_name == model_name
    and st.session_state.optimization_task_type == task_type
):

    result = st.session_state.optimization_result

    optimized_model = result["best_model"]

    st.divider()

    st.subheader("Best Hyperparameters")

    st.json(result["best_params"])

    c1, c2 = st.columns(2)

    c1.metric(
        "Best Cross Validation Score",
        f"{result['best_score']:.4f}"
    )

    c2.metric(
        "Optimization Time",
        f"{result['optimization_time']:.2f} seconds"
    )

    # ----------------------------------------------
    # CV RESULTS
    # ----------------------------------------------

    st.subheader("Parameter Search Results")

    cv_results_df = pd.DataFrame(
        result["cv_results"]
    )

    display_columns = [
        column for column in [
            "params",
            "mean_test_score",
            "std_test_score",
            "rank_test_score"
        ]
        if column in cv_results_df.columns
    ]

    st.dataframe(
        cv_results_df[display_columns].sort_values(
            "rank_test_score"
        ),
        use_container_width=True,
        hide_index=True
    )

    # ----------------------------------------------
    # BEST SCORE COMPARISON
    # ----------------------------------------------

    score_df = cv_results_df.copy()

    score_df["Combination"] = [
        f"Combination {i + 1}"
        for i in range(len(score_df))
    ]

    fig = px.bar(
        score_df,
        x="Combination",
        y="mean_test_score",
        title="Hyperparameter Combination Comparison",
        hover_data=["params"]
    )

    st.plotly_chart(
        fig,
        use_container_width=True,
        key="optimization_score_chart"
    )

    # ----------------------------------------------
    # TEST SET EVALUATION
    # ----------------------------------------------

    st.divider()

    st.subheader("Optimized Model Test Performance")

    predictions = optimized_model.predict(X_test)

    if task_type == "Classification":

        accuracy = accuracy_score(
            y_test,
            predictions
        )

        f1 = f1_score(
            y_test,
            predictions,
            average="weighted",
            zero_division=0
        )

        c1, c2 = st.columns(2)

        c1.metric("Test Accuracy", f"{accuracy:.4f}")
        c2.metric("Test F1 Score", f"{f1:.4f}")

    else:

        mae = mean_absolute_error(
            y_test,
            predictions
        )

        rmse = np.sqrt(
            mean_squared_error(y_test, predictions)
        )

        r2 = r2_score(
            y_test,
            predictions
        )

        c1, c2, c3 = st.columns(3)

        c1.metric("Test MAE", f"{mae:.4f}")
        c2.metric("Test RMSE", f"{rmse:.4f}")
        c3.metric("Test R²", f"{r2:.4f}")

    # ----------------------------------------------
    # SAVE OPTIMIZED MODEL
    # ----------------------------------------------

    st.divider()

    st.subheader("Save Optimized Model")

    if st.button(
        "💾 Save Optimized Model",
        key="save_optimized_model"
    ):

        try:

            import joblib
            from pathlib import Path

            output_dir = Path("artifacts/models")

            output_dir.mkdir(
                parents=True,
                exist_ok=True
            )

            output_path = (
                output_dir / "optimized_model.joblib"
            )

            artifact = {
                "model": optimized_model,
                "model_name": model_name,
                "best_params": result["best_params"],
                "cv_score": result["best_score"],
                "task_type": task_type,
                "target_column": target_column
            }

            joblib.dump(
                artifact,
                output_path
            )

            st.success(
                "Optimized model saved successfully!"
            )

            st.code(str(output_path))

        except Exception as error:

            st.error(
                f"Could not save optimized model: {error}"
            )
