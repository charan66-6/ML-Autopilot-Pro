
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px

from src.feature_selection.selector import (
    variance_selection,
    kbest_selection,
    random_forest_importance,
    rfe_selection,
    apply_pca
)


# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Feature Selection and PCA",
    page_icon="🎯",
    layout="wide"
)

st.title("🎯 Feature Selection & PCA Studio")

st.write(
    "Select important features, remove irrelevant features, "
    "and reduce dataset dimensionality using PCA."
)

st.divider()


# --------------------------------------------------
# CHECK PREPROCESSING DATA
# --------------------------------------------------

required_keys = [
    "X_train",
    "X_test",
    "y_train",
    "y_test",
    "task_type"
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


# --------------------------------------------------
# CHECK FEATURE FORMAT
# --------------------------------------------------

if not isinstance(X_train, pd.DataFrame):

    st.error(
        "Feature Selection Studio requires DataFrame input "
        "with feature names. Please update Preprocessing Studio "
        "to retain the transformed feature names."
    )

    st.stop()


if not isinstance(X_test, pd.DataFrame):

    st.error(
        "X_test must also be a DataFrame with matching feature names."
    )

    st.stop()


if not X_train.columns.equals(X_test.columns):

    st.error(
        "Training and testing feature columns do not match."
    )

    st.stop()


if X_train.isnull().any().any() or X_test.isnull().any().any():

    st.error(
        "Missing values found. Complete preprocessing first."
    )

    st.stop()


if not all(
    pd.api.types.is_numeric_dtype(dtype)
    for dtype in X_train.dtypes
):

    st.error(
        "All transformed features must be numeric."
    )

    st.stop()


# --------------------------------------------------
# DATASET OVERVIEW
# --------------------------------------------------

st.subheader("Dataset Overview")

c1, c2, c3 = st.columns(3)

c1.metric("Training Samples", f"{len(X_train):,}")
c2.metric("Testing Samples", f"{len(X_test):,}")
c3.metric("Features", X_train.shape[1])


# --------------------------------------------------
# FEATURE SELECTION METHOD
# --------------------------------------------------

st.divider()

method = st.selectbox(
    "Select Feature Selection Method",
    [
        "Variance Threshold",
        "SelectKBest",
        "Random Forest Importance",
        "RFE",
        "PCA"
    ],
    key="feature_selection_method"
)


# --------------------------------------------------
# VARIANCE THRESHOLD
# --------------------------------------------------

if method == "Variance Threshold":

    st.subheader("Variance Threshold")

    threshold = st.number_input(
        "Variance Threshold",
        min_value=0.0,
        max_value=1.0,
        value=0.0,
        step=0.01,
        key="variance_threshold"
    )

    if st.button(
        "Apply Variance Selection",
        key="apply_variance_selection"
    ):

        try:

            selector, X_selected, features = variance_selection(
                X_train,
                threshold
            )

            X_test_selected = selector.transform(X_test)

            st.session_state.selected_train = pd.DataFrame(
                X_selected,
                columns=features,
                index=X_train.index
            )

            st.session_state.selected_test = pd.DataFrame(
                X_test_selected,
                columns=features,
                index=X_test.index
            )

            st.session_state.selected_features = features

            st.success("Variance selection completed!")

            st.write("Selected Features:")
            st.write(features)

            st.metric(
                "Remaining Features",
                len(features)
            )

        except Exception as error:

            st.error(f"Variance selection failed: {error}")


# --------------------------------------------------
# SELECT KBEST
# --------------------------------------------------

elif method == "SelectKBest":

    st.subheader("SelectKBest")

    k = st.slider(
        "Number of Features",
        min_value=1,
        max_value=X_train.shape[1],
        value=min(10, X_train.shape[1]),
        key="kbest_number"
    )

    if st.button(
        "Apply SelectKBest",
        key="apply_kbest"
    ):

        try:

            selector, X_selected, features, scores = (
                kbest_selection(
                    X_train,
                    y_train,
                    task_type,
                    k
                )
            )

            X_test_selected = selector.transform(X_test)

            st.session_state.selected_train = pd.DataFrame(
                X_selected,
                columns=features,
                index=X_train.index
            )

            st.session_state.selected_test = pd.DataFrame(
                X_test_selected,
                columns=features,
                index=X_test.index
            )

            st.session_state.selected_features = features

            st.success("SelectKBest completed!")

            st.dataframe(
                scores,
                use_container_width=True,
                hide_index=True
            )

            fig = px.bar(
                scores.head(k),
                x="Feature",
                y="Score",
                title="Top Selected Features"
            )

            st.plotly_chart(
                fig,
                use_container_width=True,
                key="kbest_feature_scores"
            )

        except Exception as error:

            st.error(f"SelectKBest failed: {error}")


# --------------------------------------------------
# RANDOM FOREST IMPORTANCE
# --------------------------------------------------

elif method == "Random Forest Importance":

    st.subheader("Random Forest Feature Importance")

    if st.button(
        "Calculate Feature Importance",
        key="calculate_rf_importance"
    ):

        try:

            model, importance_df = random_forest_importance(
                X_train,
                y_train,
                task_type
            )

            st.session_state.feature_importance = importance_df

            st.success("Feature importance calculated!")

        except Exception as error:

            st.error(f"Feature importance failed: {error}")


    if "feature_importance" in st.session_state:

        importance_df = st.session_state.feature_importance

        fig = px.bar(
            importance_df.head(20),
            x="Importance",
            y="Feature",
            orientation="h",
            title="Random Forest Feature Importance"
        )

        fig.update_layout(
            yaxis={"categoryorder": "total ascending"}
        )

        st.plotly_chart(
            fig,
            use_container_width=True,
            key="rf_feature_importance_chart"
        )

        number = st.slider(
            "Number of Features to Keep",
            1,
            X_train.shape[1],
            min(10, X_train.shape[1]),
            key="rf_keep_features"
        )

        if st.button(
            "Apply Feature Selection",
            key="apply_rf_selection"
        ):

            features = importance_df.head(number)["Feature"].tolist()

            st.session_state.selected_train = X_train[features].copy()

            st.session_state.selected_test = X_test[features].copy()

            st.session_state.selected_features = features

            st.success("Random Forest feature selection applied!")


# --------------------------------------------------
# RFE
# --------------------------------------------------

elif method == "RFE":

    st.subheader("Recursive Feature Elimination")

    n_features = st.slider(
        "Number of Features to Select",
        1,
        X_train.shape[1],
        min(10, X_train.shape[1]),
        key="rfe_number"
    )

    if st.button(
        "Apply RFE",
        key="apply_rfe"
    ):

        with st.spinner("Running RFE..."):

            try:

                selector, X_selected, features, ranking_df = (
                    rfe_selection(
                        X_train,
                        y_train,
                        task_type,
                        n_features
                    )
                )

                X_test_selected = selector.transform(X_test)

                st.session_state.selected_train = pd.DataFrame(
                    X_selected,
                    columns=features,
                    index=X_train.index
                )

                st.session_state.selected_test = pd.DataFrame(
                    X_test_selected,
                    columns=features,
                    index=X_test.index
                )

                st.session_state.selected_features = features

                st.success("RFE completed!")

                st.dataframe(
                    ranking_df,
                    use_container_width=True,
                    hide_index=True
                )

            except Exception as error:

                st.error(f"RFE failed: {error}")


# --------------------------------------------------
# PCA
# --------------------------------------------------

elif method == "PCA":

    st.subheader("Principal Component Analysis")

    n_components = st.slider(
        "Explained Variance to Retain",
        min_value=0.50,
        max_value=0.99,
        value=0.95,
        step=0.01,
        key="pca_variance"
    )

    if st.button(
        "Apply PCA",
        key="apply_pca"
    ):

        with st.spinner("Applying PCA..."):

            try:

                (
                    pca,
                    X_train_pca,
                    X_test_pca,
                    variance_df
                ) = apply_pca(
                    X_train,
                    X_test,
                    n_components
                )

                pca_features = [
                    f"PC{i + 1}"
                    for i in range(X_train_pca.shape[1])
                ]

                st.session_state.selected_train = pd.DataFrame(
                    X_train_pca,
                    columns=pca_features
                )

                st.session_state.selected_test = pd.DataFrame(
                    X_test_pca,
                    columns=pca_features
                )

                st.session_state.selected_features = pca_features

                st.session_state.pca_model = pca

                st.success("PCA completed!")

                st.metric(
                    "Original Features",
                    X_train.shape[1]
                )

                st.metric(
                    "Principal Components",
                    X_train_pca.shape[1]
                )

                fig = px.bar(
                    variance_df,
                    x="Component",
                    y="Explained Variance",
                    title="Explained Variance by Component"
                )

                st.plotly_chart(
                    fig,
                    use_container_width=True,
                    key="pca_variance_chart"
                )

                st.write(
                    "Total explained variance:",
                    round(
                        pca.explained_variance_ratio_.sum(),
                        4
                    )
                )

            except Exception as error:

                st.error(f"PCA failed: {error}")


# --------------------------------------------------
# DISPLAY SELECTED DATA
# --------------------------------------------------

if "selected_train" in st.session_state:

    st.divider()

    st.subheader("Selected Feature Dataset")

    selected_train = st.session_state.selected_train
    selected_test = st.session_state.selected_test

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Original Features",
        X_train.shape[1]
    )

    c2.metric(
        "Selected Features",
        selected_train.shape[1]
    )

    c3.metric(
        "Features Reduced",
        X_train.shape[1] - selected_train.shape[1]
    )

    st.write("Selected Training Data Preview")

    st.dataframe(
        selected_train.head(10),
        use_container_width=True
    )

    # ----------------------------------------------
    # DOWNLOAD SELECTED TRAINING DATA
    # ----------------------------------------------

    csv = selected_train.to_csv(
        index=False
    ).encode("utf-8")

    st.download_button(
        "Download Selected Training Data",
        data=csv,
        file_name="selected_training_features.csv",
        mime="text/csv",
        key="download_selected_features"
    )

    # ----------------------------------------------
    # USE SELECTED DATA
    # ----------------------------------------------

    if st.button(
        "Use Selected Features for Next Stage",
        type="primary",
        key="use_selected_features"
    ):

        st.session_state.X_train_selected = selected_train.copy()

        st.session_state.X_test_selected = selected_test.copy()

        st.session_state.feature_selection_applied = True

        st.success(
            "Selected features saved for the next stage."
        )

        st.info(
            "The original X_train and X_test remain unchanged."
        )
