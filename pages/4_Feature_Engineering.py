
import streamlit as st
import pandas as pd

from src.preprocessing.feature_engineering import (
    create_interaction_feature,
    create_date_features,
    create_log_feature,
    rename_feature,
    remove_features,
    get_feature_summary
)


st.set_page_config(
    page_title="Feature Engineering | ML Autopilot Pro",
    page_icon="⚙️",
    layout="wide"
)


st.title("⚙️ Feature Engineering Studio")

st.write(
    "Create meaningful features from your existing dataset "
    "to improve machine learning model performance."
)

st.divider()


# --------------------------------------------------
# DATASET CHECK
# --------------------------------------------------

if (
    "working_df" not in st.session_state
    or st.session_state.working_df is None
    or st.session_state.working_df.empty
):
    st.warning("Please upload a dataset first.")
    st.stop()


df = st.session_state.working_df


# --------------------------------------------------
# OVERVIEW
# --------------------------------------------------

col1, col2, col3 = st.columns(3)

with col1:
    st.metric("Total Rows", df.shape[0])

with col2:
    st.metric("Total Features", df.shape[1])

with col3:
    st.metric(
        "Missing Values",
        int(df.isnull().sum().sum())
    )


st.divider()


# --------------------------------------------------
# FEATURE ENGINEERING TABS
# --------------------------------------------------

tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "Interaction Features",
    "Date Features",
    "Log Transformation",
    "Rename Features",
    "Remove Features"
])


# ==================================================
# TAB 1: INTERACTION FEATURES
# ==================================================

with tab1:

    st.subheader("Create Interaction Feature")

    numeric_columns = df.select_dtypes(
        include="number"
    ).columns.tolist()

    if len(numeric_columns) >= 2:

        col1, col2 = st.columns(2)

        with col1:
            column1 = st.selectbox(
                "Select First Feature",
                numeric_columns,
                key="interaction_column1"
            )

        with col2:
            column2 = st.selectbox(
                "Select Second Feature",
                numeric_columns,
                key="interaction_column2"
            )

        new_column = st.text_input(
            "New Feature Name",
            key="interaction_new_name"
        )

        if st.button(
            "Create Interaction Feature",
            key="create_interaction"
        ):

            try:

                if not new_column.strip():
                    st.error("Enter a feature name.")

                else:

                    updated_df = create_interaction_feature(
                        df,
                        column1,
                        column2,
                        new_column
                    )

                    st.session_state.working_df = updated_df

                    st.success("Interaction feature created.")

                    st.rerun()

            except Exception as error:
                st.error(str(error))

    else:
        st.info("At least two numerical features are required.")


# ==================================================
# TAB 2: DATE FEATURES
# ==================================================

with tab2:

    st.subheader("Extract Date Features")

    date_columns = [
        column for column in df.columns
        if (
            pd.api.types.is_datetime64_any_dtype(df[column])
            or "date" in str(column).lower()
            or "time" in str(column).lower()
        )
    ]

    if date_columns:

        selected_date = st.selectbox(
            "Select Date Column",
            date_columns,
            key="date_feature_column"
        )

        st.info(
            "The selected column will be converted to datetime "
            "before extracting its components."
        )

        if st.button(
            "Extract Date Features",
            key="extract_date_features"
        ):

            try:

                updated_df = create_date_features(
                    df,
                    selected_date
                )

                st.session_state.working_df = updated_df

                st.success("Date features created.")

                st.rerun()

            except Exception as error:
                st.error(str(error))

    else:
        st.info("No possible date columns detected.")


# ==================================================
# TAB 3: LOG TRANSFORMATION
# ==================================================

with tab3:

    st.subheader("Log Transformation")

    numeric_columns = df.select_dtypes(
        include="number"
    ).columns.tolist()

    if numeric_columns:

        selected_log_column = st.selectbox(
            "Select Numerical Feature",
            numeric_columns,
            key="log_feature_column"
        )

        new_log_column = st.text_input(
            "New Feature Name",
            key="log_feature_name"
        )

        st.caption(
            "Creates a new feature using log(1 + x). "
            "The original column remains unchanged."
        )

        if st.button(
            "Apply Log Transformation",
            key="apply_log_transformation"
        ):

            try:

                if not new_log_column.strip():
                    st.error("Enter a new feature name.")

                else:

                    updated_df = create_log_feature(
                        df,
                        selected_log_column,
                        new_log_column
                    )

                    st.session_state.working_df = updated_df

                    st.success("Log feature created.")

                    st.rerun()

            except Exception as error:
                st.error(str(error))

    else:
        st.info("No numerical features available.")


# ==================================================
# TAB 4: RENAME FEATURES
# ==================================================

with tab4:

    st.subheader("Rename Columns")

    selected_column = st.selectbox(
        "Select Existing Feature",
        df.columns.tolist(),
        key="rename_existing_column"
    )

    new_name = st.text_input(
        "Enter New Feature Name",
        key="rename_new_column"
    )

    if st.button(
        "Rename Feature",
        key="rename_feature_button"
    ):

        try:

            updated_df = rename_feature(
                df,
                selected_column,
                new_name
            )

            st.session_state.working_df = updated_df

            st.success("Feature renamed successfully.")

            st.rerun()

        except Exception as error:
            st.error(str(error))


# ==================================================
# TAB 5: REMOVE FEATURES
# ==================================================

with tab5:

    st.subheader("Remove Unnecessary Features")

    selected_features = st.multiselect(
        "Select Features to Remove",
        df.columns.tolist(),
        key="remove_selected_features"
    )

    if selected_features:

        st.warning(
            f"You selected {len(selected_features)} feature(s) for removal."
        )

    if st.button(
        "Remove Selected Features",
        key="remove_features_button",
        disabled=not selected_features
    ):

        if len(selected_features) >= len(df.columns):

            st.error("You cannot remove every feature.")

        else:

            updated_df = remove_features(
                df,
                selected_features
            )

            st.session_state.working_df = updated_df

            st.success("Selected features removed.")

            st.rerun()


# --------------------------------------------------
# FEATURE SUMMARY
# --------------------------------------------------

st.divider()

st.subheader("Current Feature Summary")

st.dataframe(
    get_feature_summary(st.session_state.working_df),
    use_container_width=True,
    hide_index=True
)


# --------------------------------------------------
# DATASET PREVIEW
# --------------------------------------------------

st.subheader("Updated Dataset Preview")

st.dataframe(
    st.session_state.working_df.head(20),
    use_container_width=True
)


st.download_button(
    "⬇️ Download Engineered Dataset",
    data=st.session_state.working_df.to_csv(
        index=False
    ).encode("utf-8"),
    file_name="engineered_dataset.csv",
    mime="text/csv",
    key="download_engineered_dataset"
)


st.divider()

st.caption("ML Autopilot Pro | Feature Engineering Studio")
