
import streamlit as st
import pandas as pd

from src.preprocessing.cleaning import (
    get_missing_summary,
    get_duplicate_count,
    remove_duplicate_rows,
    handle_missing_values,
    drop_columns_with_missing_values,
    get_outlier_details,
    treat_outliers,
    convert_column_type,
    get_cleaning_report
)


# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Data Cleaning | ML Autopilot Pro",
    page_icon="🧹",
    layout="wide"
)


# --------------------------------------------------
# SESSION STATE
# --------------------------------------------------

if "working_df" not in st.session_state:
    st.warning("Please upload a dataset from the Home page first.")
    st.stop()

if st.session_state.working_df is None:
    st.warning("No dataset available. Please upload a dataset.")
    st.stop()

if st.session_state.working_df.empty:
    st.warning("Your dataset is empty.")
    st.stop()

# Keep an unchanged copy for comparison and reset.
if "original_df" not in st.session_state:
    st.session_state.original_df = st.session_state.working_df.copy(deep=True)


def update_dataset(new_df):
    """Save the cleaned DataFrame in session state."""

    st.session_state.working_df = new_df.copy()
    st.success("Dataset updated successfully!")


# Always retrieve the latest working dataset.
df = st.session_state.working_df


# --------------------------------------------------
# HEADER
# --------------------------------------------------

st.title("🧹 Data Cleaning Studio")

st.write(
    "Clean your dataset by handling missing values, "
    "duplicates, outliers, and incorrect data types."
)

st.divider()


# --------------------------------------------------
# DATASET OVERVIEW
# --------------------------------------------------

st.subheader("Current Dataset Overview")

col1, col2, col3, col4 = st.columns(4)

with col1:
    st.metric("Total Rows", f"{df.shape[0]:,}")

with col2:
    st.metric("Total Columns", df.shape[1])

with col3:
    st.metric(
        "Missing Values",
        f"{int(df.isnull().sum().sum()):,}"
    )

with col4:
    st.metric(
        "Duplicate Rows",
        f"{get_duplicate_count(df):,}"
    )

st.divider()


# --------------------------------------------------
# CLEANING TABS
# --------------------------------------------------

tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "Missing Values",
    "Duplicates",
    "Outliers",
    "Data Types",
    "Cleaning Report"
])


# ==================================================
# TAB 1: MISSING VALUES
# ==================================================

with tab1:

    st.subheader("Missing Value Analysis")

    missing_summary = get_missing_summary(df)

    st.dataframe(
        missing_summary,
        use_container_width=True
    )

    total_missing = int(df.isnull().sum().sum())

    if total_missing == 0:
        st.success("No missing values found in your dataset.")

    else:

        st.markdown("### Handle Missing Values")

        selected_column = st.selectbox(
            "Select Column",
            df.columns.tolist(),
            key="clean_missing_column"
        )

        strategy = st.selectbox(
            "Select Cleaning Strategy",
            [
                "Drop rows",
                "Mean",
                "Median",
                "Mode",
                "Constant"
            ],
            key="clean_missing_strategy"
        )

        custom_value = None

        if strategy in ["Mean", "Median"]:

            if not pd.api.types.is_numeric_dtype(df[selected_column]):
                st.warning(
                    "Mean and Median are only available for numerical columns."
                )

        if strategy == "Constant":

            custom_value = st.text_input(
                "Enter replacement value",
                value="Unknown",
                key="clean_missing_constant"
            )

        if st.button(
            "Apply Missing Value Treatment",
            key="apply_missing_treatment"
        ):

            try:

                if strategy in ["Mean", "Median"] and not pd.api.types.is_numeric_dtype(
                    df[selected_column]
                ):
                    st.error(
                        "Choose a numerical column for Mean or Median."
                    )

                else:

                    if strategy == "Constant" and pd.api.types.is_numeric_dtype(
                        df[selected_column]
                    ):
                        custom_value = pd.to_numeric(
                            custom_value,
                            errors="raise"
                        )

                    cleaned_df = handle_missing_values(
                        df,
                        selected_column,
                        strategy,
                        custom_value
                    )

                    update_dataset(cleaned_df)

                    st.rerun()

            except Exception as error:
                st.error(f"Cleaning failed: {error}")

    st.divider()

    st.markdown("### Remove Columns with Excessive Missing Values")

    threshold = st.slider(
        "Missing-value percentage threshold",
        min_value=0,
        max_value=100,
        value=50,
        step=5,
        key="missing_column_threshold"
    )

    st.caption(
        "Columns with a missing-value percentage greater than "
        "the selected threshold will be removed."
    )

    if st.button(
        "Drop High-Missing Columns",
        key="drop_missing_columns"
    ):

        cleaned_df, dropped_columns = drop_columns_with_missing_values(
            df,
            threshold
        )

        if dropped_columns:

            update_dataset(cleaned_df)

            st.write("Removed columns:", ", ".join(map(str, dropped_columns)))

            st.rerun()

        else:
            st.info("No columns exceeded the selected threshold.")


# ==================================================
# TAB 2: DUPLICATE HANDLING
# ==================================================

with tab2:

    st.subheader("Duplicate Records")

    duplicate_count = get_duplicate_count(df)

    col1, col2 = st.columns(2)

    with col1:
        st.metric("Duplicate Rows", duplicate_count)

    with col2:
        st.metric(
            "Unique Rows",
            len(df) - duplicate_count
        )

    if duplicate_count == 0:

        st.success("No duplicate rows found.")

    else:

        st.warning(
            f"Your dataset contains {duplicate_count} duplicate rows."
        )

        st.markdown("### Duplicate Preview")

        duplicate_preview = df[df.duplicated(keep=False)]

        st.dataframe(
            duplicate_preview.head(20),
            use_container_width=True
        )

        if st.button(
            "Remove Duplicate Rows",
            key="remove_duplicate_rows"
        ):

            cleaned_df = remove_duplicate_rows(df)

            update_dataset(cleaned_df)

            st.rerun()


# ==================================================
# TAB 3: OUTLIER TREATMENT
# ==================================================

with tab3:

    st.subheader("Outlier Detection and Treatment")

    numeric_columns = df.select_dtypes(
        include="number"
    ).columns.tolist()

    if not numeric_columns:

        st.info("No numerical columns available.")

    else:

        selected_outlier_column = st.selectbox(
            "Select Numerical Feature",
            numeric_columns,
            key="clean_outlier_column"
        )

        try:

            details = get_outlier_details(
                df,
                selected_outlier_column
            )

            col1, col2, col3 = st.columns(3)

            with col1:
                st.metric(
                    "Outlier Count",
                    details["outlier_count"]
                )

            with col2:
                st.metric(
                    "Lower Bound",
                    f"{details['lower_bound']:.2f}"
                )

            with col3:
                st.metric(
                    "Upper Bound",
                    f"{details['upper_bound']:.2f}"
                )

            st.write(
                f"Outlier Percentage: "
                f"{details['outlier_percentage']}%"
            )

            st.divider()

            st.markdown("### Outlier Treatment Method")

            method = st.radio(
                "Choose Treatment",
                ["Cap", "Remove"],
                horizontal=True,
                key="clean_outlier_method"
            )

            if method == "Cap":

                st.info(
                    "Cap replaces values outside the IQR boundaries "
                    "with the nearest boundary value."
                )

            else:

                st.warning(
                    "Remove deletes entire rows containing outliers "
                    "in the selected feature."
                )

            if st.button(
                "Apply Outlier Treatment",
                key="apply_outlier_treatment"
            ):

                cleaned_df = treat_outliers(
                    df,
                    selected_outlier_column,
                    method
                )

                update_dataset(cleaned_df)

                st.rerun()

        except Exception as error:
            st.error(f"Outlier analysis failed: {error}")


# ==================================================
# TAB 4: DATA TYPE CONVERSION
# ==================================================

with tab4:

    st.subheader("Data Type Correction")

    dtype_summary = pd.DataFrame({
        "Column": df.columns.astype(str),
        "Current Data Type": [
            str(dtype) for dtype in df.dtypes
        ]
    })

    st.dataframe(
        dtype_summary,
        use_container_width=True
    )

    st.divider()

    st.markdown("### Convert Column Data Type")

    selected_type_column = st.selectbox(
        "Select Column",
        df.columns.tolist(),
        key="clean_dtype_column"
    )

    target_type = st.selectbox(
        "Convert To",
        ["Numeric", "Text", "Datetime"],
        key="clean_target_type"
    )

    if st.button(
        "Convert Data Type",
        key="apply_dtype_conversion"
    ):

        try:

            cleaned_df = convert_column_type(
                df,
                selected_type_column,
                target_type
            )

            converted_count = int(
                cleaned_df[selected_type_column].isnull().sum()
                - df[selected_type_column].isnull().sum()
            )

            update_dataset(cleaned_df)

            if converted_count > 0:
                st.warning(
                    f"{converted_count} values could not be converted "
                    "and became missing values."
                )

            st.rerun()

        except Exception as error:
            st.error(f"Conversion failed: {error}")


# ==================================================
# TAB 5: CLEANING REPORT
# ==================================================

with tab5:

    st.subheader("Before and After Cleaning Report")

    original_df = st.session_state.original_df
    current_df = st.session_state.working_df

    report = get_cleaning_report(
        original_df,
        current_df
    )

    st.dataframe(
        report,
        use_container_width=True,
        hide_index=True
    )

    st.divider()

    col1, col2 = st.columns(2)

    with col1:

        st.markdown("### Original Dataset")

        st.write(f"Rows: {original_df.shape[0]}")
        st.write(f"Columns: {original_df.shape[1]}")
        st.write(
            f"Missing Values: {original_df.isnull().sum().sum()}"
        )

    with col2:

        st.markdown("### Cleaned Dataset")

        st.write(f"Rows: {current_df.shape[0]}")
        st.write(f"Columns: {current_df.shape[1]}")
        st.write(
            f"Missing Values: {current_df.isnull().sum().sum()}"
        )

    st.download_button(
        label="⬇️ Download Cleaning Report",
        data=report.to_csv(index=False).encode("utf-8"),
        file_name="data_cleaning_report.csv",
        mime="text/csv",
        key="download_cleaning_report"
    )


# --------------------------------------------------
# DATASET PREVIEW AND DOWNLOAD
# --------------------------------------------------

st.divider()

st.subheader("Cleaned Dataset Preview")

st.dataframe(
    st.session_state.working_df.head(20),
    use_container_width=True
)

csv_data = st.session_state.working_df.to_csv(
    index=False
).encode("utf-8")

st.download_button(
    label="⬇️ Download Cleaned Dataset",
    data=csv_data,
    file_name="cleaned_dataset.csv",
    mime="text/csv",
    key="download_cleaned_dataset"
)


# --------------------------------------------------
# RESET DATASET
# --------------------------------------------------

st.divider()

with st.expander("Reset Dataset"):

    st.warning(
        "This will discard all cleaning changes made during this session "
        "and restore the original uploaded dataset."
    )

    if st.button(
        "Reset to Original Dataset",
        key="reset_cleaned_dataset"
    ):

        st.session_state.working_df = (
            st.session_state.original_df.copy(deep=True)
        )

        st.success("Dataset restored to its original state.")

        st.rerun()


# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.divider()

st.caption(
    "ML Autopilot Pro | Data Cleaning Studio"
)
