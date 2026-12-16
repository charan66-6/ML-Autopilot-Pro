
import streamlit as st
import pandas as pd

from src.data.loader import load_dataset
from src.data.validator import (
    profile_dataset,
    validate_dataset,
    remove_duplicates
)


# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Data Intelligence | ML Autopilot Pro",
    page_icon="📂",
    layout="wide"
)


# --------------------------------------------------
# HEADER
# --------------------------------------------------

st.title("📂 Data Intelligence")

st.write(
    "Upload, inspect, profile, and validate your dataset "
    "before starting your machine learning workflow."
)

st.divider()


# --------------------------------------------------
# FILE UPLOAD
# --------------------------------------------------

st.subheader("Upload Your Dataset")

uploaded_file = st.file_uploader(
    "Choose a CSV or Excel file",
    type=["csv", "xlsx", "xls"],
    help="Supported formats: CSV, XLSX, XLS"
)


# --------------------------------------------------
# LOAD DATASET
# --------------------------------------------------

if uploaded_file is not None:

    try:

        # Load uploaded dataset
        df = load_dataset(uploaded_file)

        if df.empty:
            st.error("The uploaded dataset is empty.")
            st.stop()

        if len(df.columns) == 0:
            st.error("No columns found in the uploaded dataset.")
            st.stop()

        # Initialize session state only when a new file is uploaded
        uploaded_file_id = (
            uploaded_file.name,
            uploaded_file.size
        )

        if st.session_state.get("uploaded_file_id") != uploaded_file_id:

            st.session_state.working_df = df.copy(deep=True)

            st.session_state.original_df = df.copy(deep=True)

            st.session_state.uploaded_file_id = uploaded_file_id

        st.success(
            f"Dataset loaded successfully: {uploaded_file.name}"
        )

    except Exception as error:

        st.error(f"Unable to load dataset: {error}")
        st.stop()


# --------------------------------------------------
# CHECK DATASET AVAILABILITY
# --------------------------------------------------

if "working_df" not in st.session_state:

    st.info(
        "Upload a CSV or Excel dataset to get started."
    )

    st.markdown(
        """
        ### What you can do here

        - Upload CSV and Excel datasets
        - Explore rows and columns
        - Check missing values
        - Identify duplicate records
        - Review data types
        - Generate a dataset profile
        """
    )

    st.stop()


df = st.session_state.working_df

if df is None or df.empty:
    st.warning("No usable dataset is currently available.")
    st.stop()


# --------------------------------------------------
# DATASET OVERVIEW
# --------------------------------------------------

st.divider()

st.subheader("Dataset Overview")

col1, col2, col3, col4 = st.columns(4)

with col1:
    st.metric(
        "Total Rows",
        f"{df.shape[0]:,}"
    )

with col2:
    st.metric(
        "Total Columns",
        df.shape[1]
    )

with col3:
    st.metric(
        "Missing Values",
        f"{int(df.isnull().sum().sum()):,}"
    )

with col4:
    st.metric(
        "Duplicate Rows",
        f"{int(df.duplicated().sum()):,}"
    )


# --------------------------------------------------
# DATASET TABS
# --------------------------------------------------

tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "Data Preview",
    "Data Profile",
    "Data Quality",
    "Column Information",
    "Data Cleaning"
])


# ==================================================
# TAB 1: DATA PREVIEW
# ==================================================

with tab1:

    st.subheader("Dataset Preview")

    st.write("Explore the first and last records.")

    preview_option = st.radio(
        "Select Preview",
        ["First 10 Rows", "Last 10 Rows", "Entire Dataset"],
        horizontal=True,
        key="data_preview_option"
    )

    if preview_option == "First 10 Rows":

        preview_df = df.head(10)

    elif preview_option == "Last 10 Rows":

        preview_df = df.tail(10)

    else:

        preview_df = df

    st.dataframe(
        preview_df,
        use_container_width=True,
        height=400
    )

    st.caption(
        f"Showing {len(preview_df):,} of {len(df):,} rows."
    )


# ==================================================
# TAB 2: DATA PROFILE
# ==================================================

with tab2:

    st.subheader("Dataset Statistical Profile")

    numeric_columns = df.select_dtypes(
        include="number"
    ).columns.tolist()

    categorical_columns = df.select_dtypes(
        include=["object", "category", "string"]
    ).columns.tolist()

    datetime_columns = df.select_dtypes(
        include=["datetime", "datetimetz"]
    ).columns.tolist()

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric(
            "Numerical Columns",
            len(numeric_columns)
        )

    with col2:
        st.metric(
            "Categorical Columns",
            len(categorical_columns)
        )

    with col3:
        st.metric(
            "Datetime Columns",
            len(datetime_columns)
        )

    st.divider()

    st.markdown("### Numerical Statistics")

    if numeric_columns:

        st.dataframe(
            df[numeric_columns].describe().T,
            use_container_width=True
        )

    else:

        st.info("No numerical columns available.")

    st.markdown("### Categorical Statistics")

    if categorical_columns:

        st.dataframe(
            df[categorical_columns].describe().T,
            use_container_width=True
        )

    else:

        st.info("No categorical columns available.")

    st.markdown("### Dataset Memory Usage")

    memory_usage = df.memory_usage(deep=True).sum()

    st.metric(
        "Memory Usage",
        f"{memory_usage / (1024 ** 2):.2f} MB"
    )


# ==================================================
# TAB 3: DATA QUALITY
# ==================================================

with tab3:

    st.subheader("Data Quality Validation")

    validation_messages = validate_dataset(df)

    if validation_messages:

        for message in validation_messages:

            if "error" in message.lower():

                st.error(message)

            elif "warning" in message.lower():

                st.warning(message)

            else:

                st.info(message)

    else:

        st.success("No validation issues reported.")

    st.divider()

    st.markdown("### Missing Value Analysis")

    missing_summary = pd.DataFrame({
        "Column": df.columns.astype(str),
        "Missing Values": df.isnull().sum().values,
        "Missing Percentage": (
            df.isnull().mean().values * 100
        ).round(2)
    })

    st.dataframe(
        missing_summary,
        use_container_width=True,
        hide_index=True
    )

    st.markdown("### Duplicate Analysis")

    duplicate_count = int(df.duplicated().sum())

    if duplicate_count > 0:

        st.warning(
            f"{duplicate_count} duplicate rows detected."
        )

    else:

        st.success("No duplicate rows detected.")


# ==================================================
# TAB 4: COLUMN INFORMATION
# ==================================================

with tab4:

    st.subheader("Column Information")

    column_info = pd.DataFrame({
        "Column": df.columns.astype(str),
        "Data Type": df.dtypes.astype(str).values,
        "Non-Null Count": df.notnull().sum().values,
        "Missing Count": df.isnull().sum().values,
        "Unique Values": df.nunique(dropna=True).values
    })

    st.dataframe(
        column_info,
        use_container_width=True,
        hide_index=True
    )

    st.divider()

    selected_column = st.selectbox(
        "Select a column to explore",
        df.columns.tolist(),
        key="data_intelligence_column"
    )

    st.markdown(f"### Details: {selected_column}")

    col1, col2, col3 = st.columns(3)

    with col1:

        st.metric(
            "Unique Values",
            df[selected_column].nunique()
        )

    with col2:

        st.metric(
            "Missing Values",
            df[selected_column].isnull().sum()
        )

    with col3:

        st.metric(
            "Data Type",
            str(df[selected_column].dtype)
        )

    st.markdown("### Most Frequent Values")

    value_counts = (
        df[selected_column]
        .value_counts(dropna=False)
        .head(10)
        .rename_axis("Value")
        .reset_index(name="Count")
    )

    st.dataframe(
        value_counts,
        use_container_width=True,
        hide_index=True
    )


# ==================================================
# TAB 5: DATA CLEANING
# ==================================================

with tab5:

    st.subheader("Quick Dataset Cleaning")

    st.write(
        "You can remove duplicate records here. "
        "For advanced cleaning, use Data Cleaning Studio."
    )

    duplicate_count = int(df.duplicated().sum())

    st.metric(
        "Duplicate Rows Found",
        duplicate_count
    )

    if duplicate_count > 0:

        if st.button(
            "Remove All Duplicate Rows",
            key="quick_remove_duplicates"
        ):

            cleaned_df = remove_duplicates(df)

            st.session_state.working_df = cleaned_df.copy()

            st.success(
                f"Removed {duplicate_count} duplicate rows."
            )

            st.rerun()

    else:

        st.success("Your dataset has no duplicate rows.")


# --------------------------------------------------
# DOWNLOAD DATASET
# --------------------------------------------------

st.divider()

st.subheader("Download Dataset")

csv_data = st.session_state.working_df.to_csv(
    index=False
).encode("utf-8")

st.download_button(
    label="⬇️ Download Current Dataset",
    data=csv_data,
    file_name="uploaded_dataset.csv",
    mime="text/csv",
    key="download_current_dataset"
)


# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.divider()

st.caption(
    "ML Autopilot Pro | Data Intelligence | "
    "Understand your data before building ML models."
)
