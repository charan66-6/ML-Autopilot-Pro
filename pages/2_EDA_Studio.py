
import streamlit as st
import pandas as pd

from src.eda.analysis import (
    get_numeric_columns,
    get_categorical_columns,
    get_numeric_summary,
    get_categorical_summary,
    get_correlation_matrix,
    get_outlier_summary,
)

from src.eda.visualization import (
    create_histogram,
    create_boxplot,
    create_bar_chart,
    create_correlation_heatmap,
    create_scatter_plot,
    create_line_plot,
)


# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="EDA Studio | ML Autopilot Pro",
    page_icon="📊",
    layout="wide"
)


# --------------------------------------------------
# PAGE HEADER
# --------------------------------------------------

st.title("📊 EDA Studio")

st.write(
    "Explore your dataset using statistical analysis, "
    "interactive visualizations, correlation analysis, "
    "and outlier detection."
)

st.divider()


# --------------------------------------------------
# GET DATASET
# --------------------------------------------------

if "working_df" not in st.session_state:
    st.warning("Please upload a dataset from the Home page first.")
    st.stop()

df = st.session_state.working_df

if df is None or df.empty:
    st.warning("Your dataset is empty. Please upload a valid dataset.")
    st.stop()


# --------------------------------------------------
# DATASET INFORMATION
# --------------------------------------------------

numeric_columns = get_numeric_columns(df)
categorical_columns = get_categorical_columns(df)

col1, col2, col3, col4 = st.columns(4)

with col1:
    st.metric("Total Rows", f"{df.shape[0]:,}")

with col2:
    st.metric("Total Columns", df.shape[1])

with col3:
    st.metric("Numerical Features", len(numeric_columns))

with col4:
    st.metric("Categorical Features", len(categorical_columns))

st.divider()


# --------------------------------------------------
# EDA TABS
# --------------------------------------------------

(
    tab1,
    tab2,
    tab3,
    tab4,
    tab5
) = st.tabs([
    "📈 Univariate Analysis",
    "🔗 Bivariate Analysis",
    "🔥 Correlation Analysis",
    "🚨 Outlier Detection",
    "📋 Statistical Summary"
])


# ==================================================
# TAB 1: UNIVARIATE ANALYSIS
# ==================================================

with tab1:

    st.subheader("Univariate Analysis")

    st.write(
        "Analyze individual numerical and categorical features."
    )

    if numeric_columns:

        st.markdown("### Numerical Feature Analysis")

        selected_numeric = st.selectbox(
            "Select Numerical Feature",
            numeric_columns,
            key="eda_univariate_numeric"
        )

        col1, col2 = st.columns(2)

        with col1:

            st.markdown("#### Distribution")

            fig = create_histogram(
                df,
                selected_numeric
            )

            st.plotly_chart(
                fig,
                use_container_width=True,
                key="univariate_histogram"
            )

        with col2:

            st.markdown("#### Boxplot")

            fig = create_boxplot(
                df,
                selected_numeric
            )

            st.plotly_chart(
                fig,
                use_container_width=True,
                key="univariate_boxplot"
            )

    else:
        st.info("No numerical columns available.")

    st.divider()

    if categorical_columns:

        st.markdown("### Categorical Feature Analysis")

        selected_category = st.selectbox(
            "Select Categorical Feature",
            categorical_columns,
            key="eda_univariate_category"
        )

        fig = create_bar_chart(
            df,
            selected_category
        )

        st.plotly_chart(
            fig,
            use_container_width=True,
            key="categorical_bar_chart"
        )

    else:
        st.info("No categorical columns available.")


# ==================================================
# TAB 2: BIVARIATE ANALYSIS
# ==================================================

with tab2:

    st.subheader("Bivariate Analysis")

    st.write(
        "Explore relationships between two or more features."
    )

    if len(numeric_columns) >= 2:

        st.markdown("### Scatter Plot")

        col1, col2, col3 = st.columns(3)

        with col1:

            x_column = st.selectbox(
                "X-axis Feature",
                numeric_columns,
                key="eda_scatter_x"
            )

        with col2:

            y_options = [
                col for col in numeric_columns
                if col != x_column
            ]

            y_column = st.selectbox(
                "Y-axis Feature",
                y_options,
                key="eda_scatter_y"
            )

        with col3:

            color_options = [None] + categorical_columns

            selected_color = st.selectbox(
                "Color Group (Optional)",
                color_options,
                key="eda_scatter_color"
            )

        fig = create_scatter_plot(
            df,
            x_column,
            y_column,
            selected_color
        )

        st.plotly_chart(
            fig,
            use_container_width=True,
            key="bivariate_scatter_plot"
        )

        st.divider()

        st.markdown("### Line Plot")

        col1, col2 = st.columns(2)

        with col1:

            line_x = st.selectbox(
                "Line X-axis",
                numeric_columns,
                key="eda_line_x"
            )

        with col2:

            line_y_options = [
                col for col in numeric_columns
                if col != line_x
            ]

            line_y = st.selectbox(
                "Line Y-axis",
                line_y_options,
                key="eda_line_y"
            )

        fig = create_line_plot(
            df,
            line_x,
            line_y
        )

        st.plotly_chart(
            fig,
            use_container_width=True,
            key="bivariate_line_plot"
        )

    else:
        st.info(
            "Bivariate numerical analysis requires at least "
            "two numerical columns."
        )


# ==================================================
# TAB 3: CORRELATION ANALYSIS
# ==================================================

with tab3:

    st.subheader("Correlation Analysis")

    st.write(
        "Understand the strength and direction of relationships "
        "between numerical features."
    )

    if len(numeric_columns) >= 2:

        correlation = get_correlation_matrix(df)

        fig = create_correlation_heatmap(
            correlation
        )

        st.plotly_chart(
            fig,
            use_container_width=True,
            key="correlation_heatmap"
        )

        st.markdown("### Correlation Matrix")

        st.dataframe(
            correlation,
            use_container_width=True
        )

        st.download_button(
            label="⬇️ Download Correlation Matrix",
            data=correlation.to_csv().encode("utf-8"),
            file_name="correlation_matrix.csv",
            mime="text/csv",
            key="download_correlation"
        )

    else:
        st.info(
            "Correlation analysis requires at least "
            "two numerical columns."
        )


# ==================================================
# TAB 4: OUTLIER DETECTION
# ==================================================

with tab4:

    st.subheader("Outlier Detection")

    st.write(
        "Identify potential outliers using the "
        "Interquartile Range (IQR) method."
    )

    if numeric_columns:

        outlier_summary = get_outlier_summary(df)

        st.markdown("### Outlier Summary")

        st.dataframe(
            outlier_summary,
            use_container_width=True
        )

        st.download_button(
            label="⬇️ Download Outlier Report",
            data=outlier_summary.to_csv(index=False).encode("utf-8"),
            file_name="outlier_report.csv",
            mime="text/csv",
            key="download_outlier_report"
        )

        st.divider()

        st.markdown("### Feature-wise Outlier Visualization")

        selected_outlier = st.selectbox(
            "Select Feature",
            numeric_columns,
            key="eda_outlier_feature"
        )

        fig = create_boxplot(
            df,
            selected_outlier
        )

        st.plotly_chart(
            fig,
            use_container_width=True,
            key="outlier_boxplot"
        )

    else:
        st.info("No numerical columns available for outlier detection.")


# ==================================================
# TAB 5: STATISTICAL SUMMARY
# ==================================================

with tab5:

    st.subheader("Statistical Summary")

    if numeric_columns:

        st.markdown("### Numerical Summary")

        numeric_summary = get_numeric_summary(df)

        st.dataframe(
            numeric_summary,
            use_container_width=True
        )

        st.download_button(
            label="⬇️ Download Numerical Summary",
            data=numeric_summary.to_csv().encode("utf-8"),
            file_name="numerical_summary.csv",
            mime="text/csv",
            key="download_numeric_summary"
        )

    else:
        st.info("No numerical columns available.")

    st.divider()

    if categorical_columns:

        st.markdown("### Categorical Summary")

        categorical_summary = get_categorical_summary(df)

        st.dataframe(
            categorical_summary,
            use_container_width=True
        )

        st.download_button(
            label="⬇️ Download Categorical Summary",
            data=categorical_summary.to_csv().encode("utf-8"),
            file_name="categorical_summary.csv",
            mime="text/csv",
            key="download_categorical_summary"
        )

    else:
        st.info("No categorical columns available.")


# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.divider()

st.caption(
    "ML Autopilot Pro | EDA Studio | Explore your data before modeling."
)
