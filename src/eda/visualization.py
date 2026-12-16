
import plotly.express as px
import plotly.graph_objects as go

from src.eda.analysis import get_numeric_columns


def create_histogram(df, column):
    """Create a numerical distribution chart."""

    fig = px.histogram(
        df,
        x=column,
        title=f"Distribution of {column}",
        marginal="box",
        template="plotly_white",
        opacity=0.8
    )

    fig.update_layout(
        xaxis_title=column,
        yaxis_title="Frequency",
        bargap=0.1
    )

    return fig


def create_boxplot(df, column):
    """Create a boxplot for outlier visualization."""

    fig = px.box(
        df,
        y=column,
        title=f"Boxplot of {column}",
        template="plotly_white",
        points="outliers"
    )

    return fig


def create_bar_chart(df, column, top_n=15):
    """Create a frequency chart for categorical data."""

    counts = (
        df[column]
        .fillna("Missing")
        .astype(str)
        .value_counts()
        .head(top_n)
        .reset_index()
    )

    counts.columns = [column, "Count"]

    fig = px.bar(
        counts,
        x=column,
        y="Count",
        title=f"Top Categories in {column}",
        template="plotly_white"
    )

    fig.update_layout(
        xaxis_title=column,
        yaxis_title="Count"
    )

    return fig


def create_correlation_heatmap(df):
    """Create a numerical correlation heatmap."""

    numeric_columns = get_numeric_columns(df)

    if len(numeric_columns) < 2:
        return None

    corr = df[numeric_columns].corr()

    fig = go.Figure(
        data=go.Heatmap(
            z=corr.values,
            x=corr.columns.tolist(),
            y=corr.index.tolist(),
            colorscale="RdBu",
            zmin=-1,
            zmax=1,
            zmid=0,
            text=corr.round(2).values,
            texttemplate="%{text}",
            colorbar_title="Correlation"
        )
    )

    fig.update_layout(
        title="Feature Correlation Heatmap",
        template="plotly_white",
        height=650
    )

    return fig


def create_scatter_plot(df, x_column, y_column, color_column=None):
    """Create a scatter plot between two numerical features."""

    fig = px.scatter(
        df,
        x=x_column,
        y=y_column,
        color=color_column,
        title=f"{x_column} vs {y_column}",
        template="plotly_white",
        opacity=0.7
    )

    return fig


def create_line_plot(df, x_column, y_column):
    """Create a line chart between selected columns."""

    fig = px.line(
        df,
        x=x_column,
        y=y_column,
        title=f"{y_column} over {x_column}",
        template="plotly_white"
    )

    return fig
