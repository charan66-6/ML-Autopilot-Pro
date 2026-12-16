
import numpy as np
import pandas as pd
import shap

from sklearn.ensemble import (
    RandomForestClassifier,
    RandomForestRegressor,
    ExtraTreesClassifier,
    ExtraTreesRegressor,
    GradientBoostingClassifier,
    GradientBoostingRegressor
)
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor


def get_feature_importance(model, feature_names):
    """
    Extract feature importance from a trained model.
    Supports tree-based models and linear models.
    """

    if hasattr(model, "feature_importances_"):
        importance = model.feature_importances_

    elif hasattr(model, "coef_"):
        importance = np.abs(model.coef_)

        if importance.ndim > 1:
            importance = np.mean(importance, axis=0)

    else:
        raise ValueError(
            "This model does not provide built-in feature importance."
        )

    if len(importance) != len(feature_names):
        raise ValueError("Feature names and importance values do not match.")

    result = pd.DataFrame({
        "Feature": feature_names,
        "Importance": importance
    })

    return result.sort_values(
        by="Importance",
        ascending=False
    ).reset_index(drop=True)


def get_tree_explainer(model, background_data):
    """
    Create a SHAP TreeExplainer for supported tree-based models.
    """

    supported_models = (
        RandomForestClassifier,
        RandomForestRegressor,
        ExtraTreesClassifier,
        ExtraTreesRegressor,
        GradientBoostingClassifier,
        GradientBoostingRegressor,
        DecisionTreeClassifier,
        DecisionTreeRegressor
    )

    if not isinstance(model, supported_models):
        raise ValueError(
            "SHAP TreeExplainer currently supports the selected tree-based "
            "models only."
        )

    return shap.TreeExplainer(model, data=background_data)


def calculate_shap_values(
    model,
    X_background,
    X_explain,
    task_type="Classification",
    class_index=1
):
    """
    Calculate SHAP values for a trained tree-based model.

    X_background: Training samples used as the SHAP background.
    X_explain: Samples whose predictions need explanations.
    """

    if not isinstance(X_background, pd.DataFrame):
        raise TypeError("X_background must be a pandas DataFrame.")

    if not isinstance(X_explain, pd.DataFrame):
        raise TypeError("X_explain must be a pandas DataFrame.")

    if list(X_background.columns) != list(X_explain.columns):
        raise ValueError(
            "Training and explanation datasets must have matching columns."
        )

    if X_explain.empty or X_background.empty:
        raise ValueError("Input data cannot be empty.")

    # Convert pandas sparse columns to dense if necessary.
    if any(
        isinstance(dtype, pd.SparseDtype)
        for dtype in X_background.dtypes
    ):
        X_background = X_background.sparse.to_dense()

    if any(
        isinstance(dtype, pd.SparseDtype)
        for dtype in X_explain.dtypes
    ):
        X_explain = X_explain.sparse.to_dense()

    explainer = get_tree_explainer(model, X_background)

    shap_values = explainer.shap_values(X_explain)

    # Handle SHAP output for classification models.
    if task_type == "Classification" and isinstance(shap_values, list):

        if class_index >= len(shap_values):
            raise ValueError("Invalid class index.")

        shap_values = shap_values[class_index]

    elif (
        task_type == "Classification"
        and isinstance(shap_values, np.ndarray)
        and shap_values.ndim == 3
    ):

        if class_index >= shap_values.shape[2]:
            raise ValueError("Invalid class index.")

        shap_values = shap_values[:, :, class_index]

    return explainer, shap_values


def get_shap_summary(
    shap_values,
    X_explain
):
    """
    Create a DataFrame containing mean absolute SHAP values.
    """

    values = np.asarray(shap_values)

    if values.ndim == 3:
        values = np.mean(np.abs(values), axis=2)

    if values.ndim != 2:
        raise ValueError("Unexpected SHAP values format.")

    importance = np.mean(np.abs(values), axis=0)

    summary = pd.DataFrame({
        "Feature": X_explain.columns,
        "Mean Absolute SHAP": importance
    })

    return summary.sort_values(
        by="Mean Absolute SHAP",
        ascending=False
    ).reset_index(drop=True)


def explain_single_prediction(
    shap_values,
    X_explain,
    row_index=0
):
    """
    Return SHAP values for one prediction.
    """

    values = np.asarray(shap_values)

    if row_index < 0 or row_index >= len(X_explain):
        raise IndexError("Invalid row index.")

    if values.ndim == 3:
        values = values[:, :, 0]

    row_values = values[row_index]

    explanation = pd.DataFrame({
        "Feature": X_explain.columns,
        "Feature Value": X_explain.iloc[row_index].values,
        "SHAP Value": row_values
    })

    explanation["Absolute SHAP"] = explanation["SHAP Value"].abs()

    return explanation.sort_values(
        by="Absolute SHAP",
        ascending=False
    ).reset_index(drop=True)
