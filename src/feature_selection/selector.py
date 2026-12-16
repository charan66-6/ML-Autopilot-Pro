
import numpy as np
import pandas as pd

from sklearn.feature_selection import (
    VarianceThreshold,
    SelectKBest,
    f_classif,
    f_regression,
    RFE
)

from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.ensemble import RandomForestRegressor


# --------------------------------------------------
# VARIANCE THRESHOLD
# --------------------------------------------------

def variance_selection(X_train, threshold=0.0):

    selector = VarianceThreshold(
        threshold=threshold
    )

    X_selected = selector.fit_transform(X_train)

    selected_features = X_train.columns[
        selector.get_support()
    ].tolist()

    return selector, X_selected, selected_features


# --------------------------------------------------
# SELECT KBEST
# --------------------------------------------------

def kbest_selection(
    X_train,
    y_train,
    task_type,
    k=10
):

    score_function = (
        f_classif
        if task_type == "Classification"
        else f_regression
    )

    k = min(k, X_train.shape[1])

    selector = SelectKBest(
        score_func=score_function,
        k=k
    )

    X_selected = selector.fit_transform(
        X_train,
        y_train
    )

    selected_features = X_train.columns[
        selector.get_support()
    ].tolist()

    scores = pd.DataFrame({
        "Feature": X_train.columns,
        "Score": selector.scores_
    })

    scores["Score"] = scores["Score"].replace(
        [np.inf, -np.inf],
        np.nan
    )

    scores = scores.sort_values(
        "Score",
        ascending=False
    )

    return selector, X_selected, selected_features, scores


# --------------------------------------------------
# RANDOM FOREST FEATURE IMPORTANCE
# --------------------------------------------------

def random_forest_importance(
    X_train,
    y_train,
    task_type
):

    if task_type == "Classification":

        model = RandomForestClassifier(
            n_estimators=100,
            random_state=42,
            n_jobs=-1
        )

    else:

        model = RandomForestRegressor(
            n_estimators=100,
            random_state=42,
            n_jobs=-1
        )

    model.fit(
        X_train,
        y_train
    )

    importance_df = pd.DataFrame({
        "Feature": X_train.columns,
        "Importance": model.feature_importances_
    })

    importance_df = importance_df.sort_values(
        "Importance",
        ascending=False
    )

    return model, importance_df


# --------------------------------------------------
# RECURSIVE FEATURE ELIMINATION
# --------------------------------------------------

def rfe_selection(
    X_train,
    y_train,
    task_type,
    n_features=10
):

    if task_type == "Classification":

        estimator = RandomForestClassifier(
            n_estimators=50,
            random_state=42,
            n_jobs=-1
        )

    else:

        estimator = RandomForestRegressor(
            n_estimators=50,
            random_state=42,
            n_jobs=-1
        )

    n_features = min(
        n_features,
        X_train.shape[1]
    )

    selector = RFE(
        estimator=estimator,
        n_features_to_select=n_features,
        step=1
    )

    X_selected = selector.fit_transform(
        X_train,
        y_train
    )

    selected_features = X_train.columns[
        selector.get_support()
    ].tolist()

    ranking_df = pd.DataFrame({
        "Feature": X_train.columns,
        "Ranking": selector.ranking_,
        "Selected": selector.support_
    }).sort_values("Ranking")

    return selector, X_selected, selected_features, ranking_df


# --------------------------------------------------
# PCA
# --------------------------------------------------

def apply_pca(
    X_train,
    X_test,
    n_components=0.95
):

    pca = PCA(
        n_components=n_components,
        random_state=42
    )

    X_train_pca = pca.fit_transform(X_train)

    X_test_pca = pca.transform(X_test)

    explained_variance = pd.DataFrame({
        "Component": [
            f"PC{i + 1}"
            for i in range(len(pca.explained_variance_ratio_))
        ],
        "Explained Variance": pca.explained_variance_ratio_
    })

    return (
        pca,
        X_train_pca,
        X_test_pca,
        explained_variance
    )
