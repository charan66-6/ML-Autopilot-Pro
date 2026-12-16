
import time

from sklearn.model_selection import (
    GridSearchCV,
    RandomizedSearchCV,
    StratifiedKFold,
    KFold
)

from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor


# --------------------------------------------------
# PARAMETER GRIDS
# --------------------------------------------------

CLASSIFICATION_PARAMS = {

    "Logistic Regression": {
        "C": [0.01, 0.1, 1, 10],
        "solver": ["lbfgs"],
        "max_iter": [1000]
    },

    "Decision Tree": {
        "max_depth": [None, 5, 10, 20],
        "min_samples_split": [2, 5, 10],
        "min_samples_leaf": [1, 2, 4],
        "criterion": ["gini", "entropy"]
    },

    "Random Forest": {
        "n_estimators": [100, 150, 200],
        "max_depth": [None, 10, 20],
        "min_samples_split": [2, 5],
        "min_samples_leaf": [1, 2],
        "max_features": ["sqrt", "log2"]
    }
}


REGRESSION_PARAMS = {

    "Ridge Regression": {
        "alpha": [0.01, 0.1, 1, 10, 100]
    },

    "Decision Tree": {
        "max_depth": [None, 5, 10, 20],
        "min_samples_split": [2, 5, 10],
        "min_samples_leaf": [1, 2, 4]
    },

    "Random Forest": {
        "n_estimators": [100, 150, 200],
        "max_depth": [None, 10, 20],
        "min_samples_split": [2, 5],
        "min_samples_leaf": [1, 2],
        "max_features": [1.0, "sqrt"]
    }
}


# --------------------------------------------------
# MODEL COLLECTION
# --------------------------------------------------

def get_optimization_model(model_name, task_type):

    if task_type == "Classification":

        models = {
            "Logistic Regression": LogisticRegression(
                random_state=42
            ),

            "Decision Tree": DecisionTreeClassifier(
                random_state=42
            ),

            "Random Forest": RandomForestClassifier(
                random_state=42,
                n_jobs=1
            )
        }

    else:

        models = {
            "Ridge Regression": Ridge(),

            "Decision Tree": DecisionTreeRegressor(
                random_state=42
            ),

            "Random Forest": RandomForestRegressor(
                random_state=42,
                n_jobs=1
            )
        }

    if model_name not in models:
        raise ValueError(
            f"Unsupported optimization model: {model_name}"
        )

    return models[model_name]


# --------------------------------------------------
# PARAMETER GRID
# --------------------------------------------------

def get_parameter_grid(model_name, task_type):

    if task_type == "Classification":
        return CLASSIFICATION_PARAMS[model_name]

    return REGRESSION_PARAMS[model_name]


# --------------------------------------------------
# OPTIMIZATION ENGINE
# --------------------------------------------------

def optimize_model(
    model_name,
    task_type,
    X_train,
    y_train,
    search_type="GridSearchCV",
    cv_folds=3,
    scoring=None,
    n_iter=10
):

    model = get_optimization_model(
        model_name,
        task_type
    )

    param_grid = get_parameter_grid(
        model_name,
        task_type
    )

    if task_type == "Classification":

        cv = StratifiedKFold(
            n_splits=cv_folds,
            shuffle=True,
            random_state=42
        )

        if scoring is None:
            scoring = "f1_weighted"

    else:

        cv = KFold(
            n_splits=cv_folds,
            shuffle=True,
            random_state=42
        )

        if scoring is None:
            scoring = "r2"

    start_time = time.time()

    if search_type == "GridSearchCV":

        search = GridSearchCV(
            estimator=model,
            param_grid=param_grid,
            scoring=scoring,
            cv=cv,
            n_jobs=-1,
            verbose=1,
            refit=True
        )

    elif search_type == "RandomizedSearchCV":

        search = RandomizedSearchCV(
            estimator=model,
            param_distributions=param_grid,
            n_iter=n_iter,
            scoring=scoring,
            cv=cv,
            n_jobs=-1,
            random_state=42,
            verbose=1,
            refit=True
        )

    else:
        raise ValueError("Invalid search type")

    search.fit(X_train, y_train)

    optimization_time = time.time() - start_time

    return {
        "best_model": search.best_estimator_,
        "best_params": search.best_params_,
        "best_score": search.best_score_,
        "best_index": search.best_index_,
        "cv_results": search.cv_results_,
        "optimization_time": optimization_time,
        "search_object": search
    }
