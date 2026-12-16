
import os
import joblib
import numpy as np
import pandas as pd

from pathlib import Path
from sklearn.base import clone
from sklearn.pipeline import Pipeline

from sklearn.linear_model import (
    LogisticRegression,
    LinearRegression,
    Ridge
)

from sklearn.tree import (
    DecisionTreeClassifier,
    DecisionTreeRegressor
)

from sklearn.ensemble import (
    RandomForestClassifier,
    ExtraTreesClassifier,
    RandomForestRegressor,
    ExtraTreesRegressor
)

from sklearn.svm import LinearSVC

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    mean_absolute_error,
    mean_squared_error,
    r2_score
)


# ==================================================
# CLASSIFICATION MODELS
# ==================================================

CLASSIFICATION_MODELS = {
    "Logistic Regression": LogisticRegression(
        max_iter=1000,
        random_state=42
    ),

    "Decision Tree": DecisionTreeClassifier(
        random_state=42
    ),

    "Random Forest": RandomForestClassifier(
        n_estimators=100,
        random_state=42,
        n_jobs=-1
    ),

    "Extra Trees": ExtraTreesClassifier(
        n_estimators=100,
        random_state=42,
        n_jobs=-1
    ),

    "Linear SVM": LinearSVC(
        random_state=42,
        max_iter=5000
    )
}


# ==================================================
# REGRESSION MODELS
# ==================================================

REGRESSION_MODELS = {
    "Linear Regression": LinearRegression(),

    "Ridge Regression": Ridge(),

    "Decision Tree": DecisionTreeRegressor(
        random_state=42
    ),

    "Random Forest": RandomForestRegressor(
        n_estimators=100,
        random_state=42,
        n_jobs=-1
    ),

    "Extra Trees": ExtraTreesRegressor(
        n_estimators=100,
        random_state=42,
        n_jobs=-1
    )
}


# ==================================================
# CLASSIFICATION EVALUATION
# ==================================================

def evaluate_classification(model, X_test, y_test):

    predictions = model.predict(X_test)

    metrics = {
        "Accuracy": accuracy_score(
            y_test,
            predictions
        ),

        "Precision": precision_score(
            y_test,
            predictions,
            average="weighted",
            zero_division=0
        ),

        "Recall": recall_score(
            y_test,
            predictions,
            average="weighted",
            zero_division=0
        ),

        "F1 Score": f1_score(
            y_test,
            predictions,
            average="weighted",
            zero_division=0
        ),

        "Confusion Matrix": confusion_matrix(
            y_test,
            predictions
        ),

        "Predictions": predictions
    }

    return metrics


# ==================================================
# REGRESSION EVALUATION
# ==================================================

def evaluate_regression(model, X_test, y_test):

    predictions = model.predict(X_test)

    mse = mean_squared_error(
        y_test,
        predictions
    )

    metrics = {
        "MAE": mean_absolute_error(
            y_test,
            predictions
        ),

        "MSE": mse,

        "RMSE": np.sqrt(mse),

        "R2 Score": r2_score(
            y_test,
            predictions
        ),

        "Predictions": predictions
    }

    return metrics


# ==================================================
# TRAIN MODELS
# ==================================================

def train_models(
    X_train,
    X_test,
    y_train,
    y_test,
    task_type,
    selected_models
):

    # Validate inputs
    if X_train.shape[1] != X_test.shape[1]:
        raise ValueError(
            "Training and testing feature counts are different."
        )

    if X_train.shape[1] == 0:
        raise ValueError(
            "No training features are available."
        )

    if len(X_train) != len(y_train):
        raise ValueError(
            "X_train and y_train have different row counts."
        )

    if len(X_test) != len(y_test):
        raise ValueError(
            "X_test and y_test have different row counts."
        )

    if task_type == "Classification":
        model_dictionary = CLASSIFICATION_MODELS

    elif task_type == "Regression":
        model_dictionary = REGRESSION_MODELS

    else:
        raise ValueError(
            f"Unsupported task type: {task_type}"
        )

    results = []

    trained_models = {}

    errors = {}

    # Train selected models
    for model_name in selected_models:

        if model_name not in model_dictionary:
            errors[model_name] = "Unknown model selection."
            continue

        try:

            model = clone(
                model_dictionary[model_name]
            )

            model.fit(
                X_train,
                y_train
            )

            # Evaluate model
            if task_type == "Classification":

                metrics = evaluate_classification(
                    model,
                    X_test,
                    y_test
                )

                score = metrics["F1 Score"]

            else:

                metrics = evaluate_regression(
                    model,
                    X_test,
                    y_test
                )

                score = metrics["R2 Score"]

            # --------------------------------------------------
            # STORE MODEL INFORMATION
            # --------------------------------------------------

            trained_models[model_name] = {

                "model": model,

                "metrics": metrics,

                # Compatibility with Model Evaluation Studio
                "predictions": metrics["Predictions"],

                # Additional useful information
                "score": score,

                "model_name": model_name,

                "task_type": task_type
            }

            # Store comparison results
            results.append({

                "Model": model_name,

                **{
                    key: value
                    for key, value in metrics.items()
                    if key not in [
                        "Predictions",
                        "Confusion Matrix"
                    ]
                }

            })

        except Exception as error:

            errors[model_name] = str(error)

    if not results:

        raise ValueError(
            "No models were trained successfully. "
            f"Errors: {errors}"
        )

    # --------------------------------------------------
    # MODEL COMPARISON
    # --------------------------------------------------

    results_df = pd.DataFrame(results)

    if task_type == "Classification":
        score_column = "F1 Score"
    else:
        score_column = "R2 Score"

    results_df = results_df.sort_values(
        by=score_column,
        ascending=False
    ).reset_index(drop=True)

    best_model_name = results_df.iloc[0]["Model"]

    return (
        results_df,
        trained_models,
        best_model_name,
        errors
    )


# ==================================================
# SAVE BEST MODEL + PREPROCESSOR
# ==================================================

def save_best_model(
    model,
    model_name,
    task_type,
    metrics,
    target_column,
    preprocessor,
    raw_feature_names=None,
    transformed_feature_names=None
):

    if preprocessor is None:
        raise ValueError(
            "Fitted preprocessor is missing. "
            "Run Preprocessing Studio first."
        )

    if not hasattr(preprocessor, "feature_names_in_"):
        raise ValueError(
            "The preprocessor does not appear to be fitted."
        )

    fitted_raw_features = list(
        preprocessor.feature_names_in_
    )

    if raw_feature_names is not None:

        if list(raw_feature_names) != fitted_raw_features:

            raise ValueError(
                "Raw feature names do not match the fitted preprocessor."
            )

    # --------------------------------------------------
    # CHECK FEATURE COUNTS
    # --------------------------------------------------

    expected_features = getattr(
        model,
        "n_features_in_",
        None
    )

    transformed_names = list(
        preprocessor.get_feature_names_out()
    )

    if expected_features is not None:

        if len(transformed_names) != expected_features:

            raise ValueError(
                "Feature mismatch: preprocessor produces "
                f"{len(transformed_names)} features, but model expects "
                f"{expected_features}."
            )

    # --------------------------------------------------
    # CREATE DEPLOYMENT PIPELINE
    # --------------------------------------------------

    deployment_pipeline = Pipeline([

        ("preprocessor", preprocessor),

        ("model", model)

    ])

    # --------------------------------------------------
    # CREATE ARTIFACT
    # --------------------------------------------------

    artifact = {

        "pipeline": deployment_pipeline,

        "model": model,

        "preprocessor": preprocessor,

        "model_name": model_name,

        "task_type": task_type,

        "metrics": metrics,

        "target_column": target_column,

        "raw_feature_names": fitted_raw_features,

        "transformed_feature_names": (
            list(transformed_feature_names)
            if transformed_feature_names is not None
            else transformed_names
        ),

        "artifact_version": 2

    }

    # --------------------------------------------------
    # SAVE ATOMICALLY
    # --------------------------------------------------

    output_directory = Path(
        "artifacts/models"
    )

    output_directory.mkdir(
        parents=True,
        exist_ok=True
    )

    model_path = (
        output_directory / "best_model.joblib"
    )

    temporary_path = (
        output_directory / "best_model.tmp"
    )

    try:

        # Save temporary artifact
        joblib.dump(
            artifact,
            temporary_path
        )

        # Verify saved artifact
        verification = joblib.load(
            temporary_path
        )

        if "pipeline" not in verification:
            raise ValueError(
                "Saved artifact verification failed."
            )

        if temporary_path.stat().st_size == 0:
            raise ValueError(
                "The temporary model file is empty."
            )

        # Replace final model only after verification
        os.replace(
            temporary_path,
            model_path
        )

    except Exception:

        if temporary_path.exists():
            temporary_path.unlink()

        raise

    if not model_path.exists():
        raise RuntimeError(
            "Model file was not created."
        )

    if model_path.stat().st_size == 0:
        raise RuntimeError(
            "The saved model file is empty."
        )

    return str(model_path)
