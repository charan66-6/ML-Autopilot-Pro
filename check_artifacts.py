
import joblib
from pathlib import Path

model_path = Path("artifacts/models/best_model.joblib")
preprocessor_path = Path(
    "artifacts/preprocessors/preprocessing_pipeline.joblib"
)

print("\n========== ARTIFACT DIAGNOSTICS ==========")

for path in [model_path, preprocessor_path]:

    print(f"\nFile: {path}")
    print("Exists:", path.exists())

    if path.exists():
        print("Size:", path.stat().st_size, "bytes")

print("\n========== PREPROCESSOR TEST ==========")

try:
    preprocessor = joblib.load(preprocessor_path)

    print("Preprocessor loaded successfully!")
    print("Raw features:", preprocessor.n_features_in_)
    print(
        "Transformed features:",
        len(preprocessor.get_feature_names_out())
    )

except Exception as error:
    print("Preprocessor loading failed:", repr(error))

print("\n========== MODEL TEST ==========")

try:
    model_artifact = joblib.load(model_path)

    model = (
        model_artifact["model"]
        if isinstance(model_artifact, dict)
        else model_artifact
    )

    print("Model loaded successfully!")
    print("Model:", type(model).__name__)
    print("Expected features:", model.n_features_in_)

except Exception as error:
    print("Model loading failed:", repr(error))
