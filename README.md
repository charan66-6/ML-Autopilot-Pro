# 🚀 ML Autopilot Pro

### An End-to-End Automated Machine Learning Platform

ML Autopilot Pro is an interactive, modular machine learning platform developed using **Python and Streamlit**. It simplifies the machine learning lifecycle by providing a structured workflow, from raw dataset analysis and preprocessing to model training, evaluation, optimization, explainability, and prediction.

The platform aims to make machine learning workflows easier, faster, and more accessible through an intuitive web application.

---

## ✨ Key Features

### 1. Data Intelligence
- Upload CSV and Excel datasets.
- Preview uploaded datasets.
- Analyze dataset dimensions and structure.
- Automatic data type detection.
- Column profiling and unique value analysis.
- Missing value analysis.
- Duplicate detection and removal.
- Constant column detection.
- Numerical statistical summaries.
- Download processed datasets.

### 2. Exploratory Data Analysis (EDA)
- Univariate and bivariate analysis.
- Numerical and categorical feature analysis.
- Correlation analysis.
- Distribution visualizations.
- Interactive charts and graphs.
- Data insights and statistical summaries.

### 3. Data Cleaning
- Missing value analysis and handling.
- Duplicate record removal.
- Data quality checks.
- Dataset cleaning operations.

### 4. Feature Engineering
- Feature creation and transformation.
- Feature manipulation.
- Preparation of meaningful input variables.
- Improved dataset representation.

### 5. Preprocessing Studio
- Numerical feature scaling.
- Categorical feature encoding.
- Data transformation.
- Preprocessing pipelines.
- Train-test data preparation.

### 6. Model Training
- Classification and regression workflows.
- Multiple machine learning algorithms.
- Automated model training.
- Model comparison.
- Model artifact saving.

### 7. Model Evaluation
- Classification performance evaluation.
- Regression performance evaluation.
- Performance metrics and visualizations.
- Actual vs. predicted analysis.
- Model performance comparison.

### 8. Hyperparameter Optimization
- Hyperparameter tuning.
- Model optimization.
- Cross-validation.
- Optimized model saving.

### 9. Feature Selection and PCA
- Feature selection techniques.
- Feature importance analysis.
- Dimensionality reduction.
- Principal Component Analysis (PCA).

### 10. Model Explainability
- Model interpretation using SHAP.
- Global feature importance.
- Individual prediction explanations.
- Feature contribution analysis.

### 11. Prediction Studio
- Single-record prediction.
- Batch prediction.
- Prediction results.
- Confidence scores where supported.

---

## 🛠️ Technologies Used

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Frontend Framework | Streamlit |
| Data Manipulation | Pandas, NumPy |
| Machine Learning | Scikit-learn |
| Data Visualization | Matplotlib, Plotly |
| Explainable AI | SHAP |
| Model Persistence | Joblib |
| Excel Processing | Openpyxl, xlrd |
| Testing | Pytest |
| Version Control | Git, GitHub |

---

## 📂 Project Structure

```text
ML-Autopilot-Pro/
│
├── artifacts/
│   ├── models/
│   │   ├── best_model.joblib
│   │   └── optimized_model.joblib
│   │
│   ├── preprocessors/
│   │   └── preprocessing_pipeline.joblib
│   │
│   ├── plots/
│   └── reports/
│
├── pages/
│   ├── 1_Data_Intelligence.py
│   ├── 2_EDA_Studio.py
│   ├── 3_Data_Cleaning.py
│   ├── 4_Feature_Engineering.py
│   ├── 5_Preprocessing_Studio.py
│   ├── 6_Model_Training.py
│   ├── 7_Model_Evaluation.py
│   ├── 8_Hyperparameter_Optimization.py
│   ├── 9_Feature_Selection_PCA.py
│   ├── 10_Model_Explainability.py
│   └── 11_Prediction_Studio.py
│
├── src/
│   ├── cleaning/
│   │   └── operations.py
│   │
│   ├── data/
│   │   ├── __init__.py
│   │   ├── loader.py
│   │   └── validator.py
│   │
│   ├── eda/
│   │   ├── __init__.py
│   │   ├── analysis.py
│   │   └── visualization.py
│   │
│   ├── explainability/
│   │   ├── __init__.py
│   │   └── explainer.py
│   │
│   ├── feature_selection/
│   │   ├── __init__.py
│   │   └── selector.py
│   │
│   ├── optimization/
│   │   ├── __init__.py
│   │   └── optimizer.py
│   │
│   ├── prediction/
│   │   ├── __init__.py
│   │   └── predictor.py
│   │
│   ├── preprocessing/
│   │   ├── __init__.py
│   │   ├── cleaning.py
│   │   ├── feature_engineering.py
│   │   └── preprocessing.py
│   │
│   └── training/
│       ├── __init__.py
│       └── trainer.py
│
├── tests/
│
├── .gitignore
├── README.md
├── app.py
├── check_artifacts.py
└── requirements.txt
```

---

## ⚙️ Installation and Setup

Follow these steps to run the project locally.

### Step 1: Clone the repository

```bash
git clone https://github.com/charan66-6/ML-Autopilot-Pro.git
```

### Step 2: Navigate to the project directory

```bash
cd ML-Autopilot-Pro
```

### Step 3: Create a virtual environment

```bash
py -3.11 -m venv .venv
```

### Step 4: Activate the virtual environment

For Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

### Step 5: Install dependencies

```bash
python -m pip install --upgrade pip
```

```bash
python -m pip install -r requirements.txt
```

### Step 6: Run the application

```bash
python -m streamlit run app.py
```

The application will open in your default web browser.

---

## 🧪 Run Tests

Execute the following command to run the project tests:

```bash
python -m pytest
```

---

## 📦 Model Artifacts

The platform maintains saved machine learning artifacts for reuse.

| Artifact | Description |
|---|---|
| `best_model.joblib` | Saved best-performing model |
| `optimized_model.joblib` | Hyperparameter-optimized model |
| `preprocessing_pipeline.joblib` | Saved preprocessing pipeline |

These artifacts support model reuse and prediction workflows without requiring model training every time.

---

## 🗺️ Development Roadmap

- [x] Milestone 1: Data Intelligence
- [x] Milestone 2: Exploratory Data Analysis
- [x] Milestone 3: Data Cleaning
- [x] Milestone 4: Feature Engineering
- [x] Milestone 5: Preprocessing Studio
- [x] Milestone 6: Model Training
- [x] Milestone 7: Model Evaluation
- [x] Milestone 8: Hyperparameter Optimization
- [x] Milestone 9: Feature Selection and PCA
- [x] Milestone 10: Model Explainability
- [x] Milestone 11: Prediction Studio
- [ ] Milestone 12: Deployment and MLOps

*Roadmap completion indicates implemented modules; individual features should be tested before release.*

---

## 🎯 Project Objective

The main objective of ML Autopilot Pro is to build a unified machine learning platform that simplifies the complete ML workflow.

Instead of manually executing every machine learning step using separate scripts, users can interact with different modules through one Streamlit application.

The platform provides a structured approach to:

- Understand and analyze datasets.
- Prepare high-quality data.
- Build machine learning models.
- Evaluate and optimize performance.
- Understand model predictions.
- Generate predictions using saved models.

---

## 🔮 Future Enhancements

- Automated model selection.
- Advanced AutoML capabilities.
- Model deployment using APIs.
- MLflow experiment tracking.
- Model monitoring and drift detection.
- Automated model retraining.
- Docker-based deployment.
- Cloud integration.

---

## 👨‍💻 Author

**Charan66-6**

GitHub: [https://github.com/charan66-6](https://github.com/charan66-6)

**Project Repository:** [ML Autopilot Pro](https://github.com/charan66-6/ML-Autopilot-Pro)

---

⭐ If you find this project interesting, consider giving the repository a star!


