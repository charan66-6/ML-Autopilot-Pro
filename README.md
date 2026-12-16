# 🚀 ML Autopilot Pro

**An End-to-End Automated Machine Learning Platform built with Python and Streamlit.**

ML Autopilot Pro is an interactive machine learning platform designed to simplify and automate the machine learning workflow. It provides a structured environment for dataset analysis, preprocessing, model training, evaluation, explainability, prediction, and deployment.

The goal is to make machine learning workflows easier, more efficient, and accessible through an intuitive web interface.

## ✨ Key Features

### 1. Data Intelligence
- CSV and Excel file upload
- Dataset preview and profiling
- Dataset dimensions and column analysis
- Data type detection
- Unique value analysis
- Missing value analysis
- Duplicate detection and removal
- Constant column detection
- Statistical summaries
- Processed dataset download

### 2. Exploratory Data Analysis (EDA)
- Univariate and bivariate analysis
- Numerical and categorical feature analysis
- Correlation analysis
- Interactive visualizations
- Distribution analysis

### 3. Data Cleaning
- Missing value handling
- Duplicate removal
- Data quality analysis
- Data preparation

### 4. Feature Engineering and Preprocessing
- Categorical encoding
- Numerical scaling
- Feature transformation
- Preprocessing pipelines
- Train-test data preparation

### 5. Model Training
- Classification and regression workflows
- Multiple machine learning algorithms
- Automated model training
- Model comparison

### 6. Model Evaluation
- Classification and regression metrics
- Actual vs predicted analysis
- Model performance comparison
- Evaluation visualizations

### 7. Hyperparameter Optimization
- Hyperparameter tuning
- Cross-validation
- Model optimization

### 8. Feature Selection and Explainability
- Feature selection
- Dimensionality reduction (PCA)
- Model explainability using SHAP
- Feature importance analysis

### 9. Prediction Studio
- Single-record prediction
- Batch prediction
- Prediction confidence (where supported)

### 10. Deployment Studio
- Model artifact management
- Deployment package generation
- Model pipeline export

## 🛠️ Technologies Used

- **Programming:** Python
- **Frontend:** Streamlit
- **Data Processing:** Pandas, NumPy
- **Machine Learning:** Scikit-learn
- **Visualization:** Matplotlib, Plotly, Seaborn
- **Explainable AI:** SHAP
- **Model Persistence:** Joblib
- **Testing:** Pytest
- **Version Control:** Git and GitHub

## 📂 Project Structure

```text
ML-Autopilot-Pro/
│
├── artifacts/
│   ├── models/
│   └── preprocessors/
│
├── pages/
│   ├── Data_Intelligence.py
│   ├── EDA_Studio.py
│   ├── Data_Cleaning_Studio.py
│   ├── Preprocessing_Studio.py
│   ├── Model_Training.py
│   ├── Model_Evaluation.py
│   ├── Hyperparameter_Optimization.py
│   ├── Model_Explainability.py
│   ├── Prediction_Studio.py
│   └── Deployment_Studio.py
│
├── src/
│   ├── data/
│   ├── preprocessing/
│   ├── training/
│   ├── evaluation/
│   └── prediction/
│
├── tests/
│
├── app.py
├── check_artifacts.py
├── requirements.txt
├── README.md
└── .gitignore
```

*Note: Adjust the example folder and file names to match your actual repository structure.*

## ⚙️ Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/charan66-6/ML-Autopilot-Pro.git
```

### 2. Navigate to the project directory

```bash
cd ML-Autopilot-Pro
```

### 3. Create a virtual environment

```bash
py -3.11 -m venv .venv
```

### 4. Activate the environment (Windows)

```powershell
.\.venv\Scripts\Activate.ps1
```

### 5. Install dependencies

```bash
python -m pip install -r requirements.txt
```

### 6. Run the application

```bash
python -m streamlit run app.py
```

The application will open in your browser.

## 🧪 Run Tests

```bash
python -m pytest
```

## 🗺️ Development Roadmap

- [x] Milestone 1: Data Intelligence
- [x] Milestone 2: EDA Studio
- [x] Milestone 3: Data Cleaning
- [x] Milestone 4: Feature Engineering and Preprocessing
- [x] Milestone 5: Model Training
- [x] Milestone 6: Model Evaluation
- [x] Milestone 7: Hyperparameter Optimization
- [x] Milestone 8: Feature Selection and Explainability
- [x] Milestone 9: Prediction Studio
- [x] Milestone 10: Deployment Studio

## 🎯 Project Objective

To develop a unified machine learning automation platform that guides users through the complete machine learning lifecycle, from raw dataset analysis to model deployment.

## 👨‍💻 Author

**Charan66-6**

GitHub: [charan66-6](https://github.com/charan66-6)

---

⭐ If you find this project interesting, consider giving it a star!
