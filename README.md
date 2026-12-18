# Comparative Analysis of Traditional and Pipeline-Based Machine Learning Workflows for Survival Prediction

## Project Description

This project presents a comparative study between traditional machine learning workflows and pipeline-based machine learning workflows using the Titanic Survival Prediction dataset. The objective is to evaluate the impact of automation, reproducibility, scalability, and maintainability on the overall machine learning development process.

The traditional workflow involves manual execution of data preprocessing tasks such as missing value imputation, categorical encoding, feature scaling, feature combination, model training, and evaluation. In contrast, the pipeline-based workflow integrates these operations into a unified and automated machine learning pipeline, reducing code complexity and minimizing the risk of data leakage.

Multiple classification algorithms, including Logistic Regression, Decision Tree, Random Forest, and Support Vector Machine (SVM), were implemented and benchmarked using accuracy metrics and cross-validation techniques. The project further incorporates feature engineering, model persistence using Pickle, and performance analysis to demonstrate industry-standard machine learning practices.

## Key Features

* Comparison of Traditional and Pipeline-Based ML Workflows
* Missing Value Imputation using SimpleImputer
* One-Hot Encoding for Categorical Variables
* Feature Scaling using MinMaxScaler
* Feature Selection and Engineering
* Multi-Model Comparison
* Cross-Validation for Robust Performance Evaluation
* Hyperparameter Optimization
* Classification Metrics Analysis
* Model Serialization using Pickle
* Deployment-Ready Workflow

## Technologies Used

* Python
* Pandas
* NumPy
* Scikit-Learn
* Matplotlib
* XGBoost
* Pickle (Python standard library)

## Setup and Usage

Use Python 3.10 or newer. From the project directory, create and activate a
virtual environment, then install the project dependencies:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Run both workflows in sequence and generate a side-by-side comparison graph:

```powershell
& ".\.venv\Scripts\python.exe" .\run_comparison.py
```

The runner first prints the traditional workflow's results, then the pipeline's
results, and automatically opens all generated graphs together in your browser.
The workflow comparison graph compares test and cross-validation accuracy for
the models shared by both workflows. The pipeline workflow compares
all five classifiers using cross-validation
accuracy and test-set accuracy, precision, recall, F1, and ROC-AUC. It prints
the KPI table and saves it to `model_comparison.csv`, with a comparison graph
in `model_kpi_comparison.png`. It also saves the ROC curve as `roc_curve.png`
and its trained model as `pipe.pkl`. The traditional workflow saves its model
and preprocessing objects as pickle files, plus its comparison scores to
`traditional_model_comparison.csv`. Generated output files and the virtual
environment are excluded from Git.

The included Titanic sample has only 15 rows, so test-set KPI scores are for
demonstration and may vary substantially with a larger dataset.

## Machine Learning Models

* Logistic Regression
* Decision Tree Classifier
* Random Forest Classifier
* Support Vector Machine (SVM)

## Workflow

### Traditional Workflow

1. Data Cleaning
2. Missing Value Imputation
3. One-Hot Encoding
4. Feature Scaling
5. Feature Concatenation
6. Model Training
7. Performance Evaluation

### Pipeline-Based Workflow

1. Automated Data Preprocessing
2. Integrated Feature Engineering
3. Automated Feature Scaling
4. Model Training within Pipeline
5. Cross-Validation
6. Performance Evaluation
7. Model Serialization

## Evaluation Metrics

* Accuracy
* Cross-Validation Score
* Precision
* Recall
* F1-Score
* Confusion Matrix

## Project Outcomes

The study demonstrates that pipeline-based machine learning workflows significantly improve code maintainability, reproducibility, scalability, and deployment readiness while achieving comparable predictive performance. The results highlight the importance of automated workflows and industry-standard machine learning engineering practices for building reliable and production-ready ML systems.

## Future Improvements

* Integration of XGBoost and Gradient Boosting Models
* Hyperparameter Tuning using GridSearchCV
* ROC-AUC Performance Analysis
* Streamlit-Based Deployment Dashboard
* Automated Experiment Tracking
* Model Monitoring and MLOps Integration
