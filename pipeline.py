# ==========================================
# TITANIC SURVIVAL PREDICTION PIPELINE
# Data Cleaning + Feature Engineering
# Model Comparison + Cross Validation
# Hyperparameter Tuning + ROC-AUC
# Feature Importance + Model Saving
# ==========================================

import numpy as np
import pandas as pd
import pickle
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.model_selection import (
    train_test_split,
    cross_val_score,
    GridSearchCV
)

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, MinMaxScaler
from sklearn.feature_selection import SelectKBest, chi2
from sklearn.pipeline import Pipeline

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC

from xgboost import XGBClassifier

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve
)

# ==========================================
# LOAD DATA
# ==========================================

df = pd.read_csv("titanic_sample.csv")

# Drop unnecessary columns
df.drop(
    columns=['PassengerId','Name','Ticket','Cabin'],
    inplace=True
)

# Features and target
X = df.drop(columns=['Survived'])
y = df['Survived']

# Train Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# ==========================================
# PREPROCESSING PIPELINE
# ==========================================

# Missing value treatment

trf1 = ColumnTransformer([
    ('impute_age',
     SimpleImputer(strategy='mean'),
     [2]),

    ('impute_embarked',
     SimpleImputer(strategy='most_frequent'),
     [6])
], remainder='passthrough')

# One Hot Encoding

trf2 = ColumnTransformer([
    ('ohe',
     OneHotEncoder(
         sparse_output=False,
         handle_unknown='ignore'
     ),
     [1,6])
], remainder='passthrough')

# Scaling

trf3 = ColumnTransformer([
    ('scale',
     MinMaxScaler(),
     slice(0,8))
])

# Feature Selection

trf4 = SelectKBest(
    score_func=chi2,
    k=5
)

# ==========================================
# MODEL COMPARISON
# ==========================================

models = {

    "Logistic Regression":
        LogisticRegression(max_iter=1000),

    "Decision Tree":
        DecisionTreeClassifier(random_state=42),

    "Random Forest":
        RandomForestClassifier(random_state=42),

    "SVM":
        SVC(probability=True, random_state=42),

    "XGBoost":
        XGBClassifier(
            eval_metric='logloss',
            random_state=42
        )
}

print("\nMODEL COMPARISON")
print("="*50)

comparison_results = []

for name, model in models.items():

    pipe = Pipeline([
        ('trf1',trf1),
        ('trf2',trf2),
        ('trf3',trf3),
        ('trf4',trf4),
        ('model',model)
    ])

    scores = cross_val_score(
        pipe,
        X_train,
        y_train,
        cv=5,
        scoring='accuracy'
    )

    pipe.fit(X_train, y_train)
    model_predictions = pipe.predict(X_test)
    model_probabilities = pipe.predict_proba(X_test)[:, 1]

    comparison_results.append({
        "Model": name,
        "CV Accuracy": scores.mean(),
        "Test Accuracy": accuracy_score(y_test, model_predictions),
        "Precision": precision_score(
            y_test, model_predictions, zero_division=0
        ),
        "Recall": recall_score(y_test, model_predictions, zero_division=0),
        "F1 Score": f1_score(y_test, model_predictions, zero_division=0),
        "ROC-AUC": (
            roc_auc_score(y_test, model_probabilities)
            if y_test.nunique() > 1
            else np.nan
        )
    })

comparison_df = pd.DataFrame(comparison_results)
print(comparison_df.to_string(index=False, float_format=lambda value: f"{value:.3f}"))

kpi_columns = [
    "CV Accuracy",
    "Test Accuracy",
    "Precision",
    "Recall",
    "F1 Score",
    "ROC-AUC"
]
comparison_df.to_csv("model_comparison.csv", index=False)

comparison_df.set_index("Model")[kpi_columns].plot(
    kind="bar",
    figsize=(12, 6)
)
plt.ylim(0, 1.05)
plt.ylabel("Score")
plt.title("Model KPI Comparison")
plt.xticks(rotation=20, ha="right")
plt.grid(axis="y", linestyle="--", alpha=0.4)
plt.legend(title="KPI", bbox_to_anchor=(1.02, 1), loc="upper left")
plt.tight_layout()
plt.savefig("model_kpi_comparison.png", bbox_inches="tight")
plt.close()
print("\nKPI chart saved to model_kpi_comparison.png")
print("KPI table saved to model_comparison.csv")

# ==========================================
# RANDOM FOREST TUNING
# ==========================================

rf_pipe = Pipeline([
    ('trf1',trf1),
    ('trf2',trf2),
    ('trf3',trf3),
    ('trf4',trf4),
    ('model',RandomForestClassifier())
])

param_grid = {

    'model__n_estimators':
        [100,200],

    'model__max_depth':
        [3,5,10,None],

    'model__min_samples_split':
        [2,5,10]
}

grid = GridSearchCV(
    rf_pipe,
    param_grid,
    cv=5,
    scoring='accuracy'
)

grid.fit(X_train,y_train)

print("\nBEST PARAMETERS")
print(grid.best_params_)

print("\nBEST CV SCORE")
print(grid.best_score_)

best_model = grid.best_estimator_

# ==========================================
# TEST PERFORMANCE
# ==========================================

y_pred = best_model.predict(X_test)

print("\nTEST ACCURACY")
print(
    accuracy_score(
        y_test,
        y_pred
    )
)

print("\nCLASSIFICATION REPORT")
print(
    classification_report(
        y_test,
        y_pred
    )
)

print("\nCONFUSION MATRIX")
print(
    confusion_matrix(
        y_test,
        y_pred
    )
)

# ==========================================
# ROC AUC
# ==========================================

y_prob = best_model.predict_proba(
    X_test
)[:,1]

auc = roc_auc_score(
    y_test,
    y_prob
)

print("\nROC-AUC SCORE")
print(auc)

fpr, tpr, _ = roc_curve(
    y_test,
    y_prob
)

plt.figure(figsize=(6,4))
plt.plot(fpr,tpr)
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve")
plt.savefig("roc_curve.png", bbox_inches="tight")
plt.close()

# ==========================================
# FEATURE IMPORTANCE
# ==========================================

preprocessor = Pipeline([
    ('trf1',trf1),
    ('trf2',trf2),
    ('trf3',trf3),
    ('trf4',trf4)
])

X_train_processed = preprocessor.fit_transform(
    X_train,
    y_train
)

rf = RandomForestClassifier()

rf.fit(
    X_train_processed,
    y_train
)

print("\nFEATURE IMPORTANCE")
print(
    rf.feature_importances_
)

# ==========================================
# SAVE MODEL
# ==========================================

pickle.dump(
    best_model,
    open('pipe.pkl','wb')
)

print("\nModel Saved Successfully")

# ==========================================
# SAMPLE PREDICTION
# ==========================================

loaded_model = pickle.load(
    open('pipe.pkl','rb')
)

sample = np.array([
    2,
    'male',
    31,
    0,
    0,
    10.5,
    'S'
],dtype=object).reshape(1,7)

prediction = loaded_model.predict(
    sample
)

print("\nPREDICTION")
print(prediction)



















































































import numpy as np





