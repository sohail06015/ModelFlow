import numpy as np
import pandas as pd
import pickle

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, MinMaxScaler
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

# =====================================
# LOAD DATA
# =====================================

df = pd.read_csv("titanic_sample.csv")

# Drop unnecessary columns
df.drop(
    columns=[
        'PassengerId',
        'Name',
        'Ticket',
        'Cabin'
    ],
    inplace=True
)

# =====================================
# TRAIN TEST SPLIT
# =====================================

X = df.drop(columns=['Survived'])
y = df['Survived']

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# =====================================
# IMPUTATION
# =====================================

age_imputer = SimpleImputer(strategy='mean')
embarked_imputer = SimpleImputer(strategy='most_frequent')

X_train['Age'] = age_imputer.fit_transform(
    X_train[['Age']]
)

X_test['Age'] = age_imputer.transform(
    X_test[['Age']]
)

X_train['Embarked'] = embarked_imputer.fit_transform(
    X_train[['Embarked']]
).ravel()

X_test['Embarked'] = embarked_imputer.transform(
    X_test[['Embarked']]
).ravel()

# =====================================
# ENCODING
# =====================================

encoder = OneHotEncoder(
    sparse_output=False,
    handle_unknown='ignore'
)

train_encoded = encoder.fit_transform(
    X_train[['Sex', 'Embarked']]
)

test_encoded = encoder.transform(
    X_test[['Sex', 'Embarked']]
)

encoded_cols = encoder.get_feature_names_out(
    ['Sex', 'Embarked']
)

train_encoded = pd.DataFrame(
    train_encoded,
    columns=encoded_cols,
    index=X_train.index
)

test_encoded = pd.DataFrame(
    test_encoded,
    columns=encoded_cols,
    index=X_test.index
)

X_train = pd.concat(
    [
        X_train.drop(
            columns=['Sex', 'Embarked']
        ),
        train_encoded
    ],
    axis=1
)

X_test = pd.concat(
    [
        X_test.drop(
            columns=['Sex', 'Embarked']
        ),
        test_encoded
    ],
    axis=1
)

# =====================================
# SCALING
# =====================================

scaler = MinMaxScaler()

X_train = pd.DataFrame(
    scaler.fit_transform(X_train),
    columns=X_train.columns
)

X_test = pd.DataFrame(
    scaler.transform(X_test),
    columns=X_test.columns
)

# =====================================
# MODEL COMPARISON
# =====================================

models = {
    "Logistic Regression":
        LogisticRegression(),

    "Decision Tree":
        DecisionTreeClassifier(
            random_state=42
        ),

    "Random Forest":
        RandomForestClassifier(
            random_state=42
        ),

    "SVM":
        SVC(probability=True, random_state=42)
}

results = []

print("\nMODEL COMPARISON")
print("=" * 50)

for name, model in models.items():

    model.fit(
        X_train,
        y_train
    )

    y_pred = model.predict(
        X_test
    )

    accuracy = accuracy_score(
        y_test,
        y_pred
    )

    cv_score = cross_val_score(
        model,
        X_train,
        y_train,
        cv=5
    ).mean()

    results.append(
        [
            name,
            accuracy,
            cv_score
        ]
    )

    print(f"{name}")
    print("Accuracy:", accuracy)
    print("CV Score:", round(cv_score, 4))
    print()

traditional_comparison_df = pd.DataFrame(
    results,
    columns=["Model", "Test Accuracy", "CV Accuracy"]
)
traditional_comparison_df.to_csv(
    "traditional_model_comparison.csv",
    index=False
)

# =====================================
# BEST MODEL
# =====================================

best_model = RandomForestClassifier(
    random_state=42
)

best_model.fit(
    X_train,
    y_train
)

y_pred = best_model.predict(
    X_test
)

print("\nFINAL RESULTS")
print("=" * 50)

print(
    classification_report(
        y_test,
        y_pred
    )
)

print(
    confusion_matrix(
        y_test,
        y_pred
    )
)

# =====================================
# FEATURE IMPORTANCE
# =====================================

importance_df = pd.DataFrame({
    "Feature": X_train.columns,
    "Importance":
        best_model.feature_importances_
})

importance_df = importance_df.sort_values(
    by="Importance",
    ascending=False
)

print("\nTOP FEATURES")
print(
    importance_df.head(10)
)

# =====================================
# SAVE MODEL
# =====================================

pickle.dump(
    best_model,
    open("model.pkl", "wb")
)

pickle.dump(
    scaler,
    open("scaler.pkl", "wb")
)

pickle.dump(
    encoder,
    open("encoder.pkl", "wb")
)

print("\nModel Saved Successfully")





















































































































