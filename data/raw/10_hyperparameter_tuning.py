
import pandas as pd

from sklearn.model_selection import (
    train_test_split,
    GridSearchCV,
    RandomizedSearchCV
)

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report

# 1. Load dataset
df = pd.read_csv(
    "04_Machine_Learning/Projects/01_Telco_Customer_Churn/data/raw/Telco-Customer-Churn.csv"
)

# 2. Clean TotalCharges
df["TotalCharges"] = pd.to_numeric(
    df["TotalCharges"].str.strip(),
    errors="coerce"
).fillna(0)

# 3. Prepare features and target
X = df.drop(columns=["customerID", "Churn"])
y = df["Churn"].map({"No": 0, "Yes": 1})

# 4. Identify feature types
numerical_features = [
    "SeniorCitizen", "tenure",
    "MonthlyCharges", "TotalCharges"
]

categorical_features = [
    col for col in X.columns
    if col not in numerical_features
]

# 5. Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# 6. Preprocessing
preprocessor = ColumnTransformer([
    ("num", StandardScaler(), numerical_features),
    ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features)
])

# 7. Create base pipeline
pipeline = Pipeline([
    ("preprocessor", preprocessor),
    ("classifier", RandomForestClassifier(
        random_state=42,
        class_weight="balanced"
    ))
])

# 8. Define hyperparameter search space
param_grid = {
    "classifier__n_estimators": [100, 200],
    "classifier__max_depth": [None, 10],
    "classifier__min_samples_split": [2, 5]
}

# 9. GridSearchCV
grid_search = GridSearchCV(
    estimator=pipeline,
    param_grid=param_grid,
    cv=3,
    scoring="recall",
    n_jobs=-1
)

grid_search.fit(X_train, y_train)

print("\nGRID SEARCH RESULTS")
print("Best Parameters:", grid_search.best_params_)
print("Best CV Recall:", grid_search.best_score_)

# 10. RandomizedSearchCV
random_search = RandomizedSearchCV(
    estimator=pipeline,
    param_distributions=param_grid,
    n_iter=8,
    cv=3,
    scoring="recall",
    random_state=42,
    n_jobs=-1
)

random_search.fit(X_train, y_train)

print("\nRANDOMIZED SEARCH RESULTS")
print("Best Parameters:", random_search.best_params_)
print("Best CV Recall:", random_search.best_score_)

# 11. Evaluate best Grid Search model
best_model = grid_search.best_estimator_

predictions = best_model.predict(X_test)

print("\nFINAL TEST RESULTS")
print(classification_report(y_test, predictions))
