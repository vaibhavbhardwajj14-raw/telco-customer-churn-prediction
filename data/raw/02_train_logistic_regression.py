
import pandas as pd

from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix


# 1. Load dataset
project_folder = Path(__file__).resolve().parent.parent

df = pd.read_csv(
    "04_Machine_Learning/Projects/01_Telco_Customer_Churn/data/raw/Telco-Customer-Churn.csv"
)


# 2. Clean TotalCharges
df["TotalCharges"] = df["TotalCharges"].astype(str).str.strip()
df["TotalCharges"] = df["TotalCharges"].replace("", pd.NA)
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
df["TotalCharges"] = df["TotalCharges"].fillna(0)


# 3. Define features and target
X = df.drop(columns=["customerID", "Churn"])
y = df["Churn"].map({"No": 0, "Yes": 1})


# 4. Identify numerical and categorical features
numerical_features = [
    "SeniorCitizen",
    "tenure",
    "MonthlyCharges",
    "TotalCharges"
]

categorical_features = [
    column for column in X.columns
    if column not in numerical_features
]


# 5. Create preprocessing system
preprocessor = ColumnTransformer(
    transformers=[
        ("num", StandardScaler(), numerical_features),
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features)
    ]
)


# 6. Create Logistic Regression pipeline
model = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        ("classifier", LogisticRegression(max_iter=1000))
    ]
)


# 7. Split dataset into training and testing
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)


# 8. Train model
model.fit(X_train, y_train)


# 9. Make predictions
y_pred = model.predict(X_test)


# 10. Evaluate model
print("TRAINING RECORDS:", len(X_train))
print("TESTING RECORDS:", len(X_test))

print("\nMODEL ACCURACY:")
print(accuracy_score(y_test, y_pred))

print("\nCLASSIFICATION REPORT:")
print(classification_report(y_test, y_pred))

print("\nCONFUSION MATRIX:")
print(confusion_matrix(y_test, y_pred))

print(classification_report(
    y_test,
    y_pred,
    target_names=["No Churn", "Churn"]
))
