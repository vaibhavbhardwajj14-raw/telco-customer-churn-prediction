
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report

# 1. Load and clean dataset
df = pd.read_csv(
    "04_Machine_Learning/Projects/01_Telco_Customer_Churn/data/raw/Telco-Customer-Churn.csv"
)

df["TotalCharges"] = pd.to_numeric(
    df["TotalCharges"].str.strip(),
    errors="coerce"
).fillna(0)

# 2. Feature Engineering
df["AverageMonthlySpend"] = np.where(
    df["tenure"] > 0,
    df["TotalCharges"] / df["tenure"],
    0
)

df["TenureGroup"] = pd.cut(
    df["tenure"],
    bins=[-1, 12, 24, 48, 72],
    labels=["0-12 Months", "13-24 Months",
            "25-48 Months", "49-72 Months"]
)

df["HighMonthlyCharges"] = np.where(
    df["MonthlyCharges"] > df["MonthlyCharges"].median(),
    1, 0
)

# 3. Prepare target
y = df["Churn"].map({"No": 0, "Yes": 1})

# Model A: Original features
X_original = df.drop(
    columns=["customerID", "Churn",
             "AverageMonthlySpend", "TenureGroup",
             "HighMonthlyCharges"]
)

# Model B: Engineered features included
X_engineered = df.drop(columns=["customerID", "Churn"])

# 4. Same train-test split
X_train_a, X_test_a, y_train, y_test = train_test_split(
    X_original, y, test_size=0.2,
    random_state=42, stratify=y
)

X_train_b, X_test_b, _, _ = train_test_split(
    X_engineered, y, test_size=0.2,
    random_state=42, stratify=y
)

# 5. Preprocessing function
def create_preprocessor(X):
    numerical = X.select_dtypes(include=["number"]).columns.tolist()
    categorical = X.select_dtypes(exclude=["number"]).columns.tolist()

    return ColumnTransformer([
        ("num", StandardScaler(), numerical),
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical)
    ])

# 6. Model A
model_a = Pipeline([
    ("preprocessor", create_preprocessor(X_train_a)),
    ("classifier", RandomForestClassifier(
        n_estimators=200,
        random_state=42,
        class_weight="balanced"
    ))
])

model_a.fit(X_train_a, y_train)
pred_a = model_a.predict(X_test_a)

# 7. Model B
model_b = Pipeline([
    ("preprocessor", create_preprocessor(X_train_b)),
    ("classifier", RandomForestClassifier(
        n_estimators=200,
        random_state=42,
        class_weight="balanced"
    ))
])

model_b.fit(X_train_b, y_train)
pred_b = model_b.predict(X_test_b)

# 8. Compare results
print("\nMODEL A - ORIGINAL FEATURES")
print(classification_report(y_test, pred_a))

print("\nMODEL B - ENGINEERED FEATURES")
print(classification_report(y_test, pred_b))
