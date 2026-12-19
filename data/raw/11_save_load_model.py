
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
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

# 7. Create tuned model
model = Pipeline([
    ("preprocessor", preprocessor),
    ("classifier", RandomForestClassifier(
        n_estimators=100,
        max_depth=10,
        min_samples_split=5,
        random_state=42,
        class_weight="balanced"
    ))
])

# 8. Train model
model.fit(X_train, y_train)

# 9. Evaluate model
predictions = model.predict(X_test)

print("MODEL PERFORMANCE")
print(classification_report(y_test, predictions))

# 10. Save trained model
joblib.dump(
    model,
    "04_Machine_Learning/Projects/01_Telco_Customer_Churn/churn_model.pkl"
)

print("\nModel saved successfully!")

# 11. Load saved model
loaded_model = joblib.load(
    "04_Machine_Learning/Projects/01_Telco_Customer_Churn/churn_model.pkl"
)

print("Model loaded successfully!")

# 12. Make predictions using loaded model
new_predictions = loaded_model.predict(X_test.iloc[:5])

print("\nPredictions using loaded model:")
print(new_predictions)
