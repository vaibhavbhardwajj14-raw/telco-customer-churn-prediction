
import pandas as pd
from sklearn.model_selection import train_test_split
from pathlib import Path
from sklearn.ensemble import RandomForestClassifier
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline

from sklearn.metrics import accuracy_score, classification_report, confusion_matrix


# 1. Load dataset
project_folder = Path(__file__).resolve().parent.parent

df = pd.read_csv( 
    r"C:\Users\Vaibhav\OneDrive\Desktop\AI_Powered_Analytics\04_Machine_Learning\Projects\01_Telco_Customer_Churn\data\raw\Telco-Customer-Churn.csv" 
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
        ("classifier", RandomForestClassifier(
            n_estimators=200,
            random_state=42,
            class_weight="balanced"
        ))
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

feature_names = model.named_steps["preprocessor"].get_feature_names_out()

importances = model.named_steps["classifier"].feature_importances_

importance_df = pd.DataFrame({
    "Feature": feature_names,
    "Importance": importances
})

# Sort features by importance
importance_df = importance_df.sort_values(
    by="Importance",
    ascending=False
)

# Display top 10 important features
print(importance_df.head(10))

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

# Create a sample customer
new_customer = X_test.iloc[[0]]

# Predict customer churn
prediction = model.predict(new_customer)

print("\nCUSTOMER CHURN PREDICTION:")
print(prediction)

probability = model.predict_proba(new_customer)

print("\nCHURN PROBABILITY:")
print(probability)

no_churn_probability = probability[0][0] * 100
churn_probability = probability[0][1] * 100

print(f"Churn Risk: {churn_probability:.2f}%")

multiple_customers = X_test.iloc[:10]

multiple_predictions = model.predict(multiple_customers)

print("\n10 CUSTOMER PREDICTIONS:")
print(multiple_predictions)

multiple_customers = X_test.iloc[:10]

multiple_predictions = model.predict(multiple_customers)

print("\n10 CUSTOMER PREDICTIONS:")
print(multiple_predictions)

results = pd.DataFrame({
    "Actual Churn": y_test.iloc[:10].values,
    "Predicted Churn": multiple_predictions
})

print(results)

results.to_csv(
    "04_Machine_Learning/Projects/01_Telco_Customer_Churn/prediction_results.csv",
    index=False
)

#Chart Making
import matplotlib.pyplot as plt

importance_df.head(10).sort_values(
    by="Importance"
).plot(
    x="Feature",
    y="Importance",
    kind="barh",
    figsize=(10, 7),
    legend=False
)

plt.title("Top 10 Customer Churn Features")
plt.xlabel("Importance Score")
plt.ylabel("Features")
plt.tight_layout()

plt.savefig(
    "04_Machine_Learning/Projects/01_Telco_Customer_Churn/feature_importance.png",
    dpi=300,
    bbox_inches="tight"
)
plt.show()