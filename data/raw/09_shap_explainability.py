
import pandas as pd
import shap
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier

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

# 5. Split dataset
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

# 7. Create and train model
model = Pipeline([
    ("preprocessor", preprocessor),
    ("classifier", RandomForestClassifier(
        n_estimators=200,
        random_state=42,
        class_weight="balanced"
    ))
])

model.fit(X_train, y_train)

# 8. Transform test data
X_test_transformed = model.named_steps[
    "preprocessor"
].transform(X_test)

#X_test_transformed = X_test_transformed.toarray()

# 9. Get feature names
feature_names = model.named_steps[
    "preprocessor"
].get_feature_names_out()

X_test_transformed = pd.DataFrame(
    X_test_transformed,
    columns=feature_names
)

# 10. Create SHAP explainer
explainer = shap.TreeExplainer(
    model.named_steps["classifier"]
)

shap_values = explainer.shap_values(
    X_test_transformed
)

# 11. Explain Churn class (1)
if isinstance(shap_values, list):
    churn_shap_values = shap_values[1]
elif shap_values.ndim == 3:
    churn_shap_values = shap_values[:, :, 1]
else:
    churn_shap_values = shap_values

# 12. SHAP summary plot
shap.summary_plot(
    churn_shap_values,
    X_test_transformed,
    show=False
)

plt.tight_layout()
plt.savefig(
    "04_Machine_Learning/Projects/01_Telco_Customer_Churn/shap_summary.png",
    bbox_inches="tight"
)

plt.show()

# 13. SHAP feature importance plot
shap.summary_plot(
    churn_shap_values,
    X_test_transformed,
    plot_type="bar",
    show=False
)

plt.tight_layout()
plt.savefig(
    "04_Machine_Learning/Projects/01_Telco_Customer_Churn/shap_importance.png",
    bbox_inches="tight"
)

plt.show()
