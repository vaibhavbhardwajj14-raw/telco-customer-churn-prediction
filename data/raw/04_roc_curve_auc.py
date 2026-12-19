import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_curve, roc_auc_score
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier

df = pd.read_csv(
    r"C:\Users\Vaibhav\OneDrive\Desktop\AI_Powered_Analytics\04_Machine_Learning\Projects\01_Telco_Customer_Churn\data\raw\Telco-Customer-Churn.csv"
)

print(df.shape)
df["TotalCharges"] = df["TotalCharges"].str.strip()

df["TotalCharges"] = pd.to_numeric(
    df["TotalCharges"], errors="coerce"
).fillna(0)

print(df["TotalCharges"].isnull().sum())

X = df.drop(columns=["customerID", "Churn"])

y = df["Churn"].map({"No": 0, "Yes": 1})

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

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)
print("Training records:", len(X_train))
print("Testing records:", len(X_test))

preprocessor = ColumnTransformer(
    transformers=[
        ("num", StandardScaler(), numerical_features),
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features)
    ]
)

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
model.fit(X_train, y_train)

print("MODEL TRAINING COMPLETED!")
y_probability = model.predict_proba(X_test)[:, 1]

print("CHURN PROBABILITIES:")
print(y_probability[:10])

fpr, tpr, thresholds = roc_curve(y_test, y_probability)

print("FALSE POSITIVE RATE:")
print(fpr[:10])

print("\nTRUE POSITIVE RATE:")
print(tpr[:10])

auc_score = roc_auc_score(y_test, y_probability)

print("ROC-AUC SCORE:", auc_score)

plt.plot(fpr, tpr, label=f"Random Forest (AUC = {auc_score:.2f})")
plt.plot([0, 1], [0, 1], linestyle="--", label="Random Guessing")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve - Customer Churn Prediction")

plt.legend()
plt.savefig(
    "04_Machine_Learning/Projects/01_Telco_Customer_Churn/roc_curve.png",
    dpi=300,
    bbox_inches="tight"
)
plt.show()

