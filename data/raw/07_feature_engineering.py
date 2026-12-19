
import pandas as pd
import numpy as np

# 1. Load dataset
df = pd.read_csv(
    "04_Machine_Learning/Projects/01_Telco_Customer_Churn/data/raw/Telco-Customer-Churn.csv"
)

# 2. Clean TotalCharges
df["TotalCharges"] = pd.to_numeric(
    df["TotalCharges"].str.strip(),
    errors="coerce"
).fillna(0)

# 3. Create Average Monthly Spend
df["AverageMonthlySpend"] = np.where(
    df["tenure"] > 0,
    df["TotalCharges"] / df["tenure"],
    0
)

# 4. Create Tenure Groups
df["TenureGroup"] = pd.cut(
    df["tenure"],
    bins=[-1, 12, 24, 48, 72],
    labels=["0-12 Months", "13-24 Months",
            "25-48 Months", "49-72 Months"]
)

# 5. Create High Monthly Charges
df["HighMonthlyCharges"] = np.where(
    df["MonthlyCharges"] > df["MonthlyCharges"].median(),
    1,
    0
)

# 6. Display new features
print(df[[
    "tenure",
    "MonthlyCharges",
    "TotalCharges",
    "AverageMonthlySpend",
    "TenureGroup",
    "HighMonthlyCharges"
]].head(10))

# 7. Check new feature information
print("\nNew Feature Summary:")
print(df[[
    "AverageMonthlySpend",
    "TenureGroup",
    "HighMonthlyCharges"
]].describe(include="all"))
