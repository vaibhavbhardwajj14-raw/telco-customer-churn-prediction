import pandas as pd

# Load the dataset
df = pd.read_csv(
    "04_Machine_Learning/Projects/01_Telco_Customer_Churn/data/raw/Telco-Customer-Churn.csv"
)

# Display first 5 records
print("FIRST 5 CUSTOMER RECORDS:")
print(df.head())

# Dataset dimensions
print("\nDATASET SHAPE:")
print(df.shape)

# Dataset information
print("\nDATASET INFORMATION:")
df.info()

# Statistical summary
print("\nSTATISTICAL SUMMARY:")
print(df.describe())

# Column names
print("\nCOLUMN NAMES:")
print(df.columns.tolist())

print("\nMISSING VALUES:")
print(df.isnull().sum())

print("\nDUPLICATE ROWS:")
print(df.duplicated().sum())

print("\nCHURN DISTRIBUTION:")
print(df["Churn"].value_counts())

print("\nDATA TYPES:")
print(df.dtypes)

print("TOTAL CHARGES DATA TYPE:")
print(df["TotalCharges"].dtype)

print("\nBLANK VALUES IN TOTAL CHARGES:")
print(df["TotalCharges"].astype(str).str.strip().eq("").sum())

# Replace blank strings with missing values
df["TotalCharges"] = df["TotalCharges"].replace(" ", pd.NA)

# Convert TotalCharges into numeric datatype
df["TotalCharges"] = pd.to_numeric(
    df["TotalCharges"],
    errors="coerce"
)

print("\nTOTAL CHARGES DATA TYPE:")
print(df["TotalCharges"].dtype)

print("\nMISSING VALUES AFTER CONVERSION:")
print(df["TotalCharges"].isnull().sum())

print("\nCUSTOMERS WITH MISSING TOTAL CHARGES:")
print(df[df["TotalCharges"].isnull()][["customerID", "tenure", "TotalCharges"]])

# Fill missing TotalCharges with 0
df["TotalCharges"] = df["TotalCharges"].fillna(0)

# Verify missing values
print("MISSING VALUES AFTER CLEANING:")
print(df["TotalCharges"].isnull().sum())

# Verify data type
print("\nTOTAL CHARGES DATA TYPE:")
print(df["TotalCharges"].dtype)

# Identify categorical columns
# Identify categorical columns
categorical_columns = df.select_dtypes(include=["str"]).columns

print("\nCATEGORICAL COLUMN SUMMARY:")

for column in categorical_columns:
    print(f"{column}: {df[column].nunique()} unique values")

    # Exclude customerID and Churn from input features
categorical_features = categorical_columns.drop(
    ["customerID", "Churn"],
    errors="ignore"
)

print("\nCATEGORICAL FEATURE VALUES:")

for column in categorical_features:
    print(f"{column}: {sorted(df[column].dropna().unique())}")

    # Identify numerical columns
numerical_columns = df.select_dtypes(include=["number"]).columns

print("\nNUMERICAL COLUMN SUMMARY:")

for column in numerical_columns:
    print(f"{column}: {df[column].nunique()} unique values")

    