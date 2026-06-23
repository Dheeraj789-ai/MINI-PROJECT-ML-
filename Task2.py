# Task 2 — Clean the Dataset
# 1.Load churnguard_data.csv
import pandas as pd
data = pd.read_csv("churnguard_data.csv")
print(data)

# 2.Drop the customerID column
df = pd.DataFrame(data)
print(df)
print(df["customerID"].drop)

# 3.Remove duplicate rows
df = df.drop_duplicates()
print(df)

# 4.Strip whitespace from gender and PaymentMethod using .str.strip()
df["gender"] = df["gender"].str.strip()
df["PaymentMethod"] = df["PaymentMethod"].str.strip()
print(df["gender"])
print(df["PaymentMethod"])

# 5.Standardise casing — convert Churn, PhoneService, and PaperlessBilling to title case using .str.strip().str.title()
df["Churn"] = df["Churn"].str.strip()
df["PhoneService"] = df["PhoneService"].str.strip()
df["PaperlessBilling"] = df["PaperlessBilling"].str.strip()
print(df["Churn"])
print(df["PhoneService"])
print(df["PaperlessBilling"])

# 6.Fix Contract — map all variations to one of three valid values:
# Month-to-month, One year, Two year
# Standardize Contract values

df["Contract"] = df["Contract"].replace({
    "Month to month": "Month-to-month",
    "month-to-month": "Month-to-month",
    "One Year": "One year",
    "One-year": "One year",
    "Two Year": "Two year",
    "Two-year": "Two year"
})

# Check cleaned values
print(df["Contract"].unique())

# 7.Fix InternetService — map all variations to one of three valid values:
# DSL, Fiber optic, No
df["InternetService"] = df["InternetService"].replace({
    "dsl": "DSL",
    "Dsl": "DSL",
    "fiber optic": "Fiber optic",
    "Fiber": "Fiber optic",
    "No internet": "No"
})

# Check cleaned values
print(df["InternetService"].unique())

# 8.Fix TotalCharges — convert to numeric using pd.to_numeric(..., errors='coerce') so junk becomes NaN
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"],errors='coerce')
print(df["TotalCharges"])

# 9.Remove rows where tenure is zero or negativ
# Remove rows where tenure is 0 or negative
df = df[df["tenure"] > 0]
print(df["tenure"])

# 10 Remove rows where MonthlyCharges is less than 10 or greater than 200
df = df[(df["MonthlyCharges"] >= 10) & (df["MonthlyCharges"] <= 200)]
print(df["MonthlyCharges"])

# 11.Fill missing values:
# MonthlyCharges → column mean
# TotalCharges → column mean
# tenure → column median (use integer rounding)
df["MonthlyCharges"] = df["MonthlyCharges"].fillna(df["MonthlyCharges"].mean())
print(df["MonthlyCharges"])
df["TotalCharges"] = df["TotalCharges"].fillna(df["TotalCharges"].mean())
print(df["TotalCharges"])
df["tenure"] = df["tenure"].fillna(df["tenure"].mean())
print(df["tenure"])

# 12.Print the shape of the cleaned DataFrame
print(df.shape)

# 13.Print missing value counts to confirm all issues are resolved
# Print missing value counts
print(df.isna().sum())