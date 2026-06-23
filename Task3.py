# Task 3 — Train a Classification Model
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split


# Task 2 - Clean the Dataset
# 1. Load churnguard_data.csv
df = pd.read_csv("churnguard_data.csv")
print(df)

# 2. Drop the customerID column
df = df.drop("customerID", axis=1)

# 3. Remove duplicate rows
df = df.drop_duplicates()
print(df)

# 4. Strip whitespace from gender and PaymentMethod using .str.strip()
df["gender"] = df["gender"].str.strip()
df["PaymentMethod"] = df["PaymentMethod"].str.strip()
print(df["gender"])
print(df["PaymentMethod"])

# 5. Standardise casing for Churn, PhoneService, and PaperlessBilling
df["Churn"] = df["Churn"].str.strip().str.title()
df["PhoneService"] = df["PhoneService"].str.strip().str.title()
df["PaperlessBilling"] = df["PaperlessBilling"].str.strip().str.title()
print(df["Churn"])
print(df["PhoneService"])
print(df["PaperlessBilling"])

# 6. Fix Contract values
df["Contract"] = df["Contract"].str.strip().replace({
    "Month to month": "Month-to-month",
    "month to month": "Month-to-month",
    "month-to-month": "Month-to-month",
    "Monthly": "Month-to-month",
    "One Year": "One year",
    "One-year": "One year",
    "one year": "One year",
    "1 year": "One year",
    "Two Year": "Two year",
    "Two-year": "Two year",
    "two year": "Two year",
    "2 year": "Two year",
})
print(df["Contract"].unique())

# 7. Fix InternetService values
df["InternetService"] = df["InternetService"].str.strip().replace({
    "dsl": "DSL",
    "Dsl": "DSL",
    "DSl": "DSL",
    "fiber optic": "Fiber optic",
    "FiberOptic": "Fiber optic",
    "Fibre optic": "Fiber optic",
    "Fiber": "Fiber optic",
    "No internet": "No",
    "NO": "No",
    "no": "No",
})
print(df["InternetService"].unique())

# 8. Convert TotalCharges to numeric so junk values become NaN
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
print(df["TotalCharges"])

# 9. Remove rows where tenure is zero or negative
df = df[df["tenure"] > 0].copy()
print(df["tenure"])

# 10. Remove rows where MonthlyCharges is less than 10 or greater than 200
df = df[(df["MonthlyCharges"] >= 10) & (df["MonthlyCharges"] <= 200)].copy()
print(df["MonthlyCharges"])

# 11. Fill missing values
df["MonthlyCharges"] = df["MonthlyCharges"].fillna(df["MonthlyCharges"].mean())
df["TotalCharges"] = df["TotalCharges"].fillna(df["TotalCharges"].mean())
df["tenure"] = df["tenure"].fillna(round(df["tenure"].median()))
df["InternetService"] = df["InternetService"].fillna("No")
print(df["MonthlyCharges"])
print(df["TotalCharges"])
print(df["tenure"])

# 12. Print the shape of the cleaned DataFrame
print(df.shape)

# 13. Print missing value counts to confirm all issues are resolved
print(df.isna().sum())

# Task 3
# 2. Encode the target column Churn: Yes -> 1, No -> 0
df["Churn"] = df["Churn"].map({
    "Yes": 1,
    "No": 0,
})
print(df["Churn"])

# 3. Encode categorical columns using pd.get_dummies() with drop_first=True
df = pd.get_dummies(
    df,
    columns=[
        "gender",
        "PhoneService",
        "InternetService",
        "Contract",
        "PaperlessBilling",
        "PaymentMethod",
    ],
    drop_first=True,
)
print(df.head())

# Remove rows where Churn is missing
df = df.dropna(subset=["Churn"])

# 4. Separate the data into X and y
x = df.drop("Churn", axis=1)
y = df["Churn"]

# 5. Split into train and test sets - 80% train, 20% test
x_train, x_test, y_train, y_test = train_test_split(
    x,
    y,
    test_size=0.2,
    random_state=42,
)

# 6. Train a LogisticRegression model with max_iter=1000
model = LogisticRegression(max_iter=1000)
model.fit(x_train, y_train)
print(model,"Model trained successfully")
# Predict on test data
y_pred = model.predict(x_test)

# 7.Print the accuracy score on the test sethjh
from sklearn.metrics import accuracy_score
accuracy = accuracy_score(y_test,y_pred)
print(accuracy)

# 8.Print the classification report using classification_report with target_names=['Stay', 'Churn']
from sklearn.metrics import classification_report
cr = classification_report(
    y_test,
    y_pred,
    target_names=["Stay", "Churn"]
)
print(cr)