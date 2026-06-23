import pandas as pd
from sklearn.linear_model import LogisticRegression

# Load dataset

df = pd.read_csv("churnguard_data.csv")



# Task 2 — Data Cleaning



# Remove customerID column

df = df.drop("customerID", axis=1)

# Remove duplicate rows

df = df.drop_duplicates()

# Strip whitespace

df["gender"] = df["gender"].str.strip()
df["PaymentMethod"] = df["PaymentMethod"].str.strip()

# Standardize casing

df["Churn"] = df["Churn"].str.strip().str.title()
df["PhoneService"] = df["PhoneService"].str.strip().str.title()
df["PaperlessBilling"] = df["PaperlessBilling"].str.strip().str.title()

# Fix Contract values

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
"2 year": "Two year"
})

# Fix InternetService values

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
"no": "No"
})

# Convert TotalCharges to numeric

df["TotalCharges"] = pd.to_numeric(
df["TotalCharges"],
errors="coerce"
)

# Remove invalid tenure rows

df = df[df["tenure"] > 0]

# Remove invalid MonthlyCharges rows

df = df[
(df["MonthlyCharges"] >= 10) &
(df["MonthlyCharges"] <= 200)
]

# Fill missing values

df["MonthlyCharges"] = df["MonthlyCharges"].fillna(
df["MonthlyCharges"].mean()
)

df["TotalCharges"] = df["TotalCharges"].fillna(
df["TotalCharges"].mean()
)

df["tenure"] = df["tenure"].fillna(
round(df["tenure"].median())
)

# Encode Churn

df["Churn"] = df["Churn"].map({
"Yes": 1,
"No": 0
})

# Remove rows where Churn became NaN

df = df.dropna(subset=["Churn"])

# Encode Contract for model training

df["Contract"] = df["Contract"].map({
"Month-to-month": 0,
"One year": 1,
"Two year": 2
})

df = df.dropna(subset=["Contract"])



# Train Logistic Regression Model



features = [
"tenure",
"MonthlyCharges",
"TotalCharges",
"SeniorCitizen",
"Contract"
]

X = df[features]
y = df["Churn"]

model = LogisticRegression(max_iter=1000)

model.fit(X, y)

# -----------------------------

# Collect User Input

# -----------------------------

tenure = int(input("Enter tenure (months): "))

monthly_charges = float(
input("Enter Monthly Charges: ")
)

total_charges = float(
input("Enter Total Charges: ")
)

senior_citizen = int(
input("Senior Citizen? (1 = Yes, 0 = No): ")
)

contract_type = int(input(
"Contract type (0 = Month-to-month, 1 = One year, 2 = Two year): "
))



# Create Prediction Data



new_customer = pd.DataFrame([{
"tenure": tenure,
"MonthlyCharges": monthly_charges,
"TotalCharges": total_charges,
"SeniorCitizen": senior_citizen,
"Contract": contract_type
}])



# Predict Churn



prediction = model.predict(new_customer)[0]

if prediction == 1:
    print("Prediction: This customer is likely to CHURN.")
else:
    print("Prediction: This customer is likely to STAY.")
