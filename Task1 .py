#Task 1 — Load and Explore the Dataset
#  Task Instructions
# Write a Python script task1_load_explore.py that does all of the following:
# Import pandas and load churnguard_data.csv into a DataFrame
import pandas as pd
data = pd.read_csv("churnguard_data.csv")
print(data)
df = pd.DataFrame(data)
print(df)

# Print the shape of the dataset (rows, columns)
print(df.shape)

# # Print the shape of the dataset (rows, columns)
print(df.tail(5))

# Print column names and data types using .info()
print(df.info)
print(df.columns)

# Print the count of missing values in each column
print(df.isna().sum())

# Print the number of duplicate rows
print(df.duplicated().sum())

# Print the value counts of the Churn column — you will notice inconsistent entries
print(df['Churn'].value_counts())

# Print the unique values in the Contract column — you will notice typos/
print(df['Contract'].unique())