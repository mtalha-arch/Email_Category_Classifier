
import pandas as pd

# Load email dataset
df = pd.read_csv("dataset/emails.csv")

# Display first five emails
print("\nFirst 5 Emails:")
print(df.head())

# Display total number of emails
print("\nTotal Emails:", len(df))

# Display category distribution
print("\nCategory Distribution:")
print(df["category"].value_counts())

# Check missing values
print("\nMissing Values:")
print(df.isnull().sum())
