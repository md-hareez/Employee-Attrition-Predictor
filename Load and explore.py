import pandas as pd

# Load the dataset
df = pd.read_csv("WA_Fn-UseC_-HR-Employee-Attrition.csv")  # Ensure this file is in your working directory

# Show the first 5 rows
print("📌 First 5 Rows:")
print(df.head())

# Dataset shape
print("\n🧾 Dataset Shape:")
print(df.shape)

# Column info and datatypes
print("\n📊 Data Types and Missing Values:")
df.info()  # <-- No print() needed

# Statistical summary of numerical columns
print("\n📈 Statistical Summary:")
print(df.describe())

# Check for missing values
print("\n🔍 Missing Values (per column):")
print(df.isnull().sum())
