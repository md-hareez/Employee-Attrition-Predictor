import pandas as pd

# Load the dataset
df = pd.read_csv("WA_Fn-UseC_-HR-Employee-Attrition.csv")

# Step 1: Drop irrelevant columns (these do not contribute to prediction)
df.drop(['EmployeeCount', 'Over18', 'StandardHours', 'EmployeeNumber'], axis=1, inplace=True)

# Step 2: Check for missing values
missing_values = df.isnull().sum()
print("🔍 Missing values per column:\n", missing_values)

# Step 3: Handle missing values (if any)
# For this dataset, there are usually NO missing values.
# But if there are, you can handle them as follows:

# Example: Fill missing numerical values with median
df.fillna(df.median(numeric_only=True), inplace=True)

# Example: Fill missing categorical values with mode
for col in df.select_dtypes(include='object').columns:
    df[col].fillna(df[col].mode()[0], inplace=True)

# Step 4: Re-check missing values
print("\n✅ Missing values after cleaning:\n", df.isnull().sum())

# Step 5: Show cleaned data preview
print("\n🧹 Cleaned Data Preview:")
print(df.head())
