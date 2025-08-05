import pandas as pd
from sklearn.preprocessing import LabelEncoder

# Load dataset
df = pd.read_csv("WA_Fn-UseC_-HR-Employee-Attrition.csv")

# Drop irrelevant columns
df.drop(['EmployeeCount', 'Over18', 'StandardHours', 'EmployeeNumber'], axis=1, inplace=True)

# Check categorical columns
categorical_cols = df.select_dtypes(include='object').columns
print("🧩 Categorical Columns:\n", categorical_cols)

# Apply Label Encoding to all categorical columns
le = LabelEncoder()
for col in categorical_cols:
    df[col] = le.fit_transform(df[col])

# Show encoded data
print("\n✅ Encoded Data Preview:")
print(df.head())
