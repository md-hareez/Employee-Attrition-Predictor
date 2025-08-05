import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder

# Step 1: Load the dataset
df = pd.read_csv("WA_Fn-UseC_-HR-Employee-Attrition.csv")

# Step 2: Drop unnecessary columns
df.drop(['EmployeeCount', 'Over18', 'StandardHours', 'EmployeeNumber'], axis=1, inplace=True)

# Step 3: Encode categorical columns using LabelEncoder
label_encoders = {}
for col in df.select_dtypes(include='object').columns:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col])
    label_encoders[col] = le

# Step 4: Prepare features and target
X = df.drop('Attrition', axis=1)
y = df['Attrition']

# Step 5: Train the Random Forest model
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
model = RandomForestClassifier(random_state=42)
model.fit(X_train, y_train)

# Step 6: New employee data (replace values as needed)
new_employee = {
    'Age': 29,
    'BusinessTravel': 'Travel_Rarely',
    'DailyRate': 800,
    'Department': 'Research & Development',
    'DistanceFromHome': 4,
    'Education': 3,
    'EducationField': 'Life Sciences',
    'EnvironmentSatisfaction': 3,
    'Gender': 'Male',
    'HourlyRate': 60,
    'JobInvolvement': 3,
    'JobLevel': 1,
    'JobRole': 'Laboratory Technician',
    'JobSatisfaction': 4,
    'MaritalStatus': 'Single',
    'MonthlyIncome': 4000,
    'MonthlyRate': 15000,
    'NumCompaniesWorked': 1,
    'OverTime': 'Yes',
    'PercentSalaryHike': 13,
    'PerformanceRating': 3,
    'RelationshipSatisfaction': 2,
    'StockOptionLevel': 0,
    'TotalWorkingYears': 6,
    'TrainingTimesLastYear': 3,
    'WorkLifeBalance': 3,
    'YearsAtCompany': 3,
    'YearsInCurrentRole': 2,
    'YearsSinceLastPromotion': 1,
    'YearsWithCurrManager': 2
}

# Step 7: Convert to DataFrame
input_df = pd.DataFrame([new_employee])

# Step 8: Encode new employee categorical values using trained encoders
for col in input_df.select_dtypes(include='object').columns:
    if col in label_encoders:
        input_df[col] = label_encoders[col].transform(input_df[col])

# Step 9: Ensure column order matches training data
input_df = input_df[X.columns]

# Step 10: Predict and show result
prediction = model.predict(input_df)[0]
result = "Yes" if prediction == 1 else "No"
print(f"\n🔍 Will the employee leave? ➤ Attrition = {result}")
