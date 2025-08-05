# 📦 Step 1: Import Libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix

# 📂 Step 2: Load and Clean the Data
df = pd.read_csv("WA_Fn-UseC_-HR-Employee-Attrition.csv")
df.drop(['EmployeeCount', 'Over18', 'StandardHours', 'EmployeeNumber'], axis=1, inplace=True)

# 🔤 Step 3: Encode Categorical Features
label_encoders = {}
for col in df.select_dtypes(include='object').columns:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col])
    label_encoders[col] = le

# 🧹 Step 4: Data Preprocessing
# (Handled by encoding + dropping irrelevant features)

# 🎯 Step 5: Define Features and Target
X = df.drop('Attrition', axis=1)
y = df['Attrition']

# 🧪 Step 6: Split Data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 🤖 Step 7: Train a Random Forest Classifier
model = RandomForestClassifier(random_state=42)
model.fit(X_train, y_train)

# 📊 Step 8: Model Evaluation
y_pred = model.predict(X_test)
print("✅ Classification Report:\n")
print(classification_report(y_test, y_pred))

print("📉 Confusion Matrix:\n")
print(confusion_matrix(y_test, y_pred))

# ⭐ Step 9: Feature Importance
importances = pd.Series(model.feature_importances_, index=X.columns)
top_features = importances.sort_values(ascending=False).head(10)

plt.figure(figsize=(8, 5))
top_features.plot(kind='barh')
plt.gca().invert_yaxis()
plt.title("Top 10 Important Features Influencing Attrition")
plt.xlabel("Feature Importance")
plt.tight_layout()
plt.show()

# 📈 Step 10: Visualization Using Seaborn
plt.figure(figsize=(6, 4))
sns.countplot(data=df, x='JobSatisfaction', hue='Attrition')
plt.title("Attrition by Job Satisfaction")
plt.tight_layout()
plt.show()

plt.figure(figsize=(6, 4))
sns.countplot(data=df, x='OverTime', hue='Attrition')
plt.title("Attrition by Overtime")
plt.tight_layout()
plt.show()

plt.figure(figsize=(6, 4))
sns.boxplot(data=df, x='Attrition', y='MonthlyIncome')
plt.title("Monthly Income Distribution by Attrition")
plt.tight_layout()
plt.show()

# 🧠 Step 11: Business Analysis Insights (Printed)
print("\n📌 Business Analysis Insights:")
if df[df['Attrition'] == 1]['OverTime'].mean() > 0.5:
    print("🔹 Employees doing overtime are significantly more likely to leave.")
if df[df['Attrition'] == 1]['JobSatisfaction'].mean() < 2.5:
    print("🔹 Low job satisfaction is associated with higher attrition.")
if df[df['Attrition'] == 1]['MonthlyIncome'].mean() < df['MonthlyIncome'].mean():
    print("🔹 Employees who left generally earned less than average.")
