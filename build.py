import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

# Load dataset
df = pd.read_csv("WA_Fn-UseC_-HR-Employee-Attrition.csv")

# Filter only employees who left the company
attrition_df = df[df['Attrition'] == 'Yes']

# Set plot style
sns.set(style="whitegrid")

# 1. OverTime effect
plt.figure(figsize=(6, 4))
sns.countplot(data=attrition_df, x='OverTime')
plt.title("Attrition Count by OverTime")
plt.xlabel("OverTime")
plt.ylabel("Number of Employees Who Left")
plt.tight_layout()
plt.show()

# 2. Job Satisfaction
plt.figure(figsize=(6, 4))
sns.countplot(data=attrition_df, x='JobSatisfaction')
plt.title("Attrition Count by Job Satisfaction")
plt.xlabel("Job Satisfaction (1 = Low, 4 = High)")
plt.ylabel("Number of Employees Who Left")
plt.tight_layout()
plt.show()

# 3. Environment Satisfaction
plt.figure(figsize=(6, 4))
sns.countplot(data=attrition_df, x='EnvironmentSatisfaction')
plt.title("Attrition Count by Environment Satisfaction")
plt.xlabel("Environment Satisfaction (1 = Low, 4 = High)")
plt.ylabel("Number of Employees Who Left")
plt.tight_layout()
plt.show()

# 4. Department
plt.figure(figsize=(6, 4))
sns.countplot(data=attrition_df, x='Department')
plt.title("Attrition Count by Department")
plt.xlabel("Department")
plt.ylabel("Number of Employees Who Left")
plt.tight_layout()
plt.show()

# 5. Monthly Income Distribution
plt.figure(figsize=(6, 4))
sns.histplot(data=attrition_df, x='MonthlyIncome', bins=30, kde=True)
plt.title("Monthly Income Distribution of Employees Who Left")
plt.xlabel("Monthly Income")
plt.tight_layout()
plt.show()

# 6. Distance From Home
plt.figure(figsize=(6, 4))
sns.histplot(data=attrition_df, x='DistanceFromHome', bins=15)
plt.title("Distance From Home - Employees Who Left")
plt.xlabel("Distance From Home (in km)")
plt.tight_layout()
plt.show()
