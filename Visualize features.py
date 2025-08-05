import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

# Load dataset
df = pd.read_csv("WA_Fn-UseC_-HR-Employee-Attrition.csv")

# Drop unnecessary columns
df.drop(['EmployeeCount', 'Over18', 'StandardHours', 'EmployeeNumber'], axis=1, inplace=True)

# ========== 1. Job Satisfaction vs Attrition ==========
plt.figure(figsize=(7, 4))
sns.countplot(data=df, x='JobSatisfaction', hue='Attrition')
plt.title("Job Satisfaction vs Attrition")
plt.xlabel("Job Satisfaction (1 = Low, 4 = High)")
plt.ylabel("Number of Employees")
plt.legend(title="Attrition")
plt.tight_layout()
plt.show()

# ========== 2. OverTime vs Attrition ==========
plt.figure(figsize=(7, 4))
sns.countplot(data=df, x='OverTime', hue='Attrition')
plt.title("OverTime vs Attrition")
plt.xlabel("OverTime")
plt.ylabel("Number of Employees")
plt.legend(title="Attrition")
plt.tight_layout()
plt.show()

# ========== 3. Monthly Income vs Attrition ==========
plt.figure(figsize=(7, 4))
sns.boxplot(data=df, x='Attrition', y='MonthlyIncome')
plt.title("Monthly Income vs Attrition")
plt.xlabel("Attrition")
plt.ylabel("Monthly Income")
plt.tight_layout()
plt.show()

# ========== 4. Pairplot (Optional for deeper view) ==========
# Uncomment below if you want a pairplot (heavy plot, useful in EDA)
# sns.pairplot(df[['JobSatisfaction', 'MonthlyIncome', 'OverTime', 'Attrition']], hue='Attrition')
# plt.show()
