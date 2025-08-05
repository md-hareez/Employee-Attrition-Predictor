import pandas as pd

# Load the dataset
df = pd.read_csv("WA_Fn-UseC_-HR-Employee-Attrition.csv")

# Filter employees who left
attrition_df = df[df['Attrition'] == 'Yes']

# Strategy 1: Overtime risk
overtime_pct = attrition_df['OverTime'].value_counts(normalize=True) * 100
high_overtime_risk = overtime_pct.get('Yes', 0)

# Strategy 2: Job Satisfaction
low_job_satisfaction = attrition_df['JobSatisfaction'].value_counts().get(1, 0)

# Strategy 3: Monthly Income
low_income_threshold = 4000
low_income_pct = (attrition_df['MonthlyIncome'] < low_income_threshold).mean() * 100

# Print recommendations
print("📋 Recommended HR Strategies to Reduce Attrition:\n")

if high_overtime_risk > 50:
    print(f"1️⃣ Reduce excessive overtime: Over {high_overtime_risk:.1f}% of employees who left were doing overtime.")
    
if low_job_satisfaction > 0:
    print(f"2️⃣ Improve job satisfaction: {low_job_satisfaction} employees who left had the lowest job satisfaction (1 out of 4).")
    
if low_income_pct > 30:
    print(f"3️⃣ Consider salary adjustments: {low_income_pct:.1f}% of employees who left earned less than ₹{low_income_threshold} monthly.")

print("\n💡 Additional Ideas: Offer career development, flexible work options, and internal transfers to boost retention.")
