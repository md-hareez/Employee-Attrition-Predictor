import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
import streamlit as st
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix

st.set_page_config(page_title="Employee Attrition Dashboard", layout="wide")
st.title("📊 Employee Attrition Prediction & Analysis Dashboard")

# Load Data
df = pd.read_csv("WA_Fn-UseC_-HR-Employee-Attrition.csv")

# Data Cleaning
df.drop(['EmployeeCount', 'Over18', 'StandardHours', 'EmployeeNumber'], axis=1, inplace=True)

# Label Encoding
label_encoders = {}
for col in df.select_dtypes(include='object').columns:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col])
    label_encoders[col] = le

# Features and Target
X = df.drop('Attrition', axis=1)
y = df['Attrition']

# Split Data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train Model
model = RandomForestClassifier(random_state=42)
model.fit(X_train, y_train)
y_pred = model.predict(X_test)

# Sidebar for Input
st.sidebar.header("🔍 Predict Employee Attrition")
input_data = {}
for col in X.columns:
    if col in label_encoders:
        options = label_encoders[col].classes_.tolist()
        input_data[col] = st.sidebar.selectbox(col, options)
    else:
        input_data[col] = st.sidebar.slider(col, float(X[col].min()), float(X[col].max()), float(X[col].mean()))

# Convert input to DataFrame
input_df = pd.DataFrame([input_data])
for col in input_df.columns:
    if col in label_encoders:
        input_df[col] = label_encoders[col].transform(input_df[col])

# Predict Button
if st.sidebar.button("Predict Attrition"):
    prediction = model.predict(input_df)[0]
    result = "Yes" if prediction == 1 else "No"
    st.sidebar.success(f"Prediction: Employee will leave? ➤ {result}")

# Tabs for Output

# Tab 1: Model Evaluation
st.subheader("📈 Model Evaluation Metrics")
st.text("Classification Report:")
st.text(classification_report(y_test, y_pred))
st.text("Confusion Matrix:")
st.write(pd.DataFrame(confusion_matrix(y_test, y_pred)))

# Tab 2: Feature Importance
st.subheader("⭐ Top 10 Feature Importances")
importances = pd.Series(model.feature_importances_, index=X.columns)
top_features = importances.sort_values(ascending=False).head(10)
st.bar_chart(top_features)

# Tab 3: Visualization
st.subheader("📊 Visualization of Key Features")
col1, col2 = st.columns(2)

with col1:
    st.markdown("**Attrition by Overtime**")
    fig1, ax1 = plt.subplots()
    sns.countplot(data=df, x='OverTime', hue='Attrition', ax=ax1)
    st.pyplot(fig1)

with col2:
    st.markdown("**Attrition by Job Satisfaction**")
    fig2, ax2 = plt.subplots()
    sns.countplot(data=df, x='JobSatisfaction', hue='Attrition', ax=ax2)
    st.pyplot(fig2)

st.markdown("**Monthly Income Distribution by Attrition**")
fig3, ax3 = plt.subplots()
sns.boxplot(data=df, x='Attrition', y='MonthlyIncome', ax=ax3)
st.pyplot(fig3)

# Tab 4: Business Insights
st.subheader("📌 Business Analysis Insights")
attrition_df = df[df['Attrition'] == 1]
overtime_pct = attrition_df['OverTime'].mean() * 100
low_job_satisfaction = (attrition_df['JobSatisfaction'] == 1).sum()
low_income_pct = (attrition_df['MonthlyIncome'] < 4000).mean() * 100

if overtime_pct > 50:
    st.markdown(f"- 🔹 **OverTime Risk**: {overtime_pct:.1f}% of employees who left were working overtime.")
if low_job_satisfaction > 0:
    st.markdown(f"- 🔹 **Job Satisfaction**: {low_job_satisfaction} employees who left had the lowest job satisfaction.")
if low_income_pct > 30:
    st.markdown(f"- 🔹 **Low Salary Risk**: {low_income_pct:.1f}% of those who left earned under ₹4000/month.")

st.markdown("\n💡 *Suggestions*: Offer flexible hours, raise satisfaction via surveys, and review salary benchmarks.")
