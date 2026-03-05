#gradio app 

import gradio as gr
import pandas as pd
import pickle
import numpy as np

# 1. Load the Model
with open("attrition_rf_pipeline.pkl", "rb") as f:
    model = pickle.load(f)

# 2. The Logic Function
def predict_attrition(age, gender, department, education, education_field, job_role, 
                      marital_status, monthly_income, total_working_years, years_at_company,
                      job_level, job_satisfaction, environment_satisfaction, 
                      relationship_satisfaction, overtime, distance_from_home, 
                      num_companies_worked, percent_salary_hike):
    
    # Pack inputs into a DataFrame
    # The column names must match your CSV file exactly
    input_df = pd.DataFrame([[
        age, gender, department, education, education_field, job_role, 
        marital_status, monthly_income, total_working_years, years_at_company,
        job_level, job_satisfaction, environment_satisfaction, 
        relationship_satisfaction, overtime, distance_from_home, 
        num_companies_worked, percent_salary_hike
    ]],
    columns=[
        'Age', 'Gender', 'Department', 'Education', 'EducationField', 'JobRole',
        'MaritalStatus', 'MonthlyIncome', 'TotalWorkingYears', 'YearsAtCompany',
        'JobLevel', 'JobSatisfaction', 'EnvironmentSatisfaction', 
        'RelationshipSatisfaction', 'OverTime', 'DistanceFromHome', 
        'NumCompaniesWorked', 'PercentSalaryHike'
    ])
    
    # Predict
    prediction = model.predict(input_df)[0]
    probability = model.predict_proba(input_df)[0]
    
    # Return formatted result
    attrition_prob = probability[1] if len(probability) > 1 else 0
    return f"Attrition Prediction: {prediction}\nAttrition Probability: {attrition_prob:.2%}"

# 3. The App Interface
# Defining inputs in a list to keep it clean
inputs = [
    gr.Number(label="Age", value=35),
    gr.Radio(["Male", "Female"], label="Gender"),
    gr.Dropdown(["Sales", "Research & Development", "Human Resources"], label="Department"),
    gr.Slider(1, 5, step=1, label="Education Level"),
    gr.Dropdown(["Life Sciences", "Medical", "Other", "Technical Degree", "Human Resources"], label="Education Field"),
    gr.Dropdown(["Sales Executive", "Research Scientist", "Laboratory Technician", "Manufacturing Director", "Healthcare Representative"], label="Job Role"),
    gr.Radio(["Married", "Single", "Divorced"], label="Marital Status"),
    gr.Number(label="Monthly Income", value=5000),
    gr.Number(label="Total Working Years", value=10),
    gr.Number(label="Years at Company", value=5),
    gr.Slider(1, 5, step=1, label="Job Level"),
    gr.Slider(1, 4, step=1, label="Job Satisfaction"),
    gr.Slider(1, 4, step=1, label="Environment Satisfaction"),
    gr.Slider(1, 4, step=1, label="Relationship Satisfaction"),
    gr.Radio(["Yes", "No"], label="Overtime"),
    gr.Number(label="Distance from Home", value=10),
    gr.Number(label="Number of Companies Worked", value=2),
    gr.Slider(0, 25, step=1, label="Percent Salary Hike")
]

app = gr.Interface(
    fn=predict_attrition,
    inputs=inputs,
    outputs="text", 
    title="Employee Attrition Predictor")

app.launch(share=True)