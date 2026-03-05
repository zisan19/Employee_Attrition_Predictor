#gradio app 

import gradio as gr
import pandas as pd
import pickle
import numpy as np
from sklearn.preprocessing import LabelEncoder

# 1. Load the Model
with open("attrition_rf_pipeline.pkl", "rb") as f:
    model = pickle.load(f)

# 2. The Logic Function
def predict_attrition(age, business_travel, daily_rate, department, distance_from_home, 
                      education, education_field, environment_satisfaction, gender_input,
                      hourly_rate, job_involvement, job_level, job_role, job_satisfaction,
                      marital_status, monthly_income, monthly_rate, num_companies_worked, 
                      overtime, percent_salary_hike, performance_rating, relationship_satisfaction,
                      stock_option_level, total_working_years, training_times_last_year,
                      work_life_balance, years_at_company, years_in_current_role,
                      years_since_last_promotion, years_with_curr_manager):
    
# Create dictionary with all required columns
    data_dict = {
        'Age': age,
        'BusinessTravel': business_travel,
        'DailyRate': daily_rate,
        'Department': department,
        'DistanceFromHome': distance_from_home,
        'Education': education,
        'EducationField': education_field,
        'EnvironmentSatisfaction': environment_satisfaction,
        'Gender': 1 if gender_input == "Male" else 0, 
        'HourlyRate': hourly_rate,
        'JobInvolvement': job_involvement,
        'JobLevel': job_level,
        'JobRole': job_role,
        'JobSatisfaction': job_satisfaction,
        'MaritalStatus': marital_status,
        'MonthlyIncome': monthly_income,
        'MonthlyRate': monthly_rate,
        'NumCompaniesWorked': num_companies_worked,
        'OverTime': 1 if overtime == "Yes" else 0,  
        'PercentSalaryHike': percent_salary_hike,
        'PerformanceRating': performance_rating,
        'RelationshipSatisfaction': relationship_satisfaction,
        'StockOptionLevel': stock_option_level,
        'TotalWorkingYears': total_working_years,
        'TrainingTimesLastYear': training_times_last_year,
        'WorkLifeBalance': work_life_balance,
        'YearsAtCompany': years_at_company,
        'YearsInCurrentRole': years_in_current_role,
        'YearsSinceLastPromotion': years_since_last_promotion,
        'YearsWithCurrManager': years_with_curr_manager
    }
    
    input_df = pd.DataFrame([data_dict])
    
    # Feature Engineering (must match training script)
    input_df['ExperienceRatio']=input_df['YearsAtCompany']/(input_df['TotalWorkingYears']+1)
    input_df['TotalSatisfaction']=input_df['JobSatisfaction']+input_df['EnvironmentSatisfaction']+input_df['RelationshipSatisfaction']
    input_df['AvgSatisfaction']=input_df['TotalSatisfaction']/3
    input_df['TenurePerLevel']=input_df['YearsAtCompany']/(input_df['JobLevel']+1)
    input_df['IncomePerYear']=input_df['MonthlyIncome']/(input_df['TotalWorkingYears']+1)
    
    # Predict
    prediction = model.predict(input_df)[0]
    probability = model.predict_proba(input_df)[0]
    
    # Return formatted result
    result_text = "Yes - Employee will likely leave" if prediction == 1 else "No - Employee will likely stay"
    attrition_prob = probability[1] if len(probability) > 1 else 0
    return f"Attrition Prediction: {result_text}\nAttrition Probability: {attrition_prob:.2%}"

# 3. The App Interface
# Defining inputs in a list to keep it clean
inputs = [
    gr.Number(label="Age", value=35),
    gr.Dropdown(["Travel_Rarely", "Travel_Frequently", "Non-Travel"], label="Business Travel"),
    gr.Number(label="Daily Rate", value=800),
    gr.Dropdown(["Sales", "Research & Development", "Human Resources"], label="Department"),
    gr.Number(label="Distance from Home", value=10),
    gr.Slider(1, 5, step=1, label="Education Level"),
    gr.Dropdown(["Life Sciences", "Medical", "Other", "Technical Degree", "Human Resources"], label="Education Field"),
    gr.Slider(1, 4, step=1, label="Environment Satisfaction"),
    gr.Radio(["Male", "Female"], label="Gender"),
    gr.Number(label="Hourly Rate", value=65),
    gr.Slider(1, 4, step=1, label="Job Involvement"),
    gr.Slider(1, 5, step=1, label="Job Level"),
    gr.Dropdown(["Sales Executive", "Research Scientist", "Laboratory Technician", "Manufacturing Director", "Healthcare Representative", "Manager", "Sales Representative"], label="Job Role"),
    gr.Slider(1, 4, step=1, label="Job Satisfaction"),
    gr.Radio(["Married", "Single", "Divorced"], label="Marital Status"),
    gr.Number(label="Monthly Income", value=5000),
    gr.Number(label="Monthly Rate", value=14000),
    gr.Number(label="Number of Companies Worked", value=2),
    gr.Radio(["Yes", "No"], label="Overtime"),
    gr.Slider(0, 25, step=1, label="Percent Salary Hike"),
    gr.Slider(3, 4, step=1, label="Performance Rating"),
    gr.Slider(1, 4, step=1, label="Relationship Satisfaction"),
    gr.Slider(0, 4, step=1, label="Stock Option Level"),
    gr.Number(label="Total Working Years", value=10),
    gr.Number(label="Training Times Last Year", value=3),
    gr.Slider(1, 4, step=1, label="Work-Life Balance"),
    gr.Number(label="Years at Company", value=5),
    gr.Number(label="Years in Current Role", value=2),
    gr.Number(label="Years Since Last Promotion", value=1),
    gr.Number(label="Years with Current Manager", value=2)
]

app = gr.Interface(
    fn=predict_attrition,
    inputs=inputs,
    outputs="text", 
    title="Employee Attrition Predictor")

app.launch(share=True)