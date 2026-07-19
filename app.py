# Q1. (Setup and Libraries)
import streamlit as st # Used to create the web app interface
import pandas as pd # Used for data manipulation and creating DataFrames
import joblib # Used to load the saved machine learning model and preprocessing objects

# Q3. (Page Configuration)
# Setting the page layout to centered and adding a custom title for the browser tab.
# This gives the web app a cleaner and more professional look.
st.set_page_config(page_title="Ford Car Price Predictor", layout="centered")

# Q2. (Loading Model and Preprocessing Objects)
# Load the pre-trained linear regression model, scaler, and encoded columns
# Note: Ensure the files 'LR_model.pkl', 'scaler.pkl', and 'columns.pkl' are in the same directory.
try:
    model = joblib.load('LR_model.pkl')
    scaler = joblib.load('scaler.pkl')
    encoded_columns = joblib.load('columns.pkl')
except FileNotFoundError:
    st.error("Error: Model files not found. Please ensure 'LR_model.pkl', 'scaler.pkl', and 'columns.pkl' exist in the directory.")
    st.stop()

# Q4. (Title and Description)
st.title("Ford Car Price Predictor")
st.write("Enter the car details below to predict its selling price.")

# Q7. (Text Input)
# Taking the car model name as a text input from the user
car_model = st.text_input("Car Model (e.g. Fiesta, Focus)")

# Q5. (Numerical Input Fields)
# Using number inputs for continuous variables with appropriate limits
year = st.number_input("Manufacturing Year (year)", min_value=1990, max_value=2024, value=2018, step=1)
mileage = st.number_input("Mileage", min_value=0, max_value=300000, value=25000, step=1000)
tax = st.number_input("Road Tax (tax)", min_value=0, max_value=1000, value=145, step=5)
mpg = st.number_input("MPG", min_value=0.0, max_value=250.0, value=55.4, step=1.0)
engineSize = st.number_input("Engine Size (in liters)", min_value=0.0, max_value=10.0, value=1.0, step=0.1)

# Q6. (Categorical Input using Dropdowns)
# Using selectbox is advantageous because it restricts user input to predefined valid options,
# preventing typos and ensuring data consistency before encoding.
transmission = st.selectbox("Transmission", options=["Automatic", "Manual", "Semi-Auto"])
fuelType = st.selectbox("Fuel Type", options=["Petrol", "Diesel", "Hybrid", "Electric", "Other"])

# Q7. (Predict Button)
if st.button("Predict Price"):
    
    # Q8. (Creating Input DataFrame & Encoding)
    # Create a DataFrame from the user inputs
    input_data = pd.DataFrame({
        'model': [car_model],
        'year': [year],
        'transmission': [transmission],
        'mileage': [mileage],
        'fuelType': [fuelType],
        'tax': [tax],
        'mpg': [mpg],
        'engineSize': [engineSize]
    })
    
    # Perform One-Hot Encoding using pd.get_dummies()
    input_encoded = pd.get_dummies(input_data)
    
    # Align the columns with the training columns (encoded_columns)
    # This fills any missing columns with False (0) and ensures the same order as during training
    input_aligned = input_encoded.reindex(columns=encoded_columns, fill_value=0)
    
    # Convert bool to int after reindexing for model compatibility
    input_aligned = input_aligned.astype(int)
    
    # Q9. (Feature Scaling and Prediction)
    # Identify numerical columns and apply the loaded scaler
    numerical_cols = ['year', 'mileage', 'tax', 'mpg', 'engineSize']
    input_aligned[numerical_cols] = scaler.transform(input_aligned[numerical_cols])
    
    # Make prediction using the loaded model
    prediction = model.predict(input_aligned)
    
    # Display the predicted price with proper formatting
    st.success(f"The predicted selling price is: £{prediction[0]:,.2f}")
