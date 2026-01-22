import streamlit as st
import numpy as np
import pickle

# Page config
st.set_page_config(page_title="House Price Prediction", layout="centered")

st.title("🏠 House Price Prediction System")
st.write("Enter house details to predict the sale price.")

# Load model and scaler
with open("model/house_price_model.pkl", "rb") as file:
    model, scaler = pickle.load(file)

st.subheader("House Features")

# User inputs
overall_qual = st.selectbox("Overall Quality (1-10)", list(range(1, 11)))
gr_liv_area = st.number_input("Above Ground Living Area (sq ft)", min_value=100, value=1500)
total_bsmt_sf = st.number_input("Total Basement Area (sq ft)", min_value=0, value=800)
garage_cars = st.selectbox("Number of Garage Cars", [0, 1, 2, 3, 4])
full_bath = st.selectbox("Number of Full Bathrooms", [0, 1, 2, 3, 4])
neighborhood = st.number_input("Neighborhood code (0-25)", min_value=0, max_value=25, value=10)

# Prepare input
input_data = np.array([[overall_qual, gr_liv_area, total_bsmt_sf, garage_cars, full_bath, neighborhood]])
input_scaled = scaler.transform(input_data)

# Prediction
if st.button("Predict Price"):
    prediction = model.predict(input_scaled)
    st.success(f"💰 Predicted House Price: ${prediction[0]:,.2f}")
