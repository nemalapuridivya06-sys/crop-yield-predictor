# ============================================
# Phase 4: Streamlit Web App
# ============================================

import streamlit as st
import pandas as pd
import numpy as np
import joblib

# --- Page Configuration ---
st.set_page_config(
    page_title="Crop Yield Predictor",
    page_icon="🌾",
    layout="centered"
)

# --- Load Model & Scaler ---
@st.cache_resource
def load_model():
    model = joblib.load("models/best_model.pkl")
    scaler = joblib.load("models/scaler.pkl")
    return model, scaler

model, scaler = load_model()

# --- App Title ---
st.title("🌾 Crop Yield Prediction App")
st.markdown("### Predict crop yield based on weather & soil conditions")
st.markdown("---")

# --- Sidebar Info ---
st.sidebar.title("ℹ️ About This App")
st.sidebar.info("""
This app uses a **Random Forest ML model** 
trained on 28,000+ agricultural records 
to predict crop yield.

**Model Accuracy: 98.57% (R²)**
""")

# --- Input Fields ---
st.subheader("📋 Enter Crop & Weather Details")

col1, col2 = st.columns(2)

with col1:
    area = st.number_input(
        "🌍 Area (Encoded Region)",
        min_value=0,
        max_value=200,
        value=10,
        help="Encoded region number (0-200)"
    )
    
    item = st.number_input(
        "🌱 Crop Type (Encoded)",
        min_value=0,
        max_value=100,
        value=5,
        help="Encoded crop type number (0-100)"
    )
    
    year = st.number_input(
        "📅 Year",
        min_value=1990,
        max_value=2030,
        value=2010
    )

with col2:
    rainfall = st.number_input(
        "🌧️ Average Rainfall (mm/year)",
        min_value=0.0,
        max_value=5000.0,
        value=1000.0
    )
    
    pesticides = st.number_input(
        "🧪 Pesticides (tonnes)",
        min_value=0.0,
        max_value=500000.0,
        value=10000.0
    )
    
    avg_temp = st.number_input(
        "🌡️ Average Temperature (°C)",
        min_value=-10.0,
        max_value=50.0,
        value=20.0
    )

st.markdown("---")

# --- Predict Button ---
if st.button("🔍 Predict Crop Yield", use_container_width=True):
    
    # Prepare input
    input_data = np.array([[area, item, year, rainfall, pesticides, avg_temp]])
    input_scaled = scaler.transform(input_data)
    
    # Make prediction
    prediction = model.predict(input_scaled)[0]
    
    # Display result
    st.success(f"🌾 Predicted Crop Yield: **{prediction:,.2f} hg/ha**")
    
    # Convert to tons per hectare for better understanding
    tons = prediction / 10000
    st.info(f"📊 That's approximately **{tons:.2f} tonnes per hectare**")
    
    # Yield category
    if prediction < 20000:
        st.warning("📉 Low Yield — Consider improving soil or irrigation")
    elif prediction < 60000:
        st.success("📈 Medium Yield — Average agricultural output")
    else:
        st.success("🚀 High Yield — Excellent agricultural conditions!")

# --- Footer ---
st.markdown("---")
st.markdown("Built with ❤️ using Python, Scikit-learn & Streamlit")