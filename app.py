import streamlit as st
import pandas as pd
import pickle
import os

# PAGE CONFIG 
st.set_page_config(
    page_title="SL Health AI Predictor",
    page_icon="🇱🇰",
    layout="wide"
)

# CUSTOM STYLING 
st.markdown("""
<style>
    .main { background-color: #f4f6f9; }
    .header-container {
        padding: 20px; border-radius: 12px;
        background: linear-gradient(90deg, #0d47a1, #1976d2);
        color: white; margin-bottom: 25px;
    }
    .card {
        background-color: white; padding: 20px;
        border-radius: 12px; box-shadow: 0 4px 12px rgba(0,0,0,0.08);
        margin-bottom: 20px;
    }
    .prediction-box {
        background-color: #e3f2fd; padding: 25px;
        border-radius: 12px; text-align: center;
        border-left: 6px solid #1565c0;
    }
</style>
""", unsafe_allow_html=True)

# LOAD MODEL
@st.cache_resource
def load_model():
    try:
        with open('lgb_model.pkl', 'rb') as f:
            return pickle.load(f)
    except FileNotFoundError:
        return None

data = load_model()

if not data:
    st.error("Model file not found. Please run the training script first.")
    st.stop()

model, encoders, features = data['model'], data['encoders'], data['features']

# HEADER 
st.markdown("""
<div class="header-container">
    <h2>Sri Lanka National Health Intelligence System</h2>
</div>
""", unsafe_allow_html=True)

# SIDEBAR INPUTS 
with st.sidebar:
    st.header("Input Parameters")
    sel_gho = st.selectbox("Health Indicator (GHO)", options=encoders['GHO'].classes_)
    sel_dim = st.selectbox("Dimension Category", options=encoders['DIMENSION'].classes_)
    year_disp = st.number_input("Display Year", value=2014)
    start_yr = st.number_input("Start Year", value=2014)
    end_yr = st.number_input("End Year", value=2014)
    predict_btn = st.button("Generate Prediction", use_container_width=True)

# MAIN LAYOUT
col1, col2 = st.columns([1, 1])

with col1:
    st.subheader("Selection Summary")
    st.write(f"**Indicator:** {sel_gho}")
    st.write(f"**Category:** {sel_dim}")
    y1, y2, y3 = st.columns(3)
    y1.metric("Display Year", year_disp)
    y2.metric("Start Year", start_yr)
    y3.metric("End Year", end_yr)
    st.markdown('</div>', unsafe_allow_html=True)

with col2:
    
    st.subheader("AI Forecast Output")
    if predict_btn:
        gho_enc = encoders['GHO'].transform([sel_gho])[0]
        dim_enc = encoders['DIMENSION'].transform([sel_dim])[0]
        input_df = pd.DataFrame([[gho_enc, dim_enc, year_disp, start_yr, end_yr]], columns=features)
        prediction = model.predict(input_df)[0]
        st.markdown(f"""
            <div class="prediction-box">
                <h4>Predicted Health Metric Value</h4>
                <h1 style='color:#0d47a1;'>{prediction:.4f}</h1>
                <p>Generated using LightGBM based on WHO historical data.</p>
            </div>
        """, unsafe_allow_html=True)
    else:
        st.info("Provide parameters in the sidebar to view results.")
    st.markdown('</div>', unsafe_allow_html=True)

# XAI SECTION
st.subheader("🧠 Explainable AI (XAI)")
if os.path.exists('shap_summary.png'):
    st.image('shap_summary.png')

st.markdown(
       "<div style='text-align: center; color: gray; font-size: 12px; margin-top: 50px;'>"
            "Sri Lanka National Health Intelligence System | © 2026"
        "</div>"
        , unsafe_allow_html=True)