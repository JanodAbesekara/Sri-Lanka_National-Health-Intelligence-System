import streamlit as st
import pandas as pd
import numpy as np
import pickle
import os

# PAGE CONFIGURATION
st.set_page_config(
    page_title="Sri Lanka Health AI",
    page_icon="🇱🇰",
    layout="wide"
)

# CUSTOM STYLING (Professional UI)
st.markdown("""
<style>
    .main { background-color: #f8f9fa; }
    .header-container {
        padding: 30px; border-radius: 15px;
        background: linear-gradient(135deg, #00416A, #E4E5E6);
        color: white; margin-bottom: 30px;
        text-shadow: 1px 1px 2px rgba(0,0,0,0.2);
    }
    .prediction-card {
        background-color: white; padding: 30px;
        border-radius: 15px; text-align: center;
        box-shadow: 0 10px 25px rgba(0,0,0,0.1);
        border-top: 8px solid #0d47a1;
    }
    .metric-label { color: #555; font-size: 1.2rem; font-weight: 500; }
    .metric-value { font-size: 3.5rem; font-weight: 800; margin: 10px 0; }
    .footer { text-align: center; color: #888; margin-top: 50px; font-size: 0.8rem; }
</style>
""", unsafe_allow_html=True)

# DATA & MODEL LOADING


@st.cache_resource
def load_assets():
    if not os.path.exists('lgb_model.pkl'):
        return None
    with open('lgb_model.pkl', 'rb') as f:
        return pickle.load(f)


assets = load_assets()

if not assets:
    st.error(
        "❌ Model file 'lgb_model.pkl' not found. Please run your training script first.")
    st.stop()

model = assets['model']
encoders = assets['encoders']
features = assets['features']

# UNIT & LOGIC MAPPING (The "Valuable" Layer)
# This maps indicators to their units and whether a "higher" value is good or bad.
indicator_meta = {
    "Life expectancy at birth (years)": {"unit": "Years", "higher_is_better": True},
    "Maternal mortality ratio (per 100 000 live births)": {"unit": "per 100k births", "higher_is_better": False},
    "Mortality rate, neonatal (per 1000 live births)": {"unit": "per 1k births", "higher_is_better": False},
    "Physicians density (per 1000 population)": {"unit": "per 1k people", "higher_is_better": True},
    "Probability of dying between birth and age 5": {"unit": "per 1k births", "higher_is_better": False}
}

#  HEADER
st.markdown("""
<div class="header-container">
    <h1 style='margin:0;'>Sri Lanka National Health Intelligence</h1>
    <p style='opacity:0.9;'>Predictive Analytics Platform for WHO Health Indicators</p>
</div>
""", unsafe_allow_html=True)

# SIDEBAR INPUTS
with st.sidebar:
    st.header("🔍 Input Parameters")
    st.info("Adjust the values below to generate a new forecast.")

    sel_gho = st.selectbox("Select Health Indicator",
                           options=encoders['GHO'].classes_)
    sel_dim = st.selectbox("Population Dimension",
                           options=encoders['DIMENSION'].classes_)

    st.divider()
    year_disp = st.slider("Target Year", 2000, 2030, 2024)
    start_yr = year_disp
    end_yr = year_disp

    predict_btn = st.button("🚀 Generate Prediction", use_container_width=True)

# MAIN INTERFACE LOGIC
col1, col2 = st.columns([1, 1.2], gap="large")

with col1:
    st.subheader("📋 Selection Overview")
    st.write(f"**Target Indicator:** \n {sel_gho}")
    st.write(f"**Segment:** {sel_dim}")

    # Display metrics for years
    m1, m2 = st.columns(2)
    m1.metric("Selected Year", year_disp)
    m2.metric("Region", "Sri Lanka")

    st.markdown("---")
    st.write("### 🧠 Model Insights (XAI)")
    if os.path.exists('shap_summary.png'):
        st.image('shap_summary.png', caption="Feature Importance (SHAP)")
    else:
        st.caption("SHAP visualization not found. Run training to generate.")

with col2:
    if predict_btn:
        # Prepare Input
        gho_enc = encoders['GHO'].transform([sel_gho])[0]
        dim_enc = encoders['DIMENSION'].transform([sel_dim])[0]
        input_data = pd.DataFrame(
            [[gho_enc, dim_enc, year_disp, start_yr, end_yr]], columns=features)

        # Predict
        prediction = model.predict(input_data)[0]
        # Handle potential model noise (negative values)
        prediction = max(0, prediction)

        # Get Metadata
        meta = indicator_meta.get(
            sel_gho, {"unit": "Value", "higher_is_better": True})
        unit = meta['unit']

        # Determine Color Logic
        # Green if (high is better and value is high) OR (low is better and value is low)
        # Note: This is a simplified logic for UI feedback.
        color = "#2e7d32" if meta['higher_is_better'] else "#c62828"

        st.markdown(f"""
            <div class="prediction-card">
                <div class="metric-label">Predicted {sel_gho}</div>
                <div class="metric-value" style="color: {color};">{prediction:.2f}</div>
                <div style="font-size: 1.2rem; font-weight: bold; color: #666;">{unit}</div>
                <hr>
                <p style="color: #777; font-style: italic;">
                    This forecast is generated using a LightGBM regression model trained on historical 
                    WHO data for Sri Lanka.
                </p>
            </div>
        """, unsafe_allow_html=True)

        # Additional Contextual Insight
        if not meta['higher_is_better'] and prediction > 20:
            st.warning(
                "⚠️ **Alert:** This predicted value is significantly high compared to safety targets.")
        elif meta['higher_is_better'] and prediction > 70:
            st.success(
                "🌟 **Positive Outlook:** This indicator shows strong development for the selected year.")

    else:
        st.markdown("""
            <div style="text-align: center; padding: 100px 20px; border: 2px dashed #ccc; border-radius: 15px;">
                <h3 style="color: #aaa;">Ready to Predict</h3>
                <p style="color: #bbb;">Configure the parameters on the left and click 'Generate Prediction' to see results.</p>
            </div>
        """, unsafe_allow_html=True)

# FOOTER
st.markdown("""
    <div class="footer">
        Sri Lanka National Health Intelligence System | Powered by LightGBM & SHAP | © 2026
    </div>
""", unsafe_allow_html=True)
