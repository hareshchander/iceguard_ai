import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import utils
from data_generator import generate_data
from train_model import train_pipeline

# Set page config
st.set_page_config(
    page_title="IceGuard AI | Anchor Ice Risk Prediction",
    page_icon="❄️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for a professional look
st.markdown("""
    <style>
    .main {
        background-color: #f8f9fa;
    }
    .stMetric {
        background-color: #ffffff;
        padding: 15px;
        border-radius: 10px;
        box-shadow: 0 2px 4px rgba(0,0,0,0.05);
    }
    .css-1offfwp {
        background-color: #1e3d59;
    }
    h1, h2, h3 {
        color: #1e3d59;
        font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
    }
    .stAlert {
        border-radius: 10px;
    }
    .risk-high {
        color: #e63946;
        font-weight: bold;
    }
    .risk-medium {
        color: #f4a261;
        font-weight: bold;
    }
    .risk-low {
        color: #2a9d8f;
        font-weight: bold;
    }
    </style>
    """, unsafe_allow_html=True)

# Helper to load model
@st.cache_resource
def load_model():
    model_path = os.path.join(os.path.dirname(__file__), "model.pkl")
    if not os.path.exists(model_path):
        with st.status("🚀 First run detected: Training model...", expanded=True) as status:
            st.write("Generating synthetic physics-based dataset...")
            st.write("Training XGBoost Classifier...")
            train_pipeline()
            status.update(label="✅ Model trained and loaded!", state="complete", expanded=False)
    
    return joblib.load(model_path)

# Helper to load data
@st.cache_data
def load_data():
    data_path = os.path.join(os.path.dirname(__file__), "anchor_ice_data.csv")
    if os.path.exists(data_path):
        return pd.read_csv(data_path)
    else:
        df = generate_data()
        df.to_csv(data_path, index=False)
        return df

model = load_model()
df = load_data()

# Sidebar Navigation
st.sidebar.image("https://img.icons8.com/fluency/96/winter.png", width=80)
st.sidebar.title("IceGuard AI")
st.sidebar.caption("Hydropower Reliability System")
st.sidebar.markdown("---")
page = st.sidebar.selectbox("Dashboard Navigation", ["🌍 Prediction Center", "📈 Model Analytics", "🔍 Data Explorer", "🧪 Scenario Simulator"])

# Full Project Name in Header
st.sidebar.markdown("---")
st.sidebar.markdown("**Project:**\nMachine Learning-Based Anchor Ice Risk Prediction for Hydropower Systems")

if model is None:
    st.error("⚠️ Model file (model.pkl) not found! Please run 'python train_model.py' first.")
    st.stop()

# Shared features list
feature_cols = [
    'air_temperature', 'water_temperature', 'river_flow_rate', 
    'wind_speed', 'humidity', 'atmospheric_pressure', 
    'day_of_year', 'season', 'historical_ice_event'
]

# --- PAGE 1: PREDICTION CENTER ---
if page == "🌍 Prediction Center":
    st.title("🛡️ Anchor Ice Risk Prediction Center")
    st.markdown("##### Real-time environmental risk assessment for hydropower infrastructure.")
    
    # Realistic System Status Simulation
    with st.expander("📡 System & Sensor Status", expanded=True):
        stat1, stat2, stat3, stat4 = st.columns(4)
        stat1.success("Sensors: ONLINE")
        stat2.success("Model: LOADED")
        stat3.info("Last Sync: Just Now")
        stat4.warning("Alert Mode: ACTIVE")

    with st.container():
        st.subheader("🛠️ Manual Telemetry Override")
        col1, col2, col3 = st.columns(3)
        
        with col1:
            air_temp = st.slider("Air Temperature (°C)", -30.0, 40.0, -5.0, help="Measured ambient air temperature.")
            water_temp = st.slider("Water Temperature (°C)", 0.0, 15.0, 0.5, help="Measured river water temperature.")
            
        with col2:
            flow_rate = st.number_input("River Flow Rate (m³/s)", 0.0, 1500.0, 80.0, help="Current volumetric flow rate of the river.")
            wind_speed = st.slider("Wind Speed (m/s)", 0.0, 40.0, 12.0, help="Surface wind speed.")
            
        with col3:
            humidity = st.slider("Relative Humidity (%)", 0, 100, 80)
            pressure = st.number_input("Atmospheric Pressure (hPa)", 950.0, 1050.0, 1013.0)
            
        col4, col5 = st.columns(2)
        with col4:
            day_of_year = st.number_input("Day of Year", 1, 365, 15)
            # Season logic
            if day_of_year <= 60 or day_of_year >= 335: season = 1
            elif 61 <= day_of_year <= 152: season = 2
            elif 153 <= day_of_year <= 244: season = 3
            else: season = 4
        with col5:
            hist_event = st.radio("Recent Ice Events (Last 24h)", [0, 1], format_func=lambda x: "Yes" if x == 1 else "No", horizontal=True)

    # Prediction Logic
    input_data = pd.DataFrame([[
        air_temp, water_temp, flow_rate, wind_speed, 
        humidity, pressure, day_of_year, season, hist_event
    ]], columns=feature_cols)
    
    prob = model.predict_proba(input_data)[0][1]
    
    st.markdown("---")
    
    res_col1, res_col2 = st.columns([1, 1.5])
    
    with res_col1:
        st.subheader("📊 Risk Assessment Result")
        risk_pct = prob * 100
        
        if risk_pct < 30:
            st.markdown(f"### Risk: <span class='risk-low'>LOW ({risk_pct:.1f}%)</span>", unsafe_allow_html=True)
            st.success("✅ Conditions are stable. No immediate anchor ice risk detected.")
        elif risk_pct < 70:
            st.markdown(f"### Risk: <span class='risk-medium'>MEDIUM ({risk_pct:.1f}%)</span>", unsafe_allow_html=True)
            st.warning("⚠️ Elevated risk. Monitor water temperature and flow rate closely.")
        else:
            st.markdown(f"### Risk: <span class='risk-high'>HIGH ({risk_pct:.1f}%)</span>", unsafe_allow_html=True)
            st.error("🚨 CRITICAL RISK! Potential for rapid anchor ice formation.")

    with res_col2:
        fig = px.pie(values=[risk_pct, 100-risk_pct], names=['Formation Risk', 'Safety Margin'], 
                     color_discrete_sequence=['#e63946', '#a8dadc'], hole=0.6)
        fig.update_layout(showlegend=True, height=300, margin=dict(t=0, b=0, l=0, r=0))
        st.plotly_chart(fig, use_container_width=True)

# --- PAGE 2: MODEL ANALYTICS ---
elif page == "📈 Model Analytics":
    st.title("📈 Model Performance & Interpretability")
    st.markdown("Evaluation of the XGBoost classifier used for risk prediction.")
    
    X = df[feature_cols]
    y = df['anchor_ice_risk']
    y_pred = model.predict(X)
    
    col_a, col_b = st.columns(2)
    
    with col_a:
        st.subheader("Confusion Matrix")
        fig_cm = utils.plot_confusion_matrix(y, y_pred)
        st.pyplot(fig_cm)
        
    with col_b:
        st.subheader("Feature Importance")
        fig_fi = utils.plot_feature_importance(model, feature_cols)
        st.pyplot(fig_fi)
    
    st.markdown("---")
    st.subheader("Detailed Classification Metrics")
    report_df = utils.get_classification_report_df(y, y_pred)
    st.dataframe(report_df.style.background_gradient(cmap='Blues'), use_container_width=True)

# --- PAGE 3: DATA EXPLORER ---
elif page == "🔍 Data Explorer":
    st.title("🔍 Historical Data Analysis")
    st.markdown("Insights from the synthetic physics-based environmental dataset.")
    
    tab1, tab2, tab3 = st.tabs(["Correlation & Scatter", "Feature Distributions", "Seasonal Patterns"])
    
    with tab1:
        st.subheader("Feature Correlations")
        # Reuse correlation heatmap logic
        fig, ax = plt.subplots(figsize=(10, 8))
        sns.heatmap(df.corr(), annot=True, cmap='coolwarm', fmt='.2f', ax=ax)
        st.pyplot(fig)
        
        st.subheader("Water Temp vs Air Temp Relationship")
        fig_scatter = px.scatter(df.sample(2000), x='air_temperature', y='water_temperature', 
                                color='anchor_ice_risk', template='plotly_white',
                                labels={'anchor_ice_risk': 'Ice Event'},
                                color_continuous_scale='IceFire')
        st.plotly_chart(fig_scatter, use_container_width=True)
        
    with tab2:
        st.subheader("Univariate Distributions")
        selected_feat = st.selectbox("Select Feature to Visualize", [c for c in feature_cols if c != 'season'])
        fig_dist = utils.plot_feature_distribution(df, selected_feat)
        st.pyplot(fig_dist)
        st.info("Observe how the overlap between classes changes across different variables.")

    with tab3:
        st.subheader("Risk Probability by Season")
        seasonal_risk = df.groupby('season')['anchor_ice_risk'].mean().reset_index()
        seasonal_risk['Season Name'] = ['Winter', 'Spring', 'Summer', 'Autumn']
        fig_season = px.bar(seasonal_risk, x='Season Name', y='anchor_ice_risk', 
                           color='anchor_ice_risk', color_continuous_scale='Reds')
        st.plotly_chart(fig_season, use_container_width=True)

# --- PAGE 4: SCENARIO SIMULATOR ---
elif page == "🧪 Scenario Simulator":
    st.title("🧪 What-If Risk Simulator")
    st.markdown("Simulate hypothetical environmental changes to understand model sensitivity.")
    
    # Select random cold sample as base
    cold_samples = df[df['air_temperature'] < 0].head(50)
    base_idx = st.selectbox("Select a base scenario to modify", cold_samples.index)
    base_sample = df.loc[base_idx].copy()
    
    st.info("💡 Tip: Try lowering the flow rate while keeping temperatures sub-zero to see the risk jump.")
    
    col_x, col_y = st.columns(2)
    
    with col_x:
        st.subheader("Modify Variables")
        sim_air = st.slider("Simulated Air Temp", -30.0, 10.0, float(base_sample['air_temperature']))
        sim_water = st.slider("Simulated Water Temp", 0.0, 5.0, float(base_sample['water_temperature']))
        sim_flow = st.slider("Simulated Flow Rate", 10.0, 500.0, float(base_sample['river_flow_rate']))
        sim_wind = st.slider("Simulated Wind Speed", 0.0, 30.0, float(base_sample['wind_speed']))
        
    with col_y:
        st.subheader("Comparison Analysis")
        # Update and predict
        sim_sample = base_sample.copy()
        sim_sample['air_temperature'] = sim_air
        sim_sample['water_temperature'] = sim_water
        sim_sample['river_flow_rate'] = sim_flow
        sim_sample['wind_speed'] = sim_wind
        
        orig_prob = model.predict_proba(pd.DataFrame([base_sample[feature_cols]]))[0][1]
        sim_prob = model.predict_proba(pd.DataFrame([sim_sample[feature_cols]]))[0][1]
        
        st.metric("New Risk Probability", f"{sim_prob*100:.1f}%", f"{(sim_prob - orig_prob)*100:+.1f}%")
        
        comp_data = pd.DataFrame({
            'Scenario': ['Base Scenario', 'Simulated Scenario'],
            'Risk Probability': [orig_prob, sim_prob]
        })
        fig_comp = px.bar(comp_data, x='Scenario', y='Risk Probability', color='Scenario',
                         color_discrete_sequence=['#457b9d', '#e63946'], range_y=[0, 1])
        st.plotly_chart(fig_comp, use_container_width=True)
