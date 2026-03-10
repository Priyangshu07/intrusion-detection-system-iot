import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from pathlib import Path
import sys
import time

# ===============================
# PATH SETUP
# ===============================

BASE_DIR = Path(__file__).resolve().parents[1]
sys.path.append(str(BASE_DIR / "src"))

from hybrid_detector import HybridDetector

# ===============================
# PAGE CONFIG
# ===============================

st.set_page_config(
    page_title="Hybrid Intrusion Detection System",
    layout="wide"
)

st.title("🔐 Hybrid Intrusion Detection System (Multi-Dataset ML + DL)")
st.markdown("Real-Time Detection • Explainability • Model Comparison • SOC Dashboard")

# ===============================
# LOAD DETECTOR
# ===============================

@st.cache_resource
def load_detector():
    return HybridDetector()

detector = load_detector()

# ===============================
# SIDEBAR NAVIGATION
# ===============================

st.sidebar.title("Navigation")

page = st.sidebar.radio(
    "Go to",
    [
        "🏠 Overview",
        "🛡️ Real-Time SOC Monitor",
        "🧪 Manual Prediction",
        "📊 Feature Importance",
        "📈 Model Comparison"
    ]
)

# ===============================
# OVERVIEW PAGE
# ===============================

if page == "🏠 Overview":

    st.subheader("System Architecture Overview")

    col1, col2, col3 = st.columns(3)

    col1.metric("Datasets", "TON-IoT + Bot-IoT")
    col2.metric("Models", "Random Forest + Deep NN + Hybrid")
    col3.metric("Deployment", "Real-Time Packet Monitoring")

    st.markdown("---")

    st.write("""
    This intrusion detection system integrates:

    • Multi-dataset IoT anomaly training  
    • Random Forest classifier (ML)  
    • Deep Neural Network (DL)  
    • Hybrid probability fusion  
    • Threshold calibration  
    • Real-time packet sniffing  
    • SOC-style monitoring dashboard  
    • Manual inference testing  
    • Model explainability  

    Designed for publication-oriented research and lightweight deployment.
    """)

# ===============================
# REAL-TIME SOC MONITOR
# ===============================

elif page == "🛡️ Real-Time SOC Monitor":

    st.subheader("Security Operations Center")

    log_path = BASE_DIR / "logs" / "realtime_detection_log.csv"

    if not log_path.exists():
        st.warning("No real-time log found. Run realtime_detector.py first.")
        st.stop()

    df = pd.read_csv(log_path)

    if df.empty:
        st.info("Waiting for network traffic...")
        st.stop()

    df["timestamp"] = pd.to_datetime(df["timestamp"])

    total_flows = len(df)
    attack_count = len(df[df["prediction"] == "ATTACK"])
    normal_count = len(df[df["prediction"] == "NORMAL"])
    attack_rate = (attack_count / total_flows) * 100
    latest_prob = df.iloc[-1]["attack_probability"]
    latest_pred = df.iloc[-1]["prediction"]

    # ALERT BANNER
    if latest_pred == "ATTACK":
        st.error("🚨 ACTIVE ATTACK DETECTED")
    else:
        st.success("✅ System Operating Normally")

    st.markdown("---")

    # KPI METRICS
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total Flows", total_flows)
    col2.metric("Attacks", attack_count)
    col3.metric("Normal", normal_count)
    col4.metric("Attack Rate (%)", f"{attack_rate:.2f}")

    st.markdown("---")

    # GAUGE
    fig_gauge = go.Figure(go.Indicator(
        mode="gauge+number",
        value=latest_prob,
        title={'text': "Latest Attack Probability"},
        gauge={
            'axis': {'range': [0, 1]},
            'bar': {'color': "red" if latest_prob > 0.7 else "green"},
            'steps': [
                {'range': [0, 0.5], 'color': "#2ECC71"},
                {'range': [0.5, 0.7], 'color': "#F1C40F"},
                {'range': [0.7, 1], 'color': "#E74C3C"}
            ]
        }
    ))

    st.plotly_chart(fig_gauge, use_container_width=True)

    st.markdown("---")

    # PROBABILITY TREND
    recent_df = df.tail(100)

    fig_line = px.line(
        recent_df,
        x="timestamp",
        y="attack_probability",
        title="Attack Probability Trend (Last 100 Flows)"
    )

    fig_line.add_hline(y=0.7, line_dash="dash", line_color="red")
    st.plotly_chart(fig_line, use_container_width=True)

    st.markdown("---")

    # TRAFFIC VOLUME
    df["minute"] = df["timestamp"].dt.floor("T")
    traffic = df.groupby("minute").size().reset_index(name="flows")

    fig_volume = px.line(
        traffic,
        x="minute",
        y="flows",
        title="Traffic Volume (Flows per Minute)"
    )

    st.plotly_chart(fig_volume, use_container_width=True)

    st.markdown("---")

    # DISTRIBUTION
    fig_pie = px.pie(
        df,
        names="prediction",
        title="Traffic Classification Distribution"
    )

    st.plotly_chart(fig_pie, use_container_width=True)

    st.markdown("---")

    st.subheader("Latest 20 Events")
    st.dataframe(df.tail(20), use_container_width=True)

# ===============================
# MANUAL PREDICTION
# ===============================

elif page == "🧪 Manual Prediction":

    st.subheader("Manual Flow Prediction")

    duration = st.number_input("Duration (seconds)", 0.0, 1000.0, 5.0)
    bytes_ = st.number_input("Bytes", 0, 1000000, 5000)
    pkts = st.number_input("Packets", 0, 10000, 20)

    if st.button("Predict"):

        start_time = time.time()
        result = detector.predict(duration, bytes_, pkts)
        latency = (time.time() - start_time) * 1000

        if result["prediction"] == "ATTACK":
            st.error(f"⚠️ ATTACK DETECTED (Prob: {result['attack_probability']:.4f})")
        else:
            st.success(f"✅ NORMAL (Prob: {result['attack_probability']:.4f})")

        st.write("Model Probabilities:")
        st.json(result)

        st.info(f"Inference Latency: {latency:.2f} ms")

# ===============================
# FEATURE IMPORTANCE
# ===============================

elif page == "📊 Feature Importance":

    st.subheader("Random Forest Feature Importance")

    rf_model = detector.rf_model
    features = detector.feature_list

    importances = rf_model.feature_importances_

    importance_df = pd.DataFrame({
        "Feature": features,
        "Importance": importances
    }).sort_values(by="Importance", ascending=False)

    fig = px.bar(
        importance_df,
        x="Importance",
        y="Feature",
        orientation="h",
        title="Feature Contribution to Detection"
    )

    st.plotly_chart(fig, use_container_width=True)

    st.dataframe(importance_df)

# ===============================
# MODEL COMPARISON
# ===============================

elif page == "📈 Model Comparison":

    st.subheader("Model Performance Comparison")

    results_path = BASE_DIR / "results" / "model_comparison_results.csv"

    if not results_path.exists():
        st.warning("Run results comparison notebook first.")
        st.stop()

    comparison_df = pd.read_csv(results_path)

    st.dataframe(comparison_df, use_container_width=True)

    fig_acc = px.bar(
        comparison_df,
        x="Model",
        y="Accuracy",
        color="Dataset",
        barmode="group",
        title="Accuracy Comparison"
    )

    st.plotly_chart(fig_acc, use_container_width=True)

    fig_auc = px.bar(
        comparison_df,
        x="Model",
        y="ROC-AUC",
        color="Dataset",
        barmode="group",
        title="ROC-AUC Comparison"
    )

    st.plotly_chart(fig_auc, use_container_width=True)