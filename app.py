import streamlit as st
import pandas as pd
import plotly.express as px
import joblib
st.markdown("""
<style>
html, body, [class*="css"] {
    font-size: 16px;
}
</style>
""", unsafe_allow_html=True)


# =========================
# PAGE CONFIG
# =========================
st.set_page_config(
    page_title="India AQI Predictor",
    page_icon="🌫️",
    layout="wide"
)

# =========================
# LOAD DATA & MODELS
# =========================
xgb_model = joblib.load("xgb_model.pkl")
lgb_model = joblib.load("lgb_model.pkl")

data = pd.read_csv("aqi_data_processed.csv")
forecast_df = pd.read_csv("forecast_28days.csv")

# =========================
# HELPER FUNCTION
# =========================
def aqi_category(aqi):
    if aqi <= 50:
        return "Good 🟢"
    elif aqi <= 100:
        return "Satisfactory 🟡"
    elif aqi <= 200:
        return "Moderate 🟠"
    elif aqi <= 300:
        return "Poor 🔴"
    elif aqi <= 400:
        return "Very Poor 🟣"
    else:
        return "Severe ⚫"

# =========================
# SIDEBAR
# =========================
st.sidebar.title("⚙️ Settings")

city = st.sidebar.selectbox(
    "Select City",
    sorted(data["city"].unique())
)

days = st.sidebar.slider(
    "Forecast Days",
    min_value=7,
    max_value=28,
    value=28
)

# =========================
# HEADER
# =========================
st.title("🌫️ India Air Quality Prediction System")
st.markdown(
    """
    **AI-powered AQI forecasting web app**  
    Predicts air pollution levels in advance to help people stay safe.
    """
)

# =========================
# KPI METRICS
# =========================
col1, col2, col3 = st.columns(3)

latest_aqi = int(data[data["city"] == city].iloc[-1]["aqi"])
avg_aqi = int(data[data["city"] == city]["aqi"].mean())
max_aqi = int(data[data["city"] == city]["aqi"].max())

col1.metric("📍 Current AQI", latest_aqi, aqi_category(latest_aqi))
col2.metric("📊 Average AQI", avg_aqi)
col3.metric("🚨 Worst AQI", max_aqi)

# =========================
# HISTORICAL AQI TREND
# =========================
st.subheader(f"📈 Historical AQI Trend – {city}")

city_hist = data[data["city"] == city].tail(365)

fig_hist = px.line(
    city_hist,
    x="date",
    y="aqi",
    labels={"aqi": "AQI", "date": "Date"},
    title="Last 1 Year AQI Trend"
)

st.plotly_chart(fig_hist, use_container_width=True)

# =========================
# AQI FORECAST
# =========================
st.subheader("🔮 AQI Forecast")

forecast_show = forecast_df.head(days).copy()
forecast_show["Health Impact"] = forecast_show["predicted_aqi"].apply(aqi_category)

fig_forecast = px.line(
    forecast_show,
    x="date",
    y="predicted_aqi",
    markers=True,
    labels={"predicted_aqi": "Predicted AQI", "date": "Date"},
    title="Next AQI Forecast"
)

fig_forecast.add_hline(y=100, line_dash="dash", annotation_text="Moderate")
fig_forecast.add_hline(y=200, line_dash="dash", annotation_text="Poor")
fig_forecast.add_hline(y=300, line_dash="dash", annotation_text="Very Poor")

st.plotly_chart(fig_forecast, use_container_width=True)

st.dataframe(forecast_show, use_container_width=True)

# =========================
# HEALTH ADVISORY
# =========================
st.subheader("🏥 Health Advisory")

worst_future = forecast_show["predicted_aqi"].max()

if worst_future <= 100:
    st.success("Air quality is safe for outdoor activities.")
elif worst_future <= 200:
    st.warning("Sensitive groups should reduce prolonged outdoor exposure.")
elif worst_future <= 300:
    st.error("Avoid outdoor activities. Wearing masks is advised.")
else:
    st.error("Severe pollution expected. Stay indoors and use air purifiers.")

# =========================
# FOOTER
# =========================
st.markdown("---")
st.caption("Built for Hackathon | AI for Social Impact 🇮🇳")
