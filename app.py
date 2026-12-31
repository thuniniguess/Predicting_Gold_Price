import streamlit as st
import pandas as pd
import numpy as np
from tensorflow.keras.models import load_model
from sklearn.preprocessing import MinMaxScaler
import joblib
import datetime
import plotly.graph_objects as go
import os
import warnings
warnings.filterwarnings("ignore", category=UserWarning, module="sklearn")

# Optional Lottie animation
from streamlit_lottie import st_lottie
import requests

def load_lottieurl(url):
    r = requests.get(url)
    if r.status_code != 200:
        return None
    return r.json()

# ------------------------------- #
# Page Config & Custom CSS Styling
# ------------------------------- #
st.set_page_config(page_title="Predicting Gold Price in Cambodia", layout="wide")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@400;600&display=swap');

* {
    transition: all 0.3s ease-in-out;
}

.stApp {
    background: linear-gradient(120deg, #fdf0d5, #f5c9c6);
    font-family: 'Space Grotesk', sans-serif;
    color: #1a1a1a;
}

h1, h2, h3, h4, h5, h6 {
    color: #231942;
    font-weight: 600;
}

.element-container:has(.stMetric) {
    background: rgba(255,255,255,0.7);
    border: 1px solid #f4a261;
    border-radius: 20px;
    padding: 1rem;
    box-shadow: 0 0 20px rgba(233, 196, 106, 0.4);
}

.stDataFrame {
    background-color: #fff;
    border-radius: 12px;
    padding: 0.75rem;
    box-shadow: 0 0 8px rgba(255, 183, 197, 0.3);
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
}

button[kind="primary"] {
    background: linear-gradient(45deg, #f77f00, #fcbf49);
    color: white;
    border: none;
    border-radius: 10px;
    font-weight: 600;
    box-shadow: 0 4px 14px rgba(244, 162, 97, 0.4);
    padding: 0.6rem 1.2rem;
}

button[kind="primary"]:hover {
    background: linear-gradient(45deg, #fcbf49, #f77f00);
    transform: scale(1.05);
}

.metric-container {
    animation: fadeInUp 0.8s ease-in-out;
}

@keyframes fadeInUp {
    from { transform: translateY(20px); opacity: 0; }
    to { transform: translateY(0); opacity: 1; }
}

.stAlert {
    border-radius: 12px;
    border: 1px solid #ffafcc;
    background: #fff0f6;
}

.js-plotly-plot .plot-container .svg-container {
    border-radius: 12px;
    box-shadow: 0 0 15px rgba(244, 162, 97, 0.2);
    background-color: #fef9f7 !important;
}

.stSlider > div {
    color: #8338ec;
}

.logo-container {
    position: fixed;
    bottom: 20px;
    right: 20px;
    filter: drop-shadow(0 0 5px #ffafcc);
}

a {
    color: #ef476f;
    font-weight: 600;
    text-decoration: none;
}
a:hover {
    text-decoration: underline;
}
</style>
""", unsafe_allow_html=True)


# Optional animated gold banner
lottie_gold = load_lottieurl("https://assets2.lottiefiles.com/packages/lf20_jcikwtux.json")
st_lottie(lottie_gold, height=200, key="gold_animation")

# ------------------------------- #
# Load Model, Scaler, Data
# ------------------------------- #
model_path = 'gold_lstm_model.keras'
scaler_path = 'scaler_lstm.pkl'
csv_path = "goldprice_khr_clean.csv"

if not os.path.exists(model_path): st.error(f"Model file '{model_path}' not found."); st.stop()
if not os.path.exists(scaler_path): st.error(f"Scaler file '{scaler_path}' not found."); st.stop()
if not os.path.exists(csv_path): st.error(f"CSV file '{csv_path}' not found."); st.stop()

model = load_model(model_path)
scaler = joblib.load(scaler_path)
df = pd.read_csv(csv_path)
df.columns = df.columns.str.strip()

if not all(col in df.columns for col in ['Year', 'Month', 'Day', 'Gold Price per Gram']):
    st.error("CSV must have 'Year', 'Month', 'Day', and 'Gold Price per Gram' columns.")
    st.stop()

df['Date'] = pd.to_datetime(df[['Year', 'Month', 'Day']])
df.dropna(subset=['Date', 'Gold Price per Gram'], inplace=True)
df = df.sort_values('Date')
df.set_index('Date', inplace=True)

# ------------------------------- #
# App Title
# ------------------------------- #
st.title("📊 Predicting Gold Price in Cambodia 🇰🇭")

# ------------------------------- #
# Forecasting Section
# ------------------------------- #
st.subheader("📈 Gold Price Forecast")
st.write(f"Last available historical date: **{df.index[-1].date()}**")

n_input = 60
n_features = 1
n_days = st.slider("Select number of days to forecast", 1, 30, 7)

def predict_future_prices(last_sequence, n_days, n_input, n_features):
    predictions = []
    sequence = last_sequence.copy()
    for _ in range(n_days):
        X_input = sequence.reshape((1, n_input, n_features))
        pred = model.predict(X_input, verbose=0)
        predictions.append(pred[0, 0])
        sequence = np.roll(sequence, -1)
        sequence[-1] = pred
    predictions_array = np.array(predictions).reshape(-1, 1)
    return scaler.inverse_transform(predictions_array)

scaled_data = scaler.transform(df['Gold Price per Gram'].values.reshape(-1, 1))
last_sequence = scaled_data[-n_input:]
predictions = predict_future_prices(last_sequence, n_days, n_input, n_features)

last_date = df.index[-1]
future_dates = [last_date + datetime.timedelta(days=i) for i in range(1, n_days + 1)]
result_df = pd.DataFrame({'Date': future_dates, 'Predicted Price (KHR)': predictions.flatten()})
result_df.set_index('Date', inplace=True)

st.dataframe(result_df.style.format({'Predicted Price (KHR)': '{:,.2f}'}))

# ------------------------------- #
# Price Trend Visualization
# ------------------------------- #
st.subheader("📊 Price Trend Visualization")

fig = go.Figure()

fig.add_trace(go.Scatter(
    x=df.index, y=df['Gold Price per Gram'],
    mode='lines+markers',
    name='Historical Prices',
    line=dict(color='#EF9595', width=2)
))

fig.add_trace(go.Scatter(
    x=result_df.index, y=result_df['Predicted Price (KHR)'],
    mode='lines+markers',
    name='Forecasted Prices',
    line=dict(color="#EA3788", dash='dash')
))

fig.update_layout(
    title="Gold Price (KHR) Trend",
    xaxis_title="Date",
    yaxis_title="Price per Gram (KHR)",
    template="plotly_white",
    height=500,
    plot_bgcolor='#fff8f7',
    paper_bgcolor='#fff8f7',
    legend=dict(x=0, y=1),
    xaxis=dict(
        rangeselector=dict(
            buttons=list([
                dict(count=7, label="1W", step="day", stepmode="backward"),
                dict(count=1, label="1M", step="month", stepmode="backward"),
                dict(count=3, label="3M", step="month", stepmode="backward"),
                dict(count=6, label="6M", step="month", stepmode="backward"),
                dict(count=1, label="1Y", step="year", stepmode="backward"),
                dict(step="all")
            ])
        ),
        rangeslider=dict(visible=True),
        type="date"
    )
)

st.plotly_chart(fig, use_container_width=True)

# ------------------------------- #
# Gold Unit Converter
# ------------------------------- #
st.subheader("⚖️ Gold Unit Converter (to Grams)")

unit_options = {
    "Gram": 1,
    "Chi (ចី)": 3.75,
    "Damlung (ដំលូង)": 37.5,
    "Ounce (អោន)": 28.3495,
    "Kilogram (គីឡូក្រាម)": 1000
}

col1, col2 = st.columns(2)

with col1:
    unit_from = st.selectbox("Convert from", list(unit_options.keys()))
    quantity = st.number_input("Enter amount", min_value=0.0, step=0.1)

converted_grams = quantity * unit_options[unit_from]

with col2:
    st.metric("Converted Weight (grams)", f"{converted_grams:.2f} g")

latest_price = df['Gold Price per Gram'].iloc[-1]
total_price_today = latest_price * converted_grams
st.success(f"At {latest_price:,.2f} KHR/gram, this equals **{total_price_today:,.0f} KHR**")

predicted_price = result_df['Predicted Price (KHR)'].iloc[-1]
total_price_future = predicted_price * converted_grams

price_diff = total_price_future - total_price_today
diff_status = "increase 📈" if price_diff > 0 else "decrease 📉" if price_diff < 0 else "no change ➡️"

st.info(f"On **{result_df.index[-1].date()}**, at {predicted_price:,.2f} KHR/gram, your gold would be worth **{total_price_future:,.0f} KHR**.")

st.metric(
    label=f"Difference from today ({diff_status})",
    value=f"{price_diff:,.0f} KHR",
    delta=f"{(price_diff / total_price_today) * 100:.2f} %"
)

# ------------------------------- #
# Footer
# ------------------------------- #
st.markdown("---")
