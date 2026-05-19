import streamlit as st
import pandas as pd
import numpy as np
import joblib
from datetime import timedelta
import matplotlib.pyplot as plt

# -----------------------------------
# PAGE CONFIG
# -----------------------------------
st.set_page_config(
    page_title="PetroVision AI",
    layout="wide",
    page_icon="https://cdn-icons-png.flaticon.com/512/2933/2933880.png"
)

# -----------------------------------
# PREMIUM DARK UI
# -----------------------------------
st.markdown("""
<style>
    .stApp {
        background-color: #0e1117;
        color: #fafafa;
    }
    
    .stMetric {
        background-color: #262730;
        padding: 15px;
        border-radius: 10px;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
        color: #fafafa;
    }

    footer {visibility: hidden;}
</style>
""", unsafe_allow_html=True)

# -----------------------------------
# DATA LOADING
# -----------------------------------
@st.cache_data
def load_data():
    df = pd.read_csv("Crude oil.csv")
    df['Date'] = pd.to_datetime(df['Date'])
    df = df.sort_values("Date")
    df.rename(columns={"Close/Last": "Price"}, inplace=True)
    df = df.set_index('Date').asfreq('B')
    df['Price'] = df['Price'].interpolate(method='linear')
    return df

# -----------------------------------
# FEATURE ENGINEERING
# -----------------------------------
def create_features(df):
    df = df.copy()

    df['lag_1'] = df['Price'].shift(1)
    df['lag_2'] = df['Price'].shift(2)
    df['lag_3'] = df['Price'].shift(3)
    df['lag_7'] = df['Price'].shift(7)
    df['lag_14'] = df['Price'].shift(14)
    df['lag_30'] = df['Price'].shift(30)

    df['rolling_mean_7'] = df['Price'].rolling(7).mean()
    df['rolling_mean_14'] = df['Price'].rolling(14).mean()
    df['rolling_mean_30'] = df['Price'].rolling(30).mean()
    df['rolling_std_7'] = df['Price'].rolling(7).std()

    return df

# -----------------------------------
# LOAD MODEL
# -----------------------------------
@st.cache_resource
def load_model():
    try:
        return joblib.load("final_random_forest_model.pkl")
    except Exception as e:
        st.error(f"Model loading failed: {e}")
        return None

# -----------------------------------
# MAIN APP
# -----------------------------------
def main():

    st.sidebar.image(
        "https://cdn-icons-png.flaticon.com/512/2933/2933880.png",
        width=120
    )
    st.sidebar.title("PetroVision AI")
    page = st.sidebar.radio(
        "Navigation",
        ["Market Dashboard", "Price Prediction", "About Project"]
    )

    st.title(" PetroVision AI ")
    st.markdown("### AI-Powered Crude Oil Forecasting using Random Forest")
    st.divider()

    data = load_data()
    model = load_model()

    if model is None:
        st.stop()

    # =========================
    # MARKET DASHBOARD
    # =========================
    if page == "Market Dashboard":

        st.subheader("📈 Historical Market Overview")

        latest_price = data['Price'].iloc[-1]
        prev_price = data['Price'].iloc[-2]
        delta = latest_price - prev_price

        col1, col2, col3 = st.columns(3)
        col1.metric("Current Price", f"${latest_price:.2f}", f"{delta:.2f} USD")
        col2.metric("30-Day Mean", f"${data['Price'].tail(30).mean():.2f}")
        col3.metric("30-Day Volatility", f"{data['Price'].tail(30).std():.2f}")

        st.markdown("### Price Evolution")
        st.line_chart(data['Price'], use_container_width=True)

    # =========================
    # PRICE PREDICTION
    # =========================
    elif page == "Price Prediction":

        st.subheader("🚀 AI Forecast Engine")
        forecast_days = st.slider(
            "Select Forecast Horizon (Days)",
            min_value=7,
            max_value=30,
            value=7
        )

        if st.button("Run Forecast"):

            with st.spinner("Generating predictions using Random Forest..."):

                feature_columns = [
                    'lag_1','lag_2','lag_3',
                    'lag_7','lag_14','lag_30',
                    'rolling_mean_7',
                    'rolling_mean_14',
                    'rolling_mean_30',
                    'rolling_std_7'
                ]

                # Training residuals for CI
                feature_df = create_features(data)
                train_data = feature_df.dropna()

                X_train = train_data[feature_columns]
                y_train = train_data['Price']

                train_preds = model.predict(X_train)
                residuals = y_train - train_preds
                std_error = np.std(residuals)

                # Recursive Forecasting
                temp_data = data.copy()
                predictions = []

                for i in range(forecast_days):

                    temp_features = create_features(temp_data)
                    temp_features = temp_features.dropna()

                    last_row = temp_features.iloc[-1:][feature_columns]

                    pred = model.predict(last_row)[0]
                    predictions.append(pred)

                    # Append prediction as next day
                    next_date = temp_data.index[-1] + timedelta(days=1)
                    temp_data.loc[next_date] = pred

                # Confidence Interval
                z = 1.96
                lower_ci = []
                upper_ci = []

                for i, p in enumerate(predictions):
                    adj_std = std_error * np.sqrt(i+1)
                    lower_ci.append(p - z*adj_std)
                    upper_ci.append(p + z*adj_std)

                forecast_dates = pd.date_range(
                    start=data.index[-1] + timedelta(days=1),
                    periods=forecast_days
                )

                forecast_df = pd.DataFrame({
                    "Forecast": predictions,
                    "Lower CI": lower_ci,
                    "Upper CI": upper_ci
                }, index=forecast_dates)

                # Visualization
                plt.style.use("dark_background")
                fig, ax = plt.subplots(figsize=(12,6))

                ax.plot(data['Price'].tail(60), linewidth=2)
                ax.plot(forecast_df['Forecast'], linestyle='--')
                ax.fill_between(
                    forecast_df.index,
                    forecast_df["Lower CI"],
                    forecast_df["Upper CI"],
                    alpha=0.3
                )

                ax.set_title(f"Oil Price Forecast ({forecast_days} Days)")
                ax.set_ylabel("Price (USD)")
                ax.grid(alpha=0.3)

                st.pyplot(fig)

                st.success("Forecast Generated Successfully ✅")
                st.table(forecast_df.style.format("${:.2f}"))

    # =========================
    # ABOUT PROJECT
    # =========================
    elif page == "About Project":

        st.info("""
        ### Project Methodology
        
        - **Model Used**: Random Forest Regressor  
        - **Feature Engineering**:
            - Lag Features (1,2,3,7,14,30)
            - Rolling Means & Volatility
        - **Validation Metrics**:
            - MAE
            - RMSE
            - MAPE
            - R² Score
        - **Confidence Intervals**:
            - Residual-based expanding 95% interval
        """)

# -----------------------------------
if __name__ == "__main__":
    main()