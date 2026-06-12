import streamlit as st
import pandas as pd
import numpy as np
import joblib
from tensorflow.keras.models import load_model

st.set_page_config(page_title="Google Stock Price Forecast",page_icon="📈",layout="wide")

@st.cache_resource
def load_artifacts():
    model=load_model("google_stock_lstm.keras",compile=False)
    scaler=joblib.load("google_stock_scaler.pkl")
    return model,scaler

model,scaler=load_artifacts()

st.title("📈 Google Stock Price Forecasting Using LSTM")

tab1,tab2=st.tabs(["Forecast","Model Information"])

with tab1:

    st.subheader("Upload Stock Dataset")

    uploaded_file=st.file_uploader("Upload CSV containing Close column",type=["csv"])

    if uploaded_file is not None:

        df=pd.read_csv(uploaded_file)

        st.write("Dataset Preview")
        st.dataframe(df.head())

        if "Close" not in df.columns:
            st.error("Dataset must contain a Close column")

        else:

            close_prices=df["Close"].values.reshape(-1,1)

            if len(close_prices)<60:
                st.error("Dataset must contain at least 60 rows")

            else:

                scaled_prices=scaler.transform(close_prices)

                if st.button("Predict Next 7 Days"):

                    last_60_days=scaled_prices[-60:].flatten().tolist()

                    future_prices=[]

                    for _ in range(7):
                        x=np.array(last_60_days[-60:]).reshape(1,60,1)
                        pred=model.predict(x,verbose=0)[0][0]
                        future_prices.append(pred)
                        last_60_days.append(pred)

                    future_prices=scaler.inverse_transform(np.array(future_prices).reshape(-1,1))

                    forecast_df=pd.DataFrame({
                        "Day":[f"Day {i}" for i in range(1,8)],
                        "Predicted Price":future_prices.flatten()
                    })

                    st.subheader("Next 7 Days Forecast")

                    st.dataframe(forecast_df,use_container_width=True)

                    st.line_chart(forecast_df.set_index("Day"))

                    st.metric(
                        label="Day 7 Predicted Price",
                        value=f"${future_prices[-1][0]:.2f}"
                    )

with tab2:

    st.subheader("Model Architecture")

    st.markdown("""
    - LSTM (50 Units)
    - Dropout (0.2)
    - LSTM (50 Units)
    - Dropout (0.2)
    - Dense (25 Units)
    - Dense (1 Unit)
    """)

    st.subheader("Input")

    st.write("Previous 60 Days Closing Prices")

    st.subheader("Output")

    st.write("Forecast Next 7 Days Stock Prices")

    st.subheader("Algorithm")

    st.write("Long Short-Term Memory (LSTM)")

    st.subheader("Problem Type")

    st.write("Time Series Forecasting")