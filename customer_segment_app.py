import joblib
import numpy as np
import streamlit as st

st.set_page_config(page_title="Customer Cluster Predictor")
st.title("Predict Customer Cluster")

model = joblib.load("customer_segment_model.pkl")
scaler = joblib.load("scaler.pkl")  


recency = st.number_input("Recency (days)", min_value=0, value=20)
frequency = st.number_input("Frequency (orders)", min_value=0, value=10)
monetary = st.number_input("Monetary (total spend)", min_value=0.0, value=15000.0)
aov = st.number_input("Avg Order Value", min_value=0.0, value=1500.0)


if st.button("Predict Cluster"):
    X_new = np.array([[recency, frequency, monetary, aov]])
    X_new_scaled = scaler.transform(X_new)
    cluster = int(model.predict(X_new_scaled)[0])

    if cluster == 0:
        st.success(f"Predicted Cluster: Exclusive buyer")
    elif cluster == 1:
        st.success(f"Predicted Cluster: Premium buyer")
    elif cluster == 2:
        st.success(f"Predicted Cluster: Normal buyer")
    elif cluster == 3:
        st.success(f"Predicted Cluster: regular buyer")
    else:
        st.error('Somethig went wrong!')