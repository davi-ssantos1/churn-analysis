"""Streamlit frontend for the churn prediction API."""

import json
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

import streamlit as st

from churn_analysis.schemas import ChurnAnalysisRequest

st.set_page_config(page_title="Churn Dashboard", layout="wide")
st.title(body="Customer Churn Predictor", text_alignment="center")

with st.form(key="Churn Prediction Form"):
    st.subheader(body="Customer Features", text_alignment="center")
    col1, col2, col3 = st.columns(spec=3)

    with col1:
        st.write("Demographic Features")
        st.selectbox(label="Gender", options=["Male", "Female"], key="gender")
        st.checkbox(label="Senior Citizen", key="senior_citizen")
        st.checkbox(label="Partner", key="partner")
        st.checkbox(label="Dependents", key="dependents")

    with col2:
        st.write("Services Features")
        st.selectbox(
            label="Multiple Lines",
            options=["No phone service", "No", "Yes"],
            key="multiple_lines",
        )
        st.selectbox(
            label="Internet Services",
            options=["DSL", "Fiber optic", "No"],
            key="internet_services",
        )
        st.checkbox(label="Phone Service", key="phone_service")
        st.checkbox(label="Online Security", key="online_security")
        st.checkbox(label="Online Backup", key="online_backup")
        st.checkbox(label="Device Protection", key="device_protection")
        st.checkbox(label="Tech Support", key="tech_support")
        st.checkbox(label="Streaming TV", key="streaming_tv")
        st.checkbox(label="Streaming Movies", key="streaming_movies")

    with col3:
        st.write("Transactions Features")
        st.selectbox(
            label="Contract",
            options=["Month-to-month", "One year", "Two year"],
            key="contract",
        )
        st.selectbox(
            label="Payment Method",
            options=[
                "Electronic check",
                "Mailed check",
                "Bank transfer (automatic)",
                "Credit card (automatic)",
            ],
            key="payment_method",
        )
        st.checkbox(label="Paperless Billing", key="paper_less_billing")
        st.slider(label="Tenure", min_value=0, max_value=100, key="tenure")
        st.slider(
            label="Monthly Charges",
            min_value=0,
            max_value=200,
            step=1,
            key="monthly_charges",
        )
        st.slider(
            label="Total Charges", min_value=0, max_value=15000, key="total_charges"
        )
    submit_button = st.form_submit_button(label="Submit Features")

if submit_button:
    data_submitted = {
        key: st.session_state[key] for key in ChurnAnalysisRequest.model_fields
    }
    request = Request(
        url="http://localhost:8000/v1/customers/predict_churn",
        data=json.dumps(data_submitted).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    try:
        with (
            st.spinner("Calculating prediction..."),
            urlopen(request, timeout=30) as response,
        ):
            prediction = json.load(response)
    except HTTPError as error:
        detail = error.read().decode("utf-8", errors="replace")
        st.error(f"Prediction API returned HTTP {error.code}: {detail}")
    except (URLError, TimeoutError) as error:
        st.error(f"Could not connect to the prediction API: {error}")
    else:
        st.subheader("Prediction Results")
        result_col1, result_col2 = st.columns(2)
        with result_col1:
            st.metric(
                label="Predicted churn",
                value="Yes" if prediction["churn"] else "No",
            )
        with result_col2:
            st.metric(
                label="Churn probability",
                value=f"{prediction['probability']:.1%}",
            )
