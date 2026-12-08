
import streamlit as st
import joblib
import pandas as pd
import datetime


# --------------------------------------------------
# 1. PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Industrial Predictive Maintenance",
    page_icon="⚙️",
    layout="wide"
)


# --------------------------------------------------
# 2. LOAD SAVED MODEL AND PREPROCESSING OBJECTS
# --------------------------------------------------

@st.cache_resource
def load_models():
    model = joblib.load("best_machine_failure_model.pkl")
    preprocessor = joblib.load("preprocessor.pkl")
    scaler = joblib.load("scaler.pkl")

    return model, preprocessor, scaler


model, preprocessor, scaler = load_models()


# --------------------------------------------------
# 3. SESSION STATE
# --------------------------------------------------

if "prediction_history" not in st.session_state:
    st.session_state.prediction_history = []


# --------------------------------------------------
# 4. CUSTOM CSS
# --------------------------------------------------

st.markdown("""
<style>

.stApp {
    background-color: #101820;
    color: #FFFFFF;
}

[data-testid="stSidebar"] {
    background-color: #182630;
}

h1, h2, h3 {
    color: #FFFFFF;
}

.metric-card {
    background-color: #1C2B36;
    padding: 20px;
    border-radius: 12px;
    border: 1px solid #304653;
    text-align: center;
}

.metric-value {
    font-size: 28px;
    font-weight: bold;
    color: #00D4AA;
}

.metric-label {
    color: #B8C7D1;
    font-size: 14px;
}

</style>
""", unsafe_allow_html=True)


# --------------------------------------------------
# 5. SIDEBAR
# --------------------------------------------------

st.sidebar.title("⚙️ Predictive Maintenance")

st.sidebar.markdown("---")

st.sidebar.subheader("Project Overview")

st.sidebar.write(
    "An ML-based system that predicts potential "
    "industrial machine failures using machine parameters."
)

st.sidebar.markdown("---")

st.sidebar.subheader("Dataset Information")

st.sidebar.write("Dataset: AI4I 2020 Predictive Maintenance")
st.sidebar.write("Total Records: 10,000")
st.sidebar.write("Input Features: 6")
st.sidebar.write("Target: Machine Failure")

st.sidebar.markdown("---")

st.sidebar.subheader("Algorithms Used")

st.sidebar.write("1. Support Vector Machine")
st.sidebar.write("2. AdaBoost")
st.sidebar.write("3. Gradient Boosting")
st.sidebar.write("4. Bayesian Optimization")


# --------------------------------------------------
# 6. MAIN DASHBOARD TITLE
# --------------------------------------------------

st.title("⚙️ Machine Monitoring Dashboard")

st.markdown(
    "### Predictive Equipment Maintenance & Failure Classification"
)

st.markdown("---")


# --------------------------------------------------
# 7. MODEL PERFORMANCE METRICS
# --------------------------------------------------

st.subheader("📊 Optimized Model Performance")

col1, col2, col3, col4 = st.columns(4)

with col1:
    st.markdown("""
    <div class="metric-card">
        <div class="metric-value">98.6%</div>
        <div class="metric-label">Accuracy</div>
    </div>
    """, unsafe_allow_html=True)

with col2:
    st.markdown("""
    <div class="metric-card">
        <div class="metric-value">84.7%</div>
        <div class="metric-label">Precision</div>
    </div>
    """, unsafe_allow_html=True)

with col3:
    st.markdown("""
    <div class="metric-card">
        <div class="metric-value">73.5%</div>
        <div class="metric-label">Recall</div>
    </div>
    """, unsafe_allow_html=True)

with col4:
    st.markdown("""
    <div class="metric-card">
        <div class="metric-value">78.7%</div>
        <div class="metric-label">F1 Score</div>
    </div>
    """, unsafe_allow_html=True)

st.caption(
    "Performance measured on the 2,000-record test dataset."
)

st.markdown("---")


# --------------------------------------------------
# 8. HISTORICAL DATA ANALYSIS
# --------------------------------------------------

st.subheader("📈 Historical Machine Analysis")

try:
    data = pd.read_csv("ai4i2020.csv")

    col1, col2 = st.columns(2)

    with col1:
        st.write("Machine Failure Distribution")

        failure_counts = data["Machine failure"].value_counts()

        st.bar_chart(failure_counts)

    with col2:
        st.write("Failure Rate by Machine Type")

        failure_by_type = (
            data.groupby("Type")["Machine failure"]
            .mean() * 100
        )

        st.bar_chart(failure_by_type)

    st.write("Failure Mode Distribution")

    failure_modes = data[
        ["TWF", "HDF", "PWF", "OSF", "RNF"]
    ].sum()

    st.bar_chart(failure_modes)

except FileNotFoundError:
    st.warning(
        "Dataset file ai4i2020.csv was not found. "
        "Historical analysis is unavailable."
    )


st.markdown("---")


# --------------------------------------------------
# 9. FEATURE IMPORTANCE
# --------------------------------------------------

st.subheader("🎯 Important Factors Affecting Machine Failure")

feature_names = [
    "Torque",
    "Rotational Speed",
    "Tool Wear",
    "Air Temperature",
    "Process Temperature"
]

importance_values = [
    33.6801,
    22.3376,
    17.2336,
    11.5405,
    11.1499
]

feature_importance = pd.DataFrame({
    "Feature": feature_names,
    "Importance (%)": importance_values
})

st.bar_chart(
    feature_importance.set_index("Feature")
)

st.caption(
    "Feature importance represents the relative contribution "
    "of input features in the optimized Gradient Boosting model. "
    "It does not establish causation."
)


st.markdown("---")


# --------------------------------------------------
# 10. MACHINE PREDICTION SECTION
# --------------------------------------------------

st.subheader("🔍 Machine Failure Prediction")

st.write(
    "Enter the machine parameters below to estimate "
    "the probability of machine failure."
)

with st.form("machine_prediction_form"):

    col1, col2 = st.columns(2)

    with col1:

        machine_type = st.selectbox(
            "Machine Type",
            ["L", "M", "H"]
        )

        air_temp = st.number_input(
            "Air Temperature (K)",
            min_value=250.0,
            max_value=350.0,
            value=298.1,
            step=0.1
        )

        process_temp = st.number_input(
            "Process Temperature (K)",
            min_value=250.0,
            max_value=400.0,
            value=308.6,
            step=0.1
        )

    with col2:

        rotational_speed = st.number_input(
            "Rotational Speed (rpm)",
            min_value=100,
            max_value=5000,
            value=1551
        )

        torque = st.number_input(
            "Torque (Nm)",
            min_value=0.0,
            max_value=100.0,
            value=42.8,
            step=0.1
        )

        tool_wear = st.number_input(
            "Tool Wear (min)",
            min_value=0,
            max_value=300,
            value=0
        )

    submitted = st.form_submit_button(
        "⚡ ANALYZE MACHINE",
        use_container_width=True
    )


# --------------------------------------------------
# 11. PREDICTION AND RESULT
# --------------------------------------------------

if submitted:

    input_data = pd.DataFrame({
        "Type": [machine_type],
        "Air temperature [K]": [air_temp],
        "Process temperature [K]": [process_temp],
        "Rotational speed [rpm]": [rotational_speed],
        "Torque [Nm]": [torque],
        "Tool wear [min]": [tool_wear]
    })

    try:

        # Apply saved preprocessing
        processed_data = preprocessor.transform(input_data)

        # Apply saved scaler
        scaled_data = scaler.transform(processed_data)

        # Predict machine failure
        prediction = model.predict(scaled_data)

        probability = model.predict_proba(scaled_data)

        failure_probability = probability[0][1] * 100

        health_score = 100 - failure_probability

        # Determine machine status
        if prediction[0] == 1:
            machine_status = "FAILURE"
        else:
            machine_status = "NORMAL"

        # Determine risk level
        if failure_probability < 30:
            risk_level = "LOW"

        elif failure_probability < 60:
            risk_level = "MEDIUM"

        else:
            risk_level = "HIGH"

        # Determine health condition
        if health_score >= 90:
            health_condition = "EXCELLENT"

        elif health_score >= 70:
            health_condition = "GOOD"

        elif health_score >= 40:
            health_condition = "MODERATE"

        else:
            health_condition = "POOR"


        # --------------------------------------------------
        # 12. MAINTENANCE RECOMMENDATIONS
        # --------------------------------------------------

        recommendations = []

        if tool_wear >= 200:
            recommendations.append(
                "High tool wear detected. Inspect or replace the tool."
            )

        if (process_temp - air_temp) < 8.6 and rotational_speed < 1380:
            recommendations.append(
                "Temperature and rotational speed conditions "
                "warrant checking the heat dissipation system."
            )

        power = (
            2 * 3.14159 * rotational_speed * torque
        ) / 60

        if power < 3500 or power > 9000:
            recommendations.append(
                "Power-related operating conditions may be abnormal. "
                "Inspect the machine's power system."
            )

        osf_thresholds = {
            "L": 11000,
            "M": 12000,
            "H": 13000
        }

        if torque * tool_wear > osf_thresholds[machine_type]:
            recommendations.append(
                "High torque and tool-wear combination detected. "
                "Inspect for possible mechanical stress."
            )

        if not recommendations:

            if prediction[0] == 1:
                recommendations.append(
                    "Potential failure detected. "
                    "Perform a detailed machine inspection."
                )

            else:
                recommendations.append(
                    "No specific warning detected. "
                    "Continue routine preventive maintenance."
                )


        # --------------------------------------------------
        # 13. DISPLAY PREDICTION RESULTS
        # --------------------------------------------------

        st.markdown("---")

        st.subheader("📋 Machine Analysis Results")

        col1, col2, col3, col4 = st.columns(4)

        with col1:
            st.metric(
                "Failure Probability",
                f"{failure_probability:.2f}%"
            )

        with col2:
            st.metric(
                "Risk Level",
                risk_level
            )

        with col3:
            st.metric(
                "Machine Status",
                machine_status
            )

        with col4:
            st.metric(
                "Health Score",
                f"{health_score:.2f}%"
            )

        st.markdown("---")

        st.subheader("❤️ Machine Health")

        st.progress(
            int(max(0, min(100, health_score)))
        )

        st.write(
            f"Machine Health Condition: **{health_condition}**"
        )

        st.subheader("⚠️ Failure Probability")

        st.progress(
            int(max(0, min(100, failure_probability)))
        )

        if prediction[0] == 1:

            st.error(
                "Potential Machine Failure Detected!"
            )

        else:

            st.success(
                "Machine is predicted to be operating normally."
            )


        # --------------------------------------------------
        # 14. MAINTENANCE RECOMMENDATIONS
        # --------------------------------------------------

        st.subheader("🛠️ Maintenance Recommendations")

        for recommendation in recommendations:
            st.warning(recommendation)

        st.caption(
            "Recommendations are based on simple screening "
            "heuristics and model predictions. They are not "
            "confirmed failure-mode diagnoses."
        )

        st.info(
            "Predictions are model estimates, not guarantees "
            "of the actual machine condition."
        )


        # --------------------------------------------------
        # 15. SAVE PREDICTION HISTORY
        # --------------------------------------------------

        history_entry = {
            "Date & Time": datetime.datetime.now().strftime(
                "%d-%m-%Y %H:%M:%S"
            ),

            "Prediction No.": len(
                st.session_state.prediction_history
            ) + 1,

            "Machine Type": machine_type,

            "Failure Probability": round(
                failure_probability, 2
            ),

            "Machine Status": machine_status,

            "Risk Level": risk_level,

            "Health Score": round(
                health_score, 2
            )
        }

        st.session_state.prediction_history.append(
            history_entry
        )

    except Exception as e:

        st.error(
            f"Prediction failed: {e}"
        )


# --------------------------------------------------
# 16. PREDICTION HISTORY
# --------------------------------------------------

st.markdown("---")

st.subheader("📜 Prediction History")

if st.session_state.prediction_history:

    history_df = pd.DataFrame(
        st.session_state.prediction_history
    )

    st.dataframe(
        history_df,
        use_container_width=True
    )

    csv = history_df.to_csv(index=False)

    st.download_button(
        label="⬇️ Download Prediction History",
        data=csv,
        file_name="machine_prediction_history.csv",
        mime="text/csv"
    )

else:

    st.info(
        "No predictions made yet. "
        "Enter machine parameters and analyze a machine."
    )


# --------------------------------------------------
# 17. FOOTER
# --------------------------------------------------

st.markdown("---")

st.markdown(
    "<center>Industrial Predictive Maintenance System | "
    "Machine Learning Project</center>",
    unsafe_allow_html=True
)
