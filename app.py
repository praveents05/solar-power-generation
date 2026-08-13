# ==========================================================
# AI-Based Solar Power Generation Prediction
# Module 9 : Streamlit Dashboard
# Memory Optimized Version
# ==========================================================

import os
import time
import joblib
import numpy as np
import pandas as pd
import streamlit as st


# ==========================================================
# Page Configuration
# ==========================================================

st.set_page_config(
    page_title="Solar Power Prediction",
    page_icon="☀️",
    layout="wide"
)


# ==========================================================
# Project Paths
# ==========================================================

BASE_DIR = os.path.dirname(
    os.path.abspath(__file__)
)

MODEL_PATH = os.path.join(
    BASE_DIR,
    "models",
    "best_model.joblib"
)

# Fallback path in case your model is stored here
ALTERNATE_MODEL_PATH = os.path.join(
    BASE_DIR,
    "models",
    "best",
    "model.joblib"
)

REPORT_PATH = os.path.join(
    BASE_DIR,
    "reports"
)

FEATURE_IMPORTANCE_FILE = os.path.join(
    REPORT_PATH,
    "feature_importance.csv"
)

EVALUATION_FILE = os.path.join(
    REPORT_PATH,
    "model_evaluation",
    "evaluation_metrics.csv"
)

PREDICTION_PATH = os.path.join(
    REPORT_PATH,
    "prediction"
)


# ==========================================================
# Required Features
# ==========================================================

FEATURES = [
    "CampusKey",
    "SiteKey",
    "ApparentTemperature",
    "AirTemperature",
    "DewPointTemperature",
    "RelativeHumidity",
    "WindSpeed",
    "WindDirection",
    "Year",
    "Month",
    "Day",
    "Hour",
    "Minute",
    "Week",
    "Quarter",
    "IsWeekend",
    "Hour_sin",
    "Hour_cos",
    "Month_sin",
    "Month_cos",
    "DayOfWeekEncoded",
    "DayNight",
    "Lag_15min",
    "Lag_30min",
    "Lag_45min",
    "Lag_1Hour",
    "RollingMean_1Hour",
    "RollingMean_3Hour",
    "RollingMax_1Hour",
    "RollingMin_1Hour",
    "RollingStd_1Hour"
]


# ==========================================================
# Load Model
# ==========================================================

@st.cache_resource
def load_model():

    if os.path.exists(MODEL_PATH):

        return joblib.load(
            MODEL_PATH
        )

    elif os.path.exists(ALTERNATE_MODEL_PATH):

        return joblib.load(
            ALTERNATE_MODEL_PATH
        )

    else:

        return None


# ==========================================================
# Load Evaluation Metrics
# ==========================================================

@st.cache_data
def load_evaluation_metrics():

    if not os.path.exists(
        EVALUATION_FILE
    ):

        return None

    try:

        return pd.read_csv(
            EVALUATION_FILE
        )

    except Exception:

        return None


# ==========================================================
# Load Feature Importance
# ==========================================================

@st.cache_data
def load_feature_importance():

    if not os.path.exists(
        FEATURE_IMPORTANCE_FILE
    ):

        return None

    try:

        return pd.read_csv(
            FEATURE_IMPORTANCE_FILE
        )

    except Exception:

        return None


# ==========================================================
# Helper Functions
# ==========================================================

def calculate_time_features(
    year,
    month,
    day,
    hour,
    minute
):

    # ------------------------------------------------------
    # Date
    # ------------------------------------------------------

    try:

        date_value = pd.Timestamp(
            year=year,
            month=month,
            day=day
        )

    except Exception:

        return None

    # ------------------------------------------------------
    # Week
    # ------------------------------------------------------

    week = int(
        date_value.isocalendar().week
    )

    # ------------------------------------------------------
    # Quarter
    # ------------------------------------------------------

    quarter = (
        (month - 1) // 3
    ) + 1

    # ------------------------------------------------------
    # Day of week
    # ------------------------------------------------------

    day_of_week = (
        date_value.dayofweek
    )

    # ------------------------------------------------------
    # Weekend
    # ------------------------------------------------------

    is_weekend = int(
        day_of_week >= 5
    )

    # ------------------------------------------------------
    # Hour encoding
    # ------------------------------------------------------

    hour_sin = np.sin(
        2 * np.pi * hour / 24
    )

    hour_cos = np.cos(
        2 * np.pi * hour / 24
    )

    # ------------------------------------------------------
    # Month encoding
    # ------------------------------------------------------

    month_sin = np.sin(
        2 * np.pi * month / 12
    )

    month_cos = np.cos(
        2 * np.pi * month / 12
    )

    # ------------------------------------------------------
    # Day/Night
    # ------------------------------------------------------

    if 6 <= hour < 18:

        day_night = 1

    else:

        day_night = 0

    return {
        "Week": week,
        "Quarter": quarter,
        "IsWeekend": is_weekend,
        "Hour_sin": hour_sin,
        "Hour_cos": hour_cos,
        "Month_sin": month_sin,
        "Month_cos": month_cos,
        "DayOfWeekEncoded": day_of_week,
        "DayNight": day_night
    }


# ==========================================================
# Prediction Function
# ==========================================================

def make_prediction(
    model,
    input_data
):

    # ------------------------------------------------------
    # Create DataFrame
    # ------------------------------------------------------

    df = pd.DataFrame(
        [input_data],
        columns=FEATURES
    )

    # ------------------------------------------------------
    # Convert to float32
    # ------------------------------------------------------

    df = df.astype(
        np.float32
    )

    # ------------------------------------------------------
    # Prediction
    # ------------------------------------------------------

    start_time = time.time()

    prediction = model.predict(
        df
    )

    prediction_time = (
        time.time() - start_time
    )

    return (
        float(prediction[0]),
        prediction_time
    )


# ==========================================================
# Save Prediction
# ==========================================================

def save_prediction(
    input_data,
    prediction
):

    os.makedirs(
        PREDICTION_PATH,
        exist_ok=True
    )

    output_file = os.path.join(
        PREDICTION_PATH,
        "streamlit_predictions.csv"
    )

    row = input_data.copy()

    row[
        "PredictedSolarGeneration"
    ] = prediction

    row[
        "PredictionTime"
    ] = pd.Timestamp.now()

    new_data = pd.DataFrame(
        [row]
    )

    # ------------------------------------------------------
    # Append if file exists
    # ------------------------------------------------------

    if os.path.exists(
        output_file
    ):

        new_data.to_csv(
            output_file,
            mode="a",
            header=False,
            index=False
        )

    else:

        new_data.to_csv(
            output_file,
            index=False
        )

    return output_file


# ==========================================================
# Header
# ==========================================================

st.title(
    "☀️ AI-Based Solar Power Generation Prediction"
)

st.subheader(
    "Machine Learning Prediction Dashboard"
)

st.markdown(
    """
This dashboard uses a **Memory-Optimized Random Forest Regressor**
trained on the UNISOLAR solar power generation dataset.
"""
)

st.divider()


# ==========================================================
# Load Model
# ==========================================================

model = load_model()

if model is None:

    st.error(
        "❌ Best model not found."
    )

    st.info(
        "Run Module 6 first to create best_model.joblib."
    )

    st.stop()


# ==========================================================
# Sidebar
# ==========================================================

st.sidebar.title(
    "☀️ Solar Prediction"
)

st.sidebar.success(
    "Model Loaded Successfully"
)

st.sidebar.write(
    f"Model: {type(model).__name__}"
)

if hasattr(
    model,
    "n_estimators"
):

    st.sidebar.write(
        f"Trees: {model.n_estimators}"
    )

if hasattr(
    model,
    "max_depth"
):

    st.sidebar.write(
        f"Max Depth: {model.max_depth}"
    )


# ==========================================================
# Tabs
# ==========================================================

tab1, tab2, tab3 = st.tabs(
    [
        "🔮 Prediction",
        "📊 Model Performance",
        "⭐ Feature Importance"
    ]
)


# ==========================================================
# TAB 1 : Prediction
# ==========================================================

with tab1:

    st.header(
        "Enter Prediction Data"
    )

    # ------------------------------------------------------
    # Location
    # ------------------------------------------------------

    st.subheader(
        "📍 Solar Site Information"
    )

    col1, col2 = st.columns(2)

    with col1:

        campus_key = st.number_input(
            "Campus Key",
            min_value=0,
            value=1,
            step=1
        )

    with col2:

        site_key = st.number_input(
            "Site Key",
            min_value=0,
            value=1,
            step=1
        )

    # ------------------------------------------------------
    # Weather
    # ------------------------------------------------------

    st.subheader(
        "🌤️ Weather Conditions"
    )

    col1, col2, col3 = st.columns(3)

    with col1:

        apparent_temperature = st.number_input(
            "Apparent Temperature (°C)",
            value=31.2
        )

    with col2:

        air_temperature = st.number_input(
            "Air Temperature (°C)",
            value=30.5
        )

    with col3:

        dew_point = st.number_input(
            "Dew Point Temperature (°C)",
            value=24.1
        )

    col1, col2, col3 = st.columns(3)

    with col1:

        humidity = st.number_input(
            "Relative Humidity (%)",
            min_value=0.0,
            max_value=100.0,
            value=65.0
        )

    with col2:

        wind_speed = st.number_input(
            "Wind Speed",
            min_value=0.0,
            value=3.2
        )

    with col3:

        wind_direction = st.number_input(
            "Wind Direction (°)",
            min_value=0.0,
            max_value=360.0,
            value=180.0
        )

    # ------------------------------------------------------
    # Date & Time
    # ------------------------------------------------------

    st.subheader(
        "📅 Date & Time"
    )

    col1, col2, col3, col4, col5 = st.columns(5)

    with col1:

        year = st.number_input(
            "Year",
            min_value=2000,
            max_value=2100,
            value=2025
        )

    with col2:

        month = st.number_input(
            "Month",
            min_value=1,
            max_value=12,
            value=5
        )

    with col3:

        day = st.number_input(
            "Day",
            min_value=1,
            max_value=31,
            value=15
        )

    with col4:

        hour = st.number_input(
            "Hour",
            min_value=0,
            max_value=23,
            value=12
        )

    with col5:

        minute = st.number_input(
            "Minute",
            min_value=0,
            max_value=59,
            value=0
        )

    # ------------------------------------------------------
    # Previous Solar Generation
    # ------------------------------------------------------

    st.subheader(
        "⚡ Previous Solar Generation"
    )

    st.caption(
        "These values should ideally come from actual previous observations."
    )

    col1, col2 = st.columns(2)

    with col1:

        lag_15 = st.number_input(
            "Solar Generation 15 min ago",
            min_value=0.0,
            value=25.5
        )

        lag_30 = st.number_input(
            "Solar Generation 30 min ago",
            min_value=0.0,
            value=24.8
        )

    with col2:

        lag_45 = st.number_input(
            "Solar Generation 45 min ago",
            min_value=0.0,
            value=23.9
        )

        lag_1hour = st.number_input(
            "Solar Generation 1 hour ago",
            min_value=0.0,
            value=22.7
        )

    # ------------------------------------------------------
    # Rolling Features
    # ------------------------------------------------------

    st.subheader(
        "📈 Rolling Statistics"
    )

    col1, col2, col3 = st.columns(3)

    with col1:

        rolling_mean_1hour = st.number_input(
            "Rolling Mean - 1 Hour",
            min_value=0.0,
            value=24.2
        )

    with col2:

        rolling_mean_3hour = st.number_input(
            "Rolling Mean - 3 Hours",
            min_value=0.0,
            value=22.8
        )

    with col3:

        rolling_max_1hour = st.number_input(
            "Rolling Max - 1 Hour",
            min_value=0.0,
            value=27.7
        )

    col1, col2 = st.columns(2)

    with col1:

        rolling_min_1hour = st.number_input(
            "Rolling Min - 1 Hour",
            min_value=0.0,
            value=20.1
        )

    with col2:

        rolling_std_1hour = st.number_input(
            "Rolling Std - 1 Hour",
            min_value=0.0,
            value=2.15
        )

    st.divider()

    # ------------------------------------------------------
    # Prediction Button
    # ------------------------------------------------------

    predict_button = st.button(
        "🔮 Predict Solar Generation",
        type="primary",
        use_container_width=True
    )

    if predict_button:

        # --------------------------------------------------
        # Generate Time Features
        # --------------------------------------------------

        time_features = calculate_time_features(
            int(year),
            int(month),
            int(day),
            int(hour),
            int(minute)
        )

        if time_features is None:

            st.error(
                "❌ Invalid date entered."
            )

            st.stop()

        # --------------------------------------------------
        # Build Input
        # --------------------------------------------------

        input_data = {

            "CampusKey":
                campus_key,

            "SiteKey":
                site_key,

            "ApparentTemperature":
                apparent_temperature,

            "AirTemperature":
                air_temperature,

            "DewPointTemperature":
                dew_point,

            "RelativeHumidity":
                humidity,

            "WindSpeed":
                wind_speed,

            "WindDirection":
                wind_direction,

            "Year":
                year,

            "Month":
                month,

            "Day":
                day,

            "Hour":
                hour,

            "Minute":
                minute,

            "Week":
                time_features["Week"],

            "Quarter":
                time_features["Quarter"],

            "IsWeekend":
                time_features["IsWeekend"],

            "Hour_sin":
                time_features["Hour_sin"],

            "Hour_cos":
                time_features["Hour_cos"],

            "Month_sin":
                time_features["Month_sin"],

            "Month_cos":
                time_features["Month_cos"],

            "DayOfWeekEncoded":
                time_features["DayOfWeekEncoded"],

            "DayNight":
                time_features["DayNight"],

            "Lag_15min":
                lag_15,

            "Lag_30min":
                lag_30,

            "Lag_45min":
                lag_45,

            "Lag_1Hour":
                lag_1hour,

            "RollingMean_1Hour":
                rolling_mean_1hour,

            "RollingMean_3Hour":
                rolling_mean_3hour,

            "RollingMax_1Hour":
                rolling_max_1hour,

            "RollingMin_1Hour":
                rolling_min_1hour,

            "RollingStd_1Hour":
                rolling_std_1hour
        }

        # --------------------------------------------------
        # Prediction
        # --------------------------------------------------

        with st.spinner(
            "Generating solar power prediction..."
        ):

            prediction, prediction_time = (
                make_prediction(
                    model,
                    input_data
                )
            )

        # --------------------------------------------------
        # Result
        # --------------------------------------------------

        st.success(
            "Prediction Completed Successfully!"
        )

        st.metric(
            label="☀️ Predicted Solar Generation",
            value=f"{prediction:.6f}"
        )

        st.info(
            f"Prediction Time: "
            f"{prediction_time:.4f} seconds"
        )

        # --------------------------------------------------
        # Save Prediction
        # --------------------------------------------------

        try:

            output_file = save_prediction(
                input_data,
                prediction
            )

            st.caption(
                f"Prediction saved to: {output_file}"
            )

        except Exception as error:

            st.warning(
                f"Prediction generated, but could not be saved: {error}"
            )

        # --------------------------------------------------
        # Input Summary
        # --------------------------------------------------

        with st.expander(
            "🔍 View Input Data"
        ):

            input_df = pd.DataFrame(
                {
                    "Feature":
                        FEATURES,
                    "Value":
                        [
                            input_data[x]
                            for x in FEATURES
                        ]
                }
            )

            st.dataframe(
                input_df,
                use_container_width=True,
                hide_index=True
            )


# ==========================================================
# TAB 2 : Model Performance
# ==========================================================

with tab2:

    st.header(
        "📊 Model Performance"
    )

    metrics = load_evaluation_metrics()

    if metrics is not None:

        st.dataframe(
            metrics,
            use_container_width=True,
            hide_index=True
        )

        # --------------------------------------------------
        # Display metrics
        # --------------------------------------------------

        if len(metrics) > 0:

            row = metrics.iloc[0]

            col1, col2, col3, col4 = st.columns(4)

            with col1:

                if "MAE" in row:

                    st.metric(
                        "MAE",
                        f"{float(row['MAE']):.6f}"
                    )

            with col2:

                if "MSE" in row:

                    st.metric(
                        "MSE",
                        f"{float(row['MSE']):.6f}"
                    )

            with col3:

                if "RMSE" in row:

                    st.metric(
                        "RMSE",
                        f"{float(row['RMSE']):.6f}"
                    )

            with col4:

                if "R2" in row:

                    st.metric(
                        "R² Score",
                        f"{float(row['R2']):.6f}"
                    )

            st.markdown(
                """
                ### Model Interpretation

                **R² = 0.907509**

                This means the Random Forest model explains
                approximately **90.75% of the variation** in
                the test-set solar generation values.
                """
            )

    else:

        st.warning(
            "Evaluation metrics file not found."
        )


# ==========================================================
# TAB 3 : Feature Importance
# ==========================================================

with tab3:

    st.header(
        "⭐ Feature Importance"
    )

    importance = load_feature_importance()

    if importance is not None:

        st.dataframe(
            importance,
            use_container_width=True,
            hide_index=True
        )

        # --------------------------------------------------
        # Top 10
        # --------------------------------------------------

        st.subheader(
            "Top 10 Important Features"
        )

        top10 = (
            importance
            .head(10)
            .set_index("Feature")
        )

        st.bar_chart(
            top10["Importance"]
        )

    else:

        st.warning(
            "Feature importance file not found."
        )


# ==========================================================
# Footer
# ==========================================================

st.divider()

st.caption(
    "AI-Based Solar Power Generation Prediction | "
    "Random Forest Regression | Module 9"
)