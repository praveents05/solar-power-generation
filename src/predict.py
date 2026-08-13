# ==========================================================
# AI-Based Solar Power Generation Prediction
# Module 8 : Prediction
# Memory Optimized Version
# ==========================================================

import os
import time
import joblib
import numpy as np
import pandas as pd


# ==========================================================
# Display Settings
# ==========================================================

pd.set_option("display.max_columns", None)
pd.set_option("display.width", None)


# ==========================================================
# Project Paths
# ==========================================================

BASE_DIR = os.path.dirname(
    os.path.dirname(
        os.path.abspath(__file__)
    )
)


MODEL_PATH = os.path.join(
    BASE_DIR,
    "models",
    "best_model.joblib"
)


REPORT_PATH = os.path.join(
    BASE_DIR,
    "reports",
    "prediction"
)


PREDICTION_FILE = os.path.join(
    REPORT_PATH,
    "prediction_result.csv"
)


SUMMARY_FILE = os.path.join(
    REPORT_PATH,
    "prediction_summary.txt"
)


# ==========================================================
# Create Report Directory
# ==========================================================

os.makedirs(
    REPORT_PATH,
    exist_ok=True
)


# ==========================================================
# Selected Features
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
# Load Saved Model
# ==========================================================

def load_model():

    print(
        "\n" + "=" * 70
    )

    print(
        "LOADING SAVED BEST MODEL"
    )

    print(
        "=" * 70
    )

    if not os.path.exists(MODEL_PATH):

        raise FileNotFoundError(
            f"\nBest model not found:\n"
            f"{MODEL_PATH}\n\n"
            f"Run Module 6 first."
        )

    print(
        "\nLoading model..."
    )

    start_time = time.time()

    model = joblib.load(
        MODEL_PATH
    )

    loading_time = (
        time.time() - start_time
    )

    print(
        "\nModel Loaded Successfully"
    )

    print(
        "Model Type :",
        type(model).__name__
    )

    print(
        f"Model Loading Time : "
        f"{loading_time:.2f} seconds"
    )

    if hasattr(
        model,
        "n_estimators"
    ):

        print(
            "Number of Trees :",
            model.n_estimators
        )

    if hasattr(
        model,
        "max_depth"
    ):

        print(
            "Max Depth :",
            model.max_depth
        )

    return model


# ==========================================================
# Generate Time Features
# ==========================================================

def generate_time_features(
    year,
    month,
    day,
    hour,
    minute,
    day_of_week
):

    # ------------------------------------------------------
    # Week number
    # ------------------------------------------------------

    date = pd.Timestamp(
        year=int(year),
        month=int(month),
        day=int(day)
    )

    week = int(
        date.isocalendar().week
    )

    quarter = (
        (int(month) - 1) // 3
    ) + 1

    is_weekend = (
        1
        if int(day_of_week) >= 5
        else 0
    )

    # ------------------------------------------------------
    # Cyclic Hour Features
    # ------------------------------------------------------

    hour_sin = np.sin(
        2 * np.pi * int(hour) / 24
    )

    hour_cos = np.cos(
        2 * np.pi * int(hour) / 24
    )

    # ------------------------------------------------------
    # Cyclic Month Features
    # ------------------------------------------------------

    month_sin = np.sin(
        2 * np.pi * int(month) / 12
    )

    month_cos = np.cos(
        2 * np.pi * int(month) / 12
    )

    # ------------------------------------------------------
    # Day / Night
    # ------------------------------------------------------

    if 6 <= int(hour) < 18:

        day_night = 1

    else:

        day_night = 0

    return (
        week,
        quarter,
        is_weekend,
        hour_sin,
        hour_cos,
        month_sin,
        month_cos,
        day_night
    )


# ==========================================================
# Prepare Single Prediction Input
# ==========================================================

def prepare_input():

    print(
        "\n" + "=" * 70
    )

    print(
        "ENTER PREDICTION INPUT"
    )

    print(
        "=" * 70
    )

    print(
        "\nEnter the values for the prediction."
    )

    print(
        "Press Ctrl+C to cancel."
    )

    # ------------------------------------------------------
    # Basic Information
    # ------------------------------------------------------

    campus_key = float(
        input("\nCampusKey: ")
    )

    site_key = float(
        input("SiteKey: ")
    )

    # ------------------------------------------------------
    # Weather Information
    # ------------------------------------------------------

    apparent_temperature = float(
        input("ApparentTemperature: ")
    )

    air_temperature = float(
        input("AirTemperature: ")
    )

    dew_point_temperature = float(
        input("DewPointTemperature: ")
    )

    relative_humidity = float(
        input("RelativeHumidity: ")
    )

    wind_speed = float(
        input("WindSpeed: ")
    )

    wind_direction = float(
        input("WindDirection: ")
    )

    # ------------------------------------------------------
    # Date / Time
    # ------------------------------------------------------

    year = int(
        input("Year: ")
    )

    month = int(
        input("Month (1-12): ")
    )

    day = int(
        input("Day: ")
    )

    hour = int(
        input("Hour (0-23): ")
    )

    minute = int(
        input("Minute (0-59): ")
    )

    day_of_week = int(
        input("DayOfWeek (0=Monday, 6=Sunday): ")
    )

    # ------------------------------------------------------
    # Historical Solar Generation
    # ------------------------------------------------------

    lag_15min = float(
        input("Lag_15min: ")
    )

    lag_30min = float(
        input("Lag_30min: ")
    )

    lag_45min = float(
        input("Lag_45min: ")
    )

    lag_1hour = float(
        input("Lag_1Hour: ")
    )

    rolling_mean_1hour = float(
        input("RollingMean_1Hour: ")
    )

    rolling_mean_3hour = float(
        input("RollingMean_3Hour: ")
    )

    rolling_max_1hour = float(
        input("RollingMax_1Hour: ")
    )

    rolling_min_1hour = float(
        input("RollingMin_1Hour: ")
    )

    rolling_std_1hour = float(
        input("RollingStd_1Hour: ")
    )

    # ------------------------------------------------------
    # Generate Time Features
    # ------------------------------------------------------

    (
        week,
        quarter,
        is_weekend,
        hour_sin,
        hour_cos,
        month_sin,
        month_cos,
        day_night
    ) = generate_time_features(
        year,
        month,
        day,
        hour,
        minute,
        day_of_week
    )

    # ------------------------------------------------------
    # Create Input Dictionary
    # ------------------------------------------------------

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
            dew_point_temperature,

        "RelativeHumidity":
            relative_humidity,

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
            week,

        "Quarter":
            quarter,

        "IsWeekend":
            is_weekend,

        "Hour_sin":
            hour_sin,

        "Hour_cos":
            hour_cos,

        "Month_sin":
            month_sin,

        "Month_cos":
            month_cos,

        "DayOfWeekEncoded":
            day_of_week,

        "DayNight":
            day_night,

        "Lag_15min":
            lag_15min,

        "Lag_30min":
            lag_30min,

        "Lag_45min":
            lag_45min,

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

    # ------------------------------------------------------
    # Create DataFrame
    # ------------------------------------------------------

    input_df = pd.DataFrame(
        [input_data],
        columns=FEATURES
    )

    # ------------------------------------------------------
    # Convert to float32
    # ------------------------------------------------------

    input_df = input_df.astype(
        np.float32
    )

    return input_df


# ==========================================================
# Validate Input
# ==========================================================

def validate_input(
    input_df
):

    print(
        "\n" + "=" * 70
    )

    print(
        "VALIDATING INPUT"
    )

    print(
        "=" * 70
    )

    missing = (
        input_df.isnull()
        .sum()
        .sum()
    )

    infinite = np.isinf(
        input_df.to_numpy()
    ).sum()

    print(
        "\nMissing Values :",
        missing
    )

    print(
        "Infinite Values :",
        infinite
    )

    if missing != 0:

        raise ValueError(
            "Input contains missing values."
        )

    if infinite != 0:

        raise ValueError(
            "Input contains infinite values."
        )

    print(
        "\nInput Validation Completed Successfully"
    )


# ==========================================================
# Generate Prediction
# ==========================================================

def generate_prediction(
    model,
    input_df
):

    print(
        "\n" + "=" * 70
    )

    print(
        "GENERATING SOLAR POWER PREDICTION"
    )

    print(
        "=" * 70
    )

    print(
        "\nGenerating prediction..."
    )

    start_time = time.time()

    prediction = model.predict(
        input_df
    )

    prediction_time = (
        time.time() - start_time
    )

    predicted_value = float(
        prediction[0]
    )

    print(
        "\nPrediction Completed"
    )

    print(
        f"Prediction Time : "
        f"{prediction_time:.4f} seconds"
    )

    return (
        predicted_value,
        prediction_time
    )


# ==========================================================
# Display Prediction
# ==========================================================

def display_prediction(
    predicted_value
):

    print(
        "\n" + "=" * 70
    )

    print(
        "SOLAR POWER GENERATION PREDICTION"
    )

    print(
        "=" * 70
    )

    print(
        f"\nPredicted Solar Generation : "
        f"{predicted_value:.6f}"
    )

    print(
        "\nPrediction completed successfully."
    )


# ==========================================================
# Save Prediction
# ==========================================================

def save_prediction(
    input_df,
    predicted_value,
    prediction_time
):

    print(
        "\n" + "=" * 70
    )

    print(
        "SAVING PREDICTION"
    )

    print(
        "=" * 70
    )

    # ------------------------------------------------------
    # Create result
    # ------------------------------------------------------

    result = input_df.copy()

    result[
        "PredictedSolarGeneration"
    ] = predicted_value

    result[
        "PredictionTime"
    ] = prediction_time

    # ------------------------------------------------------
    # Save CSV
    # ------------------------------------------------------

    result.to_csv(
        PREDICTION_FILE,
        index=False
    )

    print(
        "\nPrediction Saved:"
    )

    print(
        PREDICTION_FILE
    )

    return result


# ==========================================================
# Save Summary
# ==========================================================

def save_summary(
    predicted_value,
    prediction_time
):

    summary = []

    summary.append(
        "AI-Based Solar Power Generation Prediction"
    )

    summary.append(
        "Module 8 : Prediction"
    )

    summary.append(
        ""
    )

    summary.append(
        "Model : Random Forest"
    )

    summary.append(
        "Number of Trees : 30"
    )

    summary.append(
        "Max Depth : 20"
    )

    summary.append(
        ""
    )

    summary.append(
        f"Predicted Solar Generation : "
        f"{predicted_value:.6f}"
    )

    summary.append(
        f"Prediction Time : "
        f"{prediction_time:.4f} seconds"
    )

    summary.append(
        ""
    )

    summary.append(
        "Prediction completed successfully."
    )

    with open(
        SUMMARY_FILE,
        "w",
        encoding="utf-8"
    ) as file:

        file.write(
            "\n".join(summary)
        )

    print(
        "\nPrediction Summary Saved:"
    )

    print(
        SUMMARY_FILE
    )


# ==========================================================
# Main Function
# ==========================================================

def main():

    print(
        "=" * 70
    )

    print(
        "AI-Based Solar Power Generation Prediction"
    )

    print(
        "Module 8 : Prediction"
    )

    print(
        "Memory Optimized Version"
    )

    print(
        "=" * 70
    )

    try:

        # --------------------------------------------------
        # Load Model
        # --------------------------------------------------

        model = load_model()

        # --------------------------------------------------
        # Prepare Input
        # --------------------------------------------------

        input_df = prepare_input()

        # --------------------------------------------------
        # Validate Input
        # --------------------------------------------------

        validate_input(
            input_df
        )

        # --------------------------------------------------
        # Generate Prediction
        # --------------------------------------------------

        (
            predicted_value,
            prediction_time
        ) = generate_prediction(
            model,
            input_df
        )

        # --------------------------------------------------
        # Display Prediction
        # --------------------------------------------------

        display_prediction(
            predicted_value
        )

        # --------------------------------------------------
        # Save Prediction
        # --------------------------------------------------

        save_prediction(
            input_df,
            predicted_value,
            prediction_time
        )

        # --------------------------------------------------
        # Save Summary
        # --------------------------------------------------

        save_summary(
            predicted_value,
            prediction_time
        )

        # --------------------------------------------------
        # Final Message
        # --------------------------------------------------

        print(
            "\n" + "=" * 70
        )

        print(
            "MODULE 8 COMPLETED SUCCESSFULLY"
        )

        print(
            "=" * 70
        )

    except KeyboardInterrupt:

        print(
            "\n\nPrediction cancelled by user."
        )

    except Exception as error:

        print(
            "\n" + "=" * 70
        )

        print(
            "MODULE 8 FAILED"
        )

        print(
            "=" * 70
        )

        print(
            "\nError:"
        )

        print(
            error
        )

        raise


# ==========================================================
# Execute Program
# ==========================================================

if __name__ == "__main__":

    main()