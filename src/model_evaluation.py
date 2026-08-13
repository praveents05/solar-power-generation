# ==========================================================
# AI-Based Solar Power Generation Prediction
# Module 7 : Model Evaluation
# Memory Optimized Version
# ==========================================================

import os
import gc
import time
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)


# ==========================================================
# Display Settings
# ==========================================================

pd.set_option(
    "display.max_columns",
    None
)

pd.set_option(
    "display.width",
    None
)


# ==========================================================
# Project Paths
# ==========================================================

BASE_DIR = os.path.dirname(
    os.path.dirname(
        os.path.abspath(__file__)
    )
)

FEATURE_PATH = os.path.join(
    BASE_DIR,
    "data",
    "features"
)

MODEL_PATH = os.path.join(
    BASE_DIR,
    "models"
)

REPORT_PATH = os.path.join(
    BASE_DIR,
    "reports"
)

EVALUATION_PATH = os.path.join(
    REPORT_PATH,
    "model_evaluation"
)

PLOT_PATH = os.path.join(
    EVALUATION_PATH,
    "plots"
)


# ==========================================================
# Create Directories
# ==========================================================

os.makedirs(
    EVALUATION_PATH,
    exist_ok=True
)

os.makedirs(
    PLOT_PATH,
    exist_ok=True
)


# ==========================================================
# Dataset Paths
# ==========================================================

X_TEST_FILE = os.path.join(
    FEATURE_PATH,
    "X_test.csv"
)

Y_TEST_FILE = os.path.join(
    FEATURE_PATH,
    "y_test.csv"
)


# ==========================================================
# Model Path
# ==========================================================

BEST_MODEL_FILE = os.path.join(
    MODEL_PATH,
    "best_model.joblib"
)


# ==========================================================
# Report Paths
# ==========================================================

METRICS_FILE = os.path.join(
    EVALUATION_PATH,
    "evaluation_metrics.csv"
)

PREDICTIONS_FILE = os.path.join(
    EVALUATION_PATH,
    "predictions.csv"
)

RESIDUAL_FILE = os.path.join(
    EVALUATION_PATH,
    "residual_analysis.csv"
)

SUMMARY_FILE = os.path.join(
    EVALUATION_PATH,
    "evaluation_summary.txt"
)


# ==========================================================
# Features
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


TARGET = "SolarGeneration"


# ==========================================================
# Load Test Data
# ==========================================================

def load_test_data():

    print(
        "\n" + "=" * 70
    )

    print(
        "LOADING TEST DATA"
    )

    print(
        "=" * 70
    )

    if not os.path.exists(
        X_TEST_FILE
    ):

        raise FileNotFoundError(
            f"X_test not found:\n"
            f"{X_TEST_FILE}"
        )

    if not os.path.exists(
        Y_TEST_FILE
    ):

        raise FileNotFoundError(
            f"y_test not found:\n"
            f"{Y_TEST_FILE}"
        )

    # ------------------------------------------------------
    # X Test
    # ------------------------------------------------------

    print(
        "\nLoading X_test..."
    )

    X_test = pd.read_csv(
        X_TEST_FILE
    )

    print(
        "X_test Loaded"
    )

    print(
        "Shape :",
        X_test.shape
    )

    print(
        f"Memory : "
        f"{X_test.memory_usage(deep=True).sum() / (1024 ** 2):.2f} MB"
    )

    # ------------------------------------------------------
    # y Test
    # ------------------------------------------------------

    print(
        "\nLoading y_test..."
    )

    y_test = pd.read_csv(
        Y_TEST_FILE
    )

    if isinstance(
        y_test,
        pd.DataFrame
    ):

        y_test = y_test.iloc[:, 0]

    print(
        "y_test Loaded"
    )

    print(
        "Shape :",
        y_test.shape
    )

    print(
        "\nTest Data Loading Completed"
    )

    return (
        X_test,
        y_test
    )


# ==========================================================
# Prepare Test Data
# ==========================================================

def prepare_test_data(
    X_test,
    y_test
):

    print(
        "\n" + "=" * 70
    )

    print(
        "PREPARING TEST DATA"
    )

    print(
        "=" * 70
    )

    # ------------------------------------------------------
    # Check Features
    # ------------------------------------------------------

    missing_features = [

        feature
        for feature in FEATURES

        if feature not in X_test.columns
    ]

    if missing_features:

        raise ValueError(
            f"Missing features:\n"
            f"{missing_features}"
        )

    # ------------------------------------------------------
    # Select
    # ------------------------------------------------------

    X_test = X_test[
        FEATURES
    ].copy()

    # ------------------------------------------------------
    # Numeric Conversion
    # ------------------------------------------------------

    for column in FEATURES:

        X_test[column] = pd.to_numeric(
            X_test[column],
            errors="coerce"
        )

    y_test = pd.to_numeric(
        y_test,
        errors="coerce"
    )

    # ------------------------------------------------------
    # Infinite
    # ------------------------------------------------------

    X_test.replace(
        [np.inf, -np.inf],
        np.nan,
        inplace=True
    )

    y_test.replace(
        [np.inf, -np.inf],
        np.nan,
        inplace=True
    )

    # ------------------------------------------------------
    # Fill Missing Values
    # ------------------------------------------------------

    for column in FEATURES:

        median_value = X_test[
            column
        ].median()

        X_test[column] = (
            X_test[column]
            .fillna(median_value)
        )

    # ------------------------------------------------------
    # Remove Invalid Targets
    # ------------------------------------------------------

    valid_rows = (
        ~y_test.isnull()
    )

    X_test = X_test.loc[
        valid_rows
    ].reset_index(drop=True)

    y_test = y_test.loc[
        valid_rows
    ].reset_index(drop=True)

    # ------------------------------------------------------
    # Float32
    # ------------------------------------------------------

    X_test = X_test.astype(
        np.float32
    )

    y_test = y_test.astype(
        np.float32
    )

    print(
        "\nTest Data Preparation Completed"
    )

    print(
        "Final X_test Shape :",
        X_test.shape
    )

    print(
        "Final y_test Shape :",
        y_test.shape
    )

    print(
        f"X_test Memory : "
        f"{X_test.memory_usage(deep=True).sum() / (1024 ** 2):.2f} MB"
    )

    return (
        X_test,
        y_test
    )


# ==========================================================
# Validate
# ==========================================================

def validate_test_data(
    X_test,
    y_test
):

    print(
        "\n" + "=" * 70
    )

    print(
        "VALIDATING TEST DATA"
    )

    print(
        "=" * 70
    )

    missing_x = (
        X_test.isnull()
        .sum()
        .sum()
    )

    missing_y = (
        y_test.isnull()
        .sum()
    )

    inf_x = np.isinf(
        X_test.to_numpy()
    ).sum()

    inf_y = np.isinf(
        y_test.to_numpy()
    ).sum()

    print(
        "\nMissing Values in X_test :",
        missing_x
    )

    print(
        "Missing Values in y_test :",
        missing_y
    )

    print(
        "\nInfinite Values in X_test :",
        inf_x
    )

    print(
        "Infinite Values in y_test :",
        inf_y
    )

    print(
        "\nTesting Samples :",
        len(X_test)
    )

    print(
        "Number of Features :",
        len(FEATURES)
    )

    if missing_x != 0:

        raise ValueError(
            "X_test contains missing values."
        )

    if missing_y != 0:

        raise ValueError(
            "y_test contains missing values."
        )

    if inf_x != 0:

        raise ValueError(
            "X_test contains infinite values."
        )

    if inf_y != 0:

        raise ValueError(
            "y_test contains infinite values."
        )

    print(
        "\nTest Data Validation Completed Successfully"
    )


# ==========================================================
# Load Model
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

    if not os.path.exists(
        BEST_MODEL_FILE
    ):

        raise FileNotFoundError(

            f"\nBest model not found:\n"
            f"{BEST_MODEL_FILE}\n\n"

            "Run the updated Module 6 first."
        )

    print(
        "\nLoading saved Random Forest model..."
    )

    start_time = time.time()

    model = joblib.load(
        BEST_MODEL_FILE
    )

    load_time = (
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
        f"{load_time:.2f} seconds"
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
# Chunked Prediction
# ==========================================================

def generate_predictions(
    model,
    X_test
):

    print(
        "\n" + "=" * 70
    )

    print(
        "GENERATING PREDICTIONS"
    )

    print(
        "=" * 70
    )

    chunk_size = 50000

    predictions = np.empty(
        len(X_test),
        dtype=np.float32
    )

    start_time = time.time()

    for start in range(
        0,
        len(X_test),
        chunk_size
    ):

        end = min(
            start + chunk_size,
            len(X_test)
        )

        print(
            f"Predicting rows "
            f"{start:,} - {end:,}"
        )

        chunk = X_test.iloc[
            start:end
        ]

        chunk_prediction = model.predict(
            chunk
        )

        predictions[
            start:end
        ] = chunk_prediction

        del chunk
        del chunk_prediction

        gc.collect()

    prediction_time = (
        time.time() - start_time
    )

    print(
        "\nPrediction Completed"
    )

    print(
        f"Prediction Time : "
        f"{prediction_time:.2f} seconds"
    )

    return (
        predictions,
        prediction_time
    )


# ==========================================================
# Calculate Metrics
# ==========================================================

def calculate_metrics(
    y_test,
    predictions
):

    print(
        "\n" + "=" * 70
    )

    print(
        "MODEL PERFORMANCE METRICS"
    )

    print(
        "=" * 70
    )

    mae = mean_absolute_error(
        y_test,
        predictions
    )

    mse = mean_squared_error(
        y_test,
        predictions
    )

    rmse = np.sqrt(
        mse
    )

    r2 = r2_score(
        y_test,
        predictions
    )

    print(
        f"\nMAE  : {mae:.6f}"
    )

    print(
        f"MSE  : {mse:.6f}"
    )

    print(
        f"RMSE : {rmse:.6f}"
    )

    print(
        f"R2   : {r2:.6f}"
    )

    metrics = pd.DataFrame({

        "Metric": [
            "MAE",
            "MSE",
            "RMSE",
            "R2"
        ],

        "Value": [
            mae,
            mse,
            rmse,
            r2
        ]
    })

    metrics.to_csv(
        METRICS_FILE,
        index=False
    )

    print(
        "\nEvaluation Metrics Saved:"
    )

    print(
        METRICS_FILE
    )

    return {
        "MAE": mae,
        "MSE": mse,
        "RMSE": rmse,
        "R2": r2
    }


# ==========================================================
# Save Predictions
# ==========================================================

def save_predictions(
    y_test,
    predictions
):

    print(
        "\n" + "=" * 70
    )

    print(
        "SAVING PREDICTIONS"
    )

    print(
        "=" * 70
    )

    prediction_df = pd.DataFrame({

        "Actual": y_test.to_numpy(
            dtype=np.float32
        ),

        "Predicted": predictions
    })

    prediction_df[
        "Residual"
    ] = (
        prediction_df["Actual"]
        -
        prediction_df["Predicted"]
    )

    prediction_df.to_csv(
        PREDICTIONS_FILE,
        index=False
    )

    print(
        "\nPredictions Saved:"
    )

    print(
        PREDICTIONS_FILE
    )

    return prediction_df


# ==========================================================
# Residual Analysis
# ==========================================================

def residual_analysis(
    prediction_df
):

    print(
        "\n" + "=" * 70
    )

    print(
        "RESIDUAL ANALYSIS"
    )

    print(
        "=" * 70
    )

    residual = (
        prediction_df["Residual"]
    )

    mean_residual = residual.mean()

    std_residual = residual.std()

    min_residual = residual.min()

    max_residual = residual.max()

    print(
        f"\nMean Residual : "
        f"{mean_residual:.6f}"
    )

    print(
        f"Residual Std  : "
        f"{std_residual:.6f}"
    )

    print(
        f"Minimum Residual : "
        f"{min_residual:.6f}"
    )

    print(
        f"Maximum Residual : "
        f"{max_residual:.6f}"
    )

    residual_df = pd.DataFrame({

        "Statistic": [
            "Mean Residual",
            "Residual Std",
            "Minimum Residual",
            "Maximum Residual"
        ],

        "Value": [
            mean_residual,
            std_residual,
            min_residual,
            max_residual
        ]
    })

    residual_df.to_csv(
        RESIDUAL_FILE,
        index=False
    )

    print(
        "\nResidual Analysis Saved:"
    )

    print(
        RESIDUAL_FILE
    )


# ==========================================================
# Plot Actual vs Predicted
# ==========================================================

def plot_actual_vs_predicted(
    prediction_df
):

    print(
        "\nGenerating Actual vs Predicted plot..."
    )

    # Use a sample for plotting
    sample_size = min(
        20000,
        len(prediction_df)
    )

    sample = prediction_df.iloc[
        :sample_size
    ]

    plt.figure(
        figsize=(12, 6)
    )

    plt.plot(
        sample["Actual"].to_numpy(),
        label="Actual"
    )

    plt.plot(
        sample["Predicted"].to_numpy(),
        label="Predicted"
    )

    plt.xlabel(
        "Test Sample"
    )

    plt.ylabel(
        "Solar Generation"
    )

    plt.title(
        "Actual vs Predicted Solar Generation"
    )

    plt.legend()

    plt.tight_layout()

    file = os.path.join(
        PLOT_PATH,
        "actual_vs_predicted.png"
    )

    plt.savefig(
        file,
        dpi=150
    )

    plt.close()

    print(
        "Saved:",
        file
    )


# ==========================================================
# Plot Residuals
# ==========================================================

def plot_residuals(
    prediction_df
):

    print(
        "\nGenerating Residual plot..."
    )

    sample_size = min(
        20000,
        len(prediction_df)
    )

    sample = prediction_df.iloc[
        :sample_size
    ]

    plt.figure(
        figsize=(12, 6)
    )

    plt.scatter(
        sample["Predicted"],
        sample["Residual"],
        s=5,
        alpha=0.4
    )

    plt.axhline(
        y=0,
        linestyle="--"
    )

    plt.xlabel(
        "Predicted Solar Generation"
    )

    plt.ylabel(
        "Residual"
    )

    plt.title(
        "Residual Analysis"
    )

    plt.tight_layout()

    file = os.path.join(
        PLOT_PATH,
        "residual_plot.png"
    )

    plt.savefig(
        file,
        dpi=150
    )

    plt.close()

    print(
        "Saved:",
        file
    )


# ==========================================================
# Plot Error Distribution
# ==========================================================

def plot_error_distribution(
    prediction_df
):

    print(
        "\nGenerating Error Distribution plot..."
    )

    residual = prediction_df[
        "Residual"
    ].to_numpy()

    plt.figure(
        figsize=(12, 6)
    )

    plt.hist(
        residual,
        bins=100
    )

    plt.xlabel(
        "Prediction Error"
    )

    plt.ylabel(
        "Frequency"
    )

    plt.title(
        "Prediction Error Distribution"
    )

    plt.tight_layout()

    file = os.path.join(
        PLOT_PATH,
        "error_distribution.png"
    )

    plt.savefig(
        file,
        dpi=150
    )

    plt.close()

    print(
        "Saved:",
        file
    )


# ==========================================================
# Plot Regression Comparison
# ==========================================================

def plot_regression(
    prediction_df
):

    print(
        "\nGenerating Regression plot..."
    )

    sample_size = min(
        30000,
        len(prediction_df)
    )

    sample = prediction_df.sample(
        n=sample_size,
        random_state=42
    )

    actual = sample[
        "Actual"
    ].to_numpy()

    predicted = sample[
        "Predicted"
    ].to_numpy()

    plt.figure(
        figsize=(8, 8)
    )

    plt.scatter(
        actual,
        predicted,
        s=5,
        alpha=0.3
    )

    minimum = min(
        actual.min(),
        predicted.min()
    )

    maximum = max(
        actual.max(),
        predicted.max()
    )

    plt.plot(
        [minimum, maximum],
        [minimum, maximum],
        linestyle="--"
    )

    plt.xlabel(
        "Actual Solar Generation"
    )

    plt.ylabel(
        "Predicted Solar Generation"
    )

    plt.title(
        "Actual vs Predicted Regression"
    )

    plt.tight_layout()

    file = os.path.join(
        PLOT_PATH,
        "regression_plot.png"
    )

    plt.savefig(
        file,
        dpi=150
    )

    plt.close()

    print(
        "Saved:",
        file
    )


# ==========================================================
# Evaluation Summary
# ==========================================================

def save_summary(
    metrics,
    prediction_time
):

    print(
        "\n" + "=" * 70
    )

    print(
        "SAVING EVALUATION SUMMARY"
    )

    print(
        "=" * 70
    )

    summary = f"""

AI-Based Solar Power Generation Prediction
Module 7 : Model Evaluation

==================================================

MODEL
==================================================

Random Forest

==================================================

PERFORMANCE
==================================================

MAE  : {metrics["MAE"]:.6f}

MSE  : {metrics["MSE"]:.6f}

RMSE : {metrics["RMSE"]:.6f}

R2   : {metrics["R2"]:.6f}

==================================================

PREDICTION TIME
==================================================

{prediction_time:.2f} seconds

==================================================

MODEL
==================================================

{BEST_MODEL_FILE}

==================================================

EVALUATION REPORT
==================================================

{EVALUATION_PATH}

==================================================

PLOTS
==================================================

{PLOT_PATH}

"""

    with open(
        SUMMARY_FILE,
        "w",
        encoding="utf-8"
    ) as file:

        file.write(
            summary
        )

    print(
        "Evaluation Summary Saved:"
    )

    print(
        SUMMARY_FILE
    )


# ==========================================================
# Final Summary
# ==========================================================

def final_summary(
    metrics
):

    print(
        "\n" + "=" * 70
    )

    print(
        "FINAL MODEL EVALUATION SUMMARY"
    )

    print(
        "=" * 70
    )

    print(
        "\nModel : Random Forest"
    )

    print(
        f"MAE   : "
        f"{metrics['MAE']:.6f}"
    )

    print(
        f"MSE   : "
        f"{metrics['MSE']:.6f}"
    )

    print(
        f"RMSE  : "
        f"{metrics['RMSE']:.6f}"
    )

    print(
        f"R2    : "
        f"{metrics['R2']:.6f}"
    )

    print(
        "\nEvaluation Reports:"
    )

    print(
        EVALUATION_PATH
    )

    print(
        "\nPlots:"
    )

    print(
        PLOT_PATH
    )

    print(
        "\nModule 7 Completed Successfully"
    )


# ==========================================================
# Main
# ==========================================================

def main():

    print(
        "=" * 70
    )

    print(
        "AI-Based Solar Power Generation Prediction"
    )

    print(
        "Module 7 : Model Evaluation"
    )

    print(
        "Memory Optimized Version"
    )

    print(
        "=" * 70
    )

    try:

        # --------------------------------------------------
        # Load Test Data
        # --------------------------------------------------

        X_test, y_test = (
            load_test_data()
        )

        # --------------------------------------------------
        # Prepare
        # --------------------------------------------------

        X_test, y_test = (
            prepare_test_data(
                X_test,
                y_test
            )
        )

        # --------------------------------------------------
        # Validate
        # --------------------------------------------------

        validate_test_data(
            X_test,
            y_test
        )

        # --------------------------------------------------
        # Load Model
        # --------------------------------------------------

        model = load_model()

        # --------------------------------------------------
        # Prediction
        # --------------------------------------------------

        predictions, prediction_time = (
            generate_predictions(
                model,
                X_test
            )
        )

        # --------------------------------------------------
        # Metrics
        # --------------------------------------------------

        metrics = calculate_metrics(
            y_test,
            predictions
        )

        # --------------------------------------------------
        # Save Predictions
        # --------------------------------------------------

        prediction_df = save_predictions(
            y_test,
            predictions
        )

        # --------------------------------------------------
        # Residual Analysis
        # --------------------------------------------------

        residual_analysis(
            prediction_df
        )

        # --------------------------------------------------
        # Plots
        # --------------------------------------------------

        plot_actual_vs_predicted(
            prediction_df
        )

        plot_residuals(
            prediction_df
        )

        plot_error_distribution(
            prediction_df
        )

        plot_regression(
            prediction_df
        )

        # --------------------------------------------------
        # Summary
        # --------------------------------------------------

        save_summary(
            metrics,
            prediction_time
        )

        final_summary(
            metrics
        )

        # --------------------------------------------------
        # Cleanup
        # --------------------------------------------------

        del model
        del X_test
        del y_test
        del predictions
        del prediction_df

        gc.collect()

    except Exception as error:

        print(
            "\n" + "=" * 70
        )

        print(
            "MODULE 7 FAILED"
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
# Execute
# ==========================================================

if __name__ == "__main__":

    main()