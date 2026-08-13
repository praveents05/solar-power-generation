# ==========================================================
# AI-Based Solar Power Generation Prediction
# Module 6 : Model Training
# Memory Optimized Version
# ==========================================================

import os
import gc
import time
import joblib
import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestRegressor

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)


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

MODEL_REPORT_PATH = os.path.join(
    REPORT_PATH,
    "model_training"
)


os.makedirs(
    MODEL_PATH,
    exist_ok=True
)

os.makedirs(
    MODEL_REPORT_PATH,
    exist_ok=True
)


# ==========================================================
# Dataset Paths
# ==========================================================

X_TRAIN_FILE = os.path.join(
    FEATURE_PATH,
    "X_train.csv"
)

X_TEST_FILE = os.path.join(
    FEATURE_PATH,
    "X_test.csv"
)

Y_TRAIN_FILE = os.path.join(
    FEATURE_PATH,
    "y_train.csv"
)

Y_TEST_FILE = os.path.join(
    FEATURE_PATH,
    "y_test.csv"
)


# ==========================================================
# Model Paths
# ==========================================================

RANDOM_FOREST_MODEL = os.path.join(
    MODEL_PATH,
    "random_forest_model.joblib"
)

BEST_MODEL_FILE = os.path.join(
    MODEL_PATH,
    "best_model.joblib"
)


# ==========================================================
# Report Paths
# ==========================================================

RESULTS_FILE = os.path.join(
    MODEL_REPORT_PATH,
    "model_training_results.csv"
)

FEATURE_IMPORTANCE_FILE = os.path.join(
    REPORT_PATH,
    "feature_importance.csv"
)


# ==========================================================
# Model Configuration
# ==========================================================

N_ESTIMATORS = 30

MAX_DEPTH = 20

MIN_SAMPLES_SPLIT = 2

MIN_SAMPLES_LEAF = 2

MAX_FEATURES = "sqrt"

N_JOBS = 2

RANDOM_STATE = 42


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


TARGET = "SolarGeneration"


# ==========================================================
# Load Data
# ==========================================================

def load_data():

    print("\n" + "=" * 70)
    print("LOADING TRAINING AND TESTING DATA")
    print("=" * 70)

    required_files = [
        X_TRAIN_FILE,
        X_TEST_FILE,
        Y_TRAIN_FILE,
        Y_TEST_FILE
    ]

    for file in required_files:

        if not os.path.exists(file):

            raise FileNotFoundError(
                f"\nRequired file not found:\n{file}"
            )

    # ------------------------------------------------------
    # X Train
    # ------------------------------------------------------

    print("\nLoading X_train...")

    X_train = pd.read_csv(
        X_TRAIN_FILE
    )

    print("X_train Loaded")
    print("Shape :", X_train.shape)

    print(
        f"Memory : "
        f"{X_train.memory_usage(deep=True).sum() / (1024 ** 2):.2f} MB"
    )

    # ------------------------------------------------------
    # X Test
    # ------------------------------------------------------

    print("\nLoading X_test...")

    X_test = pd.read_csv(
        X_TEST_FILE
    )

    print("X_test Loaded")
    print("Shape :", X_test.shape)

    print(
        f"Memory : "
        f"{X_test.memory_usage(deep=True).sum() / (1024 ** 2):.2f} MB"
    )

    # ------------------------------------------------------
    # y Train
    # ------------------------------------------------------

    print("\nLoading y_train...")

    y_train = pd.read_csv(
        Y_TRAIN_FILE
    )

    print("y_train Loaded")
    print("Shape :", y_train.shape)

    # ------------------------------------------------------
    # y Test
    # ------------------------------------------------------

    print("\nLoading y_test...")

    y_test = pd.read_csv(
        Y_TEST_FILE
    )

    print("y_test Loaded")
    print("Shape :", y_test.shape)

    print(
        "\nData Loading Completed Successfully"
    )

    return (
        X_train,
        X_test,
        y_train,
        y_test
    )


# ==========================================================
# Prepare Features
# ==========================================================

def prepare_features(
    X_train,
    X_test,
    y_train,
    y_test
):

    print("\n" + "=" * 70)
    print("PREPARING FEATURES")
    print("=" * 70)

    print("\nChecking Data Types...")

    # ------------------------------------------------------
    # Check Features
    # ------------------------------------------------------

    missing_train = [
        col for col in FEATURES
        if col not in X_train.columns
    ]

    missing_test = [
        col for col in FEATURES
        if col not in X_test.columns
    ]

    if missing_train:

        raise ValueError(
            f"Missing features in X_train: "
            f"{missing_train}"
        )

    if missing_test:

        raise ValueError(
            f"Missing features in X_test: "
            f"{missing_test}"
        )

    # ------------------------------------------------------
    # Select Features
    # ------------------------------------------------------

    X_train = X_train[
        FEATURES
    ].copy()

    X_test = X_test[
        FEATURES
    ].copy()

    # ------------------------------------------------------
    # Convert target
    # ------------------------------------------------------

    if isinstance(
        y_train,
        pd.DataFrame
    ):

        y_train = y_train.iloc[:, 0]

    if isinstance(
        y_test,
        pd.DataFrame
    ):

        y_test = y_test.iloc[:, 0]

    # ------------------------------------------------------
    # Convert Features
    # ------------------------------------------------------

    for column in FEATURES:

        X_train[column] = pd.to_numeric(
            X_train[column],
            errors="coerce"
        )

        X_test[column] = pd.to_numeric(
            X_test[column],
            errors="coerce"
        )

    y_train = pd.to_numeric(
        y_train,
        errors="coerce"
    )

    y_test = pd.to_numeric(
        y_test,
        errors="coerce"
    )

    # ------------------------------------------------------
    # Replace Infinite
    # ------------------------------------------------------

    X_train.replace(
        [np.inf, -np.inf],
        np.nan,
        inplace=True
    )

    X_test.replace(
        [np.inf, -np.inf],
        np.nan,
        inplace=True
    )

    y_train.replace(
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
    # Fill Missing Features
    # ------------------------------------------------------

    for column in FEATURES:

        median_value = X_train[
            column
        ].median()

        X_train[column] = (
            X_train[column]
            .fillna(median_value)
        )

        X_test[column] = (
            X_test[column]
            .fillna(median_value)
        )

    # ------------------------------------------------------
    # Remove Missing Targets
    # ------------------------------------------------------

    valid_train = (
        ~y_train.isnull()
    )

    X_train = X_train.loc[
        valid_train
    ].reset_index(drop=True)

    y_train = y_train.loc[
        valid_train
    ].reset_index(drop=True)

    valid_test = (
        ~y_test.isnull()
    )

    X_test = X_test.loc[
        valid_test
    ].reset_index(drop=True)

    y_test = y_test.loc[
        valid_test
    ].reset_index(drop=True)

    # ------------------------------------------------------
    # Convert to float32
    # ------------------------------------------------------

    print(
        "\nConverting features to float32..."
    )

    X_train = X_train.astype(
        np.float32
    )

    X_test = X_test.astype(
        np.float32
    )

    y_train = y_train.astype(
        np.float32
    )

    y_test = y_test.astype(
        np.float32
    )

    print(
        "\nFeature Preparation Completed"
    )

    print(
        "\nFinal X_train Shape:"
    )

    print(
        X_train.shape
    )

    print(
        "\nFinal X_test Shape:"
    )

    print(
        X_test.shape
    )

    print(
        "\nX_train Memory : "
        f"{X_train.memory_usage(deep=True).sum() / (1024 ** 2):.2f} MB"
    )

    print(
        "X_test Memory  : "
        f"{X_test.memory_usage(deep=True).sum() / (1024 ** 2):.2f} MB"
    )

    print(
        "\nFeatures Used:"
    )

    for index, feature in enumerate(
        FEATURES,
        start=1
    ):

        print(
            f"{index:02d}. {feature}"
        )

    return (
        X_train,
        X_test,
        y_train,
        y_test
    )


# ==========================================================
# Validate Data
# ==========================================================

def validate_data(
    X_train,
    X_test,
    y_train,
    y_test
):

    print("\n" + "=" * 70)
    print("DATA VALIDATION")
    print("=" * 70)

    train_missing = (
        X_train.isnull()
        .sum()
        .sum()
    )

    test_missing = (
        X_test.isnull()
        .sum()
        .sum()
    )

    y_train_missing = (
        y_train.isnull()
        .sum()
    )

    y_test_missing = (
        y_test.isnull()
        .sum()
    )

    print(
        "\nMissing Values in X_train :",
        train_missing
    )

    print(
        "Missing Values in X_test  :",
        test_missing
    )

    print(
        "Missing Values in y_train :",
        y_train_missing
    )

    print(
        "Missing Values in y_test  :",
        y_test_missing
    )

    train_inf = np.isinf(
        X_train.to_numpy()
    ).sum()

    test_inf = np.isinf(
        X_test.to_numpy()
    ).sum()

    y_train_inf = np.isinf(
        y_train.to_numpy()
    ).sum()

    y_test_inf = np.isinf(
        y_test.to_numpy()
    ).sum()

    print(
        "\nInfinite Values in X_train :",
        train_inf
    )

    print(
        "Infinite Values in X_test  :",
        test_inf
    )

    print(
        "Infinite Values in y_train :",
        y_train_inf
    )

    print(
        "Infinite Values in y_test  :",
        y_test_inf
    )

    print(
        "\nTraining Rows :",
        len(X_train)
    )

    print(
        "Testing Rows  :",
        len(X_test)
    )

    print(
        "\nNumber of Features :",
        len(FEATURES)
    )

    if train_missing != 0:
        raise ValueError(
            "X_train contains missing values."
        )

    if test_missing != 0:
        raise ValueError(
            "X_test contains missing values."
        )

    if y_train_missing != 0:
        raise ValueError(
            "y_train contains missing values."
        )

    if y_test_missing != 0:
        raise ValueError(
            "y_test contains missing values."
        )

    if train_inf != 0:
        raise ValueError(
            "X_train contains infinite values."
        )

    if test_inf != 0:
        raise ValueError(
            "X_test contains infinite values."
        )

    print(
        "\nData Validation Completed Successfully"
    )


# ==========================================================
# Train Random Forest
# ==========================================================

def train_random_forest(
    X_train,
    y_train,
    X_test,
    y_test
):

    print("\n" + "=" * 70)
    print("TRAINING MEMORY-OPTIMIZED RANDOM FOREST")
    print("=" * 70)

    print(
        "\nInitializing Random Forest..."
    )

    print(
        f"Trees Used   : {N_ESTIMATORS}"
    )

    print(
        f"Max Depth    : {MAX_DEPTH}"
    )

    print(
        f"Workers Used : {N_JOBS}"
    )

    print(
        f"Min Leaf     : {MIN_SAMPLES_LEAF}"
    )

    model = RandomForestRegressor(

        n_estimators=N_ESTIMATORS,

        max_depth=MAX_DEPTH,

        min_samples_split=MIN_SAMPLES_SPLIT,

        min_samples_leaf=MIN_SAMPLES_LEAF,

        max_features=MAX_FEATURES,

        n_jobs=N_JOBS,

        random_state=RANDOM_STATE
    )

    print(
        "\nTraining Random Forest..."
    )

    print(
        "This may take several minutes."
    )

    start_time = time.time()

    model.fit(
        X_train,
        y_train
    )

    training_time = (
        time.time() - start_time
    )

    print(
        "\nRandom Forest Training Completed"
    )

    print(
        f"Training Time : "
        f"{training_time:.2f} seconds"
    )

    print(
        f"Training Time : "
        f"{training_time / 60:.2f} minutes"
    )

    # ------------------------------------------------------
    # Chunked Prediction
    # ------------------------------------------------------

    print(
        "\nEvaluating Random Forest..."
    )

    prediction_start = time.time()

    predictions = []

    chunk_size = 50000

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

        chunk_prediction = model.predict(
            X_test.iloc[start:end]
        )

        predictions.append(
            chunk_prediction
        )

    predictions = np.concatenate(
        predictions
    )

    prediction_time = (
        time.time() - prediction_start
    )

    # ------------------------------------------------------
    # Metrics
    # ------------------------------------------------------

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
        "\n" + "-" * 50
    )

    print(
        "RANDOM FOREST RESULTS"
    )

    print(
        "-" * 50
    )

    print(
        f"MAE  : {mae:.6f}"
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

    print(
        f"Prediction Time : "
        f"{prediction_time:.2f} seconds"
    )

    # ------------------------------------------------------
    # Save Model
    # ------------------------------------------------------

    print(
        "\nSaving Random Forest Model..."
    )

    joblib.dump(
        model,
        RANDOM_FOREST_MODEL,
        compress=3
    )

    print(
        "Random Forest Model Saved Successfully"
    )

    print(
        RANDOM_FOREST_MODEL
    )

    # ------------------------------------------------------
    # Save Best Model
    # ------------------------------------------------------

    print(
        "\nSaving Best Model..."
    )

    joblib.dump(
        model,
        BEST_MODEL_FILE,
        compress=3
    )

    print(
        "Best Model Saved Successfully"
    )

    print(
        BEST_MODEL_FILE
    )

    # ------------------------------------------------------
    # Save Results
    # ------------------------------------------------------

    results = pd.DataFrame({

        "Model": [
            "Random Forest"
        ],

        "MAE": [
            mae
        ],

        "MSE": [
            mse
        ],

        "RMSE": [
            rmse
        ],

        "R2": [
            r2
        ],

        "TrainingTime": [
            training_time
        ],

        "PredictionTime": [
            prediction_time
        ]
    })

    results.to_csv(
        RESULTS_FILE,
        index=False
    )

    print(
        "\nModel Results Saved:"
    )

    print(
        RESULTS_FILE
    )

    print(
        "\n" + results.to_string(
            index=False
        )
    )

    return {
        "Model": "Random Forest",
        "MAE": mae,
        "MSE": mse,
        "RMSE": rmse,
        "R2": r2,
        "TrainingTime": training_time,
        "PredictionTime": prediction_time,
        "model": model
    }


# ==========================================================
# Feature Importance
# ==========================================================

def save_feature_importance(
    model
):

    print(
        "\n" + "=" * 70
    )

    print(
        "FEATURE IMPORTANCE"
    )

    print(
        "=" * 70
    )

    importance = (
        model.feature_importances_
    )

    feature_importance = pd.DataFrame({

        "Feature": FEATURES,

        "Importance": importance
    })

    feature_importance = (
        feature_importance
        .sort_values(
            by="Importance",
            ascending=False
        )
        .reset_index(drop=True)
    )

    print(
        "\nTop 15 Important Features:"
    )

    print(
        feature_importance
        .head(15)
        .to_string(
            index=False
        )
    )

    feature_importance.to_csv(
        FEATURE_IMPORTANCE_FILE,
        index=False
    )

    print(
        "\nFeature Importance Saved Successfully"
    )

    print(
        FEATURE_IMPORTANCE_FILE
    )


# ==========================================================
# Cleanup
# ==========================================================

def cleanup_memory(
    *objects
):

    for obj in objects:

        del obj

    gc.collect()


# ==========================================================
# Final Summary
# ==========================================================

def final_summary(
    X_train,
    X_test,
    result
):

    print(
        "\n" + "=" * 70
    )

    print(
        "FINAL MODEL TRAINING SUMMARY"
    )

    print(
        "=" * 70
    )

    print(
        "\nTraining Samples :",
        len(X_train)
    )

    print(
        "Testing Samples  :",
        len(X_test)
    )

    print(
        "Features Used    :",
        len(FEATURES)
    )

    print(
        "\nModel :",
        result["Model"]
    )

    print(
        f"MAE   : "
        f"{result['MAE']:.6f}"
    )

    print(
        f"RMSE  : "
        f"{result['RMSE']:.6f}"
    )

    print(
        f"R2    : "
        f"{result['R2']:.6f}"
    )

    print(
        "\nModels Saved In:"
    )

    print(
        MODEL_PATH
    )

    print(
        "\nReports Saved In:"
    )

    print(
        REPORT_PATH
    )

    print(
        "\nBest Model:"
    )

    print(
        BEST_MODEL_FILE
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
        "Module 6 : Model Training"
    )

    print(
        "Memory Optimized Version"
    )

    print(
        "=" * 70
    )

    try:

        # --------------------------------------------------
        # Load
        # --------------------------------------------------

        (
            X_train,
            X_test,
            y_train,
            y_test
        ) = load_data()

        # --------------------------------------------------
        # Prepare
        # --------------------------------------------------

        (
            X_train,
            X_test,
            y_train,
            y_test
        ) = prepare_features(
            X_train,
            X_test,
            y_train,
            y_test
        )

        # --------------------------------------------------
        # Validate
        # --------------------------------------------------

        validate_data(
            X_train,
            X_test,
            y_train,
            y_test
        )

        # --------------------------------------------------
        # Train
        # --------------------------------------------------

        result = train_random_forest(
            X_train,
            y_train,
            X_test,
            y_test
        )

        # --------------------------------------------------
        # Feature Importance
        # --------------------------------------------------

        save_feature_importance(
            result["model"]
        )

        # --------------------------------------------------
        # Final Summary
        # --------------------------------------------------

        final_summary(
            X_train,
            X_test,
            result
        )

        print(
            "\n" + "=" * 70
        )

        print(
            "Module 6 Completed Successfully"
        )

        print(
            "=" * 70
        )

        # --------------------------------------------------
        # Cleanup
        # --------------------------------------------------

        del result

        gc.collect()

    except Exception as error:

        print(
            "\n" + "=" * 70
        )

        print(
            "MODULE 6 FAILED"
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