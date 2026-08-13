# ==========================================================
# AI-Based Solar Power Generation Prediction
# Module 5 : Feature Selection & Dataset Preparation
# ==========================================================

import os
import pandas as pd
import numpy as np

# ----------------------------------------------------------
# Display Settings
# ----------------------------------------------------------

pd.set_option("display.max_columns", None)
pd.set_option("display.width", None)

# ----------------------------------------------------------
# Project Paths
# ----------------------------------------------------------

BASE_DIR = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

FEATURE_PATH = os.path.join(
    BASE_DIR,
    "data",
    "features"
)

TRAIN_PATH = os.path.join(
    BASE_DIR,
    "data",
    "train"
)

TEST_PATH = os.path.join(
    BASE_DIR,
    "data",
    "test"
)

REPORT_PATH = os.path.join(
    BASE_DIR,
    "reports"
)

os.makedirs(TRAIN_PATH, exist_ok=True)
os.makedirs(TEST_PATH, exist_ok=True)
os.makedirs(REPORT_PATH, exist_ok=True)

DATA_FILE = os.path.join(
    FEATURE_PATH,
    "feature_dataset.csv"
)

# ==========================================================
# Load Feature Dataset
# ==========================================================

def load_dataset():

    print("\nLoading Feature Dataset...\n")

    df = pd.read_csv(
        DATA_FILE,
        parse_dates=["Timestamp"]
    )

    print("Feature Dataset Loaded Successfully")
    print("Shape :", df.shape)

    return df


# ==========================================================
# Sort Dataset
# ==========================================================

def sort_dataset(df):

    print("\nSorting Dataset by Timestamp...")

    df = df.sort_values(
        by=["Timestamp", "CampusKey", "SiteKey"]
    ).reset_index(drop=True)

    print("Dataset Sorted Successfully")

    return df


# ==========================================================
# Feature Selection
# ==========================================================

def select_features(df):

    print("\n" + "=" * 70)
    print("FEATURE SELECTION")
    print("=" * 70)

    # ------------------------------------------------------
    # Target Variable
    # ------------------------------------------------------

    target = "SolarGeneration"

    # ------------------------------------------------------
    # Features selected for prediction
    # ------------------------------------------------------

    selected_features = [

        # Location
        "CampusKey",
        "SiteKey",

        # Weather Features
        "ApparentTemperature",
        "AirTemperature",
        "DewPointTemperature",
        "RelativeHumidity",
        "WindSpeed",
        "WindDirection",

        # Calendar Features
        "Year",
        "Month",
        "Day",
        "Hour",
        "Minute",
        "Week",
        "Quarter",
        "IsWeekend",

        # Cyclic Features
        "Hour_sin",
        "Hour_cos",
        "Month_sin",
        "Month_cos",

        # Encoded Features
        "DayOfWeekEncoded",
        "DayNight",

        # Lag Features
        "Lag_15min",
        "Lag_30min",
        "Lag_45min",
        "Lag_1Hour",

        # Rolling Features
        "RollingMean_1Hour",
        "RollingMean_3Hour",
        "RollingMax_1Hour",
        "RollingMin_1Hour",
        "RollingStd_1Hour"
    ]

    # ------------------------------------------------------
    # Check Feature Availability
    # ------------------------------------------------------

    missing_features = [
        feature
        for feature in selected_features
        if feature not in df.columns
    ]

    if missing_features:

        print("\nERROR: Missing Features")

        for feature in missing_features:
            print("-", feature)

        raise ValueError(
            "Some selected features are missing from dataset."
        )

    # ------------------------------------------------------
    # Create X and y
    # ------------------------------------------------------

    X = df[selected_features].copy()

    y = df[target].copy()

    print("\nTarget Variable:")
    print(target)

    print("\nNumber of Selected Features:")
    print(len(selected_features))

    print("\nSelected Features:")

    for i, feature in enumerate(
        selected_features,
        start=1
    ):
        print(f"{i:02d}. {feature}")

    print("\nX Shape :", X.shape)
    print("y Shape :", y.shape)

    return X, y, selected_features


# ==========================================================
# Feature Validation
# ==========================================================

def validate_features(X, y):

    print("\n" + "=" * 70)
    print("FEATURE VALIDATION")
    print("=" * 70)

    # ------------------------------------------------------
    # Missing Values
    # ------------------------------------------------------

    missing_X = X.isnull().sum().sum()
    missing_y = y.isnull().sum()

    print("\nMissing Values in X :", missing_X)
    print("Missing Values in y :", missing_y)

    # ------------------------------------------------------
    # Infinite Values
    # ------------------------------------------------------

    infinite_X = np.isinf(
        X.select_dtypes(include=np.number)
    ).sum().sum()

    infinite_y = np.isinf(y).sum()

    print("\nInfinite Values in X :", infinite_X)
    print("Infinite Values in y :", infinite_y)

    # ------------------------------------------------------
    # Duplicate Rows
    # ------------------------------------------------------

    duplicate_X = X.duplicated().sum()

    print("\nDuplicate Feature Rows :", duplicate_X)

    # ------------------------------------------------------
    # Target Statistics
    # ------------------------------------------------------

    print("\nTarget Variable Statistics")

    print("Mean   :", y.mean())
    print("Median :", y.median())
    print("Min    :", y.min())
    print("Max    :", y.max())
    print("Std    :", y.std())

    print("\nFeature Validation Completed Successfully")


# ==========================================================
# Time-Based Train/Test Split
# ==========================================================

def split_dataset(df, X, y):

    print("\n" + "=" * 70)
    print("TIME-BASED TRAIN / TEST SPLIT")
    print("=" * 70)

    # ------------------------------------------------------
    # 80% Training
    # 20% Testing
    # ------------------------------------------------------

    split_index = int(
        len(df) * 0.80
    )

    X_train = X.iloc[:split_index].copy()
    X_test = X.iloc[split_index:].copy()

    y_train = y.iloc[:split_index].copy()
    y_test = y.iloc[split_index:].copy()

    print("\nSplit Ratio")
    print("Training : 80%")
    print("Testing  : 20%")

    print("\nTraining Data")
    print("X_train :", X_train.shape)
    print("y_train :", y_train.shape)

    print("\nTesting Data")
    print("X_test :", X_test.shape)
    print("y_test :", y_test.shape)

    # ------------------------------------------------------
    # Display Date Ranges
    # ------------------------------------------------------

    train_start = df["Timestamp"].iloc[0]
    train_end = df["Timestamp"].iloc[
        split_index - 1
    ]

    test_start = df["Timestamp"].iloc[
        split_index
    ]

    test_end = df["Timestamp"].iloc[-1]

    print("\nTraining Time Range")
    print("Start :", train_start)
    print("End   :", train_end)

    print("\nTesting Time Range")
    print("Start :", test_start)
    print("End   :", test_end)

    return (
        X_train,
        X_test,
        y_train,
        y_test
    )


# ==========================================================
# Save Training and Testing Data
# ==========================================================

def save_datasets(
    X_train,
    X_test,
    y_train,
    y_test
):

    print("\n" + "=" * 70)
    print("SAVING TRAINING AND TESTING DATA")
    print("=" * 70)

    # ------------------------------------------------------
    # Training Data
    # ------------------------------------------------------

    X_train.to_csv(
        os.path.join(
            TRAIN_PATH,
            "X_train.csv"
        ),
        index=False
    )

    y_train.to_csv(
        os.path.join(
            TRAIN_PATH,
            "y_train.csv"
        ),
        index=False,
        header=["SolarGeneration"]
    )

    # ------------------------------------------------------
    # Testing Data
    # ------------------------------------------------------

    X_test.to_csv(
        os.path.join(
            TEST_PATH,
            "X_test.csv"
        ),
        index=False
    )

    y_test.to_csv(
        os.path.join(
            TEST_PATH,
            "y_test.csv"
        ),
        index=False,
        header=["SolarGeneration"]
    )

    print("\nTraining and Testing datasets saved successfully.")


# ==========================================================
# Save Feature List
# ==========================================================

def save_feature_list(selected_features):

    output = os.path.join(
        REPORT_PATH,
        "selected_features.txt"
    )

    with open(
        output,
        "w",
        encoding="utf-8"
    ) as file:

        file.write(
            "Selected Features for Solar Power Prediction\n"
        )

        file.write(
            "=" * 55 + "\n\n"
        )

        for i, feature in enumerate(
            selected_features,
            start=1
        ):

            file.write(
                f"{i:02d}. {feature}\n"
            )

    print("\nFeature List Saved Successfully")
    print(output)


# ==========================================================
# Dataset Summary
# ==========================================================

def dataset_summary(
    X_train,
    X_test,
    y_train,
    y_test
):

    print("\n" + "=" * 70)
    print("FINAL DATASET SUMMARY")
    print("=" * 70)

    print("\nTraining Features :", X_train.shape)
    print("Testing Features  :", X_test.shape)

    print("\nTraining Target :", y_train.shape)
    print("Testing Target  :", y_test.shape)

    print("\nTraining Target Mean :")
    print(y_train.mean())

    print("\nTesting Target Mean :")
    print(y_test.mean())

    print("\nTraining Target Maximum :")
    print(y_train.max())

    print("\nTesting Target Maximum :")
    print(y_test.max())


# ==========================================================
# Main Function
# ==========================================================

def main():

    print("=" * 70)
    print("AI-Based Solar Power Generation Prediction")
    print("Module 5 : Feature Selection & Dataset Preparation")
    print("=" * 70)

    # ------------------------------------------------------
    # Load Dataset
    # ------------------------------------------------------

    df = load_dataset()

    # ------------------------------------------------------
    # Sort Dataset
    # ------------------------------------------------------

    df = sort_dataset(df)

    # ------------------------------------------------------
    # Feature Selection
    # ------------------------------------------------------

    X, y, selected_features = select_features(df)

    # ------------------------------------------------------
    # Feature Validation
    # ------------------------------------------------------

    validate_features(X, y)

    # ------------------------------------------------------
    # Train/Test Split
    # ------------------------------------------------------

    (
        X_train,
        X_test,
        y_train,
        y_test
    ) = split_dataset(
        df,
        X,
        y
    )

    # ------------------------------------------------------
    # Save Datasets
    # ------------------------------------------------------

    save_datasets(
        X_train,
        X_test,
        y_train,
        y_test
    )

    # ------------------------------------------------------
    # Save Feature List
    # ------------------------------------------------------

    save_feature_list(
        selected_features
    )

    # ------------------------------------------------------
    # Final Summary
    # ------------------------------------------------------

    dataset_summary(
        X_train,
        X_test,
        y_train,
        y_test
    )

    print("\n" + "=" * 70)
    print("Module 5 Completed Successfully")
    print("=" * 70)


# ==========================================================
# Execute Program
# ==========================================================

if __name__ == "__main__":
    main()