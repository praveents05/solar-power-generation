# ==========================================================
# AI-Based Solar Power Generation Prediction
# Module 4 : Feature Engineering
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
    os.path.dirname(
        os.path.abspath(__file__)
    )
)

PROCESSED_PATH = os.path.join(
    BASE_DIR,
    "data",
    "processed"
)

FEATURE_PATH = os.path.join(
    BASE_DIR,
    "data",
    "features"
)

os.makedirs(
    FEATURE_PATH,
    exist_ok=True
)

# ----------------------------------------------------------
# Input Dataset
# ----------------------------------------------------------

DATA_FILE = os.path.join(
    PROCESSED_PATH,
    "cleaned_dataset.csv"
)

# ----------------------------------------------------------
# Output Dataset
# ----------------------------------------------------------

OUTPUT_FILE = os.path.join(
    FEATURE_PATH,
    "feature_dataset.csv"
)


# ==========================================================
# Load Dataset
# ==========================================================

def load_dataset():

    print("\nLoading Clean Dataset...\n")

    df = pd.read_csv(
        DATA_FILE,
        parse_dates=["Timestamp"]
    )

    print("Dataset Loaded Successfully")
    print("Shape :", df.shape)

    return df


# ==========================================================
# Sort Dataset
# ==========================================================

def sort_dataset(df):

    print("\nSorting Dataset...")

    df = df.sort_values(
        by=[
            "CampusKey",
            "SiteKey",
            "Timestamp"
        ]
    )

    df.reset_index(
        drop=True,
        inplace=True
    )

    print("Dataset Sorted Successfully")

    return df


# ==========================================================
# Create Cyclic Time Features
# ==========================================================

def create_cyclic_features(df):

    print("\nCreating Cyclic Time Features...")

    # ------------------------------------------------------
    # Hour Cyclic Features
    # ------------------------------------------------------

    df["Hour_sin"] = np.sin(
        2 * np.pi * df["Hour"] / 24
    )

    df["Hour_cos"] = np.cos(
        2 * np.pi * df["Hour"] / 24
    )

    # ------------------------------------------------------
    # Month Cyclic Features
    # ------------------------------------------------------

    df["Month_sin"] = np.sin(
        2 * np.pi * df["Month"] / 12
    )

    df["Month_cos"] = np.cos(
        2 * np.pi * df["Month"] / 12
    )

    print("Cyclic Features Created Successfully")

    return df


# ==========================================================
# Encode Day Of Week
# ==========================================================

def encode_dayofweek(df):

    print("\nEncoding DayOfWeek...")

    mapping = {
        "Monday": 0,
        "Tuesday": 1,
        "Wednesday": 2,
        "Thursday": 3,
        "Friday": 4,
        "Saturday": 5,
        "Sunday": 6
    }

    df["DayOfWeekEncoded"] = (
        df["DayOfWeek"].map(mapping)
    )

    print("DayOfWeek Encoded Successfully")

    return df


# ==========================================================
# Create Day / Night Feature
# ==========================================================

def create_day_night_feature(df):

    print("\nCreating DayNight Feature...")

    df["DayNight"] = np.where(
        (df["Hour"] >= 6) &
        (df["Hour"] <= 18),
        1,
        0
    )

    print("DayNight Feature Created Successfully")

    return df


# ==========================================================
# Create Lag Features
# ==========================================================

def create_lag_features(df):

    print("\nCreating Lag Features...")

    group_columns = [
        "CampusKey",
        "SiteKey"
    ]

    solar_generation = (
        df.groupby(group_columns)[
            "SolarGeneration"
        ]
    )

    # ------------------------------------------------------
    # Previous 15 Minutes
    # ------------------------------------------------------

    df["Lag_15min"] = (
        solar_generation.shift(1)
    )

    # ------------------------------------------------------
    # Previous 30 Minutes
    # ------------------------------------------------------

    df["Lag_30min"] = (
        solar_generation.shift(2)
    )

    # ------------------------------------------------------
    # Previous 45 Minutes
    # ------------------------------------------------------

    df["Lag_45min"] = (
        solar_generation.shift(3)
    )

    # ------------------------------------------------------
    # Previous 1 Hour
    # ------------------------------------------------------

    df["Lag_1Hour"] = (
        solar_generation.shift(4)
    )

    print("Lag Features Created Successfully")

    return df


# ==========================================================
# Handle Lag Missing Values
# ==========================================================

def handle_lag_missing(df):

    print("\nHandling Lag Feature Missing Values...")

    lag_columns = [
        "Lag_15min",
        "Lag_30min",
        "Lag_45min",
        "Lag_1Hour"
    ]

    df[lag_columns] = (
        df[lag_columns].fillna(0)
    )

    print("Lag Missing Values Filled Successfully")

    return df


# ==========================================================
# Lag Feature Summary
# ==========================================================

def lag_feature_summary(df):

    print("\n" + "=" * 60)
    print("LAG FEATURE SUMMARY")
    print("=" * 60)

    lag_columns = [
        "Lag_15min",
        "Lag_30min",
        "Lag_45min",
        "Lag_1Hour"
    ]

    print(
        df[lag_columns].head(10)
    )

    print("\nMissing Values:")

    print(
        df[lag_columns].isnull().sum()
    )


# ==========================================================
# Create Rolling Features
# ==========================================================

def create_rolling_features(df):

    print("\nCreating Rolling Features...")

    group_columns = [
        "CampusKey",
        "SiteKey"
    ]

    # ------------------------------------------------------
    # IMPORTANT:
    # Use only PREVIOUS Solar Generation values
    # to avoid data leakage.
    # ------------------------------------------------------

    previous_generation = (
        df.groupby(group_columns)[
            "SolarGeneration"
        ].shift(1)
    )

    # ------------------------------------------------------
    # 1 Hour Rolling Mean
    # 4 records = 1 hour
    # ------------------------------------------------------

    df["RollingMean_1Hour"] = (
        previous_generation
        .groupby(
            [
                df["CampusKey"],
                df["SiteKey"]
            ]
        )
        .rolling(
            window=4,
            min_periods=1
        )
        .mean()
        .reset_index(
            level=[0, 1],
            drop=True
        )
    )

    # ------------------------------------------------------
    # 3 Hour Rolling Mean
    # 12 records = 3 hours
    # ------------------------------------------------------

    df["RollingMean_3Hour"] = (
        previous_generation
        .groupby(
            [
                df["CampusKey"],
                df["SiteKey"]
            ]
        )
        .rolling(
            window=12,
            min_periods=1
        )
        .mean()
        .reset_index(
            level=[0, 1],
            drop=True
        )
    )

    # ------------------------------------------------------
    # 1 Hour Rolling Maximum
    # ------------------------------------------------------

    df["RollingMax_1Hour"] = (
        previous_generation
        .groupby(
            [
                df["CampusKey"],
                df["SiteKey"]
            ]
        )
        .rolling(
            window=4,
            min_periods=1
        )
        .max()
        .reset_index(
            level=[0, 1],
            drop=True
        )
    )

    # ------------------------------------------------------
    # 1 Hour Rolling Minimum
    # ------------------------------------------------------

    df["RollingMin_1Hour"] = (
        previous_generation
        .groupby(
            [
                df["CampusKey"],
                df["SiteKey"]
            ]
        )
        .rolling(
            window=4,
            min_periods=1
        )
        .min()
        .reset_index(
            level=[0, 1],
            drop=True
        )
    )

    # ------------------------------------------------------
    # 1 Hour Rolling Standard Deviation
    # ------------------------------------------------------

    df["RollingStd_1Hour"] = (
        previous_generation
        .groupby(
            [
                df["CampusKey"],
                df["SiteKey"]
            ]
        )
        .rolling(
            window=4,
            min_periods=1
        )
        .std()
        .reset_index(
            level=[0, 1],
            drop=True
        )
    )

    # ------------------------------------------------------
    # Handle Missing Values
    # ------------------------------------------------------

    rolling_columns = [
        "RollingMean_1Hour",
        "RollingMean_3Hour",
        "RollingMax_1Hour",
        "RollingMin_1Hour",
        "RollingStd_1Hour"
    ]

    df[rolling_columns] = (
        df[rolling_columns].fillna(0)
    )

    print(
        "Rolling Features Created Successfully"
    )

    return df


# ==========================================================
# Rolling Feature Summary
# ==========================================================

def rolling_feature_summary(df):

    print("\n" + "=" * 60)
    print("ROLLING FEATURE SUMMARY")
    print("=" * 60)

    rolling_columns = [
        "RollingMean_1Hour",
        "RollingMean_3Hour",
        "RollingMax_1Hour",
        "RollingMin_1Hour",
        "RollingStd_1Hour"
    ]

    print("\nFirst 10 Rows:")

    print(
        df[rolling_columns].head(10)
    )

    print("\nMissing Values:")

    print(
        df[rolling_columns].isnull().sum()
    )


# ==========================================================
# Feature Validation
# ==========================================================

def validate_features(df):

    print("\n" + "=" * 60)
    print("FEATURE VALIDATION")
    print("=" * 60)

    # ------------------------------------------------------
    # Missing Values
    # ------------------------------------------------------

    total_missing = (
        df.isnull().sum().sum()
    )

    print(
        "\nTotal Missing Values :",
        total_missing
    )

    # ------------------------------------------------------
    # Duplicate Rows
    # ------------------------------------------------------

    duplicate_rows = (
        df.duplicated().sum()
    )

    print(
        "Duplicate Rows :",
        duplicate_rows
    )

    # ------------------------------------------------------
    # Check DayOfWeek Encoding
    # ------------------------------------------------------

    invalid_day_encoding = (
        df["DayOfWeekEncoded"]
        .isnull()
        .sum()
    )

    print(
        "Invalid DayOfWeek Encoding :",
        invalid_day_encoding
    )

    # ------------------------------------------------------
    # Check Feature Columns
    # ------------------------------------------------------

    expected_features = [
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

    missing_features = [
        col
        for col in expected_features
        if col not in df.columns
    ]

    print(
        "Missing Feature Columns :",
        len(missing_features)
    )

    if missing_features:
        print(
            "Missing:",
            missing_features
        )

    # ------------------------------------------------------
    # Final Status
    # ------------------------------------------------------

    if (
        total_missing == 0
        and duplicate_rows == 0
        and invalid_day_encoding == 0
        and len(missing_features) == 0
    ):
        print(
            "\nFeature Validation Completed Successfully"
        )

    else:
        print(
            "\nFeature Validation Completed With Warnings"
        )


# ==========================================================
# Dataset Information
# ==========================================================

def dataset_information(df):

    print("\n" + "=" * 60)
    print("FEATURE ENGINEERING SUMMARY")
    print("=" * 60)

    print("\nShape")

    print(
        df.shape
    )

    print("\nColumns")

    print(
        df.columns.tolist()
    )

    print("\nData Types")

    print(
        df.dtypes
    )

    print("\nFirst Five Rows")

    print(
        df.head()
    )


# ==========================================================
# Save Final Dataset
# ==========================================================

def save_dataset(df):

    print("\nSaving Final Feature Dataset...")

    df.to_csv(
        OUTPUT_FILE,
        index=False
    )

    print(
        "\nDataset Saved Successfully"
    )

    print(
        OUTPUT_FILE
    )


# ==========================================================
# Main Function
# ==========================================================

def main():

    print("=" * 70)
    print("AI-Based Solar Power Generation Prediction")
    print("Module 4 : Feature Engineering")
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
    # Part 1
    # Time-Based Features
    # ------------------------------------------------------

    df = create_cyclic_features(df)

    df = encode_dayofweek(df)

    df = create_day_night_feature(df)

    # ------------------------------------------------------
    # Part 2
    # Lag Features
    # ------------------------------------------------------

    df = create_lag_features(df)

    df = handle_lag_missing(df)

    lag_feature_summary(df)

    # ------------------------------------------------------
    # Part 3
    # Rolling Features
    # ------------------------------------------------------

    df = create_rolling_features(df)

    rolling_feature_summary(df)

    # ------------------------------------------------------
    # Validate Features
    # ------------------------------------------------------

    validate_features(df)

    # ------------------------------------------------------
    # Dataset Information
    # ------------------------------------------------------

    dataset_information(df)

    # ------------------------------------------------------
    # Save Final Dataset
    # ------------------------------------------------------

    save_dataset(df)

    # ------------------------------------------------------
    # Completion Message
    # ------------------------------------------------------

    print("\n" + "=" * 70)
    print("Feature Engineering Completed Successfully")
    print("=" * 70)


# ==========================================================
# Execute Program
# ==========================================================

if __name__ == "__main__":
    main()