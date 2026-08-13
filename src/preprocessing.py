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
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

RAW_DATA_PATH = os.path.join(BASE_DIR, "data", "raw")
PROCESSED_DATA_PATH = os.path.join(BASE_DIR, "data", "processed")

os.makedirs(PROCESSED_DATA_PATH, exist_ok=True)

GENERATION_FILE = os.path.join(RAW_DATA_PATH, "Solar_Energy_Generation.csv")
WEATHER_FILE = os.path.join(RAW_DATA_PATH, "Weather_Data_reordered_all.csv")

OUTPUT_FILE = os.path.join(PROCESSED_DATA_PATH, "cleaned_dataset.csv")


# ==========================================================
# Load Dataset
# ==========================================================

def load_datasets():

    print("\nLoading datasets...\n")

    generation_df = pd.read_csv(GENERATION_FILE)

    weather_df = pd.read_csv(WEATHER_FILE)

    print("Datasets Loaded Successfully")

    return generation_df, weather_df


# ==========================================================
# Convert Timestamp
# ==========================================================

def convert_timestamp(generation_df, weather_df):

    print("\nConverting Timestamp...\n")

    generation_df["Timestamp"] = pd.to_datetime(
        generation_df["Timestamp"]
    )

    weather_df["Timestamp"] = pd.to_datetime(
        weather_df["Timestamp"]
    )

    print("Timestamp Converted Successfully")

    return generation_df, weather_df


# ==========================================================
# Merge Dataset
# ==========================================================

def merge_datasets(generation_df, weather_df):

    print("\nMerging Datasets...\n")

    merged_df = pd.merge(
        generation_df,
        weather_df,
        on=["CampusKey", "Timestamp"],
        how="left"
    )

    print("Merge Completed Successfully")

    print("Merged Shape :", merged_df.shape)

    return merged_df


# ==========================================================
# Missing Value Report
# ==========================================================

def missing_value_report(df):

    print("\nMissing Value Report\n")

    missing = df.isnull().sum()

    percentage = (missing / len(df)) * 100

    report = pd.DataFrame({

        "Missing Values": missing,

        "Percentage": percentage.round(2)

    })

    print(report)

    return report


# ==========================================================
# Handle Missing Values
# ==========================================================

def handle_missing_values(df):

    print("\nHandling Missing Values...\n")

    # ------------------------------------------------------
    # Solar Generation
    # ------------------------------------------------------

    df["SolarGeneration"] = df["SolarGeneration"].fillna(0)

    # ------------------------------------------------------
    # Weather Columns
    # ------------------------------------------------------

    weather_columns = [

        "ApparentTemperature",
        "AirTemperature",
        "DewPointTemperature",
        "RelativeHumidity",
        "WindSpeed",
        "WindDirection"

    ]

    # Sort by Campus and Time
    df = df.sort_values(["CampusKey", "Timestamp"])

    # Interpolate within each campus
    df[weather_columns] = (
        df.groupby("CampusKey")[weather_columns]
          .transform(
              lambda x: x.interpolate(
                  method="linear",
                  limit_direction="both"
              )
          )
    )

    # Fill any remaining missing values using campus-wise median
    for col in weather_columns:
        df[col] = df.groupby("CampusKey")[col].transform(
            lambda x: x.fillna(x.median())
        )

    # Check remaining missing values
    print("\nRemaining Missing Values:\n")
    print(df[weather_columns + ["SolarGeneration"]].isnull().sum())

    print("\nMissing Values Handled Successfully")

    return df


# ==========================================================
# Remove Duplicate Records
# ==========================================================

def remove_duplicates(df):

    print("\nChecking Duplicate Records...\n")

    before = df.shape[0]

    df = df.drop_duplicates()

    after = df.shape[0]

    print("Duplicate Records Removed :", before - after)

    return df


# ==========================================================
# Create Datetime Features
# ==========================================================

def create_datetime_features(df):

    print("\nCreating Datetime Features...\n")

    df["Year"] = df["Timestamp"].dt.year

    df["Month"] = df["Timestamp"].dt.month

    df["Day"] = df["Timestamp"].dt.day

    df["Hour"] = df["Timestamp"].dt.hour

    df["Minute"] = df["Timestamp"].dt.minute

    df["DayOfWeek"] = df["Timestamp"].dt.day_name()

    df["Week"] = df["Timestamp"].dt.isocalendar().week.astype(int)

    df["Quarter"] = df["Timestamp"].dt.quarter

    df["IsWeekend"] = df["DayOfWeek"].isin(
        ["Saturday", "Sunday"]
    ).astype(int)

    print("Datetime Features Created Successfully")

    return df


# ==========================================================
# Dataset Information
# ==========================================================

def dataset_information(df):

    print("\nFinal Dataset Information\n")

    print("Shape :", df.shape)

    print("\nColumns")

    print(df.columns.tolist())

    print("\nData Types")

    print(df.dtypes)

    print("\nFirst Five Rows\n")

    print(df.head())




# ==========================================================
# Data Validation
# ==========================================================

def validate_dataset(df):

    print("\n" + "=" * 60)
    print("Data Validation Report")
    print("=" * 60)

    # Missing Values
    print("\nRemaining Missing Values:")
    print(df.isnull().sum().sum())

    # Duplicate Rows
    print("\nDuplicate Rows:")
    print(df.duplicated().sum())

    # Negative Solar Generation
    negative = (df["SolarGeneration"] < 0).sum()
    print("\nNegative Solar Generation Values:")
    print(negative)

    # Humidity Range Check
    invalid_humidity = (
        (df["RelativeHumidity"] < 0) |
        (df["RelativeHumidity"] > 100)
    ).sum()

    print("\nInvalid Humidity Values:")
    print(invalid_humidity)

    # Invalid Wind Speed
    invalid_wind = (df["WindSpeed"] < 0).sum()

    print("\nNegative Wind Speed Values:")
    print(invalid_wind)

    print("\nValidation Completed Successfully")




# ==========================================================
# Save Dataset
# ==========================================================

def save_dataset(df):

    print("\nSaving Clean Dataset...\n")

    df.to_csv(

        OUTPUT_FILE,

        index=False

    )

    print("Dataset Saved Successfully")

    print(OUTPUT_FILE)


# ==========================================================
# Main Function
# ==========================================================

def main():

    print("=" * 70)
    print("AI-Based Solar Power Generation Prediction")
    print("Module 2 : Data Preprocessing")
    print("=" * 70)

    # ------------------------------------------------------
    # Load Datasets
    # ------------------------------------------------------
    generation_df, weather_df = load_datasets()

    # ------------------------------------------------------
    # Convert Timestamp
    # ------------------------------------------------------
    generation_df, weather_df = convert_timestamp(
        generation_df,
        weather_df
    )

    # ------------------------------------------------------
    # Merge Datasets
    # ------------------------------------------------------
    merged_df = merge_datasets(
        generation_df,
        weather_df
    )

    # ------------------------------------------------------
    # Missing Value Report (Before Cleaning)
    # ------------------------------------------------------
    missing_value_report(merged_df)

    # ------------------------------------------------------
    # Handle Missing Values
    # ------------------------------------------------------
    merged_df = handle_missing_values(
        merged_df
    )

    # ------------------------------------------------------
    # Remove Duplicate Records
    # ------------------------------------------------------
    merged_df = remove_duplicates(
        merged_df
    )

    # ------------------------------------------------------
    # Create Datetime Features
    # ------------------------------------------------------
    merged_df = create_datetime_features(
        merged_df
    )

    # ------------------------------------------------------
    # Final Dataset Information
    # ------------------------------------------------------
    dataset_information(
        merged_df
    )

    # ------------------------------------------------------
    # Validate Dataset
    # ------------------------------------------------------
    validate_dataset(
        merged_df
    )

    # ------------------------------------------------------
    # Save Clean Dataset
    # ------------------------------------------------------
    save_dataset(
        merged_df
    )

    print("\n" + "=" * 70)
    print("Data Preprocessing Completed Successfully")
    print("=" * 70)


# ==========================================================
# Execute Program
# ==========================================================

if __name__ == "__main__":
    main()