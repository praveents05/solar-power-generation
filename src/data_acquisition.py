
# Import Libraries
import os
import pandas as pd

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

GENERATION_FILE = os.path.join(RAW_DATA_PATH, "Solar_Energy_Generation.csv")
WEATHER_FILE = os.path.join(RAW_DATA_PATH, "Weather_Data_reordered_all.csv")
SITE_FILE = os.path.join(RAW_DATA_PATH, "Solar_Site_Details.csv")
MONTHLY_FILE = os.path.join(RAW_DATA_PATH, "Monthly_Summary_Solar.csv")


# ----------------------------------------------------------
# Function : Load Dataset
# ----------------------------------------------------------
def load_dataset(file_path, dataset_name):

    print("=" * 70)
    print(f"Loading {dataset_name} Dataset")
    print("=" * 70)

    df = pd.read_csv(file_path)

    print("Successfully Loaded")

    return df


# ----------------------------------------------------------
# Function : Dataset Information
# ----------------------------------------------------------
def dataset_information(df, dataset_name):

    print("\n" + "=" * 70)
    print(f"{dataset_name} Dataset Information")
    print("=" * 70)

    print("\nShape")
    print(df.shape)

    print("\nColumns")
    print(df.columns.tolist())

    print("\nData Types")
    print(df.dtypes)

    print("\nMissing Values")
    print(df.isnull().sum())

    print("\nDuplicate Records")
    print(df.duplicated().sum())

    print("\nFirst Five Rows")
    print(df.head())

    print("\nSummary Statistics")
    print(df.describe(include='all'))


# ----------------------------------------------------------
# Function : Dataset Summary
# ----------------------------------------------------------
def create_summary(generation_df,
                   weather_df,
                   site_df,
                   monthly_df):

    summary = pd.DataFrame({

        "Dataset": [
            "Solar Energy Generation",
            "Weather Data",
            "Solar Site Details",
            "Monthly Summary"
        ],

        "Rows": [
            generation_df.shape[0],
            weather_df.shape[0],
            site_df.shape[0],
            monthly_df.shape[0]
        ],

        "Columns": [
            generation_df.shape[1],
            weather_df.shape[1],
            site_df.shape[1],
            monthly_df.shape[1]
        ]

    })

    return summary


# ----------------------------------------------------------
# Main Function
# ----------------------------------------------------------
def main():

    print("\n")
    print("=" * 70)
    print("AI-Based Solar Power Generation Prediction")
    print("Module 1 : Data Acquisition")
    print("=" * 70)

    # Load datasets
    generation_df = load_dataset(
        GENERATION_FILE,
        "Solar Energy Generation"
    )

    weather_df = load_dataset(
        WEATHER_FILE,
        "Weather"
    )

    site_df = load_dataset(
        SITE_FILE,
        "Solar Site Details"
    )

    monthly_df = load_dataset(
        MONTHLY_FILE,
        "Monthly Summary"
    )

    # Display Information
    dataset_information(
        generation_df,
        "Solar Energy Generation"
    )

    dataset_information(
        weather_df,
        "Weather"
    )

    dataset_information(
        site_df,
        "Solar Site Details"
    )

    dataset_information(
        monthly_df,
        "Monthly Summary"
    )

    # Dataset Summary
    print("\n")
    print("=" * 70)
    print("Overall Dataset Summary")
    print("=" * 70)

    summary = create_summary(
        generation_df,
        weather_df,
        site_df,
        monthly_df
    )

    print(summary)

    print("\n")
    print("=" * 70)
    print("Data Acquisition Completed Successfully")
    print("=" * 70)


# ----------------------------------------------------------
# Execute Program
# ----------------------------------------------------------
if __name__ == "__main__":
    main()