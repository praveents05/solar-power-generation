# ==========================================================
# AI-Based Solar Power Generation Prediction
# Module 3 : Exploratory Data Analysis (Part 1)
# ==========================================================

import os
from statistics import correlation
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# ----------------------------------------------------------
# Display Settings
# ----------------------------------------------------------

pd.set_option("display.max_columns", None)
pd.set_option("display.width", None)

plt.style.use("ggplot")

# ----------------------------------------------------------
# Project Paths
# ----------------------------------------------------------

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

PROCESSED_DATA_PATH = os.path.join(BASE_DIR, "data", "processed")
IMAGE_PATH = os.path.join(BASE_DIR, "images")
REPORT_PATH = os.path.join(BASE_DIR, "reports")

os.makedirs(IMAGE_PATH, exist_ok=True)
os.makedirs(REPORT_PATH, exist_ok=True)

DATA_FILE = os.path.join(PROCESSED_DATA_PATH, "cleaned_dataset.csv")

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
    print("Dataset Shape :", df.shape)

    return df

# ==========================================================
# Dataset Overview
# ==========================================================

def dataset_overview(df):

    print("\n" + "=" * 70)
    print("DATASET OVERVIEW")
    print("=" * 70)

    print("\nShape")
    print(df.shape)

    print("\nColumns")
    print(df.columns.tolist())

    print("\nData Types")
    print(df.dtypes)

    print("\nMissing Values")
    print(df.isnull().sum())

    print("\nSummary Statistics")
    print(df.describe(include="all"))

# ==========================================================
# Save Summary Report
# ==========================================================

def save_summary(df):

    summary = df.describe(include="all")

    output = os.path.join(
        REPORT_PATH,
        "summary_statistics.csv"
    )

    summary.to_csv(output)

    print("\nSummary Report Saved Successfully")

# ==========================================================
# Create Visualization Sample
# ==========================================================

def create_sample(df):

    sample_df = df.sample(
        n=50000,
        random_state=42
    )

    print("\nVisualization Sample Created")
    print(sample_df.shape)

    return sample_df

# ==========================================================
# Solar Generation Distribution
# ==========================================================

def solar_generation_distribution(sample_df):

    plt.figure(figsize=(10,6))

    sns.histplot(
        sample_df["SolarGeneration"],
        bins=50,
        kde=True
    )

    plt.title("Solar Power Generation Distribution")
    plt.xlabel("Solar Generation")
    plt.ylabel("Frequency")

    plt.grid(True, linestyle="--", alpha=0.5)
    plt.tight_layout()

    plt.savefig(
        os.path.join(
            IMAGE_PATH,
            "solar_generation_distribution.png"
        )
    )

    plt.show()

# ==========================================================
# Air Temperature Distribution
# ==========================================================

def air_temperature_distribution(sample_df):

    plt.figure(figsize=(10,6))

    sns.histplot(
        sample_df["AirTemperature"],
        bins=40,
        kde=True,
        color="orange"
    )

    plt.title("Air Temperature Distribution")
    plt.xlabel("Temperature")
    plt.ylabel("Frequency")

    plt.tight_layout()

    plt.savefig(
        os.path.join(
            IMAGE_PATH,
            "air_temperature_distribution.png"
        )
    )

    plt.show()

# ==========================================================
# Relative Humidity Distribution
# ==========================================================

def humidity_distribution(sample_df):

    plt.figure(figsize=(10,6))

    sns.histplot(
        sample_df["RelativeHumidity"],
        bins=40,
        kde=True,
        color="green"
    )

    plt.title("Relative Humidity Distribution")
    plt.xlabel("Humidity (%)")
    plt.ylabel("Frequency")

    plt.tight_layout()

    plt.savefig(
        os.path.join(
            IMAGE_PATH,
            "humidity_distribution.png"
        )
    )

    plt.show()

# ==========================================================
# Wind Speed Distribution
# ==========================================================

def windspeed_distribution(sample_df):

    plt.figure(figsize=(10,6))

    sns.histplot(
        sample_df["WindSpeed"],
        bins=40,
        kde=True,
        color="purple"
    )

    plt.title("Wind Speed Distribution")
    plt.xlabel("Wind Speed")
    plt.ylabel("Frequency")

    plt.tight_layout()

    plt.savefig(
        os.path.join(
            IMAGE_PATH,
            "windspeed_distribution.png"
        )
    )

    plt.show()



# ==========================================================
# Correlation Matrix
# ==========================================================

def correlation_matrix(df):

    print("\nGenerating Correlation Matrix...")

    numerical_df = df.select_dtypes(include=["int64", "int32", "float64"])

    correlation = numerical_df.corr()

    correlation.to_csv(
        os.path.join(
            REPORT_PATH,
            "correlation_matrix.csv"
        )
    )

    print("Correlation Matrix Saved Successfully")

    return correlation




# ==========================================================
# Correlation Heatmap
# ==========================================================

def correlation_heatmap(correlation):

    plt.figure(figsize=(12,10))

    sns.heatmap(
    correlation,
    cmap="coolwarm",
    square=True,
    linewidths=0.5
)

    plt.title("Correlation Heatmap")

    plt.tight_layout()

    plt.savefig(
        os.path.join(
            IMAGE_PATH,
            "correlation_heatmap.png"
        )
    )

    plt.show()





# ==========================================================
# Air Temperature vs Solar Generation
# ==========================================================

def temperature_vs_generation(sample_df):

    plt.figure(figsize=(10,6))

    sns.scatterplot(
        data=sample_df,
        x="AirTemperature",
        y="SolarGeneration",
        alpha=0.3,
        s=8
    )

    plt.title("Air Temperature vs Solar Generation")

    plt.tight_layout()

    plt.savefig(
        os.path.join(
            IMAGE_PATH,
            "temperature_vs_generation.png"
        )
    )

    plt.show()







    # ==========================================================
# Relative Humidity vs Solar Generation
# ==========================================================

def humidity_vs_generation(sample_df):

    plt.figure(figsize=(10,6))

    sns.scatterplot(
        data=sample_df,
        x="RelativeHumidity",
        y="SolarGeneration",
        alpha=0.4,
        color="green"
    )

    plt.title("Humidity vs Solar Generation")

    plt.tight_layout()

    plt.savefig(
        os.path.join(
            IMAGE_PATH,
            "humidity_vs_generation.png"
        )
    )

    plt.show()






    # ==========================================================
# Wind Speed vs Solar Generation
# ==========================================================

def windspeed_vs_generation(sample_df):

    plt.figure(figsize=(10,6))

    sns.scatterplot(
        data=sample_df,
        x="WindSpeed",
        y="SolarGeneration",
        alpha=0.4,
        color="purple"
    )

    plt.title("Wind Speed vs Solar Generation")

    plt.tight_layout()

    plt.savefig(
        os.path.join(
            IMAGE_PATH,
            "windspeed_vs_generation.png"
        )
    )

    plt.show()




    # ==========================================================
# Feature Correlation with Solar Generation
# ==========================================================

def feature_importance_report(correlation):

    print("\nFeature Correlation with Solar Generation\n")

    solar_corr = (
        correlation["SolarGeneration"]
        .sort_values(ascending=False)
    )

    print(solar_corr.round(3))

    solar_corr.to_csv(
        os.path.join(
            REPORT_PATH,
            "solar_generation_correlation.csv"
        )
    )



# ==========================================================
# Hourly Solar Generation
# ==========================================================

def hourly_generation(df):

    print("\nGenerating Hourly Solar Generation Plot...")

    hourly = df.groupby("Hour")["SolarGeneration"].mean()

    plt.figure(figsize=(12,6))

    plt.plot(
        hourly.index,
        hourly.values,
        marker="o",
        linewidth=2
    )

    plt.title("Average Solar Generation by Hour")
    plt.xlabel("Hour of Day")
    plt.ylabel("Average Solar Generation")

    plt.grid(True)

    plt.tight_layout()

    plt.savefig(
        os.path.join(
            IMAGE_PATH,
            "hourly_generation.png"
        ),
        dpi=300
    )

    plt.show()
    plt.close()



# ==========================================================
# Monthly Solar Generation
# ==========================================================

def monthly_generation(df):

    print("\nGenerating Monthly Solar Generation Plot...")

    monthly = df.groupby("Month")["SolarGeneration"].mean()

    plt.figure(figsize=(12,6))

    plt.plot(
        monthly.index,
        monthly.values,
        marker="o",
        linewidth=2
    )

    plt.title("Average Solar Generation by Month")
    plt.xlabel("Month")
    plt.ylabel("Average Solar Generation")

    plt.grid(True)

    plt.tight_layout()

    plt.savefig(
        os.path.join(
            IMAGE_PATH,
            "monthly_generation.png"
        ),
        dpi=300
    )

    plt.show()
    plt.close()




# ==========================================================
# Yearly Solar Generation
# ==========================================================

def yearly_generation(df):

    print("\nGenerating Yearly Solar Generation Plot...")

    yearly = df.groupby("Year")["SolarGeneration"].mean()

    plt.figure(figsize=(8,5))

    plt.bar(
        yearly.index.astype(str),
        yearly.values
    )

    plt.title("Average Solar Generation by Year")
    plt.xlabel("Year")
    plt.ylabel("Average Solar Generation")

    plt.tight_layout()

    plt.savefig(
        os.path.join(
            IMAGE_PATH,
            "yearly_generation.png"
        ),
        dpi=300
    )

    plt.show()
    plt.close()




# ==========================================================
# Day-wise Solar Generation
# ==========================================================

def daily_generation(df):

    print("\nGenerating Daily Solar Generation Plot...")

    daily = df.groupby("Day")["SolarGeneration"].mean()

    plt.figure(figsize=(12,6))

    plt.plot(
        daily.index,
        daily.values,
        marker="o"
    )

    plt.title("Average Solar Generation by Day")
    plt.xlabel("Day")
    plt.ylabel("Average Solar Generation")

    plt.grid(True)

    plt.tight_layout()

    plt.savefig(
        os.path.join(
            IMAGE_PATH,
            "daily_generation.png"
        ),
        dpi=300
    )

    plt.show()
    plt.close()




    # ==========================================================
# Campus-wise Solar Generation
# ==========================================================

def campus_generation(df):

    print("\nGenerating Campus-wise Solar Generation Plot...")

    campus = df.groupby("CampusKey")["SolarGeneration"].mean()

    plt.figure(figsize=(8,5))

    sns.barplot(
        x=campus.index,
        y=campus.values
    )

    plt.title("Average Solar Generation by Campus")
    plt.xlabel("Campus")
    plt.ylabel("Average Solar Generation")

    plt.tight_layout()

    plt.savefig(
        os.path.join(
            IMAGE_PATH,
            "campus_generation.png"
        ),
        dpi=300
    )

    plt.show()
    plt.close()




    # ==========================================================
# Site-wise Solar Generation
# ==========================================================

def site_generation(df):

    print("\nGenerating Site-wise Solar Generation Plot...")

    site = (
        df.groupby("SiteKey")["SolarGeneration"]
        .mean()
        .sort_values(ascending=False)
        .head(15)
    )

    plt.figure(figsize=(12,6))

    sns.barplot(
        x=site.index.astype(str),
        y=site.values
    )

    plt.title("Top 15 Sites by Average Solar Generation")
    plt.xlabel("Site")
    plt.ylabel("Average Solar Generation")

    plt.xticks(rotation=45)

    plt.tight_layout()

    plt.savefig(
        os.path.join(
            IMAGE_PATH,
            "site_generation.png"
        ),
        dpi=300
    )

    plt.show()
    plt.close()







    # ==========================================================
# Weekday Solar Generation
# ==========================================================

def weekday_generation(df):

    print("\nGenerating Weekday Solar Generation Plot...")

    order = [
        "Monday",
        "Tuesday",
        "Wednesday",
        "Thursday",
        "Friday",
        "Saturday",
        "Sunday"
    ]

    plt.figure(figsize=(10,6))

    sns.barplot(
        data=df,
        x="DayOfWeek",
        y="SolarGeneration",
        order=order
    )

    plt.title("Average Solar Generation by Day of Week")

    plt.xticks(rotation=30)

    plt.tight_layout()

    plt.savefig(
        os.path.join(
            IMAGE_PATH,
            "weekday_generation.png"
        ),
        dpi=300
    )

    plt.show()
    plt.close()




# ==========================================================
# Solar Generation Boxplot
# ==========================================================

def solar_boxplot(sample_df):

    print("\nGenerating Solar Generation Boxplot...")

    plt.figure(figsize=(10,6))

    sns.boxplot(
        y=sample_df["SolarGeneration"],
        color="gold"
    )

    plt.title("Solar Generation Boxplot")

    plt.tight_layout()

    plt.savefig(
        os.path.join(
            IMAGE_PATH,
            "solar_generation_boxplot.png"
        ),
        dpi=300
    )

    plt.show()
    plt.close()





    # ==========================================================
# Weather Feature Boxplots
# ==========================================================

def weather_boxplots(sample_df):

    weather_features = [
        "AirTemperature",
        "RelativeHumidity",
        "WindSpeed"
    ]

    for feature in weather_features:

        plt.figure(figsize=(10,6))

        sns.boxplot(
            y=sample_df[feature]
        )

        plt.title(f"{feature} Boxplot")

        plt.tight_layout()

        plt.savefig(
            os.path.join(
                IMAGE_PATH,
                f"{feature}_boxplot.png"
            ),
            dpi=300
        )

        plt.show()
        plt.close()






        # ==========================================================
# Target Variable Skewness
# ==========================================================

def skewness_analysis(df):

    print("\n" + "="*60)
    print("Target Variable Skewness")
    print("="*60)

    skew_value = df["SolarGeneration"].skew()

    print(f"\nSolarGeneration Skewness : {skew_value:.3f}")

    if skew_value > 1:
        print("Highly Positively Skewed")

    elif skew_value < -1:
        print("Highly Negatively Skewed")

    else:
        print("Approximately Symmetric")





        # ==========================================================
# Statistical Insights
# ==========================================================

def statistical_insights(df):

    print("\n" + "="*60)
    print("Statistical Insights")
    print("="*60)

    print("\nMean Solar Generation")
    print(df["SolarGeneration"].mean())

    print("\nMedian Solar Generation")
    print(df["SolarGeneration"].median())

    print("\nMaximum Solar Generation")
    print(df["SolarGeneration"].max())

    print("\nMinimum Solar Generation")
    print(df["SolarGeneration"].min())

    print("\nStandard Deviation")
    print(df["SolarGeneration"].std())





    # ==========================================================
# Generate EDA Report
# ==========================================================

def generate_eda_report(df):

    report = []

    report.append("AI-Based Solar Power Generation Prediction")
    report.append("")
    report.append("Exploratory Data Analysis Report")
    report.append("="*60)

    report.append(f"Dataset Shape : {df.shape}")

    report.append("")

    report.append("Columns")

    for column in df.columns:
        report.append(column)

    report.append("")

    report.append("Missing Values")

    report.append(str(df.isnull().sum()))

    report.append("")

    report.append("Summary Statistics")

    report.append(str(df.describe()))

    output = os.path.join(
        REPORT_PATH,
        "EDA_Report.txt"
    )

    with open(output, "w") as file:

        for line in report:

            file.write(str(line))

            file.write("\n")

    print("\nEDA Report Generated Successfully")






    # ==========================================================
# Top Correlated Features
# ==========================================================

def top_correlated_features(correlation):

    print("\n" + "="*60)
    print("Top Correlated Features")
    print("="*60)

    solar_corr = correlation["SolarGeneration"]

    solar_corr = solar_corr.drop("SolarGeneration")

    solar_corr = solar_corr.abs().sort_values(
        ascending=False
    )

    print(solar_corr)





    



# ==========================================================
# Main Function
# ==========================================================

def main():

    print("=" * 70)
    print("AI-Based Solar Power Generation Prediction")
    print("Module 3 : Exploratory Data Analysis")
    print("=" * 70)

    # Load Dataset
    df = load_dataset()

    # Dataset Overview
    dataset_overview(df)

    # Save Summary
    save_summary(df)

    # Create Sample
    sample_df = create_sample(df)

    # Distribution Plots
    solar_generation_distribution(sample_df)

    air_temperature_distribution(sample_df)

    humidity_distribution(sample_df)

    windspeed_distribution(sample_df)

    # Correlation Analysis
    correlation = correlation_matrix(df)

    correlation_heatmap(correlation)

    feature_importance_report(correlation)

    # Scatter Plots
    temperature_vs_generation(sample_df)

    humidity_vs_generation(sample_df)

    windspeed_vs_generation(sample_df)





    # Time Series Analysis
    hourly_generation(df)

    daily_generation(df)

    monthly_generation(df)

    yearly_generation(df)

    campus_generation(df)

    site_generation(df)

    weekday_generation(df)

# Outlier Analysis
    solar_boxplot(sample_df)

    def weather_boxplots(sample_df):

        weather_features = [
        "AirTemperature",
        "RelativeHumidity",
        "WindSpeed"
    ]

        for feature in weather_features:

            print(f"\nGenerating {feature} Boxplot...")

            plt.figure(figsize=(10,6))

            sns.boxplot(y=sample_df[feature])

            plt.title(f"{feature} Boxplot")

            plt.tight_layout()

            plt.savefig(
                os.path.join(
                IMAGE_PATH,
                f"{feature}_boxplot.png"
                ),
                dpi=300
        )

        plt.show()
        plt.close()

# Statistical Analysis
    skewness_analysis(df)

    statistical_insights(df)

# Report Generation
    generate_eda_report(df)

    top_correlated_features(correlation)


    print("\n" + "=" * 70)
    print("EDA Completed Successfully")
    print("=" * 70)


# ==========================================================
# Execute Program
# ==========================================================

if __name__ == "__main__":
    main()