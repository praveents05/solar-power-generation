# ==============================================================
# AI-Based Solar Power Generation Prediction
# Model Performance Visualization
# Module : Model Performance Visualization
# ==============================================================

import os
import pandas as pd
import matplotlib.pyplot as plt


# ==============================================================
# PATH CONFIGURATION
# ==============================================================

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

EVALUATION_DIR = os.path.join(
    BASE_DIR,
    "reports",
    "model_evaluation"
)

METRICS_PATH = os.path.join(
    EVALUATION_DIR,
    "evaluation_metrics.csv"
)

OUTPUT_DIR = os.path.join(
    EVALUATION_DIR,
    "plots"
)

os.makedirs(OUTPUT_DIR, exist_ok=True)


# ==============================================================
# HEADER
# ==============================================================

print("=" * 70)
print("AI-Based Solar Power Generation Prediction")
print("Model Performance Visualization")
print("=" * 70)


# ==============================================================
# LOAD EVALUATION METRICS
# ==============================================================

print("\nLoading evaluation metrics...")

if not os.path.exists(METRICS_PATH):
    raise FileNotFoundError(
        f"\nEvaluation metrics file not found:\n{METRICS_PATH}\n\n"
        "Run Module 7 first."
    )

metrics_df = pd.read_csv(METRICS_PATH)

print("Evaluation metrics loaded successfully.")

print("\nEvaluation Metrics:")
print(metrics_df)


# ==============================================================
# VALIDATE CSV FORMAT
# ==============================================================

required_columns = ["Metric", "Value"]

for column in required_columns:
    if column not in metrics_df.columns:
        raise ValueError(
            f"\nRequired column '{column}' not found in "
            "evaluation_metrics.csv"
        )


# ==============================================================
# CONVERT METRICS INTO DICTIONARY
# ==============================================================

metrics_df["Metric"] = (
    metrics_df["Metric"]
    .astype(str)
    .str.strip()
    .str.upper()
)

metrics_df["Value"] = pd.to_numeric(
    metrics_df["Value"],
    errors="coerce"
)

metrics = dict(
    zip(
        metrics_df["Metric"],
        metrics_df["Value"]
    )
)


# ==============================================================
# CHECK REQUIRED METRICS
# ==============================================================

required_metrics = [
    "MAE",
    "MSE",
    "RMSE",
    "R2"
]

missing_metrics = [
    metric
    for metric in required_metrics
    if metric not in metrics
]

if missing_metrics:
    raise ValueError(
        f"\nMissing metrics in evaluation_metrics.csv: "
        f"{missing_metrics}"
    )


mae = metrics["MAE"]
mse = metrics["MSE"]
rmse = metrics["RMSE"]
r2 = metrics["R2"]


# ==============================================================
# DISPLAY METRICS
# ==============================================================

print("\n" + "=" * 70)
print("MODEL PERFORMANCE")
print("=" * 70)

print(f"\nMAE  : {mae:.6f}")
print(f"MSE  : {mse:.6f}")
print(f"RMSE : {rmse:.6f}")
print(f"R2   : {r2:.6f}")


# ==============================================================
# 1. METRICS BAR CHART
# ==============================================================

print("\nGenerating Model Performance plot...")

metric_names = [
    "MAE",
    "RMSE",
    "R²"
]

metric_values = [
    mae,
    rmse,
    r2
]

plt.figure(figsize=(9, 6))

bars = plt.bar(
    metric_names,
    metric_values
)

plt.title(
    "Random Forest Model Performance",
    fontsize=16,
    fontweight="bold"
)

plt.xlabel(
    "Evaluation Metrics",
    fontsize=12
)

plt.ylabel(
    "Score",
    fontsize=12
)

plt.grid(
    axis="y",
    linestyle="--",
    alpha=0.4
)


# Add values above bars
for bar, value in zip(bars, metric_values):

    plt.text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height(),
        f"{value:.4f}",
        ha="center",
        va="bottom",
        fontsize=11
    )


plt.tight_layout()

performance_path = os.path.join(
    OUTPUT_DIR,
    "model_performance_metrics.png"
)

plt.savefig(
    performance_path,
    dpi=300,
    bbox_inches="tight"
)

plt.close()

print(
    f"Saved: {performance_path}"
)


# ==============================================================
# 2. ALL METRICS BAR CHART
# ==============================================================

print("\nGenerating complete metrics plot...")

all_metric_names = [
    "MAE",
    "MSE",
    "RMSE",
    "R²"
]

all_metric_values = [
    mae,
    mse,
    rmse,
    r2
]

plt.figure(figsize=(10, 6))

bars = plt.bar(
    all_metric_names,
    all_metric_values
)

plt.title(
    "Random Forest Evaluation Metrics",
    fontsize=16,
    fontweight="bold"
)

plt.xlabel(
    "Metrics",
    fontsize=12
)

plt.ylabel(
    "Value",
    fontsize=12
)

plt.grid(
    axis="y",
    linestyle="--",
    alpha=0.4
)

for bar, value in zip(
    bars,
    all_metric_values
):

    plt.text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height(),
        f"{value:.4f}",
        ha="center",
        va="bottom",
        fontsize=10
    )

plt.tight_layout()

complete_metrics_path = os.path.join(
    OUTPUT_DIR,
    "all_model_metrics.png"
)

plt.savefig(
    complete_metrics_path,
    dpi=300,
    bbox_inches="tight"
)

plt.close()

print(
    f"Saved: {complete_metrics_path}"
)


# ==============================================================
# 3. R² SCORE VISUALIZATION
# ==============================================================

print("\nGenerating R² visualization...")

plt.figure(figsize=(8, 6))

plt.bar(
    ["Random Forest"],
    [r2]
)

plt.ylim(0, 1)

plt.title(
    "Random Forest R² Score",
    fontsize=16,
    fontweight="bold"
)

plt.ylabel(
    "R² Score",
    fontsize=12
)

plt.grid(
    axis="y",
    linestyle="--",
    alpha=0.4
)

plt.text(
    0,
    r2 + 0.02,
    f"{r2:.4f}",
    ha="center",
    fontsize=14,
    fontweight="bold"
)

plt.tight_layout()

r2_path = os.path.join(
    OUTPUT_DIR,
    "r2_score.png"
)

plt.savefig(
    r2_path,
    dpi=300,
    bbox_inches="tight"
)

plt.close()

print(
    f"Saved: {r2_path}"
)


# ==============================================================
# 4. PERFORMANCE SUMMARY IMAGE
# ==============================================================

print("\nGenerating performance summary...")

fig = plt.figure(
    figsize=(10, 6)
)

plt.axis("off")

summary_text = (
    "RANDOM FOREST MODEL PERFORMANCE\n\n"
    f"MAE   : {mae:.6f}\n"
    f"MSE   : {mse:.6f}\n"
    f"RMSE  : {rmse:.6f}\n"
    f"R²    : {r2:.6f}\n\n"
    "Dataset\n"
    "Training Samples : 2,185,556\n"
    "Testing Samples  : 546,390\n"
    "Features         : 31\n\n"
    "Model\n"
    "Random Forest Regressor\n"
    "Trees : 30\n"
    "Max Depth : 20"
)

plt.text(
    0.5,
    0.5,
    summary_text,
    ha="center",
    va="center",
    fontsize=16,
    family="sans-serif"
)

summary_path = os.path.join(
    OUTPUT_DIR,
    "model_performance_summary.png"
)

plt.savefig(
    summary_path,
    dpi=300,
    bbox_inches="tight"
)

plt.close()

print(
    f"Saved: {summary_path}"
)


# ==============================================================
# FINAL OUTPUT
# ==============================================================

print("\n" + "=" * 70)
print("MODEL PERFORMANCE VISUALIZATION COMPLETED")
print("=" * 70)

print("\nGenerated Files:")

print(
    f"\n1. Model Performance Metrics:"
    f"\n   {performance_path}"
)

print(
    f"\n2. Complete Model Metrics:"
    f"\n   {complete_metrics_path}"
)

print(
    f"\n3. R² Score:"
    f"\n   {r2_path}"
)

print(
    f"\n4. Performance Summary:"
    f"\n   {summary_path}"
)

print("\n" + "=" * 70)