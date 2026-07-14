"""
Rising Waters: A Machine Learning Approach to Flood Prediction
Step 3: Data Visualization & Analysis
"""
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_style("whitegrid")
plt.rcParams["figure.dpi"] = 110

DATA_DIR = "/home/harsha/Downloads/flood_project/data"
PLOT_DIR = "/home/harsha/Downloads/flood_project/plots"


flood_df = pd.read_excel(f"{DATA_DIR}/flood_dataset.xlsx")
rain_df = pd.read_excel(f"{DATA_DIR}/rainfall_in_india_1901-2015.xlsx")

print("=" * 60)
print("FLOOD DATASET")
print("=" * 60)
print(flood_df.shape)
print(flood_df.info())
print(flood_df.describe(include="all"))
print("\nMissing values:\n", flood_df.isnull().sum())
print("\nClass balance:\n", flood_df["flood"].value_counts())
print("Flood rate: {:.1f}%".format(flood_df["flood"].mean() * 100))

national_annual = rain_df.groupby("YEAR")["ANNUAL"].mean()

plt.figure(figsize=(10, 5))
plt.plot(national_annual.index, national_annual.values, color="#1f6feb", lw=1.2)
plt.title("Average Annual Rainfall Across India (1901-2015)")
plt.xlabel("Year")
plt.ylabel("Annual Rainfall (mm)")
plt.tight_layout()
plt.savefig(f"{PLOT_DIR}/india_annual_rainfall_trend.png")
plt.close()

num_cols = ["Temp", "Humidity", "Cloud Cover", "ANNUAL", "Jan-Feb",
            "Mar-May", "Jun-Sep", "Oct-Dec", "avgjune", "sub"]

fig, axes = plt.subplots(4, 3, figsize=(14, 14))
axes = axes.flatten()
for i, col in enumerate(num_cols):
    sns.histplot(flood_df[col], kde=True, ax=axes[i], color="#2e86ab")
    axes[i].set_title(f"Distribution of {col}")
for j in range(len(num_cols), len(axes)):
    fig.delaxes(axes[j])
plt.tight_layout()
plt.savefig(f"{PLOT_DIR}/univariate_distributions.png")
plt.close()


plt.figure(figsize=(5, 4))
sns.countplot(x="flood", data=flood_df, palette=["#2e86ab", "#e63946"])
plt.title("Flood vs No-Flood Class Balance")
plt.xlabel("Flood (0 = No, 1 = Yes)")
plt.tight_layout()
plt.savefig(f"{PLOT_DIR}/class_balance.png")
plt.close()


fig, axes = plt.subplots(4, 3, figsize=(14, 14))
axes = axes.flatten()
for i, col in enumerate(num_cols):
    sns.boxplot(y=flood_df[col], ax=axes[i], color="#f4a261")
    axes[i].set_title(f"Box plot of {col}")
for j in range(len(num_cols), len(axes)):
    fig.delaxes(axes[j])
plt.tight_layout()
plt.savefig(f"{PLOT_DIR}/box_plots.png")
plt.close()


plt.figure(figsize=(10, 8))
corr = flood_df.corr(numeric_only=True)
sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0)
plt.title("Feature Correlation Heat Map")
plt.tight_layout()
plt.savefig(f"{PLOT_DIR}/correlation_heatmap.png")
plt.close()


key_feats = ["ANNUAL", "Jun-Sep", "Cloud Cover", "Humidity", "flood"]
sns.pairplot(flood_df[key_feats], hue="flood", palette=["#2e86ab", "#e63946"])
plt.savefig(f"{PLOT_DIR}/pairplot_key_features.png")
plt.close()

plt.figure(figsize=(6, 5))
sns.boxplot(x="flood", y="Jun-Sep", data=flood_df, palette=["#2e86ab", "#e63946"])
plt.title("Monsoon (Jun-Sep) Rainfall vs Flood Occurrence")
plt.tight_layout()
plt.savefig(f"{PLOT_DIR}/monsoon_rainfall_vs_flood.png")
plt.close()

print("\nEDA complete. Plots saved to", PLOT_DIR)
print("\nCorrelation of each feature with target 'flood':")
print(corr["flood"].sort_values(ascending=False))
