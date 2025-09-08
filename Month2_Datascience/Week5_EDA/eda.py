# Week 5 – EDA starter
import pandas as pd
import matplotlib.pyplot as plt

# Load data
df = pd.read_csv("../data/sales_sample.csv", parse_dates=["date"])

# Basic info
print("Shape:", df.shape)
print("\nDtypes:\n", df.dtypes)
print("\nMissing values:\n", df.isna().sum())

# Summary stats
summary = df.describe(include="all")
print("\nSummary statistics:\n", summary)

# Save summary to CSV
summary.to_csv("summary_statistics.csv")

# Histograms for numeric columns
for col in df.select_dtypes(include="number").columns:
    plt.figure()
    df[col].hist(bins=30)
    plt.title(f"Histogram of {col}")
    plt.xlabel(col)
    plt.ylabel("Frequency")
    plt.tight_layout()
    plt.savefig(f"hist_{col}.png")
    plt.close()

# Boxplots
for col in df.select_dtypes(include="number").columns:
    plt.figure()
    df.boxplot(column=col, by="store_id")
    plt.title(f"Boxplot of {col} by store_id")
    plt.suptitle("")
    plt.xlabel("store_id")
    plt.ylabel(col)
    plt.tight_layout()
    plt.savefig(f"box_{col}_by_store.png")
    plt.close()

# Correlation
corr = df.select_dtypes(include="number").corr(numeric_only=True)
print("\nCorrelation matrix:\n", corr)
corr.to_csv("correlation_matrix.csv")

# Simple correlation plot (matplotlib imshow)
plt.figure()
plt.imshow(corr, interpolation='nearest')
plt.xticks(range(len(corr.columns)), corr.columns, rotation=45, ha='right')
plt.yticks(range(len(corr.columns)), corr.columns)
plt.title("Correlation Matrix")
plt.colorbar()
plt.tight_layout()
plt.savefig("correlation_matrix.png")
plt.close()

print("EDA complete. Outputs saved to Week5_EDA/")
