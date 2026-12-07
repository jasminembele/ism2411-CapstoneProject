"""
ISM2411 Capstone - Retail Sales Analysis
Author: Jasmine Mbele
Date : 12-06-2026

Business Questions:
1. What combinations of region and product category dominate the others? Which ones are the weakest? 
2. What region, product category, and customer segment should see more investment based on the data already given? 
3. Is the revenue mainly based on the price of the unit or how much of it was sold? What does this say about that product and what adaptations can be made in the future? 

AI Disclosure: I used the AI installed in VScode to help me with my cleaning. I also used AI to help me make a script to guide me on my presentatin based on my own analysis and cleaning.
"""




import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# ── 1. LOAD ───────────────────────────────────────────────────

SCRIPT_DIR = Path(__file__).resolve().parent
DATA_DIR = SCRIPT_DIR / "data"
CHARTS_DIR = SCRIPT_DIR / "charts"

df = pd.read_csv(DATA_DIR / "capstone_retail.csv")   # your dataset's file name
print(df.shape)
print(df.head())
df.info()
print(df.isnull().sum())
print(df.describe())

# ── 2. CLEAN ──────────────────────────────────────────────────
df.columns = df.columns.str.lower().str.replace(" ", "_") # Standardize column names
print(list(df.columns)) 

print("Duplicates:", df.duplicated().sum()) # Check for duplicates
df = df.drop_duplicates() # Drop duplicates

raw_dates = df["order_date"].copy() # Preserve original values for reporting invalid dates
df["order_date"] = pd.to_datetime(df["order_date"], errors="coerce") # Convert order_date to datetime format
bad = raw_dates[df["order_date"].isna()] # Identify rows with invalid order_date values
print(bad.value_counts()) # Print the counts of invalid order_date values
df = df.dropna(subset=["order_date"]) # Drop rows with missing order_date values

df["unit_price"] = df["unit_price"].str.replace("$", "", regex=False) # Remove the dollar sign from unit_price
df["unit_price"] = df["unit_price"].str.replace(",", "", regex=False).astype(float) # Convert unit_price to float after removing commas
print(df.info())
print(df.isnull().sum())

df = df.dropna(subset=["unit_price"])
df["is_return"] = df["unit_price"] < 0 # Create a new column to indicate if the order is a return (unit_price < 0)
df["unit_price"] = df["unit_price"].abs() # Convert unit_price to absolute value to handle returns
print("Returns/Refunds:", df["is_return"].sum()) # Count the number of returns/refunds

df = df[df["quantity_sold"] != 9999] # Remove rows with quantity_sold equal to 9999 (assuming it's an outlier or error)
df["quantity_sold"] = df["quantity_sold"].replace(0, float("nan")) # Replace quantity_sold values of 0 with NaN
df['quantity_sold'] = df['quantity_sold'].fillna(df['quantity_sold'].median()) # Fill missing quantity_sold values with the median of the column

print(df["product_category"].value_counts(dropna=False)) # Check for inconsistencies in product_category values
df["product_category"] = (
    df["product_category"].str.strip() # Remove leading and trailing whitespace
    .str.replace("  ", " ") # Replace double spaces with single space 
    .str.lower()  # Convert to lowercase
) # Fix name inconsistencies in product_category
df["product_category"] = df["product_category"].replace({
    "electronix": "electronics",
    "furnitu re": "furniture"
}) # Replace specific inconsistent values
df["product_category"] = df["product_category"].str.title() # Convert to title case for consistency
print(df["product_category"].value_counts(dropna=False))

df["region"] = df["region"].str.strip().str.title().fillna("Unknown") # Clean and standardize region values, filling missing values with "Unknown"

# ── 3. DERIVED COLUMNS ────────────────────────────────────────

df["revenue"] = df["unit_price"] * df["quantity_sold"]
df.loc[df["is_return"], "revenue"] = 0 # Set revenue to 0 for returns/refunds
df["month"] = df["order_date"].dt.month 
df["quarter"] = df["order_date"].dt.quarter

df = df.sort_values("order_date").reset_index(drop=True) # Sort the DataFrame by order_date and reset the index

# ── 4. DESCRIPTIVE SUMMARY ───────────────────────────────────
print("\nDescriptive stats (clean):")
print(df.describe())
print("\nRevenue by region:")
print(df.groupby("region")["revenue"].sum().sort_values(ascending=False)) # Print total revenue by region, sorted in descending order

print(df.shape)
print(df.head())
df.info()
print(df.isnull().sum())
print(df.describe())


# ── 5. BUSINESS QUESTION 1 ────────────────────────────────────
# What combinations of region and product category dominate the others? Which ones are the weakest? 
combo = df.groupby(["region", "product_category"])["revenue"].sum().reset_index().sort_values("revenue", ascending=False)
combo["combo"] = combo["region"] + " - " + combo["product_category"]

top5 = combo.head(5)
print("Top 5 combinations:")
print(top5)

plt.figure(figsize=(10,5))
plt.bar(top5["combo"], top5["revenue"], color="#f8b3de")
plt.title('Top 5 Region-Category Combinations by Revenue')
plt.xlabel("Revenue ($)")
plt.ylabel('Region - Product Category')
plt.tight_layout()
plt.savefig(CHARTS_DIR / "q1_revenue_by_region.png", dpi=150)
plt.show()


# [Write a one-sentence finding in a comment]

# ── 6. BUSINESS QUESTION 2 ────────────────────────────────────
# What region should see more investment based on the data already given? 

by_region = (df.groupby("region").agg(net_revenue=("revenue", "sum"), returns=("is_return", "mean")).reset_index().sort_values("net_revenue", ascending=False))
by_region["returns"] = by_region["returns"] * 100
by_region["share"] = by_region["net_revenue"] / by_region["net_revenue"].sum() * 100
print("Revenue by region:")
print(by_region)

plt.figure(figsize=(10,5))
plt.bar(by_region["region"], by_region["net_revenue"], color="#ba1120")
plt.title('Revenue by Region')
plt.xlabel("Region")
plt.ylabel('Revenue ($)')
plt.tight_layout()
plt.savefig(CHARTS_DIR / "q2_revenue_by_region.png", dpi=150)
plt.show()



# ── 7. BUSINESS QUESTION 3 ────────────────────────────────────
# Is the revenue mainly based on the price of the unit or how much of it was sold? What does this say about that product and what adaptations can be made in the future? 
price_vs_quantity = df.groupby("product_category").agg(avg_unit_price=("unit_price", "mean"), avg_quantity_sold=("quantity_sold", "mean"), avg_revenue=("revenue", "mean")).reset_index()
price_vs_quantity = price_vs_quantity.sort_values("avg_revenue", ascending=False)
print("Average unit price, quantity sold, and revenue by product category:")
print(price_vs_quantity.round(2))

ratio_price = price_vs_quantity["avg_unit_price"].head(4).mean() / price_vs_quantity["avg_unit_price"].tail(4).mean()
ratio_quantity = price_vs_quantity["avg_quantity_sold"].head(4).mean() / price_vs_quantity["avg_quantity_sold"].tail(4).mean()

plt.figure(figsize=(10,5))
plt.bar(["Unit Price", "Quantity Sold"], [ratio_price, ratio_quantity], color=["#512bcf", "#3cb71d"])
plt.title('Revenue Drivers: Unit Price vs Quantity Sold')
plt.xlabel("Driver")
plt.ylabel('Ratio of Top 4 to Bottom 4 Product Categories')
plt.tight_layout()
plt.savefig(CHARTS_DIR / "q3_price_vs_quantity.png", dpi=150)
plt.show()



# ── 8. SAVE CLEAN DATA ────────────────────────────────────────
df.to_csv(DATA_DIR / "clean_data.csv", index=False)
print(f"\nCapstone complete. Clean data saved to {DATA_DIR / 'clean_data.csv'}")
