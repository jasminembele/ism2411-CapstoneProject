import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

df = pd.read_csv("data/capstone_retail.csv")   # your dataset's file name
print(df.shape)
print(df.head())
df.info()
print(df.isnull().sum())
print(df.describe())

df.columns = df.columns.str.lower().str.replace(" ", "_") # Standardize column names
print(list(df.columns)) 

df["order_date"] = pd.to_datetime(df["order_date"], errors="coerce") # Convert order_date to datetime format
raw_dates = pd.read_csv("data/capstone_retail.csv", dtype=str)["Order Date"] # Read the original order_date column as string
bad = raw_dates[df["order_date"].isna()] # Identify rows with invalid order_date values
print(bad.value_counts()) # Print the counts of invalid order_date values
df = df.dropna(subset=["order_date"]) # Drop rows with missing order_date values

df["unit_price"] = df["unit_price"].str.replace("$", "", regex=False) # Remove the dollar sign from unit_price
df["unit_price"] = df["unit_price"].str.replace(",", "", regex=False).astype(float) # Convert unit_price to float after removing commas
print(df.info())
print(df.isnull().sum())

df = df.dropna(subset=["unit_price"])
df = df[df["unit_price"] >= 0] # Remove rows with negative unit_price values
df = df[df["quantity_sold"] != 9999] # Remove rows with quantity_sold equal to 9999 (assuming it's an outlier or error)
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
df["product_category"] = df["product_category"].str.title()
print(df["product_category"].value_counts(dropna=False))

df = df.drop_duplicates()
print("Clean shape:", df.shape)

df["region"] = df["region"].str.strip().str.title().fillna("Unknown")

df["revenue"] = df["unit_price"] * df["quantity_sold"]
df["month"] = df["order_date"].dt.month
df["quarter"] = df["order_date"].dt.quarter

print("\nDescriptive stats (clean):")
print(df.describe())
print("\nRevenue by region:")
print(df.groupby("region")["revenue"].sum().sort_values(ascending=False))

print(df.shape)
print(df.head())
df.info()
print(df.isnull().sum())
print(df.describe())
