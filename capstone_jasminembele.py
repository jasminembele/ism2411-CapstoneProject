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


df["revenue"] = df["unit_price"] * df["quantity_sold"]
df.loc[df["is_return"], "revenue"] = 0 # Set revenue to 0 for returns/refunds
df["month"] = df["order_date"].dt.month 
df["quarter"] = df["order_date"].dt.quarter

df = df.sort_values("order_date").reset_index(drop=True) # Sort the DataFrame by order_date and reset the index

print("\nDescriptive stats (clean):")
print(df.describe())
print("\nRevenue by region:")
print(df.groupby("region")["revenue"].sum().sort_values(ascending=False)) # Print total revenue by region, sorted in descending order

print(df.shape)
print(df.head())
df.info()
print(df.isnull().sum())
print(df.describe())

df.to_csv("data/capstone_retail_clean.csv", index=False) 
