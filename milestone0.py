# Student submission for Milestone 0
# Authors: Arav Bhatt, Omer Ozgul

"""
DATASET: California Housing Prices
SOURCE: https://www.kaggle.com/datasets/camnugent/california-housing-prices
DESCRIPTION: Housing data for California block groups from the 1990 U.S. Census.
             Each row is one census block group (a small geographic area,
             typically 600-3,000 people). Includes location, housing age,
             room/bedroom counts, population, income, and median house value.

DATA DICTIONARY:
- longitude: How far west the block group is (degrees; more negative = farther west)
- latitude: How far north the block group is (degrees; higher = farther north)
- housing_median_age: Median age of houses in the block group (years)
- total_rooms: Total number of rooms in all houses in the block group
- total_bedrooms: Total number of bedrooms in all houses in the block group
- population: Total number of people living in the block group
- households: Total number of households (groups of people living in one home unit)
- median_income: Median household income (in tens of thousands of USD, e.g. 8.3 = $83,000)
- median_house_value: Median house value (USD) -- our TARGET variable
- ocean_proximity: Location relative to the ocean
                   (<1H OCEAN, INLAND, NEAR OCEAN, NEAR BAY, ISLAND)
"""

import pandas as pd
import numpy as np

pd.set_option('display.width', 200)
pd.set_option('display.max_columns', 20)

df = pd.read_csv('data/housing.csv')

# ---------------------------------------------------------------
# INITIAL QUALITY AUDIT
# ---------------------------------------------------------------

# 1. Rows and columns
print("=" * 60)
print("INITIAL QUALITY AUDIT")
print("=" * 60)
print(f"Rows: {df.shape[0]}")
print(f"Columns: {df.shape[1]}")

# 2. Data types
print("\nData types:")
print(df.dtypes)
n_numeric = df.select_dtypes(include=np.number).shape[1]
n_object = df.select_dtypes(exclude=np.number).shape[1]
print(f"\nSummary: {n_numeric} numeric, {n_object} object")

# 3. Missing values
print("\nMissing values:")
missing = df.isnull().sum()
for col, count in missing[missing > 0].items():
    print(f"  {col}: {count} missing ({count / len(df) * 100:.1f}%)")
print(f"Total missing cells: {missing.sum()}")

# 4. Duplicates
print(f"\nDuplicate rows: {df.duplicated().sum()}")

# 5. Obvious problems
print("\nCategory counts for ocean_proximity:")
print(df['ocean_proximity'].value_counts())

print("\nDescriptive statistics (numeric columns):")
print(df.describe().round(2).T)

# Capped values: the census data caps house value and age at a maximum
max_value = df['median_house_value'].max()
max_age = df['housing_median_age'].max()
max_income = df['median_income'].max()
print(f"\nmedian_house_value at cap (${max_value:,.0f}): "
      f"{(df['median_house_value'] == max_value).sum()} rows")
print(f"housing_median_age at cap ({max_age:.0f}): "
      f"{(df['housing_median_age'] == max_age).sum()} rows")
print(f"median_income at cap ({max_income}): "
      f"{(df['median_income'] == max_income).sum()} rows")

# Outliers using the IQR rule
print("\nOutliers (IQR rule, outside Q1 - 1.5*IQR or Q3 + 1.5*IQR):")
for col in ['total_rooms', 'total_bedrooms', 'population', 'households', 'median_income']:
    q1, q3 = df[col].quantile([0.25, 0.75])
    iqr = q3 - q1
    n_out = ((df[col] < q1 - 1.5 * iqr) | (df[col] > q3 + 1.5 * iqr)).sum()
    print(f"  {col}: {n_out} outliers (max = {df[col].max():,.0f})")

"""
INITIAL QUALITY AUDIT (results from running the code above):
- Rows: 20640
- Columns: 10
- Data types: 9 numeric (float64), 1 object (ocean_proximity)
- Missing values:
  - total_bedrooms: 207 missing (1.0%)
  - All other columns: 0 missing
- Duplicates: 0
- Obvious problems:
  - CAPPED VALUES: median_house_value is capped at $500,001 (965 rows),
    housing_median_age is capped at 52 (1,273 rows), and median_income is
    capped at 15.0001 (49 rows). The real values of these rows are unknown and
    likely higher, which will bias analysis and any prediction model.
  - RARE CATEGORY: ocean_proximity = 'ISLAND' has only 5 rows, too few to
    draw conclusions from.
  - OUTLIERS: total_rooms, total_bedrooms, population, and households are
    heavily right-skewed with extreme values (e.g. max population = 35,682,
    max total_rooms = 39,320). These may be very large block groups, not errors.
  - TOTALS, NOT PER-HOUSEHOLD: total_rooms, total_bedrooms, and population are
    totals for the whole block group, so they mostly reflect block size.
    Per-household ratios (rooms per household, etc.) will be more meaningful.
  - SCALED UNITS: median_income is in tens of thousands of dollars, not dollars.
  - OLD DATA: data is from the 1990 Census, so prices do not reflect today.
"""
