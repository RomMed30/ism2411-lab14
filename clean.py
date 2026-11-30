"""
ISM 2411 - Lab 14: Cleaning messy_sales.csv
Author: Roman Medina

SELF-ASSESSMENT
---------------
1. Which cleaning decision (drop, fill, or flag) feels most ambiguous?
   Filling. Using the mean for a missing quantity or price makes up a
   value that looks real but isn't, and it can hide a pattern, like one
   region that always leaves the price blank. Before filling on real
   data, I'd want to know why the values are missing (system error,
   skipped field, cancelled order) and how many rows each one affects.

2. Would someone who didn't know the dataset understand my decisions?
   Yes. Each step's comment says why I made the choice, not just what
   the code does. For example, it explains that rows without an order_id
   or order_date are dropped because they can't be traced or placed in
   time, and that 9,999 quantities are dropped because they are typed
   placeholders, not real orders.

3. What did describe() show that I didn't expect?
   Just 3 rows with a quantity of 9,999 pushed the quantity mean to 11.4
   when the median was 3, and made the max revenue $59,994. Once they
   were dropped, the mean fell to about 5 and the max revenue to about
   $7,316. I also didn't expect negative revenue (as low as -$3,268), but
   those are returns, so they stay.
"""

import pandas as pd

# Exercise 1 - Inspect
df = pd.read_csv('data/messy_sales.csv')
df.info()
print(df.isnull().sum())
print((df.isnull().mean() * 100).round(1))
# Data quality issues observed (4,800 rows total):
# 1. Unit Price is dtype str but should be float64. It's stored as text
#    with "$" and thousands commas ("$1,010.99"), and returns have a
#    leading minus ("-$19.99").
# 2. Order Date is dtype str but should be datetime64. Most dates are
#    2025-01-01 style, but 61 are typed other ways: "03/03/2025",
#    "March 20 2025", and junk like "TBD", "unknown" and "00/00/0000".
# 3. Missing values: Customer ID is missing 7.5% (362 rows), Region 2.3%
#    (111), Quantity Sold 2.0% (94), Order ID 0.6% (31) and Order Date
#    0.5% (25).
# 4. Quantity Sold is float64 but should be int64, since you can't sell
#    half a unit. Its max is 9,999 while the median is only 3.
# 5. There are 48 exact duplicate rows.

# Exercise 2 - Standardize column names
df.columns = df.columns.str.strip().str.lower().str.replace(' ', '_')
print(df.columns.tolist())

# Exercise 3 - Handle missing values
print("Shape before:", df.shape)
# Fill numeric measure columns with the mean. Only a few values are
# missing, so the mean keeps those rows without shifting the column's
# average. ID columns are left out, because an "average customer ID"
# means nothing. unit_price is still text here, so it gets filled after
# it's converted to a number in Exercise 4.
num_cols = [c for c in df.select_dtypes('number').columns
            if c not in ('order_id', 'customer_id')]
# The mean leaves out the 9,999 placeholder quantities (see Exercise 6).
# Otherwise those fake values would inflate the number used to fill.
df[num_cols] = df[num_cols].fillna(df[num_cols][df[num_cols] != 9999].mean())
# Drop rows missing order_id or order_date. Without an ID the order
# can't be traced or de-duplicated, and without a date it can't be used
# in any trend over time. A made-up ID or date would be worse than no row.
df = df.dropna(subset=['order_id', 'order_date'])
# Rows missing region or customer_id are kept and flagged. These are
# text columns, so there's no mean to fill with, and the order itself
# (date, price, quantity) is still valid for most analysis.
print("Shape after:", df.shape)
print(df.isnull().sum())

# Exercise 4 - Fix types
df['order_date'] = pd.to_datetime(df['order_date'], errors='coerce')
print("Dates that became NaT:", df['order_date'].isna().sum())
# 65 dates became NaT: the junk entries plus the real dates typed as
# "03/03/2025" or "March 20 2025". NaT rows are kept and flagged rather
# than dropped. The rest of each
# order (price, quantity, region) is still valid for non-time analysis.
df['unit_price'] = (df['unit_price']
                    .str.replace('$', '', regex=False)
                    .str.replace(',', '', regex=False)
                    .astype(float))
# Now that unit_price is numeric, fill its few missing values with the
# mean, for the same reason as the other numeric columns in Exercise 3.
df['unit_price'] = df['unit_price'].fillna(df['unit_price'].mean())
# Round first because the mean fill can leave decimals. Quantities are
# whole units.
df['quantity_sold'] = df['quantity_sold'].round().astype(int)
df['revenue'] = (df['unit_price'] * df['quantity_sold']).round(2)
print(df.dtypes)

# Exercise 5 - Check duplicates
print("Duplicate rows:", df.duplicated().sum())
# 46 exact duplicate rows remained. Each is the same order entered twice. Keeping them
# would double-count revenue.
df = df.drop_duplicates()
print("Shape after removing duplicates:", df.shape)

# Exercise 6 - Describe
print(df.describe())
# Suspicious statistics:
# 1. quantity_sold max is 9,999, and the mean (11.4) is almost 4 times the
#    median (3). Business explanation: 9,999 is a placeholder someone
#    typed when the real quantity was unknown. That's a data-entry error,
#    not a sale, so those 3 rows are dropped below.
# 2. revenue max is $59,994, about 140 times the 75th percentile ($431).
#    Business explanation: it comes from a 9,999 row (price x fake
#    quantity), so it goes away when those rows are dropped.
# 3. revenue min is -$3,268 and unit_price min is -$1,774.99. Business
#    explanation: these are returns or refunds, real money that went
#    back to customers, so the rows stay. Removing them would overstate
#    revenue.
# 4. quantity_sold min is 0 (21 rows with $0 revenue). Business
#    explanation: these may be cancelled orders or free replacements.
#    I'm keeping them because they could be real and they don't distort
#    revenue, but I'd ask the sales team before using them in an
#    order count.
df = df[df['quantity_sold'] != 9999]
print("Shape after dropping 9,999 placeholders:", df.shape)
print(df.describe())

# Exercise 7 - Save
df.to_csv('data/clean_sales.csv', index=False)
check = pd.read_csv('data/clean_sales.csv')
check.info()
# order_date comes back as text (object) because a CSV has no date type.
# parse_dates converts it back to datetime64. Use this line in Lab 15.
check = pd.read_csv('data/clean_sales.csv', parse_dates=['order_date'])
check.info()
