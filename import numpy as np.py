import numpy as np
import pandas as pd

# ==========================================
# STEP 1: Create raw synthetic dataset
# (Added messy IDs and a negative stock value on purpose to test cleaning)
# ==========================================
raw_inventory = pd.DataFrame({
    "sku_id": [" sku-101 ", "SKU-102", "sku-103", "SKU-104 ", "sku_105", "SKU-106", " SKU-107", "SKU-108"],
    "item_name": [
        "USB-C Cable", "Wireless Mouse", "Laptop Stand", "Mechanical Keyboard",
        "HDMI Adapter", "Power Bank 10000mAh", "Webcam HD", "Earphones Wired"
    ],
    "warehouse": ["wh_del ", "WH-MUM", "wh-blr", "WH-DEL", "WH_MUM", "WH-BLR", "wh-del", "WH-MUM"],
    "supplier": [
        "Apex Tech", "Metro Traders", "Bharat Supplies", "Metro Traders",
        "Apex Tech", "Vikas Logistics", "Vikas Logistics", "Bharat Supplies"
    ],
    "stock_on_hand": [120, -10, 260, 95, 340, 80, 140, 410],
    "reorder_point": [150, 100, 120, 110, 180, 130, 120, 200],
    "lead_time_days": [5, 7, 4, 8, 5, 10, 9, 3]
})

# 10 days of daily unit sales for each SKU
daily_sales_data = {
    "SKU-101": [20, 25, 22, 30, 28, 24, 26, 32, 23, 30],
    "SKU-102": [15, 18, 12, 20, 16, 14, 22, 19, 17, 17],
    "SKU-103": [10, 12, 11, 14, 13, 12, 15, 11, 10, 12],
    "SKU-104": [14, 16, 15, 22, 18, 12, 20, 17, 16, 20],
    "SKU-105": [28, 30, 32, 29, 31, 35, 30, 27, 28, 30],
    "SKU-106": [18, 24, 20, 26, 22, 19, 25, 28, 17, 21],
    "SKU-107": [15, 18, 22, 16, 20, 24, 19, 17, 21, 18],
    "SKU-108": [35, 38, 40, 42, 36, 44, 39, 41, 45, 40]
}

# ==========================================
# STEP 2: Clean IDs and validate quantities
# ==========================================
df = raw_inventory.copy()

# Strip extra spaces, fix underscores to hyphens, and convert to uppercase
df["sku_id"] = df["sku_id"].str.strip().str.replace("_", "-", regex=False).str.upper()
df["warehouse"] = df["warehouse"].str.strip().str.replace("_", "-", regex=False).str.upper()

# Check for invalid negative stock and replace with 0
invalid_rows = df[df["stock_on_hand"] < 0]
if not invalid_rows.empty:
    print("Invalid negative stock found and reset to 0:")
    print(invalid_rows[["sku_id", "stock_on_hand"]], "\n")
    df["stock_on_hand"] = df["stock_on_hand"].clip(lower=0)

# Validate lead time and reorder point are positive
assert (df["lead_time_days"] > 0).all(), "Lead time must be greater than 0"
assert (df["reorder_point"] >= 0).all(), "Reorder point cannot be negative"

# ==========================================
# STEP 3: Demand stats & NumPy buffer calculations
# ==========================================
avg_demands = []
std_demands = []
p90_demands = []

for sku in df["sku_id"]:
    sales_arr = np.array(daily_sales_data[sku])
    avg_demands.append(np.mean(sales_arr))
    std_demands.append(np.std(sales_arr))           # population std dev (ddof=0)
    p90_demands.append(np.percentile(sales_arr, 90)) # 90th percentile daily demand

df["avg_daily_demand"] = np.round(avg_demands, 2)
df["demand_std"] = np.round(std_demands, 2)
df["p90_daily_demand"] = np.round(p90_demands, 2)

# Lead-time demand = avg daily demand * lead time
df["lead_time_demand"] = np.round(df["avg_daily_demand"] * df["lead_time_days"], 2)

# Percentile-based safety buffer = extra demand if sales hit 90th percentile during lead time
df["safety_buffer"] = np.round((df["p90_daily_demand"] - df["avg_daily_demand"]) * df["lead_time_days"], 2)

# Total stock needed to survive the lead time safely
df["total_required"] = np.round(df["lead_time_demand"] + df["safety_buffer"], 2)

# Days of cover left with current stock
df["days_of_cover"] = np.round(df["stock_on_hand"] / df["avg_daily_demand"], 2)

# ==========================================
# STEP 4: Flag stockout risk & calculate risk score
# ==========================================
df["below_rop"] = df["stock_on_hand"] < df["reorder_point"]
df["stockout_risk"] = df["stock_on_hand"] < df["total_required"]

# Simple 0-100 Risk Score:
# 1) Stock deficit vs required stock -> max 60 points
# 2) Demand variability (CV = std/mean * 100) -> max 20 points
# 3) Supplier lead time (lead_time * 2, capped at 20) -> max 20 points
deficit_ratio = np.maximum(0, (df["total_required"] - df["stock_on_hand"]) / df["total_required"])
deficit_pts = deficit_ratio * 60
cv_pts = np.minimum(20, (df["demand_std"] / df["avg_daily_demand"]) * 100)
lt_pts = np.minimum(20, df["lead_time_days"] * 2)

df["risk_score"] = np.round(deficit_pts + cv_pts + lt_pts, 2)

# Assign risk level label
def get_risk_level(score):
    if score >= 70:
        return "Critical"
    elif score >= 45:
        return "High"
    elif score >= 30:
        return "Medium"
    else:
        return "Low"

df["risk_level"] = df["risk_score"].apply(get_risk_level)

# Rank SKUs from highest risk to lowest risk
df = df.sort_values(by="risk_score", ascending=False).reset_index(drop=True)
df["risk_rank"] = df.index + 1

# Suggested order quantity for at-risk SKUs:
# Cover the current gap + 7 days of normal cycle stock
def calc_order_qty(row):
    if row["stockout_risk"] or row["below_rop"]:
        gap = max(0, row["total_required"] - row["stock_on_hand"])
        return int(np.ceil(round(gap + (row["avg_daily_demand"] * 7), 2)))
    return 0

df["recommended_order_qty"] = df.apply(calc_order_qty, axis=1)

# ==========================================
# STEP 5: Supplier & Warehouse summaries
# ==========================================
supplier_summary = df.groupby("supplier").agg(
    sku_count=("sku_id", "count"),
    avg_lead_time=("lead_time_days", "mean"),
    skus_at_risk=("stockout_risk", "sum")
).reset_index()

warehouse_summary = df.groupby("warehouse").agg(
    sku_count=("sku_id", "count"),
    total_stock=("stock_on_hand", "sum"),
    skus_at_risk=("stockout_risk", "sum")
).reset_index()

# ==========================================
# STEP 6: Print & Export submission files
# ==========================================
risk_register = df[[
    "risk_rank", "sku_id", "item_name", "warehouse", "supplier",
    "stock_on_hand", "reorder_point", "lead_time_days",
    "avg_daily_demand", "demand_std", "lead_time_demand",
    "safety_buffer", "total_required", "days_of_cover",
    "below_rop", "stockout_risk", "risk_score", "risk_level"
]]

replenishment_list = df[df["recommended_order_qty"] > 0][[
    "risk_rank", "sku_id", "item_name", "warehouse", "supplier",
    "stock_on_hand", "total_required", "days_of_cover",
    "lead_time_days", "recommended_order_qty", "risk_level"
]]

print("=== SKU RISK REGISTER ===")
print(risk_register.to_string(index=False))

print("\n=== REPLENISHMENT PRIORITY LIST ===")
print(replenishment_list.to_string(index=False))

print("\n=== SUPPLIER COMPARISON ===")
print(supplier_summary.to_string(index=False))

print("\n=== WAREHOUSE INVENTORY SUMMARY ===")
print(warehouse_summary.to_string(index=False))

# Export files for submission
risk_register.to_csv("sku_risk_register.csv", index=False)
replenishment_list.to_csv("replenishment_priority_list.csv", index=False)
print("\nSaved 'sku_risk_register.csv' and 'replenishment_priority_list.csv' successfully.")