import pandas as pd
import os
from pathlib import Path

SHOW_EXAMPLES = False

mpl_config_dir = Path(".matplotlib")
mpl_config_dir.mkdir(exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(mpl_config_dir.resolve()))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def show(title: str, obj, rows: int = 10) -> None:
    if not SHOW_EXAMPLES:
        return
    print(f"\n{'=' * 18} {title} {'=' * 18}")
    if isinstance(obj, pd.Series):
        print(obj.head(rows))
    else:
        print(obj.head(rows).to_string(index=False))


# Load data
df = pd.read_csv("sales.csv", index_col=0)

# Basic cleanup
df["City"] = df["City"].str.strip()
df["Order Date"] = pd.to_datetime(df["Order Date"], errors="coerce")
for col in ["Quantity Ordered", "Price Each", "Month", "Sales"]:
    df[col] = pd.to_numeric(df[col], errors="coerce")
for col in ["Revenue", "Profit Margin", "ProfitMargin", "Profit", "Orders"]:
    if col in df.columns:
        df[col] = pd.to_numeric(df[col], errors="coerce")


# 1) Single aggregation (sum)
ex1 = df.groupby("City")["Sales"].sum().sort_values(ascending=False)
show("1. Sum Sales by City (Series)", ex1)




# 2) Single aggregation as DataFrame
ex2 = (
    df.groupby("City", as_index=False)["Sales"]
    .sum()
    .rename(columns={"Sales": "total_sales"})
    .sort_values("total_sales", ascending=False)
)
show("2. Sum Sales by City (DataFrame)", ex2)


# 3) Multiple aggregations on one column
ex3 = (
    df.groupby("City")["Sales"]
    .agg(["count", "sum", "mean", "min", "max", "median"])
    .sort_values("sum", ascending=False)
)
show("3. Multi Aggregation on Sales", ex3)


# 4) Named aggregations across multiple columns
ex4 = (
    df.groupby("City", as_index=False)
    .agg(
        orders=("Order ID", "count"),
        unique_products=("Product", "nunique"),
        total_qty=("Quantity Ordered", "sum"),
        total_sales=("Sales", "sum"),
        avg_price=("Price Each", "mean"),
    )
    .sort_values("total_sales", ascending=False)
)
show("4. Named Aggregations (Multi Columns)", ex4)


# 5) Group by multiple keys (City + Month)
ex5 = (
    df.groupby(["City", "Month"], as_index=False)
    .agg(monthly_sales=("Sales", "sum"), orders=("Order ID", "count"))
    .sort_values(["City", "Month"])
)
show("5. Group by City and Month", ex5, rows=20)


# 6) size() vs count()
ex6 = (
    df.groupby("City")
    .size()
    .rename("rows")
    .to_frame()
    .join(df.groupby("City")["Order Date"].count().rename("non_null_order_date"))
)
show("6. size() vs count()", ex6)


# 7) Custom functions in agg
ex7 = (
    df.groupby("City")
    .agg(
        total_sales=("Sales", "sum"),
        avg_sales=("Sales", "mean"),
        p90_sales=("Sales", lambda s: s.quantile(0.90)),
        sales_range=("Sales", lambda s: s.max() - s.min()),
    )
    .sort_values("total_sales", ascending=False)
)
show("7. Custom Aggregations", ex7)


# 8) transform() for per-row group metrics
city_totals = df.groupby("City")["Sales"].transform("sum")
ex8 = df.assign(
    city_total_sales=city_totals, pct_of_city_total=(df["Sales"] / city_totals)
)[["Order ID", "City", "Sales", "city_total_sales", "pct_of_city_total"]]
show("8. transform() with Group Totals", ex8)


# 9) filter groups, then aggregate
ex9 = (
    df.groupby("City")
    .filter(lambda g: g["Sales"].sum() > 3_000_000)
    .groupby("City", as_index=False)["Sales"]
    .sum()
    .rename(columns={"Sales": "total_sales"})
    .sort_values("total_sales", ascending=False)
)
show("9. Filter Groups then Aggregate", ex9)


# 10) Top product by sales in each city
city_product = (
    df.groupby(["City", "Product"], as_index=False)["Sales"]
    .sum()
    .rename(columns={"Sales": "product_sales"})
)
top_idx = city_product.groupby("City")["product_sales"].idxmax()
ex10 = city_product.loc[top_idx].sort_values("product_sales", ascending=False)
show("10. Top Product per City", ex10)


# 11) Pivot table (grouping alternative)
ex11 = pd.pivot_table(
    df,
    index="City",
    columns="Month",
    values="Sales",
    aggfunc="sum",
    fill_value=0,
)
show("11. Pivot Table (City x Month Sales)", ex11)


# 12) Time-based grouping with resample
ex12 = (
    df.dropna(subset=["Order Date"])
    .set_index("Order Date")
    .resample("MS")["Sales"]
    .sum()
    .reset_index()
    .rename(columns={"Sales": "monthly_sales"})
)
show("12. Monthly Sales by Order Date", ex12, rows=24)


# 13) Group by Region + Category with HAVING (margin > 25%)
need_cols = ["Region", "Category", "Revenue", "Orders", "Profit Margin"]
ex13 = pd.DataFrame()
if all(c in df.columns for c in need_cols):
    ex13 = (
        df.groupby(["Region", "Category"], as_index=False)
        .agg(
            total_revenue=("Revenue", "sum"),
            order_count=("Orders", "count"),
            avg_margin=("Profit Margin", "mean"),
        )
        .query("avg_margin > 0.25")  # use > 25 if margin is stored as 0-100
    )
    show("13. Region + Category (Avg Margin > 25%)", ex13, rows=20)
else:
    print("\nSkipping ex13: need columns Region, Category, Revenue, Orders, Profit Margin")


# 14) Data visualization (saved to ./charts)
charts_dir = Path("charts")
charts_dir.mkdir(exist_ok=True)

# Top cities by total sales
top_cities = ex2.head(10).sort_values("total_sales")
plt.figure(figsize=(10, 5))
plt.barh(top_cities["City"], top_cities["total_sales"], color="#2A9D8F")
plt.title("Top 10 Cities by Total Sales")
plt.xlabel("Total Sales")
plt.ylabel("City")
plt.tight_layout()
plt.savefig(charts_dir / "top_cities_sales.png", dpi=150)
plt.close()

# Monthly sales trend
plt.figure(figsize=(10, 5))
plt.plot(ex12["Order Date"], ex12["monthly_sales"], marker="o", color="#E76F51")
plt.title("Monthly Sales Trend")
plt.xlabel("Month")
plt.ylabel("Sales")
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(charts_dir / "monthly_sales_trend.png", dpi=150)
plt.close()

# Region + category margin chart (only if ex13 exists)
if not ex13.empty:
    margin_plot = ex13.sort_values("avg_margin", ascending=False).head(12)
    labels = margin_plot["Region"] + " | " + margin_plot["Category"]
    plt.figure(figsize=(12, 6))
    plt.bar(labels, margin_plot["avg_margin"], color="#264653")
    plt.axhline(0.25, color="red", linestyle="--", linewidth=1, label="25% threshold")
    plt.title("Avg Profit Margin by Region + Category")
    plt.ylabel("Avg Profit Margin")
    plt.xticks(rotation=45, ha="right")
    plt.legend()
    plt.tight_layout()
    plt.savefig(charts_dir / "region_category_margin.png", dpi=150)
    plt.close()

print(f"\nCharts saved in: {charts_dir.resolve()}")
