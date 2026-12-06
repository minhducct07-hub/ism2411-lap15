"""Lab 15 sales aggregations and charts."""

import calendar
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import StrMethodFormatter
import pandas as pd
import seaborn as sns


script_dir = Path(__file__).resolve().parent
data_path = script_dir / "data" / "clean_sales.csv"
charts_dir = script_dir / "charts"
charts_dir.mkdir(parents=True, exist_ok=True)

if not data_path.exists():
    raise FileNotFoundError(
        f"Missing input file: {data_path}. "
        "Place clean_sales.csv in the data folder next to this script."
    )

df = pd.read_csv(data_path, parse_dates=["order_date"])
required_columns = {"order_date", "region", "product", "revenue"}
missing_columns = required_columns.difference(df.columns)
if missing_columns:
    raise ValueError(f"clean_sales.csv is missing required columns: {sorted(missing_columns)}")
if df["order_date"].isna().any():
    raise ValueError("clean_sales.csv contains order_date values that could not be parsed.")

df["revenue"] = pd.to_numeric(df["revenue"], errors="raise")
# Keep records with a blank region visible instead of silently excluding them from groupby.
df["region"] = df["region"].fillna("").str.strip().replace("", "Unknown")
sns.set_theme(style="whitegrid")


# Exercise 1 - Revenue by region
region_revenue = (
    df.groupby("region")["revenue"]
    .sum()
    .reset_index()
    .sort_values("revenue", ascending=False)
)
top_region = region_revenue.iloc[0]
average_region_revenue = region_revenue["revenue"].mean()

fig, ax = plt.subplots(figsize=(9, 5))
# Seaborn gives the categorical comparison a consistent grid and a concise barplot call.
sns.barplot(
    data=region_revenue,
    x="region",
    y="revenue",
    color="#4C78A8",
    errorbar=None,
    ax=ax,
)
ax.set_title(f"Total Revenue by Region\n{top_region['region']} leads at ${top_region['revenue']:,.2f}")
ax.set_xlabel("Region")
ax.set_ylabel("Total revenue (USD)")
ax.yaxis.set_major_formatter(StrMethodFormatter("${x:,.0f}"))
ax.annotate(
    f"${top_region['revenue']:,.0f}",
    xy=(0, top_region["revenue"]),
    xytext=(0, 7),
    textcoords="offset points",
    ha="center",
    fontweight="bold",
)
fig.tight_layout()
fig.savefig(charts_dir / "q1_revenue_by_region.png", dpi=160, bbox_inches="tight")
plt.close(fig)

print(
    f"Q1 finding: {top_region['region']} drove ${top_region['revenue']:,.2f} in revenue, "
    f"{(top_region['revenue'] / average_region_revenue - 1) * 100:.1f}% above "
    f"the average region's ${average_region_revenue:,.2f}."
)


# Exercise 2 - Monthly revenue trend
df["month"] = df["order_date"].dt.month
monthly_revenue = (
    df.groupby("month")["revenue"]
    .sum()
    .reindex(range(1, 13), fill_value=0)
    .rename("revenue")
    .reset_index()
)
peak_month = monthly_revenue.loc[monthly_revenue["revenue"].idxmax()]
average_monthly_revenue = monthly_revenue["revenue"].mean()
month_names = [calendar.month_abbr[month] for month in range(1, 13)]

fig, ax = plt.subplots(figsize=(10, 5))
ax.plot(
    month_names,
    monthly_revenue["revenue"],
    marker="o",
    linewidth=2,
    color="#2A9D8F",
)
peak_index = int(peak_month["month"]) - 1
ax.annotate(
    f"Peak: ${peak_month['revenue']:,.0f}",
    xy=(peak_index, peak_month["revenue"]),
    xytext=(0, -28),
    textcoords="offset points",
    ha="center",
    va="top",
    fontweight="bold",
)
ax.set_title("Monthly Revenue Trend")
ax.set_xlabel("Month")
ax.set_ylabel("Total revenue (USD)")
ax.yaxis.set_major_formatter(StrMethodFormatter("${x:,.0f}"))
ax.set_xticks(range(12), month_names)
fig.tight_layout()
fig.savefig(charts_dir / "q2_monthly_trend.png", dpi=160, bbox_inches="tight")
plt.close(fig)

print(
    f"Q2 finding: {calendar.month_name[int(peak_month['month'])]} was the peak month at "
    f"${peak_month['revenue']:,.2f}, {(peak_month['revenue'] / average_monthly_revenue - 1) * 100:.1f}% "
    f"above the ${average_monthly_revenue:,.2f} monthly average."
)


# Exercise 3 - Order size distribution
mean_order = df["revenue"].mean()
median_order = df["revenue"].median()
revenue_skew = df["revenue"].skew()
if revenue_skew > 0.5:
    skew_description = "right-skewed"
    skew_interpretation = "the long upper tail pulls the mean up, so the median better represents a typical order"
elif revenue_skew < -0.5:
    skew_description = "left-skewed"
    skew_interpretation = "the long lower tail pulls the mean down, so the median better represents a typical order"
else:
    skew_description = "approximately symmetric"
    skew_interpretation = "the mean and median should be similar, so either can represent a typical order"

fig, ax = plt.subplots(figsize=(9, 5))
ax.hist(df["revenue"], bins=20, color="#72A0C1", edgecolor="white")
ax.axvline(mean_order, color="#E76F51", linestyle="--", linewidth=2, label=f"Mean: ${mean_order:,.2f}")
ax.axvline(median_order, color="#264653", linestyle="-", linewidth=2, label=f"Median: ${median_order:,.2f}")
ax.text(
    0.98,
    0.95,
    f"{skew_description.capitalize()}\n"
    f"Mean: {mean_order:,.0f} USD\nMedian: {median_order:,.0f} USD",
    transform=ax.transAxes,
    ha="right",
    va="top",
    fontsize=10,
    linespacing=1.5,
    bbox={"facecolor": "white", "alpha": 0.85, "edgecolor": "none"},
)
ax.set_title("Order Revenue Distribution")
ax.set_xlabel("Order revenue (USD)")
ax.set_ylabel("Number of orders")
ax.xaxis.set_major_formatter(StrMethodFormatter("${x:,.0f}"))
ax.legend()
fig.tight_layout()
fig.savefig(charts_dir / "q3_order_distribution.png", dpi=160, bbox_inches="tight")
plt.close(fig)

print(f"Q3 median order size: ${median_order:,.2f}")
print(f"Q3 mean order size: ${mean_order:,.2f}")
print(
    f"Q3 finding: The order revenue distribution is {skew_description}; {skew_interpretation}. "
    "The mean remains useful for total-revenue planning."
)


# Exercise 4 - Which products generate the most revenue?
# A sorted horizontal bar chart makes product names easy to scan and compare by revenue.
product_revenue = (
    df.groupby("product")["revenue"]
    .sum()
    .nlargest(10)
    .sort_values(ascending=True)
    .reset_index()
)
top_product = product_revenue.iloc[-1]

fig, ax = plt.subplots(figsize=(10, 6))
bars = ax.barh(product_revenue["product"], product_revenue["revenue"], color="#59A14F")
ax.set_title(f"Top 10 Products by Revenue\n{top_product['product']} leads at ${top_product['revenue']:,.0f}")
ax.set_xlabel("Total revenue (USD)")
ax.set_ylabel("Product")
ax.xaxis.set_major_formatter(StrMethodFormatter("${x:,.0f}"))
ax.set_xlim(right=product_revenue["revenue"].max() * 1.16)
ax.bar_label(bars, labels=[f"${value:,.0f}" for value in product_revenue["revenue"]], padding=3, fontsize=8)
fig.tight_layout()
fig.savefig(charts_dir / "q4_custom.png", dpi=160, bbox_inches="tight")
plt.close(fig)
print(f"Q4 finding: {top_product['product']} generated the most revenue: ${top_product['revenue']:,.2f}.")


# Exercise 6 - Total revenue and order count by region
region_summary = (
    df.groupby("region")["revenue"]
    .agg(total_revenue="sum", order_count="count")
    .reset_index()
)
region_summary["average_order_value"] = (
    region_summary["total_revenue"] / region_summary["order_count"]
)
print("\nExercise 6 - Revenue, order count, and average order value by region")
print(region_summary.to_string(index=False, formatters={
    "total_revenue": "${:,.2f}".format,
    "average_order_value": "${:,.2f}".format,
}))
# South has the most orders (1,560) and the highest average order value ($400.83).


# Reflection - Self-assessment
# 1. Titles name the business question; Q1/Q2 annotate the leaders, Q3 shows the mean and median,
#    and Q4 labels product revenue. Those annotations make each chart's key finding scannable.
# 2. The Q1 and Q2 printed findings give the value and comparison to the relevant average.
#    Q3's mean, median, and skew sentence provide context for the distribution.
# 3. Choosing a fair comparison baseline was the main point to clarify: region revenue is compared
#    with average revenue per region, while monthly revenue is compared with the average month.