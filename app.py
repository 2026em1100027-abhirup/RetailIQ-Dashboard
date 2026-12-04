# ============================================================
# RETAILIQ — RETAIL PERFORMANCE INTELLIGENCE
# BITS Pilani Digital | Data Visualization and Storytelling
# ============================================================

from pathlib import Path
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# ------------------------------------------------------------
# 1. Page configuration & editable identity
# ------------------------------------------------------------

st.set_page_config(
    page_title="RetailIQ | Performance Intelligence",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

COLORS = {
    "navy": "#142D3C",
    "sales": "#315B7D",
    "profit": "#167D8D",
    "loss": "#B84C65",
    "discount": "#B58B42",
    "neutral": "#64748B",
    "gold": "#E5C68E",
    "background": "#F8F7F4",
}

# Edit these details before running or submitting
STUDENT_NAME = "Abhirup Das"
STUDENT_ID = "2026EM1100027"
INSTITUTION = "BITS Pilani Digital"
PROGRAMME = "MSc Data Science & Artificial Intelligence"
COURSE = "Data Visualization and Storytelling"

# ------------------------------------------------------------
# 2. Custom styling
# ------------------------------------------------------------

st.markdown(
    """
<style>

/* MAIN DASHBOARD */

.block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
    max-width: 1600px;
}

/* SIDEBAR SCROLLBAR */

[data-testid="stSidebarContent"] {
    overflow-y: scroll !important;
    scrollbar-gutter: stable;
    scrollbar-width: thin;
    scrollbar-color: #B58B42 #284654;
}

[data-testid="stSidebarContent"]::-webkit-scrollbar {
    width: 9px;
}

[data-testid="stSidebarContent"]::-webkit-scrollbar-track {
    background: #284654;
}

[data-testid="stSidebarContent"]::-webkit-scrollbar-thumb {
    background: #B58B42;
    border-radius: 8px;
    border: 2px solid #284654;
}

[data-testid="stSidebarContent"]::-webkit-scrollbar-thumb:hover {
    background: #E5C68E;
}

/* COMPACT SIDEBAR SPACING */

[data-testid="stSidebar"] [data-testid="stVerticalBlock"] {
    gap: 0.65rem;
}

[data-testid="stSidebar"] hr {
    margin: 0.5rem 0;
}

/* KPI CARDS */

[data-testid="stMetric"] {
    background-color: #FFFFFF;
    border: 1px solid #E4E1DA;
    border-top: 3px solid #B58B42;
    padding: 20px;
    border-radius: 12px;
    box-shadow: 0 4px 14px rgba(20, 45, 60, 0.05);
}

[data-testid="stMetricValue"] {
    font-weight: 700;
    color: #142D3C;
}

/* EXECUTIVE HEADER */

.hero {
    background: linear-gradient(
        120deg,
        #142D3C 0%,
        #254654 100%
    );
    padding: 30px 34px;
    border-radius: 14px;
    border-bottom: 4px solid #B58B42;
    color: white;
    margin-bottom: 24px;
}

.hero h1 {
    color: #FFFFFF;
    margin: 8px 0;
    padding: 0;
    font-size: 38px;
    font-weight: 700;
}

.hero p {
    color: #D4E0E5;
    margin: 8px 0;
    font-size: 15px;
}

.eyebrow {
    color: #E5C68E;
    font-size: 12px;
    letter-spacing: 2px;
    font-weight: 600;
}

.author {
    color: #E5C68E;
    font-size: 13px;
    margin-top: 18px;
    padding-top: 14px;
    border-top: 1px solid rgba(229, 198, 142, 0.3);
}

/* CHART CONTAINERS */

[data-testid="stPlotlyChart"] {
    background: #FFFFFF;
    border: 1px solid #E4E1DA;
    border-radius: 12px;
    padding: 8px;
}

/* HEADINGS */

h1, h2, h3, h4 {
    letter-spacing: -0.4px;
}

</style>
""",
    unsafe_allow_html=True,
)

# ------------------------------------------------------------
# 3. Load the validated analytical dataset
# ------------------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent
CANDIDATE_PATHS = [
    BASE_DIR / "data" / "BITS_Retail_Cleaned_Integrated.csv",
    BASE_DIR / "BITS_Retail_Cleaned_Integrated.csv",
]

BANDS = [
    "0%",
    ">0–10%",
    ">10–20%",
    ">20–30%",
    ">30–50%",
    ">50–100%",
]


def resolve_data_path() -> Path:
    for path in CANDIDATE_PATHS:
        if path.exists():
            return path
    raise FileNotFoundError(
        "Could not find 'BITS_Retail_Cleaned_Integrated.csv' in "
        f"'{BASE_DIR / 'data'}' or '{BASE_DIR}'."
    )


@st.cache_data
def load_data():
    data_path = resolve_data_path()
    data = pd.read_csv(data_path)

    required_columns = {
        "Order_ID",
        "Order_Date",
        "Region",
        "Category",
        "Subcategory",
        "Customer_Segment",
        "Quantity",
        "Sales",
        "Profit",
        "Gross_Sales",
        "Total_Cost",
        "Discount_Pct",
    }

    missing = required_columns - set(data.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    data["Order_Date"] = pd.to_datetime(data["Order_Date"], errors="raise")
    data["Year"] = data["Order_Date"].dt.year
    data["Month"] = data["Order_Date"].dt.month
    data["Year_Month"] = data["Order_Date"].dt.to_period("M").dt.to_timestamp()

    data["Discount_Percent"] = data["Discount_Pct"] * 100
    data["Discount_Band"] = pd.cut(
        data["Discount_Percent"],
        bins=[-0.001, 0, 10, 20, 30, 50, 100],
        labels=BANDS,
    )

    data["Profit_Margin"] = (
        data["Profit"].div(data["Sales"].replace(0, np.nan)).mul(100)
    )
    data["Loss_Making"] = data["Profit"] < 0
    data["Product_Group"] = data["Category"] + " | " + data["Subcategory"]

    if not data["Order_ID"].is_unique:
        raise ValueError("Duplicate Order IDs detected.")

    if data["Discount_Band"].isna().any():
        raise ValueError("Invalid discount values detected.")

    if not np.allclose(data["Sales"] - data["Total_Cost"], data["Profit"]):
        raise ValueError("Profit reconciliation failed.")

    return data


try:
    df = load_data()
except Exception as error:
    st.error(f"Unable to load analytical dataset: {error}")
    st.stop()

# ------------------------------------------------------------
# 4. Reusable business aggregation & formatting helpers
# ------------------------------------------------------------


def summarize(data, group):
    summary = (
        data.groupby(group, observed=True)
        .agg(
            Sales=("Sales", "sum"),
            Profit=("Profit", "sum"),
            Orders=("Order_ID", "nunique"),
            Units=("Quantity", "sum"),
            Loss_Orders=("Loss_Making", "sum"),
        )
        .reset_index()
    )

    summary["Margin"] = (
        summary["Profit"].div(summary["Sales"].replace(0, np.nan)).mul(100)
    )
    summary["Loss_Rate"] = summary["Loss_Orders"] / summary["Orders"] * 100
    summary["Sales_Lakh"] = summary["Sales"] / 100000
    summary["Profit_Lakh"] = summary["Profit"] / 100000

    return summary


def money(value):
    if abs(value) >= 10000000:
        return f"₹{value / 10000000:,.2f} Cr"
    if abs(value) >= 100000:
        return f"₹{value / 100000:,.2f} L"
    return f"₹{value:,.2f}"


def margin(data):
    sales = data["Sales"].sum()
    if sales == 0:
        return np.nan
    return data["Profit"].sum() / sales * 100


def show_chart(fig, key):
    fig.update_layout(
        template="plotly_white",
        font=dict(family="Arial", size=12, color=COLORS["navy"]),
        title_font_size=17,
        margin=dict(l=25, r=25, t=65, b=35),
        height=370,
        legend_title_text="",
    )

    st.plotly_chart(
        fig,
        width="stretch",
        theme=None,
        key=key,
        config={"displaylogo": False},
    )


# ------------------------------------------------------------
# 5. Dashboard sidebar and navigation
# ------------------------------------------------------------

st.sidebar.title("RetailIQ")
st.sidebar.caption("Retail Performance Intelligence")
st.sidebar.divider()

page = st.sidebar.radio(
    "Navigation",
    [
        "Executive Overview",
        "Sales & Seasonality",
        "Regional Analysis",
        "Product Portfolio",
        "Discount Strategy",
        "Strategic Recommendations",
    ],
)

st.sidebar.divider()
st.sidebar.subheader("Global Filters")

filter_columns = {
    "Year": "Year",
    "Region": "Region",
    "Category": "Product Category",
    "Customer_Segment": "Customer Segment",
}


def reset_filters():
    for column in filter_columns:
        st.session_state[f"filter_{column}"] = "All"


st.sidebar.button("Reset All Filters", on_click=reset_filters)

selected_filters = {}

for column, label in filter_columns.items():
    options = ["All"] + sorted(df[column].dropna().unique().tolist())
    selected_filters[column] = st.sidebar.selectbox(
        label, options=options, key=f"filter_{column}"
    )

filtered = df.copy()

for column, value in selected_filters.items():
    if value != "All":
        filtered = filtered[filtered[column] == value]

st.sidebar.divider()
st.sidebar.caption(f"Showing {len(filtered):,} of {len(df):,} transactions")
st.sidebar.caption(f"{INSTITUTION} | {STUDENT_ID}")

# ------------------------------------------------------------
# 6. Main dashboard header
# ------------------------------------------------------------

st.html(
    f"""
<div class="hero">

    <div class="eyebrow">
        RETAIL INTELLIGENCE • 2024–2026
    </div>

    <h1>RetailIQ</h1>

    <p style="font-size:21px; color:#FFFFFF;">
        From Raw Data to Business Decisions
    </p>

    <p>
        Strategic Business Intelligence &amp;
        Financial Performance Analytics
    </p>

    <div class="author">
        Designed and Developed by
        <strong>{STUDENT_NAME}</strong> ({STUDENT_ID})
        <br>
        {INSTITUTION} |
        {PROGRAMME}
    </div>

</div>
"""
)

st.subheader(page)

active_filters = [
    f"{filter_columns[column]}: {value}"
    for column, value in selected_filters.items()
    if value != "All"
]

st.caption(
    "Active filters: "
    + (" | ".join(active_filters) if active_filters else "All transactions")
)

if filtered.empty:
    st.warning(
        "No transactions match the selected filters. "
        "Please change or reset your filters."
    )
    st.stop()

# ------------------------------------------------------------
# 7. Dynamic executive KPIs
# ------------------------------------------------------------

total_sales = filtered["Sales"].sum()
total_profit = filtered["Profit"].sum()
profit_margin = margin(filtered)
total_orders = filtered["Order_ID"].nunique()

k1, k2, k3, k4 = st.columns(4)

k1.metric("Total Net Sales", money(total_sales))
k2.metric("Total Profit", money(total_profit))
k3.metric("Profit Margin", f"{profit_margin:.2f}%")
k4.metric("Total Orders", f"{total_orders:,}")

st.divider()

# ------------------------------------------------------------
# 8. Prepare filtered analytical summaries
# ------------------------------------------------------------

annual = summarize(filtered, "Year").sort_values("Year")
monthly = summarize(filtered, "Year_Month").sort_values("Year_Month")
regional = summarize(filtered, "Region").sort_values("Sales", ascending=False)
category = summarize(filtered, "Category").sort_values("Sales", ascending=False)
subcategory = summarize(filtered, "Product_Group").sort_values(
    "Profit", ascending=False
)
discount = summarize(filtered, "Discount_Band")
discount["Discount_Band"] = discount["Discount_Band"].astype(str)

# ============================================================
# ANALYTICAL DASHBOARD SECTIONS
# ============================================================


def financial_comparison(data, dimension, title):
    chart_data = data.melt(
        id_vars=[dimension],
        value_vars=["Sales_Lakh", "Profit_Lakh"],
        var_name="Measure",
        value_name="Amount",
    )

    chart_data["Measure"] = chart_data["Measure"].map(
        {"Sales_Lakh": "Net Sales", "Profit_Lakh": "Profit"}
    )

    fig = px.bar(
        chart_data,
        x=dimension,
        y="Amount",
        color="Measure",
        barmode="group",
        color_discrete_map={
            "Net Sales": COLORS["sales"],
            "Profit": COLORS["profit"],
        },
        title=title,
        labels={
            "Amount": "Amount (₹ Lakh)",
            dimension: dimension.replace("_", " "),
        },
    )

    fig.update_yaxes(rangemode="tozero", zeroline=True)
    return fig


def margin_chart(data, dimension, title):
    chart_data = data.sort_values("Margin")

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=chart_data["Margin"],
            y=chart_data[dimension],
            orientation="h",
            marker_color=np.where(
                chart_data["Margin"] >= 0, COLORS["profit"], COLORS["loss"]
            ),
            text=[f"{value:.2f}%" for value in chart_data["Margin"]],
            textposition="auto",
        )
    )

    fig.update_layout(
        title=title,
        xaxis_title="Profit Margin (%)",
        yaxis_title=None,
    )
    fig.update_xaxes(rangemode="tozero")
    return fig


def monthly_chart():
    periods = pd.date_range(
        start=monthly["Year_Month"].min(),
        end=monthly["Year_Month"].max(),
        freq="MS",
    )

    chart_data = (
        monthly.set_index("Year_Month")[["Sales_Lakh"]]
        .reindex(periods, fill_value=0)
        .rename_axis("Year_Month")
        .reset_index()
    )

    fig = px.line(
        chart_data,
        x="Year_Month",
        y="Sales_Lakh",
        markers=True,
        title="Monthly Net Sales Trend",
        labels={
            "Year_Month": "Month",
            "Sales_Lakh": "Net Sales (₹ Lakh)",
        },
    )

    fig.update_traces(line_color=COLORS["sales"], line_width=3)
    fig.update_yaxes(rangemode="tozero")
    return fig


# ------------------------------------------------------------
# PAGE 1 — EXECUTIVE OVERVIEW
# ------------------------------------------------------------

if page == "Executive Overview":
    st.markdown("### Business Performance at a Glance")

    c1, c2 = st.columns(2)

    with c1:
        fig = financial_comparison(
            annual.assign(Year=annual["Year"].astype(str)),
            "Year",
            "Annual Sales and Profit",
        )
        show_chart(fig, "overview_annual")

    with c2:
        show_chart(monthly_chart(), "overview_monthly")

    c3, c4 = st.columns(2)

    with c3:
        show_chart(
            financial_comparison(
                regional, "Region", "Regional Financial Performance"
            ),
            "overview_region",
        )

    with c4:
        fig = px.bar(
            category.sort_values("Sales_Lakh"),
            x="Sales_Lakh",
            y="Category",
            orientation="h",
            title="Product Category Sales Contribution",
            text_auto=".2f",
            color_discrete_sequence=[COLORS["sales"]],
            labels={"Sales_Lakh": "Net Sales (₹ Lakh)"},
        )
        show_chart(fig, "overview_category")

    leading_region = regional.loc[regional["Sales"].idxmax()]
    leading_category = category.loc[category["Sales"].idxmax()]
    loss_rate = filtered["Loss_Making"].mean() * 100

    st.markdown("### Management Insights")

    a, b, c = st.columns(3)

    with a:
        st.info(
            f"**Revenue leadership**\n\n"
            f"{leading_region['Region']} generates "
            f"the highest regional sales within "
            f"the current selection."
        )

    with b:
        share = leading_category["Sales"] / total_sales * 100
        st.info(
            f"**Product concentration**\n\n"
            f"{leading_category['Category']} contributes "
            f"{share:.2f}% of selected net sales."
        )

    with c:
        st.info(
            f"**Financial risk**\n\n"
            f"{loss_rate:.2f}% of selected "
            f"transactions are loss-making."
        )


# ------------------------------------------------------------
# PAGE 2 — SALES AND SEASONALITY
# ------------------------------------------------------------

elif page == "Sales & Seasonality":
    st.markdown("### How have sales changed from 2024 to 2026?")

    annual["Growth"] = annual["Sales"].pct_change() * 100
    annual["Average_Order_Value"] = annual["Sales"] / annual["Orders"]

    c1, c2 = st.columns(2)

    with c1:
        fig = financial_comparison(
            annual.assign(Year=annual["Year"].astype(str)),
            "Year",
            "Annual Financial Performance",
        )
        show_chart(fig, "sales_annual")

    with c2:
        fig = px.line(
            annual.assign(Year=annual["Year"].astype(str)),
            x="Year",
            y="Margin",
            markers=True,
            title="Annual Profit Margin",
            labels={"Margin": "Profit Margin (%)"},
        )
        fig.update_traces(line_color=COLORS["profit"], line_width=3)
        show_chart(fig, "sales_margin")

    show_chart(monthly_chart(), "sales_monthly")

    heatmap = (
        filtered.pivot_table(
            index="Year", columns="Month", values="Sales", aggfunc="sum"
        )
        .reindex(columns=range(1, 13))
        .fillna(0)
    )
    heatmap = heatmap / 100000
    heatmap.columns = [
        "Jan",
        "Feb",
        "Mar",
        "Apr",
        "May",
        "Jun",
        "Jul",
        "Aug",
        "Sep",
        "Oct",
        "Nov",
        "Dec",
    ]
    heatmap.index = heatmap.index.astype(str)

    fig = px.imshow(
        heatmap,
        text_auto=".1f",
        aspect="auto",
        color_continuous_scale="Blues",
        title="Monthly Sales Seasonality",
        labels={"color": "Sales (₹ Lakh)", "x": "Month", "y": "Year"},
    )
    show_chart(fig, "sales_heatmap")

    st.markdown("### Supporting Annual Readings")

    st.dataframe(
        annual[
            [
                "Year",
                "Sales_Lakh",
                "Profit_Lakh",
                "Margin",
                "Orders",
                "Growth",
                "Average_Order_Value",
            ]
        ]
        .round(2)
        .rename(
            columns={
                "Sales_Lakh": "Sales (₹ Lakh)",
                "Profit_Lakh": "Profit (₹ Lakh)",
                "Margin": "Margin (%)",
                "Growth": "YoY Growth (%)",
                "Average_Order_Value": "Avg. Order Value (₹)",
            }
        ),
        hide_index=True,
        width="stretch",
    )

    st.caption(
        "Seasonality findings are descriptive and based "
        "on three annual observation cycles."
    )


# ------------------------------------------------------------
# PAGE 3 — REGIONAL ANALYSIS
# ------------------------------------------------------------

elif page == "Regional Analysis":
    st.markdown("### Does higher sales always mean higher profitability?")

    c1, c2 = st.columns(2)

    with c1:
        show_chart(
            financial_comparison(
                regional, "Region", "Regional Sales and Profit"
            ),
            "region_comparison",
        )

    with c2:
        fig = margin_chart(regional, "Region", "Regional Profit Margin")
        fig.add_vline(
            x=profit_margin,
            line_dash="dash",
            line_color=COLORS["discount"],
            annotation_text="Selected overall margin",
        )
        show_chart(fig, "region_margin")

    fig = px.scatter(
        regional,
        x="Sales_Lakh",
        y="Margin",
        size="Orders",
        text="Region",
        color="Region",
        title="Revenue Scale versus Financial Efficiency",
        labels={
            "Sales_Lakh": "Net Sales (₹ Lakh)",
            "Margin": "Profit Margin (%)",
        },
    )
    fig.update_traces(textposition="top center")
    fig.update_layout(showlegend=False)
    show_chart(fig, "region_efficiency")

    st.markdown("### Regional Performance Rankings")

    regional["Sales Rank"] = (
        regional["Sales"].rank(ascending=False, method="min").astype(int)
    )
    regional["Profit Rank"] = (
        regional["Profit"].rank(ascending=False, method="min").astype(int)
    )
    regional["Margin Rank"] = (
        regional["Margin"].rank(ascending=False, method="min").astype(int)
    )

    st.dataframe(
        regional[
            [
                "Region",
                "Sales_Lakh",
                "Profit_Lakh",
                "Margin",
                "Sales Rank",
                "Profit Rank",
                "Margin Rank",
            ]
        ]
        .round(2)
        .rename(
            columns={
                "Sales_Lakh": "Sales (₹ Lakh)",
                "Profit_Lakh": "Profit (₹ Lakh)",
                "Margin": "Margin (%)",
            }
        ),
        hide_index=True,
        width="stretch",
    )

    st.info(
        "Evaluate revenue, absolute profit and profit "
        "margin together. Revenue leadership does not "
        "necessarily imply the highest financial efficiency."
    )


# ------------------------------------------------------------
# PAGE 4 — PRODUCT PORTFOLIO
# ------------------------------------------------------------

elif page == "Product Portfolio":
    st.markdown(
        "### Which product groups contribute most "
        "and least to business performance?"
    )

    c1, c2 = st.columns(2)

    with c1:
        fig = px.pie(
            category,
            names="Category",
            values="Sales",
            hole=0.58,
            title="Category Revenue Contribution",
            color="Category",
            color_discrete_map={
                "Technology": COLORS["sales"],
                "Furniture": COLORS["profit"],
                "Office Supplies": COLORS["discount"],
            },
        )
        fig.update_traces(textinfo="percent+label")
        show_chart(fig, "product_donut")

    with c2:
        show_chart(
            margin_chart(category, "Category", "Category Profitability"),
            "product_margin",
        )

    c3, c4 = st.columns(2)

    with c3:
        fig = px.bar(
            subcategory.sort_values("Sales_Lakh"),
            x="Sales_Lakh",
            y="Product_Group",
            orientation="h",
            color_discrete_sequence=[COLORS["sales"]],
            title="Subcategory Sales Rankings",
            labels={
                "Sales_Lakh": "Net Sales (₹ Lakh)",
                "Product_Group": "Subcategory",
            },
        )
        show_chart(fig, "product_sales_rank")

    with c4:
        chart_data = subcategory.sort_values("Profit")
        fig = go.Figure(
            go.Bar(
                x=chart_data["Profit_Lakh"],
                y=chart_data["Product_Group"],
                orientation="h",
                marker_color=np.where(
                    chart_data["Profit"] >= 0,
                    COLORS["profit"],
                    COLORS["loss"],
                ),
            )
        )
        fig.update_layout(
            title="Subcategory Profit Rankings",
            xaxis_title="Profit (₹ Lakh)",
        )
        show_chart(fig, "product_profit_rank")

    st.markdown("### Customer Segment Contribution")

    segments = summarize(filtered, "Customer_Segment")
    show_chart(
        financial_comparison(
            segments,
            "Customer_Segment",
            "Customer Segment Financial Performance",
        ),
        "product_segments",
    )

    st.info(
        "Product contribution and profit margin measure "
        "different aspects of business performance. "
        "A smaller product group may still generate "
        "an attractive margin."
    )


# ------------------------------------------------------------
# PAGE 5 — DISCOUNT STRATEGY
# ------------------------------------------------------------

elif page == "Discount Strategy":
    st.markdown("### Promotional Effectiveness and Financial Risk")

    c1, c2 = st.columns(2)

    with c1:
        fig = go.Figure(
            go.Bar(
                x=discount["Discount_Band"],
                y=discount["Margin"],
                marker_color=np.where(
                    discount["Margin"] >= 0,
                    COLORS["profit"],
                    COLORS["loss"],
                ),
                text=[f"{value:.2f}%" for value in discount["Margin"]],
                textposition="auto",
                customdata=discount["Orders"],
                hovertemplate=(
                    "Discount: %{x}<br>"
                    "Margin: %{y:.2f}%<br>"
                    "Orders: %{customdata}"
                    "<extra></extra>"
                ),
            )
        )
        fig.update_layout(
            title="Profit Margin by Discount Band",
            xaxis_title="Discount Band",
            yaxis_title="Profit Margin (%)",
        )
        fig.add_hline(y=0, line_dash="dash", line_color="gray")
        show_chart(fig, "discount_margin")

    with c2:
        fig = px.bar(
            discount,
            x="Discount_Band",
            y="Loss_Rate",
            hover_data=["Orders", "Loss_Orders"],
            text_auto=".1f",
            title="Loss-Making Order Percentage",
            color_discrete_sequence=[COLORS["discount"]],
            labels={
                "Discount_Band": "Discount Band",
                "Loss_Rate": "Loss-Making Orders (%)",
            },
        )
        fig.update_yaxes(range=[0, 100])
        show_chart(fig, "discount_risk")

    scatter_data = filtered.assign(
        Sales_Lakh=filtered["Sales"] / 100000,
        Profit_Thousand=filtered["Profit"] / 1000,
        Outcome=np.where(
            filtered["Profit"] < 0, "Loss-Making", "Non-Loss-Making"
        ),
    )

    c3, c4 = st.columns(2)

    with c3:
        fig = px.scatter(
            scatter_data,
            x="Discount_Percent",
            y="Sales_Lakh",
            opacity=0.45,
            title="Discount versus Transaction Sales",
            color_discrete_sequence=[COLORS["sales"]],
            labels={
                "Discount_Percent": "Discount (%)",
                "Sales_Lakh": "Net Sales (₹ Lakh)",
            },
        )
        show_chart(fig, "discount_sales")

    with c4:
        fig = px.scatter(
            scatter_data,
            x="Discount_Percent",
            y="Profit_Thousand",
            color="Outcome",
            opacity=0.55,
            title="Discount versus Transaction Profit",
            color_discrete_map={
                "Non-Loss-Making": COLORS["profit"],
                "Loss-Making": COLORS["loss"],
            },
            labels={
                "Discount_Percent": "Discount (%)",
                "Profit_Thousand": "Profit (₹ Thousand)",
            },
        )
        fig.add_hline(y=0, line_dash="dash", line_color="gray")
        show_chart(fig, "discount_profit")

    st.markdown("### Discount-Band Financial Readings")

    st.dataframe(
        discount[
            [
                "Discount_Band",
                "Orders",
                "Sales_Lakh",
                "Profit_Lakh",
                "Margin",
                "Loss_Orders",
                "Loss_Rate",
            ]
        ]
        .round(2)
        .rename(
            columns={
                "Discount_Band": "Discount Band",
                "Sales_Lakh": "Sales (₹ Lakh)",
                "Profit_Lakh": "Profit (₹ Lakh)",
                "Margin": "Margin (%)",
                "Loss_Orders": "Loss Orders",
                "Loss_Rate": "Loss Rate (%)",
            }
        ),
        hide_index=True,
        width="stretch",
    )

    st.markdown("### Supporting Correlation Analysis")

    variables = [
        "Discount_Percent",
        "Sales",
        "Profit",
        "Profit_Margin",
        "Quantity",
    ]

    correlation = pd.DataFrame(
        {
            "Pearson": filtered[variables].corr(method="pearson")[
                "Discount_Percent"
            ],
            "Spearman": filtered[variables].corr(method="spearman")[
                "Discount_Percent"
            ],
        }
    ).drop(index="Discount_Percent")

    st.dataframe(correlation.round(3), width="stretch")

    st.warning(
        "Discount relationships are descriptive, not causal. "
        "Discounts directly enter the financial formulas, "
        "while product mix and promotional targeting may "
        "also influence profitability. Small discount bands "
        "should be interpreted cautiously."
    )


# ------------------------------------------------------------
# PAGE 6 — STRATEGIC RECOMMENDATIONS
# ------------------------------------------------------------

elif page == "Strategic Recommendations":
    st.markdown("### Evidence-Based Management Priorities")

    st.caption(
        "The two recommendations are based on the full "
        "2024–2026 dataset. Evidence for the current "
        "filter selection is shown below."
    )

    high_discount = filtered[filtered["Discount_Percent"] > 20]
    core_technology = filtered[
        (filtered["Category"] == "Technology")
        & filtered["Subcategory"].isin(["Computers", "Phones"])
    ]

    left, right = st.columns(2)

    with left:
        st.markdown("#### Priority 1 — Margin-Aware Discount Controls")

        st.metric(
            "Orders with Discounts Above 20%", len(high_discount)
        )
        st.metric(
            "Combined Profit from These Orders",
            money(high_discount["Profit"].sum()),
        )

        if not high_discount.empty:
            st.metric(
                "High-Discount Profit Margin",
                f"{margin(high_discount):.2f}%",
            )
        else:
            st.caption("No high-discount orders in this selection.")

        st.markdown(
            """
**Recommended action**

Introduce transaction-specific discount approval thresholds
based on product costs, shipping expenses and minimum
acceptable contribution margins.

**Expected benefit**

Reduce avoidable promotional losses while retaining
commercially justified discount flexibility.

**Monitor**

- Promotional profit contribution
- Loss-making order percentage
- Customer response and sales retention
"""
        )

    with right:
        st.markdown("#### Priority 2 — Technology Profitability")

        core_share = core_technology["Sales"].sum() / total_sales * 100

        st.metric(
            "Computers and Phones Sales",
            money(core_technology["Sales"].sum()),
        )
        st.metric("Selected Revenue Contribution", f"{core_share:.2f}%")

        if not core_technology.empty:
            st.metric(
                "Combined Profit Margin",
                f"{margin(core_technology):.2f}%",
            )
        else:
            st.caption("No Computers or Phones in this selection.")

        st.markdown(
            """
**Recommended action**

Review procurement costs, pricing, discount practices
and shipping expenses for Computers and Phones.

**Expected benefit**

Improve profitability within the largest
revenue-generating product groups.

**Monitor**

- Technology category profit margin
- Average profit per order
- Absolute profit contribution and sales retention
"""
        )

    st.divider()

    st.markdown("### Interactive Discount Decision Simulator")

    st.caption(
        "Illustrative what-if analysis. Enter proposed "
        "transaction values to evaluate discount feasibility."
    )

    left, right = st.columns([1, 2])

    with left:
        gross_sales = st.number_input(
            "Gross transaction sales (₹)",
            min_value=1.0,
            value=10000.0,
            step=500.0,
        )

        total_cost = st.number_input(
            "Product and shipping cost (₹)",
            min_value=0.0,
            value=8000.0,
            step=500.0,
        )

        applied_discount = st.slider(
            "Proposed discount (%)",
            min_value=0.0,
            max_value=95.0,
            value=10.0,
            step=0.5,
        )

        target_margin = st.slider(
            "Minimum desired profit margin (%)",
            min_value=0.0,
            max_value=50.0,
            value=10.0,
            step=0.5,
        )

    break_even_discount = (1 - total_cost / gross_sales) * 100
    simulated_sales = gross_sales * (1 - applied_discount / 100)
    simulated_profit = simulated_sales - total_cost
    simulated_margin = simulated_profit / simulated_sales * 100

    target_discount = (
        1 - total_cost / (gross_sales * (1 - target_margin / 100))
    ) * 100

    with right:
        a, b, c = st.columns(3)

        a.metric("Break-Even Discount", f"{break_even_discount:.2f}%")
        b.metric("Estimated Profit", money(simulated_profit))
        c.metric("Estimated Margin", f"{simulated_margin:.2f}%")

        simulation = go.Figure(
            go.Bar(
                x=["Gross Sales", "Net Sales", "Total Cost", "Profit"],
                y=[
                    gross_sales,
                    simulated_sales,
                    total_cost,
                    simulated_profit,
                ],
                marker_color=[
                    COLORS["sales"],
                    COLORS["sales"],
                    COLORS["neutral"],
                    COLORS["profit"]
                    if simulated_profit >= 0
                    else COLORS["loss"],
                ],
                text=[
                    f"₹{value:,.0f}"
                    for value in [
                        gross_sales,
                        simulated_sales,
                        total_cost,
                        simulated_profit,
                    ]
                ],
                textposition="auto",
            )
        )

        simulation.update_layout(
            title="Simulated Transaction Economics",
            yaxis_title="Amount (₹)",
        )
        simulation.add_hline(y=0)
        show_chart(simulation, "strategy_simulator")

        if simulated_profit < -0.005:
            st.error(
                "Loss-making transaction. "
                "Review the proposed discount and costs."
            )
        elif abs(simulated_profit) <= 0.005:
            st.warning(
                "The transaction is approximately "
                "at its break-even point."
            )
        elif simulated_margin < target_margin:
            st.warning(
                "The transaction is profitable but below "
                "the desired profit margin."
            )
        else:
            st.success(
                "The transaction meets the selected "
                "profitability target."
            )

        if target_discount < 0:
            st.warning(
                "The desired margin cannot be achieved "
                "even without a discount, given these "
                "sales and cost assumptions."
            )
        else:
            st.info(
                f"Maximum discount for the desired "
                f"{target_margin:.1f}% profit margin: "
                f"{min(target_discount, 100):.2f}%"
            )

    st.caption(
        "The simulator assumes unchanged quantity, unit price "
        "before discount and costs. It does not predict "
        "customer demand or promotional sales uplift."
    )


# ------------------------------------------------------------
# Dashboard footer
# ------------------------------------------------------------

st.divider()

st.html(
    f"""
<div style="
    text-align:center;
    padding:24px;
    border-top:2px solid #B58B42;
    color:#142D3C;
">

    <strong>
        RetailIQ — Retail Performance Intelligence
    </strong>

    <p>
        Designed and Developed by
        <strong>{STUDENT_NAME}</strong> ({STUDENT_ID})
    </p>

    <p style="font-size:13px;">
        {INSTITUTION} |
        {PROGRAMME}
        <br>
        {COURSE} |
        Academic Year 2026–27
    </p>

    <p style="font-size:12px; color:#64748B;">
        Assignment 1 — From Raw Data to Business Decisions
    </p>

</div>
"""
)

st.caption(
    "Data source: BITS Retail datasets (2024–2026). "
    "Profit represents transaction-level contribution "
    "after product and shipping costs, not corporate net profit."
)
