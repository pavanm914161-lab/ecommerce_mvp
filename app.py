import joblib
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(
    page_title="E-Commerce Intelligence Hub",
    page_icon="📦",
    layout="wide",
    initial_sidebar_state="expanded",
)

# --- Custom CSS for Hackathon-Grade UI ---
st.markdown(
    """
    <style>
    .block-container { padding-top: 1.5rem; padding-bottom: 2rem; }
    div[data-testid="stMetric"] {
        background: rgba(255, 255, 255, 0.04);
        border: 1px solid rgba(255, 255, 255, 0.12);
        border-radius: 12px;
        padding: 14px 18px;
    }
    .hero-box {
        background: linear-gradient(135deg, #1e293b 0%, #0f172a 100%);
        border: 1px solid rgba(99, 102, 241, 0.35);
        border-radius: 14px;
        padding: 20px 24px;
        margin-bottom: 1.2rem;
    }
    .hero-title {
        font-size: 1.7rem;
        font-weight: 700;
        color: #f8fafc;
        margin: 0;
    }
    .hero-sub {
        font-size: 0.95rem;
        color: #94a3b8;
        margin-top: 4px;
        margin-bottom: 0;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data
def load_data():
    orders = pd.read_parquet("clean_orders.parquet")
    inventory = pd.read_parquet("clean_inventory.parquet")
    return orders, inventory


@st.cache_resource
def load_model():
    return joblib.load("cancel_model.joblib")


orders, inventory = load_data()
model = load_model()

# --- Header Banner ---
st.markdown(
    """
    <div class="hero-box">
        <p class="hero-title">📦 E-Commerce Order, Inventory & Cancellation Intelligence</p>
        <p class="hero-sub">Real-time revenue analytics, SKU stockout alerts, and ML-powered cancellation risk scoring</p>
    </div>
    """,
    unsafe_allow_html=True,
)

# --- Sidebar Filters ---
st.sidebar.header("🎛️ Dashboard Filters")
min_date, max_date = orders["Date"].min().date(), orders["Date"].max().date()
date_range = st.sidebar.date_input("Date Range", value=(min_date, max_date), min_value=min_date, max_value=max_date)

categories = sorted(orders["Category"].unique())
selected_cats = st.sidebar.multiselect("Categories", categories, default=categories)

all_states = sorted(orders["ship-state"].unique())
top_states = orders["ship-state"].value_counts().head(15).index.tolist()
selected_states = st.sidebar.multiselect("States (Default: Top 15)", all_states, default=top_states)

if isinstance(date_range, tuple) and len(date_range) == 2:
    start_d, end_d = pd.to_datetime(date_range[0]), pd.to_datetime(date_range[1])
else:
    start_d, end_d = pd.to_datetime(min_date), pd.to_datetime(max_date)

filtered = orders[
    (orders["Date"] >= start_d)
    & (orders["Date"] <= end_d)
    & (orders["Category"].isin(selected_cats))
    & (orders["ship-state"].isin(selected_states))
]

st.sidebar.markdown("---")
st.sidebar.info(f"Showing *{len(filtered):,}* of *{len(orders):,}* total orders")

tab1, tab2, tab3 = st.tabs(["📊 Executive Overview", "⚠️ Low-Stock Alerts", "🤖 Cancellation Risk Predictor"])

# --- Tab 1: Executive Overview ---
with tab1:
    total_orders = len(filtered)
    net_rev = filtered.loc[filtered["is_cancelled"] == 0, "Amount"].sum()
    cancel_rate = (filtered["is_cancelled"].mean() * 100) if total_orders > 0 else 0.0
    total_units = filtered["Qty"].sum()

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Orders", f"{total_orders:,}")
    c2.metric("Net Revenue", f"₹{net_rev:,.0f}")
    c3.metric("Cancellation Rate", f"{cancel_rate:.1f}%")
    c4.metric("Units Ordered", f"{total_units:,}")

    st.markdown("")
    r1_left, r1_right = st.columns([2, 1])

    with r1_left:
        daily = filtered[filtered["is_cancelled"] == 0].groupby("Date", as_index=False)["Amount"].sum()
        fig_trend = px.area(
            daily,
            x="Date",
            y="Amount",
            title="Daily Net Revenue Trend (INR)",
            color_discrete_sequence=["#6366f1"],
        )
        fig_trend.update_layout(margin=dict(l=10, r=10, t=40, b=10), hovermode="x unified")
        st.plotly_chart(fig_trend, use_container_width=True)

    with r1_right:
        status_counts = (
            filtered["Status"]
            .replace({"Shipped - Delivered to Buyer": "Delivered", "Shipped - Returned to Seller": "Returned"})
            .value_counts()
            .head(5)
            .reset_index()
        )
        status_counts.columns = ["Status", "Count"]
        fig_donut = px.pie(
            status_counts,
            names="Status",
            values="Count",
            hole=0.55,
            title="Top Order Statuses",
            color_discrete_sequence=px.colors.qualitative.Set2,
        )
        fig_donut.update_layout(margin=dict(l=10, r=10, t=40, b=10), legend=dict(orientation="h", y=-0.15))
        st.plotly_chart(fig_donut, use_container_width=True)

    r2_left, r2_right = st.columns(2)
    with r2_left:
        cat_rev = (
            filtered[filtered["is_cancelled"] == 0]
            .groupby("Category", as_index=False)["Amount"]
            .sum()
            .sort_values("Amount", ascending=False)
        )
        fig_cat = px.bar(
            cat_rev,
            x="Category",
            y="Amount",
            title="Revenue by Product Category",
            color="Amount",
            color_continuous_scale="Blues",
        )
        fig_cat.update_layout(margin=dict(l=10, r=10, t=40, b=10), coloraxis_showscale=False)
        st.plotly_chart(fig_cat, use_container_width=True)

    with r2_right:
        state_rev = (
            filtered[filtered["is_cancelled"] == 0]
            .groupby("ship-state", as_index=False)["Amount"]
            .sum()
            .sort_values("Amount", ascending=False)
            .head(10)
        )
        fig_state = px.bar(
            state_rev,
            x="Amount",
            y="ship-state",
            orientation="h",
            title="Top 10 States by Revenue",
            color="Amount",
            color_continuous_scale="Purples",
        )
        fig_state.update_layout(
            yaxis={"categoryorder": "total ascending"},
            margin=dict(l=10, r=10, t=40, b=10),
            coloraxis_showscale=False,
        )
        st.plotly_chart(fig_state, use_container_width=True)

# --- Tab 2: Inventory & Low-Stock Alerts ---
with tab2:
    sku_demand = (
        filtered[filtered["is_cancelled"] == 0]
        .groupby("SKU", as_index=False)
        .agg(Orders=("Order ID", "count"), Units_Sold=("Qty", "sum"))
    )
    merged_inv = inventory.merge(sku_demand, left_on="SKU Code", right_on="SKU", how="inner")
    low_stock = merged_inv[merged_inv["Stock"] <= 5].sort_values("Units_Sold", ascending=False)
    out_of_stock = low_stock[low_stock["Stock"] == 0]

    m1, m2, m3 = st.columns(3)
    m1.metric("Low-Stock SKUs (<= 5)", f"{len(low_stock):,}")
    m2.metric("Out-of-Stock SKUs (0)", f"{len(out_of_stock):,}")
    m3.metric("Units Sold in At-Risk SKUs", f"{low_stock['Units_Sold'].sum():,}")

    st.markdown("")
    top_risk_skus = low_stock.head(15)
    if not top_risk_skus.empty:
        fig_stock = px.bar(
            top_risk_skus,
            x="Units_Sold",
            y="SKU Code",
            color="Stock",
            orientation="h",
            title="Top 15 High-Demand SKUs with Critical Stock (<= 5)",
            color_continuous_scale="Reds_r",
        )
        fig_stock.update_layout(yaxis={"categoryorder": "total ascending"}, margin=dict(l=10, r=10, t=40, b=10))
        st.plotly_chart(fig_stock, use_container_width=True)

    st.subheader("Restock Priority Table")
    st.dataframe(
        low_stock[["SKU Code", "Design No.", "Category", "Size", "Color", "Stock", "Units_Sold"]].head(50),
        use_container_width=True,
        hide_index=True,
    )

# --- Tab 3: Live Cancellation Risk Predictor ---
with tab3:
    st.subheader("Live Order Cancellation Risk Scoring")
    left_form, right_gauge = st.columns([1.2, 1])

    with left_form:
        with st.form("predict_form"):
            p_col1, p_col2 = st.columns(2)
            with p_col1:
                p_cat = st.selectbox("Category", categories)
                p_fulfil = st.selectbox("Fulfilment", sorted(orders["Fulfilment"].unique()))
                p_level = st.selectbox("Ship Service Level", sorted(orders["ship-service-level"].unique()))
                p_b2b = st.checkbox("B2B Order", value=False)
            with p_col2:
                p_state = st.selectbox("Ship State", all_states)
                p_qty = st.number_input("Quantity", min_value=1, max_value=50, value=1)
                p_amt = st.number_input("Order Amount (INR)", min_value=0.0, max_value=50000.0, value=750.0, step=50.0)

            submitted = st.form_submit_button("🔍 Predict Cancellation Risk", use_container_width=True)

    with right_gauge:
        if submitted:
            input_df = pd.DataFrame(
                [{
                    "Category": p_cat,
                    "Fulfilment": p_fulfil,
                    "ship-service-level": p_level,
                    "ship-state": p_state,
                    "Qty": p_qty,
                    "Amount": p_amt,
                    "B2B": p_b2b,
                }]
            )
            prob = model.predict_proba(input_df)[0][1] * 100
        else:
            prob = 14.2  # Default preview before first click

        fig_gauge = go.Figure(
            go.Indicator(
                mode="gauge+number",
                value=prob,
                number={"suffix": "%", "font": {"size": 38}},
                title={"text": "Cancellation Probability"},
                gauge={
                    "axis": {"range": [0, 100]},
                    "bar": {"color": "#6366f1"},
                    "steps": [
                        {"range": [0, 18], "color": "rgba(34, 197, 94, 0.25)"},
                        {"range": [18, 35], "color": "rgba(234, 179, 8, 0.25)"},
                        {"range": [35, 100], "color": "rgba(239, 68, 68, 0.25)"},
                    ],
                },
            )
        )
        fig_gauge.update_layout(height=280, margin=dict(l=20, r=20, t=50, b=10))
        st.plotly_chart(fig_gauge, use_container_width=True)

        if prob >= 35:
            st.error("*High Risk:* Trigger WhatsApp/OTP order confirmation before dispatch.")
        elif prob >= 18:
            st.warning("*Medium Risk:* Send automated delivery ETA reminder to reduce buyer drop-off.")
        else:
            st.success("*Low Risk:* Proceed with standard automated fulfillment.")