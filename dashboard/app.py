
import sys
from pathlib import Path

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

# Project directory
PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Configure page FIRST
st.set_page_config(
    page_title="Stock Market Analytics",
    page_icon="📈",
    layout="wide"
)

# Project imports
from src.portfolio_analytics import (
    prepare_price_data,
    validate_weights,
    calculate_portfolio_returns,
    calculate_portfolio_metrics,
    calculate_allocation,
    calculate_correlation,
    calculate_contribution
)

from src.dashboard_ui import (
    apply_dashboard_style,
    section_header,
    show_kpi
)

from src.advanced_analytics import (
    calculate_cumulative_returns,
    calculate_drawdown,
    calculate_sharpe_ratio,
    calculate_annualized_return,
    calculate_monthly_returns,
    calculate_stock_metrics,
    calculate_all_stock_metrics
)

# Apply professional UI
apply_dashboard_style()

# Load data
@st.cache_data
def load_data():
    df = pd.read_csv("dataset/stock_data.csv")
    df["Date"] = pd.to_datetime(df["Date"])
    return df

df = load_data()

# Header
st.title("Stock Market & Trading Analytics")
st.caption("Indian Stock Market | Historical Data Analysis")

# Sidebar
st.sidebar.header("Dashboard Filters")

stocks = sorted(df["Ticker"].unique())

selected_stock = st.sidebar.selectbox(
    "Select Stock",
    stocks
)

stock_df = df[
    df["Ticker"] == selected_stock
].sort_values("Date")

min_date = stock_df["Date"].min().date()
max_date = stock_df["Date"].max().date()

date_range = st.sidebar.date_input(
    "Select Date Range",
    value=(min_date, max_date),
    min_value=min_date,
    max_value=max_date
)

if len(date_range) == 2:
    start_date, end_date = date_range

    stock_df = stock_df[
        (stock_df["Date"].dt.date >= start_date) &
        (stock_df["Date"].dt.date <= end_date)
    ]

if stock_df.empty:
    st.warning("No data available for this selection.")
    st.stop()

# KPI calculations
latest_price = stock_df["Close"].iloc[-1]

first_price = stock_df["Close"].iloc[0]

total_return = (
    (latest_price / first_price) - 1
) * 100

avg_volume = stock_df["Volume"].mean()

avg_volatility = stock_df["Volatility"].mean() 

# KPI cards
col1, col2, col3, col4 = st.columns(4)

col1.metric(
    "Latest Price",
    f"₹{latest_price:,.2f}"
)

col2.metric(
    "Period Price Return",
    f"{total_return:.2f}%"
)

col3.metric(
    "Average Volume",
    f"{avg_volume:,.0f}"
)

col4.metric(
    "Annualized Volatility",
    f"{avg_volatility:.2f}%"
)

st.divider()

# Tabs
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "Price Analysis",
    "Returns & Risk",
    "Market Insights",
    "Advanced Analytics",
    "Portfolio Analytics"
])

with tab1:

    st.subheader(
        f"{selected_stock} Historical Price"
    )

    fig = go.Figure()

    fig.add_trace(go.Scatter(
        x=stock_df["Date"],
        y=stock_df["Close"],
        name="Closing Price",
        mode="lines"
    ))

    fig.add_trace(go.Scatter(
        x=stock_df["Date"],
        y=stock_df["MA20"],
        name="20-Day MA"
    ))

    fig.add_trace(go.Scatter(
        x=stock_df["Date"],
        y=stock_df["MA50"],
        name="50-Day MA"
    ))

    fig.update_layout(
        xaxis_title="Date",
        yaxis_title="Price (INR)",
        hovermode="x unified"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.subheader("Trading Volume")

    volume_fig = px.bar(
        stock_df,
        x="Date",
        y="Volume",
        title="Daily Trading Volume"
    )

    st.plotly_chart(
        volume_fig,
        use_container_width=True
    )

with tab2:

    st.subheader("Daily Returns")

    return_fig = px.line(
        stock_df,
        x="Date",
        y="Daily_Return",
        title="Daily Percentage Returns"
    )

    st.plotly_chart(
        return_fig,
        use_container_width=True
    )

    st.subheader("Volatility")

    risk_fig = px.line(
        stock_df,
        x="Date",
        y="Volatility",
        title="20-Day Annualized Volatility"
    )

    st.plotly_chart(
        risk_fig,
        use_container_width=True
    )

    st.subheader("Relative Strength Index")

    rsi_fig = px.line(
        stock_df,
        x="Date",
        y="RSI",
        title="RSI Indicator"
    )

    rsi_fig.add_hline(y=70, line_dash="dash")
    rsi_fig.add_hline(y=30, line_dash="dash")

    st.plotly_chart(
        rsi_fig,
        use_container_width=True
    )

with tab3:

    st.subheader("Stock Performance Ranking")

    summary = df.groupby("Ticker").agg(
        Average_Return=("Daily_Return", "mean"),
        Average_Volatility=("Volatility", "mean"),
        Total_Volume=("Volume", "sum")
    ).reset_index()

    st.dataframe(
        summary.sort_values(
            "Average_Return",
            ascending=False
        ),
        use_container_width=True
    )

    st.subheader("Stock Return Correlation")

    pivot = df.pivot(
        index="Date",
        columns="Ticker",
        values="Daily_Return"
    )

    correlation = pivot.corr()

    corr_fig = px.imshow(
        correlation,
        text_auto=".2f",
        color_continuous_scale="RdBu",
        zmin=-1,
        zmax=1,
        title="Stock Correlation Matrix"
    )

    st.plotly_chart(
        corr_fig,
        use_container_width=True
    )

# =====================================
# ADVANCED ANALYTICS TAB
# =====================================

with tab4:

    st.header("Advanced Financial Analytics")

    # Calculate advanced metrics
    metrics = calculate_stock_metrics(stock_df)

    # KPI ROW 1
    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Cumulative Return",
        f"{metrics['Total Return (%)']:.2f}%"
    )

    col2.metric(
        "Annualized Return",
        f"{metrics['Annualized Return (%)']:.2f}%"
    )

    col3.metric(
        "Sharpe Ratio",
        f"{metrics['Sharpe Ratio']:.2f}"
        if pd.notna(metrics["Sharpe Ratio"])
        else "N/A"
    )

    # KPI ROW 2
    col4, col5, col6 = st.columns(3)

    col4.metric(
        "Maximum Drawdown",
        f"{metrics['Maximum Drawdown (%)']:.2f}%"
    )

    col5.metric(
        "Annualized Volatility",
        f"{metrics['Annualized Volatility (%)']:.2f}%"
    )

    col6.metric(
        "Latest Stock Price",
        f"₹{metrics['Latest Price']:,.2f}"
    )

    st.divider()

    # ---------------------------------
    # CUMULATIVE RETURNS
    # ---------------------------------

    st.subheader("Cumulative Return Analysis")

    cumulative_df = calculate_cumulative_returns(
        stock_df
    )

    cumulative_fig = px.line(
        cumulative_df,
        x="Date",
        y="Cumulative_Return",
        title="Historical Cumulative Returns"
    )

    cumulative_fig.update_layout(
        xaxis_title="Date",
        yaxis_title="Cumulative Return (%)",
        hovermode="x unified"
    )

    st.plotly_chart(
        cumulative_fig,
        use_container_width=True
    )

    st.divider()

    # ---------------------------------
    # DRAWDOWN ANALYSIS
    # ---------------------------------

    st.subheader("Maximum Drawdown Analysis")

    drawdown_df, max_drawdown = calculate_drawdown(
        stock_df
    )

    drawdown_fig = px.area(
        drawdown_df,
        x="Date",
        y="Drawdown",
        title="Historical Drawdown (%)"
    )

    drawdown_fig.add_hline(
        y=max_drawdown,
        line_dash="dash",
        annotation_text="Maximum Drawdown"
    )

    st.plotly_chart(
        drawdown_fig,
        use_container_width=True
    )

    st.caption(
        f"Maximum historical drawdown: "
        f"{max_drawdown:.2f}%"
    )

    st.divider()

    # ---------------------------------
    # MONTHLY RETURN ANALYSIS
    # ---------------------------------

    st.subheader("Monthly Return Analysis")

    monthly_df = calculate_monthly_returns(
        stock_df
    )

    if not monthly_df.empty:

        monthly_fig = px.bar(
            monthly_df,
            x="Date",
            y="Monthly_Return",
            title="Monthly Stock Returns",
            color="Monthly_Return",
            color_continuous_scale="RdYlGn"
        )

        monthly_fig.update_layout(
            xaxis_title="Month",
            yaxis_title="Return (%)"
        )

        st.plotly_chart(
            monthly_fig,
            use_container_width=True
        )

    else:
        st.info("Not enough data for monthly analysis.")

    st.divider()

    # ---------------------------------
    # STOCK PERFORMANCE RANKING
    # ---------------------------------

    st.subheader("All Stock Performance Ranking")

    ranking_df = calculate_all_stock_metrics(df)

    ranking_df = ranking_df.sort_values(
        "Total Return (%)",
        ascending=False
    )

    st.dataframe(
        ranking_df.round(3),
        use_container_width=True,
        hide_index=True
    )

    # ---------------------------------
    # BEST AND WORST PERFORMERS
    # ---------------------------------

    valid_ranking = ranking_df.dropna(
        subset=["Total Return (%)"]
    )

    if not valid_ranking.empty:

        best_stock = valid_ranking.iloc[0]

        worst_stock = valid_ranking.iloc[-1]

        col7, col8 = st.columns(2)

        col7.metric(
            "Best Performing Stock",
            best_stock["Ticker"],
            f"{best_stock['Total Return (%)']:.2f}%"
        )

        col8.metric(
            "Worst Performing Stock",
            worst_stock["Ticker"],
            f"{worst_stock['Total Return (%)']:.2f}%"
        )

    # ---------------------------------
    # RISK RANKING
    # ---------------------------------

    st.subheader("Stock Risk Comparison")

    risk_df = ranking_df.sort_values(
        "Annualized Volatility (%)",
        ascending=False
    )

    risk_fig = px.bar(
        risk_df,
        x="Ticker",
        y="Annualized Volatility (%)",
        title="Stock-wise Annualized Volatility",
        color="Annualized Volatility (%)",
        color_continuous_scale="Reds"
    )

    st.plotly_chart(
        risk_fig,
        use_container_width=True
    )

# ==========================================
# PORTFOLIO ANALYTICS DASHBOARD
# ==========================================

with tab5:

    st.header("Portfolio Analytics")

    st.write(
        "Analyse portfolio allocation, historical "
        "performance, risk and market benchmark."
    )

    # Prepare historical prices
    prices = prepare_price_data(df)

    # Exclude benchmark from investment choices
    available_stocks = [
        stock for stock in prices.columns
        if stock != "^NSEI"
    ]

    if not available_stocks:

        st.warning("No stock data available.")

    else:

        # ----------------------------------
        # STOCK SELECTION
        # ----------------------------------

        st.subheader("Select Portfolio Stocks")

        default_stocks = [
            "RELIANCE.NS",
            "TCS.NS",
            "INFY.NS",
            "HDFCBANK.NS",
            "ICICIBANK.NS"
        ]

        default_stocks = [
            stock for stock in default_stocks
            if stock in available_stocks
        ]

        selected_stocks = st.multiselect(
            "Choose companies",
            options=available_stocks,
            default=default_stocks
        )

        if not selected_stocks:

            st.info("Select at least one stock.")

        else:

            # ----------------------------------
            # INITIAL INVESTMENT
            # ----------------------------------

            investment = st.number_input(
                "Initial Investment (₹)",
                min_value=1000,
                max_value=100000000,
                value=100000,
                step=5000
            )

            # ----------------------------------
            # CUSTOM ALLOCATION
            # ----------------------------------

            st.subheader("Portfolio Allocation")

            st.caption(
                "Enter the allocation percentage for "
                "each selected stock. Values will be "
                "normalized to a total of 100%."
            )

            weights_input = {}

            cols = st.columns(
                min(len(selected_stocks), 3)
            )

            for i, stock in enumerate(selected_stocks):

                with cols[i % len(cols)]:

                    weights_input[stock] = st.number_input(
                        stock,
                        min_value=0.0,
                        max_value=100.0,
                        value=100.0 / len(selected_stocks),
                        step=5.0,
                        key=f"portfolio_weight_{stock}"
                    )

            total_weight = sum(weights_input.values())

            st.write(
                f"Entered allocation: {total_weight:.2f}%"
            )

            if total_weight <= 0:

                st.error(
                    "Your total allocation must be greater than zero."
                )

            else:

                # Normalize to 100%
                weights = validate_weights(
                    weights_input,
                    available_stocks
                )

                # ----------------------------------
                # PORTFOLIO CALCULATIONS
                # ----------------------------------

                try:

                    portfolio, returns = (
                        calculate_portfolio_returns(
                            prices,
                            weights,
                            investment
                        )
                    )

                    metrics = calculate_portfolio_metrics(
                        portfolio,
                        investment
                    )

                    allocation = calculate_allocation(
                        weights,
                        investment
                    )

                    # ----------------------------------
                    # PORTFOLIO KPI CARDS
                    # ----------------------------------

                    st.divider()

                    st.subheader(
                        "Portfolio Performance Overview"
                    )

                    col1, col2, col3 = st.columns(3)

                    col1.metric(
                        "Initial Investment",
                        f"₹{investment:,.2f}"
                    )

                    col2.metric(
                        "Current Portfolio Value",
                        f"₹{metrics['Final Portfolio Value']:,.2f}"
                    )

                    col3.metric(
                        "Total Return",
                        f"{metrics['Total Return (%)']:.2f}%"
                    )

                    col4, col5, col6 = st.columns(3)

                    col4.metric(
                        "Annualized Return",
                        f"{metrics['Annualized Return (%)']:.2f}%"
                    )

                    col5.metric(
                        "Annualized Volatility",
                        f"{metrics['Annualized Volatility (%)']:.2f}%"
                    )

                    col6.metric(
                        "Sharpe Ratio",
                        f"{metrics['Sharpe Ratio']:.2f}"
                        if pd.notna(metrics["Sharpe Ratio"])
                        else "N/A"
                    )

                    st.metric(
                        "Maximum Drawdown",
                        f"{metrics['Maximum Drawdown (%)']:.2f}%"
                    )

                    # ----------------------------------
                    # PORTFOLIO ALLOCATION CHART
                    # ----------------------------------

                    st.divider()

                    st.subheader(
                        "Portfolio Allocation Distribution"
                    )

                    allocation_fig = px.pie(
                        allocation,
                        names="Ticker",
                        values="Weight (%)",
                        hole=0.45,
                        title="Stock Allocation"
                    )

                    allocation_fig.update_traces(
                        textinfo="label+percent"
                    )

                    st.plotly_chart(
                        allocation_fig,
                        use_container_width=True
                    )

                    st.dataframe(
                        allocation.round(2),
                        use_container_width=True,
                        hide_index=True
                    )

                    # ----------------------------------
                    # PORTFOLIO VALUE CHART
                    # ----------------------------------

                    st.divider()

                    st.subheader(
                        "Portfolio Growth Over Time"
                    )

                    portfolio_fig = px.line(
                        portfolio,
                        x=portfolio.index,
                        y="Portfolio_Value",
                        title="Historical Portfolio Value"
                    )

                    portfolio_fig.update_layout(
                        xaxis_title="Date",
                        yaxis_title="Portfolio Value (INR)",
                        hovermode="x unified"
                    )

                    st.plotly_chart(
                        portfolio_fig,
                        use_container_width=True
                    )

                    # ----------------------------------
                    # DRAWDOWN CHART
                    # ----------------------------------

                    st.subheader(
                        "Portfolio Drawdown Analysis"
                    )

                    portfolio_peak = (
                        portfolio["Portfolio_Value"].cummax()
                    )

                    portfolio_drawdown = (
                        (portfolio["Portfolio_Value"]
                         - portfolio_peak)
                        / portfolio_peak
                    ) * 100

                    drawdown_chart = px.area(
                        x=portfolio.index,
                        y=portfolio_drawdown,
                        title="Portfolio Drawdown (%)"
                    )

                    drawdown_chart.update_layout(
                        xaxis_title="Date",
                        yaxis_title="Drawdown (%)"
                    )

                    st.plotly_chart(
                        drawdown_chart,
                        use_container_width=True
                    )

                    # ----------------------------------
                    # BENCHMARK COMPARISON
                    # ----------------------------------

                    st.divider()

                    st.subheader(
                        "Portfolio vs NIFTY 50"
                    )

                    if "^NSEI" in prices.columns:

                        benchmark_prices = (
                            prices["^NSEI"]
                            .reindex(portfolio.index)
                            .dropna()
                        )

                        benchmark_prices = (
                            benchmark_prices[
                                ~benchmark_prices.index.duplicated()
                            ]
                        )

                        benchmark_returns = (
                            benchmark_prices.pct_change(
                                fill_method=None
                            ).dropna()
                        )

                        if not benchmark_returns.empty:

                            portfolio_compare = (
                                portfolio["Daily_Return"]
                                .reindex(benchmark_returns.index)
                                .dropna()
                            )

                            common_dates = (
                                portfolio_compare.index.intersection(
                                    benchmark_returns.index
                                )
                            )

                            comparison = pd.DataFrame({
                                "Portfolio": (
                                    100000
                                    * (1 + portfolio_compare.loc[
                                        common_dates
                                    ]).cumprod()
                                ),
                                "NIFTY 50": (
                                    100000
                                    * (1 + benchmark_returns.loc[
                                        common_dates
                                    ]).cumprod()
                                )
                            })

                            benchmark_fig = px.line(
                                comparison,
                                title="Portfolio vs NIFTY 50"
                            )

                            benchmark_fig.update_layout(
                                xaxis_title="Date",
                                yaxis_title="Value (INR)",
                                hovermode="x unified"
                            )

                            st.plotly_chart(
                                benchmark_fig,
                                use_container_width=True
                            )

                        else:

                            st.info(
                                "Not enough common dates for benchmark comparison."
                            )

                    else:

                        st.warning(
                            "NIFTY 50 data is missing. "
                            "Download ^NSEI historical data first."
                        )

                    # ----------------------------------
                    # CORRELATION ANALYSIS
                    # ----------------------------------

                    st.divider()

                    st.subheader(
                        "Portfolio Stock Correlation"
                    )

                    correlation = calculate_correlation(
                        returns
                    )

                    correlation_fig = px.imshow(
                        correlation,
                        text_auto=".2f",
                        color_continuous_scale="RdBu",
                        zmin=-1,
                        zmax=1,
                        title="Stock Return Correlation"
                    )

                    st.plotly_chart(
                        correlation_fig,
                        use_container_width=True
                    )

                    # ----------------------------------
                    # STOCK CONTRIBUTION
                    # ----------------------------------

                    st.subheader(
                        "Stock Contribution Analysis"
                    )

                    contribution = calculate_contribution(
                        returns,
                        weights
                    )

                    contribution_fig = px.bar(
                        contribution,
                        x="Ticker",
                        y="Average Daily Contribution (%)",
                        title="Average Daily Return Contribution"
                    )

                    st.plotly_chart(
                        contribution_fig,
                        use_container_width=True
                    )

                    # ----------------------------------
                    # DOWNLOAD PORTFOLIO REPORT
                    # ----------------------------------

                    st.divider()

                    st.subheader(
                        "Download Portfolio Report"
                    )

                    report = portfolio.copy()

                    report.index.name = "Date"

                    st.download_button(
                        "Download Portfolio History",
                        data=report.to_csv(),
                        file_name="portfolio_history.csv",
                        mime="text/csv"
                    )

                    st.download_button(
                        "Download Portfolio Allocation",
                        data=allocation.to_csv(index=False),
                        file_name="portfolio_allocation.csv",
                        mime="text/csv"
                    )

                except (ValueError, KeyError) as error:

                    st.error(
                        f"Portfolio calculation error: {error}"
                    )

    # ---------------------------------
    # DOWNLOAD REPORT
    # ---------------------------------

    st.subheader("Download Advanced Analytics Report")

    st.download_button(
        label="Download Performance Report",
        data=ranking_df.to_csv(index=False),
        file_name="advanced_stock_analytics.csv",
        mime="text/csv"
    )

# Download data
st.subheader("Download Analysed Data")

st.download_button(
    "Download CSV",
    data=stock_df.to_csv(index=False),
    file_name="stock_analysis.csv",
    mime="text/csv"
)

st.success("Stock analytics dashboard loaded successfully!")
