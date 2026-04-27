
import streamlit as st
import pandas as pd
import numpy as np

# ============================================================
# FINA 4011/5011 Project 2
# Discounted Cash Flow Valuation App
# ============================================================

# Optional online data source.
# App still runs without yfinance because every pulled value can be manually entered.
try:
    import yfinance as yf
    YFINANCE_AVAILABLE = True
except Exception:
    YFINANCE_AVAILABLE = False


# -----------------------------
# Page Configuration
# -----------------------------
st.set_page_config(
    page_title="DCF Stock Valuation App",
    page_icon="📊",
    layout="wide"
)

st.title("📊 Discounted Cash Flow Stock Valuation App")
st.write(
    "This app estimates the intrinsic value of a stock using a Free Cash Flow DCF model "
    "and compares that value to the current market price."
)


# -----------------------------
# Helper Functions
# -----------------------------
def get_market_data(ticker):
    """
    Pulls company, price, shares, cash, debt, beta, and revenue data if yfinance works.
    If not, returns fallback values so the app still runs.
    """
    data = {
        "company_name": ticker.upper(),
        "market_price": None,
        "shares_outstanding": None,
        "total_cash": None,
        "total_debt": None,
        "beta": None,
        "revenue": None,
        "currency": "USD",
        "data_note": "Manual inputs are being used."
    }

    if not YFINANCE_AVAILABLE:
        data["data_note"] = "yfinance is not installed. Manual inputs are being used."
        return data

    try:
        stock = yf.Ticker(ticker)
        info = stock.info

        data["company_name"] = info.get("longName", ticker.upper())
        data["market_price"] = (
            info.get("currentPrice")
            or info.get("regularMarketPrice")
            or info.get("previousClose")
        )
        data["shares_outstanding"] = info.get("sharesOutstanding")
        data["total_cash"] = info.get("totalCash")
        data["total_debt"] = info.get("totalDebt")
        data["beta"] = info.get("beta")
        data["revenue"] = info.get("totalRevenue")
        data["currency"] = info.get("currency", "USD")
        data["data_note"] = "Market data retrieved from Yahoo Finance through yfinance."
        return data

    except Exception:
        data["data_note"] = "Online data retrieval failed. Manual inputs are being used."
        return data


def money(x):
    if x is None or pd.isna(x):
        return "N/A"
    return f"${x:,.2f}"


def money_millions(x):
    if x is None or pd.isna(x):
        return "N/A"
    return f"${x:,.1f}M"


def percent(x):
    if x is None or pd.isna(x):
        return "N/A"
    return f"{x:.2%}"


def calculate_wacc(risk_free_rate, beta, market_risk_premium, pre_tax_cost_debt, tax_rate, equity_weight, debt_weight):
    """
    WACC = (E/V × Re) + (D/V × Rd × (1 - Tax Rate))
    Re = Risk-free Rate + Beta × Market Risk Premium
    """
    cost_of_equity = risk_free_rate + beta * market_risk_premium
    after_tax_cost_debt = pre_tax_cost_debt * (1 - tax_rate)
    wacc = (equity_weight * cost_of_equity) + (debt_weight * after_tax_cost_debt)

    return cost_of_equity, after_tax_cost_debt, wacc


def run_dcf(
    starting_revenue,
    revenue_growth_rate,
    ebit_margin,
    tax_rate,
    da_percent_revenue,
    capex_percent_revenue,
    nwc_percent_revenue,
    wacc,
    terminal_growth_rate,
    forecast_years,
    cash,
    debt,
    shares_outstanding
):
    """
    Standard Unlevered Free Cash Flow DCF.

    Revenue
    - Operating income through EBIT margin
    - Taxes through tax rate
    - NOPAT = EBIT × (1 - tax rate)
    - Add back D&A
    - Subtract CapEx
    - Subtract change in NWC
    - Discount FCF at WACC
    - Add PV of terminal value
    - Convert enterprise value to equity value
    - Divide by shares outstanding
    """

    rows = []
    previous_revenue = starting_revenue
    pv_fcf_total = 0

    for year in range(1, forecast_years + 1):
        revenue = previous_revenue * (1 + revenue_growth_rate)
        ebit = revenue * ebit_margin
        taxes = ebit * tax_rate
        nopat = ebit - taxes
        depreciation_amortization = revenue * da_percent_revenue
        capex = revenue * capex_percent_revenue

        nwc_current = revenue * nwc_percent_revenue
        nwc_previous = previous_revenue * nwc_percent_revenue
        change_in_nwc = nwc_current - nwc_previous

        free_cash_flow = nopat + depreciation_amortization - capex - change_in_nwc
        discount_factor = 1 / ((1 + wacc) ** year)
        pv_fcf = free_cash_flow * discount_factor

        pv_fcf_total += pv_fcf

        rows.append({
            "Year": year,
            "Revenue": revenue,
            "EBIT": ebit,
            "Taxes": taxes,
            "NOPAT": nopat,
            "D&A": depreciation_amortization,
            "CapEx": capex,
            "Change in NWC": change_in_nwc,
            "Free Cash Flow": free_cash_flow,
            "Discount Factor": discount_factor,
            "PV of FCF": pv_fcf
        })

        previous_revenue = revenue

    valuation_table = pd.DataFrame(rows)

    final_year_fcf = valuation_table.iloc[-1]["Free Cash Flow"]
    terminal_fcf = final_year_fcf * (1 + terminal_growth_rate)

    if wacc <= terminal_growth_rate:
        terminal_value = np.nan
        pv_terminal_value = np.nan
        enterprise_value = np.nan
        equity_value = np.nan
        intrinsic_value_per_share = np.nan
    else:
        terminal_value = terminal_fcf / (wacc - terminal_growth_rate)
        pv_terminal_value = terminal_value / ((1 + wacc) ** forecast_years)
        enterprise_value = pv_fcf_total + pv_terminal_value
        equity_value = enterprise_value + cash - debt
        intrinsic_value_per_share = equity_value / shares_outstanding

    return {
        "valuation_table": valuation_table,
        "pv_fcf_total": pv_fcf_total,
        "terminal_fcf": terminal_fcf,
        "terminal_value": terminal_value,
        "pv_terminal_value": pv_terminal_value,
        "enterprise_value": enterprise_value,
        "equity_value": equity_value,
        "intrinsic_value_per_share": intrinsic_value_per_share
    }


def valuation_signal(intrinsic_value, market_price):
    if pd.isna(intrinsic_value) or market_price <= 0:
        return "Not Available", np.nan

    upside_downside = (intrinsic_value - market_price) / market_price

    if upside_downside >= 0.10:
        signal = "Potentially Undervalued"
    elif upside_downside <= -0.10:
        signal = "Potentially Overvalued"
    else:
        signal = "Near Fair Value"

    return signal, upside_downside


# -----------------------------
# Sidebar Inputs
# -----------------------------
st.sidebar.header("1. Stock Selection")

ticker = st.sidebar.text_input(
    "Ticker Symbol",
    value="AAPL",
    help="Enter the ticker symbol of the company being valued."
).upper().strip()

market_data = get_market_data(ticker)
st.sidebar.caption(market_data["data_note"])

st.sidebar.header("2. Market Data Inputs")

default_market_price = market_data["market_price"] if market_data["market_price"] else 200.00
default_revenue = market_data["revenue"] / 1_000_000 if market_data["revenue"] else 100_000.00
default_cash = market_data["total_cash"] / 1_000_000 if market_data["total_cash"] else 10_000.00
default_debt = market_data["total_debt"] / 1_000_000 if market_data["total_debt"] else 20_000.00
default_shares = market_data["shares_outstanding"] / 1_000_000 if market_data["shares_outstanding"] else 1_000.00
default_beta = market_data["beta"] if market_data["beta"] else 1.00

market_price = st.sidebar.number_input(
    "Current Market Price Per Share ($)",
    min_value=0.01,
    value=float(default_market_price),
    step=1.00,
    help="The current stock price. The app compares this to estimated intrinsic value per share."
)

starting_revenue = st.sidebar.number_input(
    "Most Recent Annual Revenue ($ millions)",
    min_value=0.01,
    value=float(default_revenue),
    step=100.00,
    help="The starting revenue base for the forecast."
)

cash = st.sidebar.number_input(
    "Cash and Cash Equivalents ($ millions)",
    min_value=0.00,
    value=float(default_cash),
    step=100.00,
    help="Cash is added to enterprise value to calculate equity value."
)

debt = st.sidebar.number_input(
    "Total Debt ($ millions)",
    min_value=0.00,
    value=float(default_debt),
    step=100.00,
    help="Debt is subtracted from enterprise value to calculate equity value."
)

shares_outstanding = st.sidebar.number_input(
    "Shares Outstanding ($ millions)",
    min_value=0.01,
    value=float(default_shares),
    step=10.00,
    help="Equity value is divided by shares outstanding to estimate intrinsic value per share."
)

st.sidebar.header("3. Operating Forecast Assumptions")

forecast_years = st.sidebar.slider(
    "Forecast Period Length",
    min_value=3,
    max_value=10,
    value=5,
    help="Number of years in the explicit forecast period."
)

revenue_growth_rate = st.sidebar.number_input(
    "Annual Revenue Growth Rate (%)",
    min_value=-20.00,
    max_value=50.00,
    value=5.00,
    step=0.25,
    help="Expected annual sales growth during the forecast period."
) / 100

ebit_margin = st.sidebar.number_input(
    "EBIT Margin (%)",
    min_value=-20.00,
    max_value=60.00,
    value=25.00,
    step=0.25,
    help="Operating income as a percentage of revenue."
) / 100

tax_rate = st.sidebar.number_input(
    "Tax Rate (%)",
    min_value=0.00,
    max_value=50.00,
    value=21.00,
    step=0.25,
    help="Tax rate applied to EBIT to calculate NOPAT."
) / 100

da_percent_revenue = st.sidebar.number_input(
    "D&A as % of Revenue",
    min_value=0.00,
    max_value=30.00,
    value=3.00,
    step=0.25,
    help="Depreciation and amortization added back because it is a non-cash expense."
) / 100

capex_percent_revenue = st.sidebar.number_input(
    "CapEx as % of Revenue",
    min_value=0.00,
    max_value=50.00,
    value=4.00,
    step=0.25,
    help="Capital expenditures are subtracted because they are cash outflows needed to maintain or grow the business."
) / 100

nwc_percent_revenue = st.sidebar.number_input(
    "Net Working Capital as % of Revenue",
    min_value=-20.00,
    max_value=50.00,
    value=5.00,
    step=0.25,
    help="Used to estimate annual investment in net working capital as the company grows."
) / 100

st.sidebar.header("4. Discount Rate / WACC Inputs")

risk_free_rate = st.sidebar.number_input(
    "Risk-Free Rate (%)",
    min_value=0.00,
    max_value=15.00,
    value=4.25,
    step=0.25,
    help="Usually based on U.S. Treasury yields."
) / 100

beta = st.sidebar.number_input(
    "Beta",
    min_value=0.00,
    max_value=3.00,
    value=float(default_beta),
    step=0.05,
    help="Measures stock risk relative to the overall market."
)

market_risk_premium = st.sidebar.number_input(
    "Market Risk Premium (%)",
    min_value=0.00,
    max_value=15.00,
    value=5.00,
    step=0.25,
    help="Extra return investors require for investing in equities rather than risk-free securities."
) / 100

pre_tax_cost_debt = st.sidebar.number_input(
    "Pre-Tax Cost of Debt (%)",
    min_value=0.00,
    max_value=20.00,
    value=5.00,
    step=0.25,
    help="Estimated borrowing cost before taxes."
) / 100

equity_weight = st.sidebar.slider(
    "Equity Weight in Capital Structure",
    min_value=0.00,
    max_value=1.00,
    value=0.90,
    step=0.01,
    help="Percentage of company financing from equity."
)

debt_weight = 1 - equity_weight

terminal_growth_rate = st.sidebar.number_input(
    "Terminal Growth Rate (%)",
    min_value=-5.00,
    max_value=10.00,
    value=2.50,
    step=0.25,
    help="Long-term perpetual FCF growth rate after the forecast period."
) / 100

show_sensitivity = st.sidebar.checkbox("Show Sensitivity Analysis", value=True)
show_explanations = st.sidebar.checkbox("Show Model Explanations", value=True)


# -----------------------------
# WACC Calculation
# -----------------------------
cost_of_equity, after_tax_cost_debt, wacc = calculate_wacc(
    risk_free_rate=risk_free_rate,
    beta=beta,
    market_risk_premium=market_risk_premium,
    pre_tax_cost_debt=pre_tax_cost_debt,
    tax_rate=tax_rate,
    equity_weight=equity_weight,
    debt_weight=debt_weight
)


# -----------------------------
# Main Dashboard
# -----------------------------
st.divider()
st.header("1. Stock and Assumption Summary")

summary_col1, summary_col2, summary_col3, summary_col4 = st.columns(4)

with summary_col1:
    st.metric("Ticker", ticker)
    st.metric("Company", market_data["company_name"])

with summary_col2:
    st.metric("Market Price", money(market_price))
    st.metric("Revenue", money_millions(starting_revenue))

with summary_col3:
    st.metric("WACC", percent(wacc))
    st.metric("Terminal Growth", percent(terminal_growth_rate))

with summary_col4:
    st.metric("Shares Outstanding", f"{shares_outstanding:,.1f}M")
    st.metric("Forecast Period", f"{forecast_years} years")


assumption_table = pd.DataFrame({
    "Input": [
        "Ticker",
        "Company",
        "Market price per share",
        "Revenue",
        "Revenue growth",
        "EBIT margin",
        "Tax rate",
        "D&A as % of revenue",
        "CapEx as % of revenue",
        "NWC as % of revenue",
        "Cash",
        "Debt",
        "Shares outstanding",
        "Cost of equity",
        "After-tax cost of debt",
        "Equity weight",
        "Debt weight",
        "WACC",
        "Terminal growth rate"
    ],
    "Value": [
        ticker,
        market_data["company_name"],
        money(market_price),
        money_millions(starting_revenue),
        percent(revenue_growth_rate),
        percent(ebit_margin),
        percent(tax_rate),
        percent(da_percent_revenue),
        percent(capex_percent_revenue),
        percent(nwc_percent_revenue),
        money_millions(cash),
        money_millions(debt),
        f"{shares_outstanding:,.1f}M",
        percent(cost_of_equity),
        percent(after_tax_cost_debt),
        percent(equity_weight),
        percent(debt_weight),
        percent(wacc),
        percent(terminal_growth_rate)
    ],
    "Why it matters": [
        "Identifies the stock being valued.",
        "Confirms the company selected.",
        "Used to compare against intrinsic value.",
        "Starting point for the DCF forecast.",
        "Drives future sales projections.",
        "Converts revenue into operating income.",
        "Converts EBIT into after-tax operating profit.",
        "Added back because it is a non-cash expense.",
        "Subtracted because it is a cash reinvestment need.",
        "Measures cash tied up in operations as sales grow.",
        "Added to enterprise value to calculate equity value.",
        "Subtracted from enterprise value to calculate equity value.",
        "Used to convert equity value into per-share value.",
        "Required return for equity investors.",
        "Debt cost after tax shield.",
        "Capital structure weight used in WACC.",
        "Capital structure weight used in WACC.",
        "Discount rate used for free cash flows.",
        "Long-term growth after the explicit forecast period."
    ]
})

st.dataframe(assumption_table, hide_index=True, use_container_width=True)


if show_explanations:
    st.divider()
    st.header("2. How the DCF Model Works")

    st.markdown(
        """
        This app uses an **unlevered Free Cash Flow DCF model**.

        **Step 1: Forecast revenue.**  
        Revenue grows each year based on the user-selected revenue growth rate.

        **Step 2: Estimate operating profit.**  
        EBIT is calculated using the EBIT margin.

        **Step 3: Calculate NOPAT.**  
        NOPAT equals EBIT after taxes. This estimates operating profit available to all capital providers.

        **Step 4: Calculate Free Cash Flow.**  
        Free Cash Flow = NOPAT + D&A − CapEx − Change in Net Working Capital.

        **Step 5: Discount FCF at WACC.**  
        Each year's free cash flow is discounted back to present value using WACC.

        **Step 6: Calculate Terminal Value.**  
        Terminal value estimates the value of cash flows after the forecast period.

        **Step 7: Convert enterprise value to equity value.**  
        Equity Value = Enterprise Value + Cash − Debt.

        **Step 8: Calculate intrinsic value per share.**  
        Intrinsic Value Per Share = Equity Value ÷ Shares Outstanding.
        """
    )


# -----------------------------
# DCF Output
# -----------------------------
st.divider()
st.header("3. Intrinsic Value Output")

if wacc <= terminal_growth_rate:
    st.error(
        "WACC must be greater than the terminal growth rate. "
        "Otherwise, the terminal value formula is not valid."
    )
else:
    dcf = run_dcf(
        starting_revenue=starting_revenue,
        revenue_growth_rate=revenue_growth_rate,
        ebit_margin=ebit_margin,
        tax_rate=tax_rate,
        da_percent_revenue=da_percent_revenue,
        capex_percent_revenue=capex_percent_revenue,
        nwc_percent_revenue=nwc_percent_revenue,
        wacc=wacc,
        terminal_growth_rate=terminal_growth_rate,
        forecast_years=forecast_years,
        cash=cash,
        debt=debt,
        shares_outstanding=shares_outstanding
    )

    signal, upside_downside = valuation_signal(dcf["intrinsic_value_per_share"], market_price)

    output_col1, output_col2, output_col3, output_col4 = st.columns(4)

    with output_col1:
        st.metric("Intrinsic Value / Share", money(dcf["intrinsic_value_per_share"]))

    with output_col2:
        st.metric("Current Market Price", money(market_price))

    with output_col3:
        st.metric("Upside / Downside", percent(upside_downside))

    with output_col4:
        st.metric("Valuation Signal", signal)

    if signal == "Potentially Undervalued":
        st.success("The DCF intrinsic value is more than 10% above the current market price.")
    elif signal == "Potentially Overvalued":
        st.warning("The DCF intrinsic value is more than 10% below the current market price.")
    else:
        st.info("The DCF intrinsic value is within 10% of the current market price.")

    st.subheader("A. Free Cash Flow Forecast")

    display_dcf = dcf["valuation_table"].copy()

    money_columns = [
        "Revenue", "EBIT", "Taxes", "NOPAT", "D&A",
        "CapEx", "Change in NWC", "Free Cash Flow", "PV of FCF"
    ]

    for col in money_columns:
        display_dcf[col] = display_dcf[col].map(lambda x: f"${x:,.1f}M")

    display_dcf["Discount Factor"] = display_dcf["Discount Factor"].map(lambda x: f"{x:.4f}")

    st.dataframe(display_dcf, hide_index=True, use_container_width=True)

    st.subheader("B. Valuation Bridge")

    valuation_bridge = pd.DataFrame({
        "Line Item": [
            "Present value of forecast FCF",
            "Terminal FCF",
            "Terminal value",
            "Present value of terminal value",
            "Enterprise value",
            "Add: Cash",
            "Less: Debt",
            "Equity value",
            "Shares outstanding",
            "Intrinsic value per share",
            "Current market price",
            "Dollar difference",
            "Upside / downside"
        ],
        "Formula / Explanation": [
            "Sum of discounted free cash flows",
            "Final forecast year FCF × (1 + terminal growth rate)",
            "Terminal FCF ÷ (WACC − terminal growth rate)",
            "Terminal value discounted back to today",
            "PV of forecast FCF + PV of terminal value",
            "Cash belongs to equity holders after debt claims",
            "Debt must be paid before equity holders",
            "Enterprise value + cash − debt",
            "Number of shares outstanding",
            "Equity value ÷ shares outstanding",
            "Current stock price entered by user or pulled from online data",
            "Intrinsic value per share − market price",
            "(Intrinsic value per share − market price) ÷ market price"
        ],
        "Result": [
            money_millions(dcf["pv_fcf_total"]),
            money_millions(dcf["terminal_fcf"]),
            money_millions(dcf["terminal_value"]),
            money_millions(dcf["pv_terminal_value"]),
            money_millions(dcf["enterprise_value"]),
            money_millions(cash),
            money_millions(debt),
            money_millions(dcf["equity_value"]),
            f"{shares_outstanding:,.1f}M",
            money(dcf["intrinsic_value_per_share"]),
            money(market_price),
            money(dcf["intrinsic_value_per_share"] - market_price),
            percent(upside_downside)
        ]
    })

    st.dataframe(valuation_bridge, hide_index=True, use_container_width=True)

    st.subheader("C. Plain-English Interpretation")

    st.write(
        f"Based on the assumptions entered, the estimated intrinsic value of "
        f"**{market_data['company_name']} ({ticker})** is **{money(dcf['intrinsic_value_per_share'])} per share**."
    )

    st.write(
        f"The current market price used in the app is **{money(market_price)} per share**. "
        f"The model therefore implies **{percent(upside_downside)} upside/downside**, "
        f"which classifies the stock as **{signal}**."
    )

    st.write(
        "The most important drivers of the valuation are revenue growth, EBIT margin, WACC, "
        "terminal growth, reinvestment through CapEx, and working capital needs."
    )


    # -----------------------------
    # Sensitivity Analysis
    # -----------------------------
    if show_sensitivity:
        st.divider()
        st.header("4. Sensitivity Analysis")

        st.write(
            "This table shows how intrinsic value per share changes when WACC and terminal growth assumptions change. "
            "This helps users understand how sensitive the valuation is to key assumptions."
        )

        wacc_range = np.arange(max(0.01, wacc - 0.02), wacc + 0.021, 0.005)
        terminal_growth_range = np.arange(max(-0.02, terminal_growth_rate - 0.01), terminal_growth_rate + 0.011, 0.005)

        sensitivity_table = pd.DataFrame()

        for tg in terminal_growth_range:
            row = {}
            for w in wacc_range:
                label = f"{w:.1%}"

                if w <= tg:
                    row[label] = np.nan
                else:
                    temp = run_dcf(
                        starting_revenue=starting_revenue,
                        revenue_growth_rate=revenue_growth_rate,
                        ebit_margin=ebit_margin,
                        tax_rate=tax_rate,
                        da_percent_revenue=da_percent_revenue,
                        capex_percent_revenue=capex_percent_revenue,
                        nwc_percent_revenue=nwc_percent_revenue,
                        wacc=w,
                        terminal_growth_rate=tg,
                        forecast_years=forecast_years,
                        cash=cash,
                        debt=debt,
                        shares_outstanding=shares_outstanding
                    )
                    row[label] = temp["intrinsic_value_per_share"]

            sensitivity_table[f"{tg:.1%}"] = pd.Series(row)

        sensitivity_table = sensitivity_table.T
        sensitivity_table.index.name = "Terminal Growth Rate"
        sensitivity_table.columns.name = "WACC"

        st.dataframe(
            sensitivity_table.style.format("${:,.2f}", na_rep="N/A"),
            use_container_width=True
        )

st.caption(
    "Educational use only. This app is a valuation learning tool and should not be treated as investment advice."
)
