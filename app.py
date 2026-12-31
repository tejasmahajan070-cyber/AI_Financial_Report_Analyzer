
import os
import re
import pandas as pd
import streamlit as st
import plotly.express as px
import pdfplumber

from src.preprocessing import clean_financial_data
from src.analysis import (
    calculate_financial_kpis,
    analyze_stock_data
)
from src.insight_generator import generate_financial_insights
from src.sentiment_analysis import (
    load_sentiment_data,
    train_sentiment_model,
    predict_sentiment
)
from src.genai_summary import generate_financial_summary


# =========================================================
# PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="AI Financial Report Analyzer",
    page_icon="📊",
    layout="wide"
)


# =========================================================
# CUSTOM CSS
# =========================================================

st.markdown("""
<style>

.stApp {
    background-color: #0e1117;
    color: white;
}

[data-testid="stSidebar"] {
    background-color: #111827;
}

[data-testid="stMetric"] {
    background-color: #1e293b;
    padding: 18px;
    border-radius: 12px;
    border: 1px solid #334155;
}

[data-testid="stMetricLabel"] {
    color: #94a3b8;
}

[data-testid="stMetricValue"] {
    color: #38bdf8;
}

h1, h2, h3 {
    color: #38bdf8;
}

.stButton button {
    background-color: #2563eb;
    color: white;
    border-radius: 8px;
    border: none;
}

.stButton button:hover {
    background-color: #1d4ed8;
    color: white;
}

</style>
""", unsafe_allow_html=True)


# =========================================================
# PROJECT PATHS
# =========================================================

FINANCIAL_DATA_PATH = "data/2018_Financial_Data.csv"

SENTIMENT_DATA_PATH = (
    "data/FinancialPhraseBank/Sentences_50Agree.txt"
)

STOCK_DATA_PATH = "data/stocks"


# =========================================================
# SESSION STATE
# =========================================================

if "pdf_text" not in st.session_state:
    st.session_state["pdf_text"] = ""

if "pdf_filename" not in st.session_state:
    st.session_state["pdf_filename"] = ""

if "ai_summary" not in st.session_state:
    st.session_state["ai_summary"] = ""


# =========================================================
# HELPER FUNCTIONS
# =========================================================

def get_kpi(kpis, *possible_names, default=0):

    for name in possible_names:

        if name in kpis:

            value = pd.to_numeric(
                kpis[name],
                errors="coerce"
            )

            if pd.notna(value):
                return float(value)

    return default


def show_insight(value):

    if isinstance(value, (list, tuple)):

        for item in value:
            st.write("🔹", item)

    elif value:

        st.write(value)

    else:

        st.info("No information available.")


def get_stock_value(results, *possible_names, default=0):

    for name in possible_names:

        if name in results:

            value = pd.to_numeric(
                results[name],
                errors="coerce"
            )

            if pd.notna(value):
                return float(value)

    return default


# =========================================================
# LOAD FINANCIAL DATA
# =========================================================

@st.cache_data
def load_financial_data(file_path):

    df = pd.read_csv(file_path)

    df = clean_financial_data(df)

    return df


# =========================================================
# LOAD SENTIMENT MODEL
# =========================================================

@st.cache_resource
def load_trained_sentiment_model():

    sentiment_df = load_sentiment_data(
        SENTIMENT_DATA_PATH
    )

    model = train_sentiment_model(
        sentiment_df
    )

    return model


# =========================================================
# PDF TEXT EXTRACTION
# =========================================================

def extract_pdf_text(pdf_file):

    extracted_text = ""

    pdf_file.seek(0)

    with pdfplumber.open(pdf_file) as pdf:

        total_pages = len(pdf.pages)

        progress = st.progress(0)

        for page_number, page in enumerate(
            pdf.pages,
            start=1
        ):

            page_text = page.extract_text()

            if page_text:

                extracted_text += (
                    f"\n--- Page {page_number} ---\n"
                    + page_text
                    + "\n"
                )

            progress.progress(
                page_number / total_pages
            )

        progress.empty()

    return extracted_text


# =========================================================
# FINANCIAL FIGURE EXTRACTION
# =========================================================

def extract_financial_figures(pdf_text):

    results = {
        "Revenue": [],
        "Net Profit": [],
        "Total Assets": [],
        "Total Liabilities": []
    }

    keywords = {

        "Revenue": [
            "total revenue",
            "revenue",
            "net sales",
            "sales revenue",
            "total sales"
        ],

        "Net Profit": [
            "net profit",
            "net income",
            "profit after tax",
            "net earnings",
            "profit for the year",
            "profit for the period"
        ],

        "Total Assets": [
            "total assets",
            "assets total"
        ],

        "Total Liabilities": [
            "total liabilities",
            "liabilities total",
            "total debt and liabilities",
            "current and non-current liabilities",
            "total debt",
            "liabilities"
        ]
    }

    lines = pdf_text.splitlines()

    for line in lines:

        clean_line = line.strip()

        lower_line = clean_line.lower()

        if not clean_line:
            continue

        for metric, terms in keywords.items():

            for term in terms:

                if term in lower_line:

                    numbers = re.findall(
                        r"[-+]?\d[\d,]*(?:\.\d+)?",
                        clean_line
                    )

                    if numbers:

                        results[metric].append({
                            "line": clean_line,
                            "numbers": numbers
                        })

                    break

    return results


# =========================================================
# LOAD COMPANY DATA
# =========================================================

st.sidebar.title("📊 Financial Analyzer")

st.sidebar.markdown(
    "AI Financial Report Analyzer & Insight Generator"
)

page = st.sidebar.radio(
    "Navigation",
    [
        "Dashboard",
        "Upload Report",
        "Financial Metrics",
        "AI Insights",
        "Risk & Opportunities",
        "Stock Analysis",
        "Reports"
    ]
)

st.sidebar.markdown("---")

uploaded_csv = st.sidebar.file_uploader(
    "Upload Financial CSV Dataset",
    type=["csv"],
    key="financial_csv_upload"
)

if uploaded_csv is not None:

    try:

        financial_df = pd.read_csv(
            uploaded_csv
        )

        financial_df = clean_financial_data(
            financial_df
        )

    except Exception as e:

        st.error(
            f"Could not load uploaded CSV: {e}"
        )

        st.stop()

elif os.path.exists(FINANCIAL_DATA_PATH):

    financial_df = load_financial_data(
        FINANCIAL_DATA_PATH
    )

else:

    st.error(
        "Financial dataset not found. "
        "Upload a financial CSV using the sidebar."
    )

    st.info(
        "For the default dataset, place "
        "2018_Financial_Data.csv inside the data folder."
    )

    st.stop()


# =========================================================
# COMPANY SELECTION
# =========================================================

if "Unnamed: 0" in financial_df.columns:

    company_list = (
        financial_df["Unnamed: 0"]
        .dropna()
        .astype(str)
        .unique()
        .tolist()
    )

    company_list = sorted(company_list)

    if not company_list:

        st.error("No company symbols found.")

        st.stop()

    selected_company = st.sidebar.selectbox(
        "Select Company",
        company_list
    )

    company_data = financial_df[
        financial_df["Unnamed: 0"].astype(str)
        == selected_company
    ]

else:

    selected_company = "Uploaded Dataset"

    company_data = financial_df


# =========================================================
# FINANCIAL KPI CALCULATION
# =========================================================

try:

    kpis = calculate_financial_kpis(
        company_data
    )

    insights = generate_financial_insights(
        kpis
    )

except Exception as e:

    st.error(
        f"Financial analysis failed: {e}"
    )

    st.stop()


# =========================================================
# COMMON KPI VALUES
# =========================================================

revenue = get_kpi(
    kpis,
    "Revenue",
    "Total Revenue"
)

net_income = get_kpi(
    kpis,
    "Net Income",
    "Total Net Income"
)

ebitda = get_kpi(
    kpis,
    "EBITDA",
    "Total EBITDA"
)

profit_margin = get_kpi(
    kpis,
    "Profit Margin",
    "Average Profit Margin"
)

revenue_growth = get_kpi(
    kpis,
    "Revenue Growth",
    "Average Revenue Growth"
)

roe = get_kpi(
    kpis,
    "returnOnEquity",
    "Average ROE"
)

roa = get_kpi(
    kpis,
    "returnOnAssets",
    "Average ROA"
)

current_ratio = get_kpi(
    kpis,
    "currentRatio",
    "Average Current Ratio"
)

debt_equity = get_kpi(
    kpis,
    "debtEquityRatio",
    "Average Debt to Equity Ratio"
)


# =========================================================
# APPLICATION HEADER
# =========================================================

st.title("AI Financial Report Analyzer")

st.markdown(
    "Financial performance, stock analysis, "
    "Gemini AI insights, machine learning "
    "and risk evaluation."
)

st.markdown("---")


# =========================================================
# DASHBOARD
# =========================================================

if page == "Dashboard":

    st.header("Financial Dashboard")

    st.write(
        f"Selected Company: **{selected_company}**"
    )

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Revenue",
        f"${revenue:,.2f}"
    )

    col2.metric(
        "Net Income",
        f"${net_income:,.2f}"
    )

    col3.metric(
        "Profit Margin",
        f"{profit_margin:.2f}%"
    )

    col4.metric(
        "Revenue Growth",
        f"{revenue_growth:.2f}%"
    )

    st.markdown("---")

    st.subheader("Financial Performance")

    chart_data = pd.DataFrame({

        "Metric": [
            "Revenue",
            "Net Income",
            "EBITDA"
        ],

        "Value": [
            revenue,
            net_income,
            ebitda
        ]

    })

    fig = px.bar(
        chart_data,
        x="Metric",
        y="Value",
        color="Metric",
        title="Company Financial Performance"
    )

    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="#0e1117",
        plot_bgcolor="#0e1117"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.markdown("---")

    st.subheader("Financial Ratios")

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Return on Equity",
        f"{roe:.2f}%"
    )

    col2.metric(
        "Return on Assets",
        f"{roa:.2f}%"
    )

    col3.metric(
        "Current Ratio",
        f"{current_ratio:.2f}"
    )

    st.markdown("---")

    st.subheader("Executive Summary")

    show_insight(
        insights.get("Executive Summary")
    )

    st.subheader("Financial Insights")

    show_insight(
        insights.get("Financial Insights")
    )


# =========================================================
# UPLOAD FINANCIAL REPORT
# =========================================================

elif page == "Upload Report":

    st.header("Upload Financial Report")

    st.write(
        "Upload a company annual report or quarterly "
        "financial statement in PDF format."
    )

    uploaded_pdf = st.file_uploader(
        "Choose Financial PDF Report",
        type=["pdf"],
        key="financial_pdf_upload"
    )

    if uploaded_pdf is not None:

        st.success(
            f"Uploaded: {uploaded_pdf.name}"
        )

        if st.button(
            "Extract PDF Text",
            key="extract_pdf_text_button"
        ):

            try:

                with st.spinner(
                    "Extracting financial report text..."
                ):

                    extracted_text = extract_pdf_text(
                        uploaded_pdf
                    )

                if extracted_text.strip():

                    st.session_state["pdf_text"] = (
                        extracted_text
                    )

                    st.session_state["pdf_filename"] = (
                        uploaded_pdf.name
                    )

                    st.session_state["ai_summary"] = ""

                    st.success(
                        "PDF text extracted successfully!"
                    )

                else:

                    st.warning(
                        "No readable text found. "
                        "This PDF may contain scanned images."
                    )

            except Exception as e:

                st.error(
                    f"PDF extraction failed: {e}"
                )

    if st.session_state["pdf_text"]:

        st.markdown("---")

        st.subheader("Extracted Financial Report Text")

        st.caption(
            st.session_state["pdf_filename"]
        )

        st.text_area(
            "PDF Content",
            st.session_state["pdf_text"],
            height=350
        )

        st.download_button(
            label="Download Extracted PDF Text",
            data=st.session_state["pdf_text"],
            file_name="extracted_financial_report.txt",
            mime="text/plain"
        )


# =========================================================
# FINANCIAL METRICS
# =========================================================

elif page == "Financial Metrics":

    st.header("Financial Metrics")

    st.write(
        f"Company: **{selected_company}**"
    )

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Revenue",
        f"${revenue:,.2f}"
    )

    col2.metric(
        "Net Income",
        f"${net_income:,.2f}"
    )

    col3.metric(
        "EBITDA",
        f"${ebitda:,.2f}"
    )

    st.markdown("---")

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Profit Margin",
        f"{profit_margin:.2f}%"
    )

    col2.metric(
        "Return on Equity",
        f"{roe:.2f}%"
    )

    col3.metric(
        "Return on Assets",
        f"{roa:.2f}%"
    )

    st.markdown("---")

    col1, col2 = st.columns(2)

    col1.metric(
        "Current Ratio",
        f"{current_ratio:.2f}"
    )

    col2.metric(
        "Debt to Equity",
        f"{debt_equity:.2f}"
    )

    st.markdown("---")

    st.subheader("Complete Financial KPI Table")

    metric_df = pd.DataFrame(
        list(kpis.items()),
        columns=[
            "Financial Metric",
            "Value"
        ]
    )

    st.dataframe(
        metric_df,
        use_container_width=True
    )

    st.subheader("Company Financial Data")

    st.dataframe(
        company_data,
        use_container_width=True
    )


# =========================================================
# AI INSIGHTS
# =========================================================

elif page == "AI Insights":

    st.header("AI Financial Insights")

    st.subheader("Rule-Based Financial Insights")

    st.write(
        "These insights are generated using financial "
        "ratios and predefined financial analysis rules."
    )

    st.markdown("### Executive Summary")

    show_insight(
        insights.get("Executive Summary")
    )

    st.markdown("### Financial Insights")

    show_insight(
        insights.get("Financial Insights")
    )

    st.markdown("---")

    # -----------------------------------------------------
    # GEMINI AI REPORT SUMMARIZATION
    # -----------------------------------------------------

    st.subheader(
        "Gemini AI Financial Report Summarization"
    )

    st.write(
        "Generate an investor-friendly financial analysis "
        "using Google's Gemini generative AI model."
    )

    if st.session_state["pdf_text"]:

        if st.button(
            "Generate AI Financial Summary",
            key="generate_gemini_summary"
        ):

            try:

                api_key = st.secrets.get(
                    "GEMINI_API_KEY",
                    ""
                )

            except Exception:

                api_key = ""

            if not api_key:

                st.error(
                    "Gemini API key not found. "
                    "Check .streamlit/secrets.toml."
                )

            else:

                try:

                    with st.spinner(
                        "Gemini AI is analyzing your financial report..."
                    ):

                        ai_summary = generate_financial_summary(
                            st.session_state["pdf_text"],
                            api_key
                        )

                    st.session_state["ai_summary"] = (
                        ai_summary
                    )

                    st.success(
                        "AI Financial Summary Generated Successfully!"
                    )

                except Exception as e:

                    st.error(
                        f"Gemini AI analysis failed: {e}"
                    )

        if st.session_state["ai_summary"]:

            st.markdown("---")

            st.subheader("Gemini AI Analysis Results")

            st.markdown(
                st.session_state["ai_summary"]
            )

            st.download_button(
                label="Download AI Financial Summary",
                data=st.session_state["ai_summary"],
                file_name="gemini_financial_summary.md",
                mime="text/markdown"
            )

    else:

        st.info(
            "Upload a financial PDF from the Upload Report "
            "page and extract its text first."
        )

    st.markdown("---")

    # -----------------------------------------------------
    # FINANCIAL FIGURE EXTRACTION
    # -----------------------------------------------------

    st.subheader("Financial Figure Extraction")

    if st.session_state["pdf_text"]:

        if st.button(
            "Extract Financial Figures",
            key="financial_figure_extraction"
        ):

            figures = extract_financial_figures(
                st.session_state["pdf_text"]
            )

            for metric, values in figures.items():

                st.markdown(
                    f"### {metric}"
                )

                if values:

                    for item in values:

                        st.write(
                            "**Original Text:** "
                            + item["line"]
                        )

                        st.write(
                            "**Numbers Found:** "
                            + ", ".join(item["numbers"])
                        )

                else:

                    st.warning(
                        f"No matching lines found for {metric}."
                    )

            st.info(
                "Extracted figures are keyword-based and may contain "
                "multiple years, units or unrelated numbers. "
                "Verify values against the original financial report."
            )

    else:

        st.info(
            "Upload and extract a PDF report first."
        )

    st.markdown("---")

    # -----------------------------------------------------
    # FINANCIAL NEWS SENTIMENT ANALYSIS
    # -----------------------------------------------------

    st.subheader(
        "Financial News Sentiment Analysis"
    )

    st.write(
        "Enter a financial news sentence to predict "
        "its sentiment using a trained Machine Learning model."
    )

    news_text = st.text_area(
        "Enter Financial News",
        placeholder=(
            "Example: The company reported strong "
            "revenue growth and higher profits."
        ),
        key="financial_news_input"
    )

    if st.button(
        "Analyze News Sentiment",
        key="analyze_sentiment_button"
    ):

        if news_text.strip():

            try:

                with st.spinner(
                    "Loading sentiment model and analyzing news..."
                ):

                    sentiment_model = (
                        load_trained_sentiment_model()
                    )

                    prediction = predict_sentiment(
                        sentiment_model,
                        news_text
                    )

                prediction = str(prediction).lower()

                st.subheader("Sentiment Prediction")

                if prediction == "positive":

                    st.success(
                        "Positive Sentiment"
                    )

                elif prediction == "negative":

                    st.error(
                        "Negative Sentiment"
                    )

                else:

                    st.info(
                        "Neutral Sentiment"
                    )

            except Exception as e:

                st.error(
                    f"Sentiment analysis failed: {e}"
                )

        else:

            st.warning(
                "Please enter a financial news sentence."
            )


# =========================================================
# RISK & OPPORTUNITIES
# =========================================================

elif page == "Risk & Opportunities":

    st.header("Risk & Opportunities Analysis")

    st.write(
        f"Company: **{selected_company}**"
    )

    st.subheader("Financial Risk Indicators")

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Profit Margin",
        f"{profit_margin:.2f}%"
    )

    col2.metric(
        "Current Ratio",
        f"{current_ratio:.2f}"
    )

    col3.metric(
        "Debt to Equity",
        f"{debt_equity:.2f}"
    )

    st.markdown("---")

    st.subheader("Risk Assessment")

    if profit_margin < 0:

        st.error(
            "Profitability Risk: Company is reporting "
            "negative profit margins."
        )

    else:

        st.success(
            "Profitability Risk: Company is reporting "
            "positive profit margins."
        )

    if current_ratio < 1:

        st.error(
            "Liquidity Risk: Current assets may be insufficient "
            "to cover short-term liabilities."
        )

    elif current_ratio < 2:

        st.warning(
            "Liquidity Risk: Short-term coverage is relatively limited."
        )

    else:

        st.success(
            "Liquidity Risk: Current ratio indicates "
            "reasonable short-term coverage."
        )

    if debt_equity > 2:

        st.error(
            "Debt Risk: High debt relative to equity "
            "may increase financial risk."
        )

    elif debt_equity > 1:

        st.warning(
            "Debt Risk: Debt-to-equity ratio indicates "
            "a relatively leveraged capital structure."
        )

    else:

        st.success(
            "Debt Risk: Debt-to-equity ratio is "
            "within a moderate range."
        )

    st.markdown("---")

    st.subheader("Business Opportunities")

    if revenue_growth > 0:

        st.success(
            "Revenue Opportunity: Positive revenue growth "
            "may indicate potential business expansion."
        )

    else:

        st.warning(
            "Revenue Opportunity: Revenue growth is weak "
            "or negative. Explore strategies to improve sales."
        )

    if profit_margin > 10:

        st.success(
            "Profitability Opportunity: Strong margins may "
            "provide room for investment and expansion."
        )

    elif profit_margin > 0:

        st.info(
            "Profitability Opportunity: Positive profitability "
            "may support future operational improvements."
        )

    else:

        st.warning(
            "Profitability Opportunity: Cost optimization "
            "and revenue improvement may help."
        )

    if debt_equity < 1:

        st.success(
            "Capital Structure Opportunity: Debt-to-equity "
            "ratio is relatively low."
        )

    st.markdown("---")

    st.info(
        "Risk assessments are indicative screening signals "
        "based on available financial indicators. "
        "They are not investment advice."
    )


# =========================================================
# STOCK MARKET ANALYSIS
# =========================================================

elif page == "Stock Analysis":

    st.header("Stock Market Analysis")

    stock_file = os.path.join(
        STOCK_DATA_PATH,
        f"{selected_company}.csv"
    )

    if os.path.exists(stock_file):

        try:

            stock_output = analyze_stock_data(
                stock_file
            )

            # Support both dictionary and tuple returns.
            if isinstance(stock_output, tuple):

                stock_df = stock_output[0]
                stock_results = stock_output[1]

            else:

                stock_results = stock_output

                stock_df = stock_results.get(
                    "historical_data"
                )

            if stock_df is None or stock_df.empty:

                st.warning(
                    "No historical stock data available."
                )

            else:

                stock_df = stock_df.copy()

                stock_df["Date"] = pd.to_datetime(
                    stock_df["Date"],
                    errors="coerce"
                )

                stock_df = (
                    stock_df
                    .dropna(subset=["Date"])
                    .sort_values("Date")
                )

                latest_close = get_stock_value(
                    stock_results,
                    "latest_close",
                    "Latest Closing Price"
                )

                total_change = get_stock_value(
                    stock_results,
                    "total_change",
                    "Total Price Change (%)"
                )

                annual_volatility = get_stock_value(
                    stock_results,
                    "annualized_volatility",
                    "Annualized Volatility (%)"
                )

                daily_volatility = get_stock_value(
                    stock_results,
                    "daily_volatility",
                    "Daily Volatility (%)"
                )

                st.subheader("Stock Performance")

                col1, col2, col3 = st.columns(3)

                col1.metric(
                    "Latest Closing Price",
                    f"${latest_close:,.2f}"
                )

                col2.metric(
                    "Total Price Change",
                    f"{total_change:.2f}%"
                )

                col3.metric(
                    "Annualized Volatility",
                    f"{annual_volatility:.2f}%"
                )

                st.markdown("---")

                price_column = (
                    "Adj Close"
                    if "Adj Close" in stock_df.columns
                    else "Close"
                )

                st.subheader("Stock Price Trend")

                fig = px.line(
                    stock_df,
                    x="Date",
                    y=price_column,
                    title="Historical Stock Price"
                )

                fig.update_layout(
                    template="plotly_dark",
                    paper_bgcolor="#0e1117",
                    plot_bgcolor="#0e1117"
                )

                st.plotly_chart(
                    fig,
                    use_container_width=True
                )

                st.subheader("Stock Moving Averages")

                moving_average_columns = [
                    price_column
                ]

                possible_ma_columns = [
                    "MA50",
                    "MA200",
                    "50 Day Moving Average",
                    "200 Day Moving Average"
                ]

                for column in possible_ma_columns:

                    if (
                        column in stock_df.columns
                        and column not in moving_average_columns
                    ):

                        moving_average_columns.append(
                            column
                        )

                if len(moving_average_columns) > 1:

                    fig_ma = px.line(
                        stock_df,
                        x="Date",
                        y=moving_average_columns,
                        title="Stock Price and Moving Averages"
                    )

                    fig_ma.update_layout(
                        template="plotly_dark",
                        paper_bgcolor="#0e1117",
                        plot_bgcolor="#0e1117"
                    )

                    st.plotly_chart(
                        fig_ma,
                        use_container_width=True
                    )

                else:

                    st.info(
                        "Moving average columns are not available."
                    )

                st.subheader("Stock Risk Analysis")

                st.metric(
                    "Daily Volatility",
                    f"{daily_volatility:.2f}%"
                )

                st.info(
                    "Annualized volatility measures how much "
                    "the stock price fluctuates over time. "
                    "Higher volatility generally means "
                    "higher price uncertainty."
                )

                st.subheader("Recent Stock Data")

                st.dataframe(
                    stock_df.tail(20),
                    use_container_width=True
                )

        except Exception as e:

            st.error(
                f"Stock analysis failed: {e}"
            )

    else:

        st.warning(
            f"Stock file not found: {stock_file}"
        )

        st.info(
            "Check whether the ticker CSV exists "
            "inside the data/stocks folder."
        )


# =========================================================
# REPORTS
# =========================================================

elif page == "Reports":

    st.header("Financial Reports")

    st.subheader("Financial KPI Report")

    report_data = pd.DataFrame(
        list(kpis.items()),
        columns=[
            "Financial Metric",
            "Value"
        ]
    )

    st.dataframe(
        report_data,
        use_container_width=True
    )

    csv_report = report_data.to_csv(
        index=False
    ).encode("utf-8")

    st.download_button(
        label="Download Financial KPI Report",
        data=csv_report,
        file_name=f"{selected_company}_financial_report.csv",
        mime="text/csv"
    )

    st.markdown("---")

    st.subheader("Financial Insights Report")

    st.markdown("### Executive Summary")

    executive_summary = insights.get(
        "Executive Summary",
        "Not available"
    )

    show_insight(executive_summary)

    st.markdown("### Financial Insights")

    show_insight(
        insights.get("Financial Insights")
    )

    st.markdown("### Risks")

    show_insight(
        insights.get("Risks")
    )

    st.markdown("### Opportunities")

    show_insight(
        insights.get("Opportunities")
    )

    report_text = f"""
AI FINANCIAL REPORT ANALYZER
================================

Company: {selected_company}

FINANCIAL PERFORMANCE
---------------------

Revenue: {revenue}
Net Income: {net_income}
EBITDA: {ebitda}

Profit Margin: {profit_margin}%
Revenue Growth: {revenue_growth}%

Return on Equity: {roe}
Return on Assets: {roa}

Current Ratio: {current_ratio}
Debt to Equity: {debt_equity}


EXECUTIVE SUMMARY
-----------------

{executive_summary}


FINANCIAL INSIGHTS
------------------

{insights.get("Financial Insights", "")}


RISKS
-----

{insights.get("Risks", "")}


OPPORTUNITIES
-------------

{insights.get("Opportunities", "")}
"""

    st.download_button(
        label="Download Financial Insights Report",
        data=report_text,
        file_name=f"{selected_company}_financial_insights.txt",
        mime="text/plain"
    )

    if st.session_state["ai_summary"]:

        st.markdown("---")

        st.subheader("Gemini AI Financial Report")

        st.download_button(
            label="Download Gemini AI Summary",
            data=st.session_state["ai_summary"],
            file_name="gemini_financial_summary.md",
            mime="text/markdown"
        )


# =========================================================
# FOOTER
# =========================================================

st.markdown("---")

st.caption(
    "AI Financial Report Analyzer & Insight Generator | "
    "Python • Pandas • NumPy • Plotly • Streamlit • "
    "Scikit-learn • Gemini AI"
)
