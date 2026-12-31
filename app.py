
import io
import os
import re

import pandas as pd
import streamlit as st
import plotly.express as px
import pdfplumber

from src.preprocessing import clean_financial_data
from src.analysis import calculate_financial_kpis, analyze_stock_data
from src.insight_generator import generate_financial_insights
from src.sentiment_analysis import (
    load_sentiment_data,
    train_sentiment_model,
    predict_sentiment
)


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
    color: #ffffff;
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

div[data-testid="stAlert"] {
    border-radius: 10px;
}
</style>
""", unsafe_allow_html=True)


# =========================================================
# PATHS
# =========================================================

FINANCIAL_DATA_PATH = "data/2018_Financial_Data.csv"

SENTIMENT_DATA_PATH = (
    "data/FinancialPhraseBank/Sentences_50Agree.txt"
)

STOCK_DATA_PATH = "data/stocks"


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
def load_sentiment_model():

    sentiment_df = load_sentiment_data(
        SENTIMENT_DATA_PATH
    )

    model = train_sentiment_model(sentiment_df)

    return model


# =========================================================
# PDF TEXT EXTRACTION
# =========================================================

def extract_pdf_text(pdf_file):

    extracted_text = ""

    with pdfplumber.open(pdf_file) as pdf:

        total_pages = len(pdf.pages)

        progress_bar = st.progress(0)

        for page_number, page in enumerate(pdf.pages):

            page_text = page.extract_text()

            if page_text:
                extracted_text += page_text + "\n"

            progress_bar.progress(
                (page_number + 1) / total_pages
            )

        progress_bar.empty()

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

            matched = False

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

                    matched = True
                    break

            if matched:
                continue

    return results


# =========================================================
# GENERATE PDF SUMMARY
# =========================================================

def generate_pdf_summary(pdf_text):

    sentences = re.split(
        r"(?<=[.!?])\s+",
        pdf_text
    )

    important_keywords = [
        "revenue",
        "profit",
        "loss",
        "growth",
        "assets",
        "liabilities",
        "cash flow",
        "debt",
        "risk",
        "investment",
        "performance"
    ]

    important_sentences = []

    for sentence in sentences:

        sentence_lower = sentence.lower()

        if any(
            keyword in sentence_lower
            for keyword in important_keywords
        ):

            if len(sentence.strip()) > 30:

                important_sentences.append(
                    sentence.strip()
                )

    summary = "\n".join(
        important_sentences[:10]
    )

    if not summary:

        summary = (
            "No relevant financial summary sentences "
            "could be identified in the extracted PDF text."
        )

    return summary


# =========================================================
# SIDEBAR NAVIGATION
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

st.sidebar.info(
    "Analyze company financial performance, "
    "stock trends, sentiment, risks, and opportunities."
)


# =========================================================
# LOAD DATA
# =========================================================

if not os.path.exists(FINANCIAL_DATA_PATH):

    st.error(
        f"Financial dataset not found: {FINANCIAL_DATA_PATH}"
    )

    st.stop()


financial_df = load_financial_data(
    FINANCIAL_DATA_PATH
)


# =========================================================
# COMPANY SELECTION
# =========================================================

if "Unnamed: 0" in financial_df.columns:

    company_list = financial_df["Unnamed: 0"].dropna()

    company_list = company_list.astype(str).unique().tolist()

else:

    company_list = financial_df.index.astype(str).tolist()


selected_company = st.sidebar.selectbox(
    "Select Company",
    company_list
)


# =========================================================
# SELECT COMPANY DATA
# =========================================================

if "Unnamed: 0" in financial_df.columns:

    company_data = financial_df[
        financial_df["Unnamed: 0"].astype(str)
        == selected_company
    ]

else:

    company_data = financial_df.loc[
        [selected_company]
    ]


# =========================================================
# CALCULATE FINANCIAL KPIS
# =========================================================

kpis = calculate_financial_kpis(
    company_data
)


# =========================================================
# HEADER
# =========================================================

st.title("AI Financial Report Analyzer")

st.markdown(
    "Financial performance, stock analysis, "
    "AI insights and risk evaluation."
)

st.markdown("---")


# =========================================================
# DASHBOARD
# =========================================================

if page == "Dashboard":

    st.header("Financial Dashboard")

    col1, col2, col3, col4 = st.columns(4)

    revenue = kpis.get("Revenue", 0)

    net_income = kpis.get("Net Income", 0)

    profit_margin = kpis.get("Profit Margin", 0)

    revenue_growth = kpis.get("Revenue Growth", 0)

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
            kpis.get("Revenue", 0),
            kpis.get("Net Income", 0),
            kpis.get("EBITDA", 0)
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

    st.subheader("Executive Summary")

    insights = generate_financial_insights(
        kpis
    )

    st.write(
        insights.get(
            "Executive Summary",
            "Executive summary is unavailable."
        )
    )

    st.subheader("Key Financial Insights")

    st.write(
        insights.get(
            "Financial Insights",
            "No insights available."
        )
    )


# =========================================================
# UPLOAD REPORT
# =========================================================

elif page == "Upload Report":

    st.header("Upload Financial Report")

    uploaded_file = st.file_uploader(
        "Upload a PDF Financial Report",
        type=["pdf"]
    )

    if uploaded_file is not None:

        st.success(
            f"Uploaded: {uploaded_file.name}"
        )

        if st.button("Extract PDF Text"):

            with st.spinner(
                "Extracting PDF text..."
            ):

                extracted_text = extract_pdf_text(
                    uploaded_file
                )

                st.session_state["pdf_text"] = (
                    extracted_text
                )

                st.session_state["pdf_filename"] = (
                    uploaded_file.name
                )

            if extracted_text:

                st.success(
                    "PDF text extraction completed."
                )

                st.subheader("Extracted PDF Text")

                st.text_area(
                    "Extracted Content",
                    extracted_text,
                    height=350
                )

            else:

                st.warning(
                    "No text was extracted. "
                    "This PDF may be scanned or image-based."
                )

        if "pdf_text" in st.session_state:

            st.download_button(
                "Download Extracted Text",
                data=st.session_state["pdf_text"],
                file_name="extracted_financial_report.txt",
                mime="text/plain"
            )


# =========================================================
# FINANCIAL METRICS
# =========================================================

elif page == "Financial Metrics":

    st.header("Financial Metrics")

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Revenue",
        f"${kpis.get('Revenue', 0):,.2f}"
    )

    col2.metric(
        "Net Income",
        f"${kpis.get('Net Income', 0):,.2f}"
    )

    col3.metric(
        "EBITDA",
        f"${kpis.get('EBITDA', 0):,.2f}"
    )

    st.markdown("---")

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Profit Margin",
        f"{kpis.get('Profit Margin', 0):.2f}%"
    )

    col2.metric(
        "Return on Equity",
        f"{kpis.get('returnOnEquity', 0):.2f}%"
    )

    col3.metric(
        "Return on Assets",
        f"{kpis.get('returnOnAssets', 0):.2f}%"
    )

    st.markdown("---")

    col1, col2 = st.columns(2)

    col1.metric(
        "Current Ratio",
        f"{kpis.get('currentRatio', 0):.2f}"
    )

    col2.metric(
        "Debt to Equity",
        f"{kpis.get('debtEquityRatio', 0):.2f}"
    )

    st.subheader("Financial Data")

    st.dataframe(
        company_data,
        use_container_width=True
    )


# =========================================================
# AI INSIGHTS
# =========================================================

elif page == "AI Insights":

    st.header("AI Financial Insights")

    insights = generate_financial_insights(
        kpis
    )

    st.subheader("Executive Summary")

    st.write(
        insights.get(
            "Executive Summary",
            "No executive summary available."
        )
    )

    st.subheader("Financial Insights")

    st.write(
        insights.get(
            "Financial Insights",
            "No financial insights available."
        )
    )

    st.markdown("---")

    st.subheader("Uploaded PDF Report Analysis")

    if "pdf_text" in st.session_state:

        pdf_text = st.session_state["pdf_text"]

        st.success(
            "PDF report text is available for analysis."
        )

        st.subheader("Financial Figure Extraction Results")

        if st.button("Extract Financial Figures"):

            figures = extract_financial_figures(
                pdf_text
            )

            for metric, values in figures.items():

                st.markdown(
                    f"### {metric}"
                )

                if values:

                    for item in values:

                        st.write(
                            f"**Extracted line:** {item['line']}"
                        )

                        st.write(
                            f"**Numbers found:** {', '.join(item['numbers'])}"
                        )

                else:

                    st.warning(
                        f"No matching lines found for {metric}."
                    )

            st.info(
                "Extracted numbers are shown in their original text context. "
                "They may include multiple years, units, table figures, "
                "or unrelated numbers. Verify against the original report."
            )

        st.markdown("---")

        st.subheader("PDF Report Summary")

        if st.button("Generate PDF Report Summary"):

            summary = generate_pdf_summary(
                pdf_text
            )

            st.write(summary)

            st.info(
                "This summary uses keyword-based sentence extraction, "
                "not a generative AI model."
            )

    else:

        st.info(
            "Upload a PDF report from the Upload Report page "
            "and extract its text first."
        )

    st.markdown("---")

    st.subheader("Financial News Sentiment Analysis")

    st.write(
        "Enter a financial news sentence to predict its sentiment "
        "using the trained Machine Learning model."
    )

    news_text = st.text_area(
        "Enter Financial News",
        placeholder=(
            "Example: The company reported strong revenue growth."
        )
    )

    if st.button("Analyze Sentiment"):

        if news_text.strip():

            with st.spinner(
                "Loading sentiment model..."
            ):

                sentiment_model = load_sentiment_model()

            prediction = predict_sentiment(
                sentiment_model,
                news_text
            )

            st.subheader("Sentiment Prediction")

            if str(prediction).lower() == "positive":

                st.success(
                    f"Positive Sentiment: {prediction}"
                )

            elif str(prediction).lower() == "negative":

                st.error(
                    f"Negative Sentiment: {prediction}"
                )

            else:

                st.info(
                    f"Neutral Sentiment: {prediction}"
                )

        else:

            st.warning(
                "Please enter a financial news sentence."
            )


# =========================================================
# RISK AND OPPORTUNITIES
# =========================================================

elif page == "Risk & Opportunities":

    st.header("Risk & Opportunities Analysis")

    st.write(
        f"Company: {selected_company}"
    )

    st.subheader("Financial Risk Indicators")

    col1, col2, col3 = st.columns(3)

    profit_margin = kpis.get(
        "Profit Margin",
        0
    )

    current_ratio = kpis.get(
        "currentRatio",
        0
    )

    debt_equity = kpis.get(
        "debtEquityRatio",
        0
    )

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

    st.subheader("Risk Assessment")

    if profit_margin < 0:

        st.error(
            "Profitability Risk: The company is reporting "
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
            "Debt Risk: Debt-to-equity ratio is within a moderate range."
        )

    st.markdown("---")

    st.subheader("Opportunities")

    if kpis.get("Revenue Growth", 0) > 0:

        st.success(
            "Revenue Opportunity: Positive revenue growth "
            "may indicate potential business expansion."
        )

    else:

        st.warning(
            "Revenue Opportunity: Revenue growth is weak or negative. "
            "Explore strategies to improve sales."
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


# =========================================================
# STOCK ANALYSIS
# =========================================================

elif page == "Stock Analysis":

    st.header("Stock Market Analysis")

    stock_file = os.path.join(
        STOCK_DATA_PATH,
        f"{selected_company}.csv"
    )

    if os.path.exists(stock_file):

        stock_results = analyze_stock_data(
            stock_file
        )

        stock_df = stock_results.get(
            "historical_data"
        )

        if stock_df is not None and not stock_df.empty:

            st.subheader("Stock Performance")

            col1, col2, col3 = st.columns(3)

            col1.metric(
                "Latest Closing Price",
                f"${stock_results.get('latest_close', 0):,.2f}"
            )

            col2.metric(
                "Total Price Change",
                f"{stock_results.get('total_change', 0):.2f}%"
            )

            col3.metric(
                "Annualized Volatility",
                f"{stock_results.get('annualized_volatility', 0):.2f}%"
            )

            st.markdown("---")

            st.subheader("Stock Price Trend")

            fig = px.line(
                stock_df,
                x="Date",
                y="Adj Close",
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

            moving_average_df = stock_df.copy()

            fig_ma = px.line(
                moving_average_df,
                x="Date",
                y=[
                    "Adj Close",
                    "MA50",
                    "MA200"
                ],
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

            st.subheader("Stock Risk Analysis")

            st.metric(
                "Daily Volatility",
                f"{stock_results.get('daily_volatility', 0):.2f}%"
            )

            st.info(
                "Annualized volatility measures how much the stock price "
                "fluctuates over time. Higher volatility generally means "
                "higher price uncertainty."
            )

            st.dataframe(
                stock_df.tail(20),
                use_container_width=True
            )

        else:

            st.warning(
                "No historical stock data available for this company."
            )

    else:

        st.warning(
            f"Stock data file not found: {stock_file}"
        )

        st.info(
            "Check whether the selected company ticker exists "
            "in the data/stocks folder."
        )


# =========================================================
# REPORTS
# =========================================================

elif page == "Reports":

    st.header("Financial Reports")

    st.subheader("Company Financial Data")

    st.dataframe(
        company_data,
        use_container_width=True
    )

    csv_data = company_data.to_csv(
        index=False
    ).encode("utf-8")

    st.download_button(
        label="Download Financial Data CSV",
        data=csv_data,
        file_name=f"{selected_company}_financial_report.csv",
        mime="text/csv"
    )

    st.markdown("---")

    st.subheader("Financial Insights Report")

    insights = generate_financial_insights(
        kpis
    )

    report_text = (
        "AI FINANCIAL REPORT ANALYZER\n\n"
        f"Company: {selected_company}\n\n"
        "FINANCIAL KPIs\n"
        f"Revenue: {kpis.get('Revenue', 0)}\n"
        f"Net Income: {kpis.get('Net Income', 0)}\n"
        f"Profit Margin: {kpis.get('Profit Margin', 0)}%\n"
        f"Revenue Growth: {kpis.get('Revenue Growth', 0)}%\n"
        f"Current Ratio: {kpis.get('currentRatio', 0)}\n"
        f"Debt to Equity: {kpis.get('debtEquityRatio', 0)}\n\n"
        "EXECUTIVE SUMMARY\n"
        f"{insights.get('Executive Summary', '')}\n\n"
        "FINANCIAL INSIGHTS\n"
        f"{insights.get('Financial Insights', '')}\n\n"
        "RISKS\n"
        f"{insights.get('Risks', '')}\n\n"
        "OPPORTUNITIES\n"
        f"{insights.get('Opportunities', '')}\n"
    )

    st.download_button(
        label="Download Financial Insights Report",
        data=report_text,
        file_name=f"{selected_company}_financial_insights.txt",
        mime="text/plain"
    )


# =========================================================
# FOOTER
# =========================================================

st.markdown("---")

st.caption(
    "AI Financial Report Analyzer & Insight Generator | "
    "Python • Streamlit • Pandas • Scikit-learn • Plotly"
)
