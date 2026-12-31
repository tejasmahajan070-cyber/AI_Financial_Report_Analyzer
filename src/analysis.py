
import pandas as pd
import numpy as np


def calculate_financial_kpis(df):
    """
    Calculate key financial performance indicators.
    """

    kpis = {}

    # Revenue Growth
    if "Revenue Growth" in df.columns:
        kpis["Average Revenue Growth"] = df["Revenue Growth"].mean()

    # Profit Margin
    if "Profit Margin" in df.columns:
        kpis["Average Profit Margin"] = df["Profit Margin"].mean()

    # Return on Equity
    if "returnOnEquity" in df.columns:
        kpis["Average ROE"] = df["returnOnEquity"].mean()

    # Return on Assets
    if "returnOnAssets" in df.columns:
        kpis["Average ROA"] = df["returnOnAssets"].mean()

    # Current Ratio
    if "currentRatio" in df.columns:
        kpis["Average Current Ratio"] = df["currentRatio"].mean()

    # Debt to Equity Ratio
    if "debtEquityRatio" in df.columns:
        kpis["Average Debt to Equity Ratio"] = df["debtEquityRatio"].mean()

    # Net Income
    if "Net Income" in df.columns:
        kpis["Total Net Income"] = df["Net Income"].sum()

    # Revenue
    if "Revenue" in df.columns:
        kpis["Total Revenue"] = df["Revenue"].sum()

    # EBITDA
    if "EBITDA" in df.columns:
        kpis["Total EBITDA"] = df["EBITDA"].sum()

    return kpis


def display_financial_kpis(kpis):
    """
    Display calculated financial KPIs.
    """

    print("\n===== Financial KPI Report =====")

    for metric, value in kpis.items():
        print(f"{metric}: {value:,.4f}")


def analyze_stock_data(file_path):
    """
    Analyze stock price trends, daily returns,
    and annualized volatility.
    """

    df = pd.read_csv(file_path)

    df["Date"] = pd.to_datetime(df["Date"])

    df = df.sort_values("Date")

    # Calculate daily percentage returns
    df["Daily Return"] = df["Adj Close"].pct_change() * 100

    # Calculate moving averages
    df["50 Day Moving Average"] = df["Adj Close"].rolling(50).mean()

    df["200 Day Moving Average"] = df["Adj Close"].rolling(200).mean()

    # Calculate annualized volatility
    daily_volatility = df["Daily Return"].std()

    annualized_volatility = daily_volatility * np.sqrt(252)

    # Calculate total price change
    first_price = df["Adj Close"].iloc[0]
    last_price = df["Adj Close"].iloc[-1]

    total_return = ((last_price - first_price) / first_price) * 100

    results = {
        "Latest Closing Price": last_price,
        "Total Price Change (%)": total_return,
        "Daily Volatility (%)": daily_volatility,
        "Annualized Volatility (%)": annualized_volatility,
        "50 Day Moving Average": df["50 Day Moving Average"].iloc[-1],
        "200 Day Moving Average": df["200 Day Moving Average"].iloc[-1]
    }

    return df, results


def display_stock_analysis(results):
    """
    Display stock analysis results.
    """

    print("\n===== Stock Analysis Report =====")

    for metric, value in results.items():
        print(f"{metric}: {value:,.4f}")


if __name__ == "__main__":

    # Financial KPI Analysis
    file_path = "data/2018_Financial_Data.csv"

    df = pd.read_csv(file_path)

    from preprocessing import clean_financial_data

    df = clean_financial_data(df)

    kpis = calculate_financial_kpis(df)

    display_financial_kpis(kpis)

    # Stock Analysis
    stock_file = "data/stocks/AAPL.csv"

    stock_df, stock_results = analyze_stock_data(stock_file)

    display_stock_analysis(stock_results)
