def generate_financial_insights(kpis):
    """
    Generate financial insights, risks, and opportunities
    based on calculated financial KPIs.
    """

    insights = []
    risks = []
    opportunities = []

    revenue_growth = kpis.get("Average Revenue Growth", 0)
    profit_margin = kpis.get("Average Profit Margin", 0)
    roe = kpis.get("Average ROE", 0)
    current_ratio = kpis.get("Average Current Ratio", 0)
    debt_ratio = kpis.get("Average Debt to Equity Ratio", 0)

    # Revenue Growth Analysis
    if revenue_growth > 0:
        insights.append("The company shows positive revenue growth.")
        opportunities.append("Business expansion may improve future revenue.")
    else:
        insights.append("Revenue growth is weak or negative.")
        risks.append("Declining revenue may affect future profitability.")

    # Profit Margin Analysis
    if profit_margin > 0:
        insights.append("The company is generating positive profit margins.")
    else:
        insights.append("The company is experiencing negative profit margins.")
        risks.append("Low profitability may affect long-term financial stability.")

    # Return on Equity Analysis
    if roe > 0:
        insights.append("The company is generating positive returns on equity.")
    else:
        risks.append("Negative return on equity may indicate weak shareholder returns.")

    # Liquidity Analysis
    if current_ratio >= 1:
        insights.append("The company has a reasonable current ratio.")
        opportunities.append("Efficient working capital management can improve liquidity.")
    else:
        risks.append("The company may face short-term liquidity challenges.")

    # Debt Analysis
    if debt_ratio > 1:
        risks.append("High debt relative to equity may increase financial risk.")
    else:
        insights.append("Debt-to-equity ratio is within a moderate range.")

    return {
        "Executive Summary": " ".join(insights),
        "Financial Insights": insights,
        "Risks": risks,
        "Opportunities": opportunities
    }


def display_financial_insights(result):
    """
    Display generated financial insights.
    """

    print("\n===== Executive Summary =====")
    print(result["Executive Summary"])

    print("\n===== Financial Insights =====")
    for insight in result["Financial Insights"]:
        print("-", insight)

    print("\n===== Risks =====")
    for risk in result["Risks"]:
        print("-", risk)

    print("\n===== Opportunities =====")
    for opportunity in result["Opportunities"]:
        print("-", opportunity)


if __name__ == "__main__":
    import pandas as pd
    from preprocessing import clean_financial_data
    from analysis import calculate_financial_kpis

    file_path = "data/2018_Financial_Data.csv"

    df = pd.read_csv(file_path)
    df = clean_financial_data(df)

    kpis = calculate_financial_kpis(df)

    insights = generate_financial_insights(kpis)

    display_financial_insights(insights)