# AI Financial Report Analyzer & Insight Generator

## Project Overview

AI Financial Report Analyzer is a Python-based financial analysis application that processes company financial data, analyzes stock market trends, extracts information from PDF financial reports, predicts financial news sentiment, and generates AI-powered financial summaries and insights.

The application provides an interactive dashboard built using Streamlit to help users understand financial performance, risks, and opportunities.

## Features

- **Financial Dashboard:** Displays revenue, net income, profit margin, and revenue growth.
- **Financial Metrics:** Analyzes profitability, ROE, ROA, current ratio, and debt-to-equity ratio.
- **PDF Report Upload:** Extracts text from uploaded financial reports using pdfplumber.
- **Financial Figure Extraction:** Searches report text for Revenue, Net Profit, Total Assets, and Total Liabilities.
- **Gemini AI Financial Summary:** Generates executive summaries and investor-friendly financial explanations using Google Gemini.
- **Financial Insights:** Generates financial observations using rule-based analysis.
- **Risk & Opportunities Analysis:** Evaluates profitability, liquidity, debt, and revenue growth.
- **Financial News Sentiment Analysis:** Uses TF-IDF and Logistic Regression to classify financial news as Positive, Negative, or Neutral.
- **Stock Market Analysis:** Displays stock prices, moving averages, and volatility.
- **Downloadable Reports:** Allows users to download financial analysis results and insights.

## Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Streamlit
- Plotly
- Matplotlib
- pdfplumber
- Google Gemini API
- Git and GitHub

## Datasets

The project uses the following datasets:

1. Financial Indicators of US Stocks
2. Historical Stock Market Data
3. Financial PhraseBank Financial News Sentiment Dataset

Financial data is stored in the `data` directory.

- Financial indicator CSV files: `data/`
- Historical stock CSV files: `data/stocks/`
- Financial PhraseBank dataset: `data/FinancialPhraseBank/`

Large financial and stock datasets are excluded from the GitHub repository. Users must obtain the datasets separately and place them in the appropriate directories before running the application.

The Financial PhraseBank dataset license and documentation are retained in the project.

## Project Structure

```text
AI_Financial_Report_Analyzer/
│
├── app.py
├── requirements.txt
├── README.md
├── .gitignore
│
├── .streamlit/
│   └── secrets.toml        # Local API key, not committed
│
├── data/
│   ├── 2014_Financial_Data.csv
│   ├── 2015_Financial_Data.csv
│   ├── 2016_Financial_Data.csv
│   ├── 2017_Financial_Data.csv
│   ├── 2018_Financial_Data.csv
│   ├── stocks/
│   └── FinancialPhraseBank/
│       └── Sentences_50Agree.txt
│
├── src/
│   ├── preprocessing.py
│   ├── analysis.py
│   ├── insight_generator.py
│   ├── sentiment_analysis.py
│   └── genai_summary.py
│
└── reports/
```

## Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/tejasmahajan070-cyber/AI_Financial_Report_Analyzer.git
```

### 2. Open the project folder

```bash
cd AI_Financial_Report_Analyzer
```

### 3. Create a virtual environment

```bash
python -m venv venv
```

### 4. Activate the virtual environment (Windows)

```bash
venv\Scripts\activate
```

### 5. Install dependencies

```bash
pip install -r requirements.txt
```

### 6. Configure Gemini API

Obtain a Gemini API key from Google AI Studio.

Create the file:

`.streamlit/secrets.toml`

Add the following configuration:

```toml
GEMINI_API_KEY = "YOUR_ACTUAL_GEMINI_API_KEY"
```

Replace the placeholder with your own API key.

**Never upload your API key or secrets.toml file to GitHub.**

### 7. Run the application

```bash
streamlit run app.py
```

The application will open in your browser.

## How to Use

1. Launch the Streamlit application.
2. Select a company from the sidebar.
3. Explore financial KPIs on the Dashboard.
4. View detailed financial ratios in Financial Metrics.
5. Upload a PDF financial report.
6. Extract financial figures and view the report summary.
7. Generate an AI Financial Summary using Gemini.
8. Enter financial news to predict its sentiment.
9. Explore company stock trends in Stock Analysis.
10. Download financial analysis reports from the Reports section.

## Limitations

- PDF financial figure extraction uses keyword matching and regular expressions. Extracted figures should be verified against the original report.
- PDF table extraction may not accurately identify every financial figure or reporting period.
- Gemini AI summaries depend on the provided report text and API availability.
- Sentiment predictions depend on the training dataset and machine learning model performance.
- Financial risk assessments are indicative and should not be treated as investment advice.
- Large financial and stock datasets must be downloaded separately.

## Future Improvements

- Improve financial table extraction from PDFs.
- Add OCR support for scanned financial reports.
- Improve sentiment classification accuracy.
- Add PDF and Excel report generation.
- Deploy the application online.
- Expand automated financial forecasting and analysis.

## Dataset Attribution

### Financial PhraseBank

This project uses the Financial PhraseBank dataset for financial news sentiment analysis.

- Dataset: Financial PhraseBank v1.0
- File used: `Sentences_50Agree.txt`
- Format: Sentence and sentiment labels separated by `@`
- Sentiment classes: Positive, Negative, and Neutral
- License: Creative Commons Attribution-NonCommercial-ShareAlike 3.0 Unported (CC BY-NC-SA 3.0)

Original research publication:

Malo, P., Sinha, A., Korhonen, P., Wallenius, J., & Takala, P. (2014). *Good debt or bad debt: Detecting semantic orientations in economic texts.* Journal of the Association for Information Science and Technology, 65(4), 782–796.

Original dataset documentation and license are retained in `data/FinancialPhraseBank/`.

For commercial use, contact the dataset authors for appropriate permission.

## Author

Developed as an AI/ML internship project.

**Project:** AI Financial Report Analyzer & Insight Generator
