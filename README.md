
# AI Financial Report Analyzer & Insight Generator

## Project Overview
AI Financial Report Analyzer is a Python-based application that analyzes company financial data, examines stock market trends, extracts information from PDF financial reports, predicts financial news sentiment, and generates financial insights.

The application provides an interactive dashboard built using Streamlit.

## Features

- **Financial Dashboard:** Displays revenue, net income, profit margin and revenue growth.
- **Financial Metrics:** Analyzes profitability, return on equity, return on assets, current ratio and debt-to-equity ratio.
- **PDF Report Upload:** Uploads financial reports and extracts text using pdfplumber.
- **Financial Figure Extraction:** Searches PDF text for Revenue, Net Profit, Total Assets and Total Liabilities.
- **AI Financial Insights:** Generates executive summaries and financial observations using rule-based analysis.
- **Risk & Opportunities Analysis:** Evaluates profitability, liquidity, debt and revenue growth.
- **Financial News Sentiment Analysis:** Uses TF-IDF and Logistic Regression to classify financial news as Positive, Negative or Neutral.
- **Stock Market Analysis:** Displays stock prices, moving averages and volatility.
- **Reports:** Allows users to download financial data and insights.

## Technologies Used

- Python
- Pandas
- NumPy
- Streamlit
- Plotly
- Scikit-learn
- pdfplumber
- Matplotlib
- Git and GitHub

## Datasets

The project uses the following datasets:

1. Financial Indicators of US Stocks
2. Historical Stock Market Data
3. Financial PhraseBank – Financial News Sentiment Dataset

Financial data is stored in the `data` directory. Stock CSV files are stored in `data/stocks`, and sentiment data is stored in `data/FinancialPhraseBank`.

Please retain the original dataset licenses and follow their redistribution terms.

## Project Structure

```text
AI_Financial_Report_Analyzer/
│
├── app.py
├── requirements.txt
├── README.md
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
│   └── sentiment_analysis.py
│
└── reports/
```

## Installation and Setup

### 1. Clone the repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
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

### 6. Run the application

```bash
streamlit run app.py
```

The application will open in your browser.

## How to Use

1. Launch the Streamlit application.
2. Select a company from the sidebar.
3. View financial KPIs on the Dashboard.
4. Explore detailed financial ratios in Financial Metrics.
5. Upload a PDF financial report.
6. Extract financial figures and view the report summary in AI Insights.
7. Enter financial news to predict its sentiment.
8. Explore company stock trends in Stock Analysis.
9. Download financial reports from the Reports section.

## Limitations

- PDF figure extraction uses keyword matching and regular expressions. Extracted figures must be verified against the original report.
- The PDF summary uses keyword-based sentence extraction rather than a generative AI model.
- Sentiment predictions depend on the training dataset and model performance.
- Risk assessments are indicative and should not be treated as investment advice.

## Future Improvements

- Improve financial table extraction from PDFs.
- Add OCR support for scanned financial reports.
- Integrate an LLM for advanced financial summaries.
- Improve sentiment model accuracy.
- Add PDF and Excel report generation.
- Deploy the application online.

## Author

Developed as an AI/ML internship project.

**Project:** AI Financial Report Analyzer & Insight Generator


## Dataset Attribution

### Financial PhraseBank

This project uses the Financial PhraseBank dataset for financial news sentiment analysis.

- Dataset: Financial PhraseBank v1.0
- File used: Sentences_50Agree.txt
- Format: Sentence and sentiment labels separated by `@`.
- Sentiment classes: Positive, Negative and Neutral.
- License: Creative Commons Attribution-NonCommercial-ShareAlike 3.0 Unported (CC BY-NC-SA 3.0).

Original research publication:

Malo, P., Sinha, A., Korhonen, P., Wallenius, J., & Takala, P. (2014). *Good debt or bad debt: Detecting semantic orientations in economic texts.* Journal of the Association for Information Science and Technology, 65(4), 782–796.

Original dataset documentation and license are retained in `data/FinancialPhraseBank/`.

For commercial use, contact the dataset authors for appropriate permission.

