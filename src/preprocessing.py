import pandas as pd
import numpy as np


def clean_financial_data(df):
    """
    Clean financial data while preserving categorical columns.
    """

    df = df.copy()

    # Replace infinite values with NaN
    df.replace([np.inf, -np.inf], np.nan, inplace=True)

    # Handle missing values in numeric columns only
    numeric_columns = df.select_dtypes(include=np.number).columns

    for column in numeric_columns:
        median_value = df[column].median()

        if pd.notna(median_value):
            df[column] = df[column].fillna(median_value)

    # Remove duplicate rows
    df = df.drop_duplicates()

    return df


def load_and_clean_financial_data(file_path):
    """
    Load financial data from CSV and clean it.
    """

    df = pd.read_csv(file_path)

    cleaned_df = clean_financial_data(df)

    return cleaned_df


if __name__ == "__main__":

    file_path = "data/2018_Financial_Data.csv"

    df = load_and_clean_financial_data(file_path)

    print("Financial data cleaning completed.")
    print("Dataset shape:", df.shape)
    print("Remaining missing values:", df.isnull().sum().sum())
    print("Company symbols preserved:", df["Unnamed: 0"].notna().sum())