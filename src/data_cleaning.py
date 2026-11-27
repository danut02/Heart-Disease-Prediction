
import pandas as pd


def clean_data(df):

    print("\n========== DATA CLEANING ==========")

    # Check duplicate rows
    duplicates = df.duplicated().sum()

    print(f"Duplicate rows: {duplicates}")

    if duplicates > 0:
        df = df.drop_duplicates()

    # Check missing values
    missing_values = df.isnull().sum().sum()

    print(f"Missing values: {missing_values}")

    print("\nDataset shape after cleaning:")
    print(df.shape)

    return df
