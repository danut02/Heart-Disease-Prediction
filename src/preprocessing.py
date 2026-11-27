
import pandas as pd


DATASET_PATH = "dataset/heart.csv"


def load_data():

    # Load dataset
    df = pd.read_csv(DATASET_PATH)

    print("\n========== DATASET INFORMATION ==========")

    print("\nFirst 5 rows:")
    print(df.head())

    print("\nDataset shape:")
    print(df.shape)

    print("\nMissing values:")
    print(df.isnull().sum())

    print("\nColumn names:")
    print(df.columns.tolist())

    return df
