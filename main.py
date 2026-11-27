from src.model import build_model
from src.preprocessing import load_data
from src.data_cleaning import clean_data
from src.eda import analyze_data


def main():

    print("HEART DISEASE PREDICTION")

    # Load dataset
    df = load_data()

    # Clean dataset
    df = clean_data(df)

    # Exploratory Data Analysis
    analyze_data(df)


    model = build_model(input_dim=13)
    model.summary()


if __name__ == "__main__":
    main()
