
from src.model import build_model
from src.cross_validation import run_cross_validation
from src.preprocessing import load_data
from src.data_cleaning import clean_data
from src.eda import analyze_data
from src.evaluation import evaluate_model
from src.onnx_export import export_model


def main():

    print("HEART DISEASE PREDICTION")

    # Load dataset
    df = load_data()

    # Clean dataset
    df = clean_data(df)

    # Exploratory Data Analysis
    analyze_data(df)

    # Separate features and target
    X = df.drop(columns=["target"])
    y = df["target"]

    print("\nDataset information:")
    print(f"Features shape: {X.shape}")
    print(f"Target shape: {y.shape}")

    # Cross Validation
    results = run_cross_validation(
        X,
        y,
        n_splits=5,
        epochs=50,
        batch_size=16
    )

    # Model Evaluation
    metrics = evaluate_model(results)

    # Final model training and ONNX export
    export_results = export_model(
        X,
        y,
        epochs=50,
        batch_size=16
    )


if __name__ == "__main__":
    main()
