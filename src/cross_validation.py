
import numpy as np
import tensorflow as tf

from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

from src.model import build_model


def run_cross_validation(
    X,
    y,
    n_splits=5,
    epochs=50,
    batch_size=16,
    random_state=42
):

    X = np.asarray(X, dtype=np.float32)
    y = np.asarray(y).reshape(-1)

    skf = StratifiedKFold(
        n_splits=n_splits,
        shuffle=True,
        random_state=random_state
    )

    histories = []
    fold_accuracies = []

    oof_predictions = np.zeros(len(y))
    oof_probabilities = np.zeros(len(y))

    print("\nStarting Stratified K-Fold Cross Validation...\n")

    for fold, (train_idx, val_idx) in enumerate(
        skf.split(X, y), start=1
    ):

        print(f"\n========== FOLD {fold}/{n_splits} ==========")

        # Split dataset
        X_train, X_val = X[train_idx], X[val_idx]
        y_train, y_val = y[train_idx], y[val_idx]

        # Standardization
        scaler = StandardScaler()

        X_train = scaler.fit_transform(X_train)
        X_val = scaler.transform(X_val)

        # Build a new model for every fold
        tf.keras.backend.clear_session()

        model = build_model(
            input_dim=X_train.shape[1]
        )

        # Training
        history = model.fit(
            X_train,
            y_train,
            epochs=epochs,
            batch_size=batch_size,
            verbose=0
        )

        # Predictions
        probabilities = model.predict(
            X_val,
            verbose=0
        ).flatten()

        predictions = (probabilities >= 0.5).astype(int)

        # Store predictions
        oof_predictions[val_idx] = predictions
        oof_probabilities[val_idx] = probabilities

        # Fold accuracy
        accuracy = np.mean(predictions == y_val)

        fold_accuracies.append(accuracy)
        histories.append(history.history)

        print(f"Fold Accuracy: {accuracy:.4f}")

    # Final cross-validation results
    mean_accuracy = np.mean(fold_accuracies)
    std_accuracy = np.std(fold_accuracies)

    print("\n========== CROSS VALIDATION RESULTS ==========")

    for i, accuracy in enumerate(fold_accuracies, start=1):
        print(f"Fold {i}: {accuracy:.4f}")

    print(f"\nMean Accuracy: {mean_accuracy:.4f}")
    print(f"Standard Deviation: {std_accuracy:.4f}")

    return {
        "histories": histories,
        "fold_accuracies": fold_accuracies,
        "mean_accuracy": mean_accuracy,
        "std_accuracy": std_accuracy,
        "y_true": y,
        "y_pred": oof_predictions,
        "y_prob": oof_probabilities
    }
