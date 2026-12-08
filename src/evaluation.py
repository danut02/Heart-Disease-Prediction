
import numpy as np
import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report,
    ConfusionMatrixDisplay,
    RocCurveDisplay
)


def evaluate_model(results, save_plots=True):

    y_true = np.asarray(results["y_true"])
    y_pred = np.asarray(results["y_pred"])
    y_prob = np.asarray(results["y_prob"])

    # Calculate evaluation metrics
    metrics = {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(
            y_true, y_pred, zero_division=0
        ),
        "recall": recall_score(
            y_true, y_pred, zero_division=0
        ),
        "f1_score": f1_score(
            y_true, y_pred, zero_division=0
        ),
        "roc_auc": roc_auc_score(y_true, y_prob)
    }

    print("\n========== MODEL EVALUATION ==========")

    for name, value in metrics.items():
        print(f"{name.replace('_', ' ').title()}: {value:.4f}")

    # Classification report
    print("\n========== CLASSIFICATION REPORT ==========")

    print(
        classification_report(
            y_true,
            y_pred,
            zero_division=0
        )
    )

    # Confusion matrix
    cm = confusion_matrix(y_true, y_pred)

    print("\n========== CONFUSION MATRIX ==========")
    print(cm)

    if save_plots:

        # Confusion matrix visualization
        ConfusionMatrixDisplay(
            confusion_matrix=cm,
            display_labels=["No Disease", "Disease"]
        ).plot(cmap="Blues")

        plt.title("Confusion Matrix")
        plt.tight_layout()
        plt.savefig("confusion_matrix.png")
        plt.close()

        # ROC curve
        RocCurveDisplay.from_predictions(
            y_true,
            y_prob
        )

        plt.title("ROC Curve")
        plt.tight_layout()
        plt.savefig("roc_curve.png")
        plt.close()

    return metrics
