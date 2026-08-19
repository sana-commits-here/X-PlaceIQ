import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, Any
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report
)
from src.config import PLOTS_DIR


class ModelEvaluator:
    """
    Computes classification performance metrics and saves diagnostic plots.
    """

    @staticmethod
    def evaluate_model(
        model_name: str,
        model: Any,
        X_test: np.ndarray,
        y_test: np.ndarray
    ) -> Dict[str, float]:
        """
        Calculates accuracy, precision, recall, f1, and ROC-AUC for a given model.
        """
        y_pred = model.predict(X_test)
        
        # Predict probability for ROC-AUC
        if hasattr(model, "predict_proba"):
            y_prob = model.predict_proba(X_test)[:, 1]
        elif hasattr(model, "decision_function"):
            y_prob = model.decision_function(X_test)
        else:
            y_prob = y_pred

        metrics = {
            "accuracy": float(accuracy_score(y_test, y_pred)),
            "precision": float(precision_score(y_test, y_pred, zero_division=0)),
            "recall": float(recall_score(y_test, y_pred, zero_division=0)),
            "f1_score": float(f1_score(y_test, y_pred, zero_division=0)),
            "roc_auc": float(roc_auc_score(y_test, y_prob))
        }

        print(f"\n{'='*20} {model_name} Performance {'='*20}")
        for k, v in metrics.items():
            print(f"{k.replace('_', ' ').capitalize():<15}: {v:.4f}")
        print("\nClassification Report:\n", classification_report(y_test, y_pred, digits=4))

        # Generate & save confusion matrix
        ModelEvaluator.plot_confusion_matrix(y_test, y_pred, model_name)

        return metrics

    @staticmethod
    def plot_confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, model_name: str) -> None:
        """
        Renders and saves a clean confusion matrix plot.
        """
        cm = confusion_matrix(y_true, y_pred)
        plt.figure(figsize=(5, 4))
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            xticklabels=["Not Placed (0)", "Placed (1)"],
            yticklabels=["Not Placed (0)", "Placed (1)"]
        )
        plt.title(f"Confusion Matrix: {model_name}")
        plt.ylabel("Actual Label")
        plt.xlabel("Predicted Label")
        plt.tight_layout()
        
        plot_path = PLOTS_DIR / f"confusion_matrix_{model_name.lower().replace(' ', '_')}.png"
        plt.savefig(plot_path, dpi=300)
        plt.close()