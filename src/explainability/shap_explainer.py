import joblib
import shap
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from typing import Dict, Any, List

from src.config import (
    BEST_MODEL_PATH,
    FEATURE_NAMES_PATH,
    PROCESSED_TRAIN_PATH,
    PLOTS_DIR
)


class PlacementSHAPExplainer:
    """
    Handles global and local SHAP explanations using TreeExplainer or KernelExplainer.
    """

    def __init__(self):
        self.model = joblib.load(BEST_MODEL_PATH)
        self.feature_names: List[str] = joblib.load(FEATURE_NAMES_PATH)
        
        train_df = pd.read_csv(PROCESSED_TRAIN_PATH)
        self.X_train = train_df[self.feature_names].values
        
        # Use kmeans summary for high performance with KernelExplainer
        self.background_data = shap.kmeans(self.X_train, 25)

        # Initialize appropriate explainer based on model family
        if hasattr(self.model, "estimators_") or "XGB" in type(self.model).__name__:
            self.explainer = shap.TreeExplainer(self.model)
        else:
            self.explainer = shap.KernelExplainer(
                self.model.predict_proba,
                self.background_data
            )

    def generate_global_summary_plot(self, X_sample: np.ndarray = None) -> str:
        """
        Generates and saves the Global SHAP Summary Bar and Beeswarm Plots.
        """
        # Explain a representative sample of 50 records for speed and clarity
        if X_sample is None:
            np.random.seed(42)
            idx = np.random.choice(self.X_train.shape[0], min(50, self.X_train.shape[0]), replace=False)
            data_to_explain = self.X_train[idx]
        else:
            data_to_explain = X_sample

        raw_shap = self.explainer.shap_values(data_to_explain)

        # Standardize shap values to 2D matrix for Class 1 (Placed)
        if isinstance(raw_shap, list):
            vals = raw_shap[1]
        elif isinstance(raw_shap, np.ndarray) and raw_shap.ndim == 3:
            vals = raw_shap[:, :, 1]
        else:
            vals = raw_shap

        # Summary Bar Plot
        plt.figure(figsize=(10, 6))
        shap.summary_plot(
            vals,
            features=data_to_explain,
            feature_names=self.feature_names,
            plot_type="bar",
            show=False
        )
        plt.title("Global Feature Importance (SHAP)")
        plt.tight_layout()
        bar_path = PLOTS_DIR / "shap_global_bar.png"
        plt.savefig(bar_path, dpi=300)
        plt.close()

        # Summary Beeswarm Plot
        plt.figure(figsize=(10, 6))
        shap.summary_plot(
            vals,
            features=data_to_explain,
            feature_names=self.feature_names,
            show=False
        )
        plt.title("Global Feature Impact (SHAP Beeswarm)")
        plt.tight_layout()
        beeswarm_path = PLOTS_DIR / "shap_global_beeswarm.png"
        plt.savefig(beeswarm_path, dpi=300)
        plt.close()

        print(f"[INFO] Global SHAP plots saved to: {PLOTS_DIR}")
        return str(bar_path)

    def explain_instance(self, single_transformed_sample: np.ndarray) -> Dict[str, Any]:
        """
        Produces local SHAP attribution values for a single student instance.
        """
        sample_2d = single_transformed_sample.reshape(1, -1)
        raw_shap = self.explainer.shap_values(sample_2d)

        # Extract Class 1 (Placed) 1D feature attribution array
        if isinstance(raw_shap, list):
            instance_shap = np.array(raw_shap[1]).flatten()
        elif isinstance(raw_shap, np.ndarray) and raw_shap.ndim == 3:
            instance_shap = raw_shap[0, :, 1].flatten()
        elif isinstance(raw_shap, np.ndarray) and raw_shap.ndim == 2:
            instance_shap = raw_shap[0].flatten()
        else:
            instance_shap = np.array(raw_shap).flatten()

        # Extract scalar base expected value
        expected_val = self.explainer.expected_value
        if isinstance(expected_val, (list, np.ndarray)):
            base_val = float(expected_val[1] if len(expected_val) > 1 else expected_val[0])
        else:
            base_val = float(expected_val)

        feature_contributions = []
        for name, val, s_val in zip(self.feature_names, sample_2d[0], instance_shap):
            val_scalar = float(np.ravel(s_val)[0])
            feature_contributions.append({
                "feature": name,
                "value": float(val),
                "shap_value": val_scalar,
                "impact": "positive" if val_scalar > 0 else "negative"
            })

        # Sort features by absolute attribution impact
        feature_contributions = sorted(
            feature_contributions,
            key=lambda x: abs(x["shap_value"]),
            reverse=True
        )

        # Generate and save clean local contribution bar chart
        plt.figure(figsize=(9, 5))
        top_features = feature_contributions[:8]
        feat_labels = [f["feature"] for f in reversed(top_features)]
        s_vals = [f["shap_value"] for f in reversed(top_features)]
        colors = ["#2ecc71" if v > 0 else "#e74c3c" for v in s_vals]

        plt.barh(feat_labels, s_vals, color=colors)
        plt.axvline(0, color="black", linestyle="--", alpha=0.7)
        plt.title("Student Feature Attribution (SHAP)")
        plt.xlabel("Impact on Placement Likelihood (SHAP Value)")
        plt.tight_layout()
        local_plot_path = PLOTS_DIR / "shap_single_student.png"
        plt.savefig(local_plot_path, dpi=300)
        plt.close()

        return {
            "base_value": base_val,
            "contributions": feature_contributions,
            "plot_path": str(local_plot_path)
        }


if __name__ == "__main__":
    explainer = PlacementSHAPExplainer()
    explainer.generate_global_summary_plot()
    sample = explainer.X_train[0]
    out = explainer.explain_instance(sample)
    print(f"[SUCCESS] Instance explanation generated successfully. Base value: {out['base_value']:.4f}")