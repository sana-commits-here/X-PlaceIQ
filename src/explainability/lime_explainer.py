import joblib
import numpy as np
import pandas as pd
from typing import Dict, Any, List
from lime.lime_tabular import LimeTabularExplainer

from src.config import (
    BEST_MODEL_PATH,
    FEATURE_NAMES_PATH,
    PROCESSED_TRAIN_PATH,
    TARGET_COLUMN
)


class PlacementLIMEExplainer:
    """
    Handles local surrogate interpretability via LIME for individual student predictions.
    """

    def __init__(self):
        self.model = joblib.load(BEST_MODEL_PATH)
        self.feature_names: List[str] = joblib.load(FEATURE_NAMES_PATH)
        
        train_df = pd.read_csv(PROCESSED_TRAIN_PATH)
        self.X_train = train_df[self.feature_names].values
        self.y_train = train_df[TARGET_COLUMN].values

        self.explainer = LimeTabularExplainer(
            training_data=self.X_train,
            feature_names=self.feature_names,
            class_names=["Not Placed", "Placed"],
            mode="classification",
            random_state=42
        )

    def explain_instance(self, single_transformed_sample: np.ndarray, num_features: int = 6) -> Dict[str, Any]:
        """
        Explains single inference using a sparse local linear surrogate.
        """
        sample_1d = single_transformed_sample.flatten()

        exp = self.explainer.explain_instance(
            data_row=sample_1d,
            predict_fn=self.model.predict_proba,
            num_features=num_features
        )

        exp_list = exp.as_list()
        explanations = []
        for rule, weight in exp_list:
            explanations.append({
                "rule": rule,
                "weight": float(weight),
                "direction": "supports_placement" if weight > 0 else "inhibits_placement"
            })

        prediction_probs = self.model.predict_proba(sample_1d.reshape(1, -1))[0]

        return {
            "placement_probability": float(prediction_probs[1]),
            "lime_rules": explanations
        }


if __name__ == "__main__":
    lime_exp = PlacementLIMEExplainer()
    sample = lime_exp.X_train[0]
    out = lime_exp.explain_instance(sample)
    print("\n[SUCCESS] LIME Local Explanation:")
    for rule in out["lime_rules"]:
        print(f" - {rule['rule']}: {rule['weight']:.4f} ({rule['direction']})")