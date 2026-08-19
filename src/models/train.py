import joblib
import pandas as pd
from typing import Dict, Any
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from xgboost import XGBClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score

from src.config import (
    PROCESSED_TRAIN_PATH,
    PROCESSED_TEST_PATH,
    BEST_MODEL_PATH,
    TARGET_COLUMN,
    RANDOM_STATE,
    CV_FOLDS
)
from src.models.evaluate import ModelEvaluator


class PlacementModelTrainer:
    """
    Trains, cross-validates, and evaluates standard classifiers for placement prediction.
    """

    def __init__(self):
        self.models: Dict[str, Any] = {
            "Logistic Regression": LogisticRegression(
                max_iter=1000,
                random_state=RANDOM_STATE
            ),
            "Random Forest": RandomForestClassifier(
                n_estimators=150,
                max_depth=8,
                min_samples_split=4,
                random_state=RANDOM_STATE
            ),
            "XGBoost": XGBClassifier(
                n_estimators=150,
                max_depth=5,
                learning_rate=0.05,
                eval_metric="logloss",
                random_state=RANDOM_STATE
            ),
            "Support Vector Machine": SVC(
                kernel="rbf",
                probability=True,
                C=1.0,
                random_state=RANDOM_STATE
            )
        }
        self.results: Dict[str, Dict[str, float]] = {}
        self.best_model_name: str = ""
        self.best_model: Any = None

    def load_processed_data(self):
        """
        Loads preprocessed training and testing datasets.
        """
        train_df = pd.read_csv(PROCESSED_TRAIN_PATH)
        test_df = pd.read_csv(PROCESSED_TEST_PATH)

        X_train = train_df.drop(columns=[TARGET_COLUMN]).values
        y_train = train_df[TARGET_COLUMN].values

        X_test = test_df.drop(columns=[TARGET_COLUMN]).values
        y_test = test_df[TARGET_COLUMN].values

        return X_train, X_test, y_train, y_test

    def train_and_benchmark(self) -> None:
        """
        Runs stratified 5-fold CV, fits models, evaluates on test set, and saves the top performer.
        """
        X_train, X_test, y_train, y_test = self.load_processed_data()
        cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)

        best_f1 = -1.0

        for name, model in self.models.items():
            print(f"\n[INFO] Training {name} with {CV_FOLDS}-Fold Cross Validation...")
            
            # Cross validation on train split
            cv_scores = cross_val_score(model, X_train, y_train, cv=cv, scoring="f1")
            print(f"[CV] {name} Mean F1: {cv_scores.mean():.4f} (+/- {cv_scores.std():.4f})")

            # Fit on full training set
            model.fit(X_train, y_train)

            # Evaluate on unseen test set
            metrics = ModelEvaluator.evaluate_model(name, model, X_test, y_test)
            metrics["cv_f1_mean"] = float(cv_scores.mean())
            self.results[name] = metrics

            # Check if this model outperforms previous models
            if metrics["f1_score"] > best_f1:
                best_f1 = metrics["f1_score"]
                self.best_model_name = name
                self.best_model = model

        print(f"\n{'*'*60}")
        print(f"[BEST MODEL SELECTED]: {self.best_model_name} (Test F1 Score: {best_f1:.4f})")
        print(f"{'*'*60}")

        # Save Best Model to artifacts
        joblib.dump(self.best_model, BEST_MODEL_PATH)
        print(f"[INFO] Serialized best model saved to: {BEST_MODEL_PATH}")

        # Save summary benchmark comparison
        summary_df = pd.DataFrame(self.results).T
        print("\nModel Comparison Table:")
        print(summary_df)


if __name__ == "__main__":
    trainer = PlacementModelTrainer()
    trainer.train_and_benchmark()