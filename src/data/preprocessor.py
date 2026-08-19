import os
from pathlib import Path
from typing import Tuple, Optional
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer

from src.config import (
    RAW_DATA_PATH,
    PROCESSED_TRAIN_PATH,
    PROCESSED_TEST_PATH,
    PREPROCESSOR_PATH,
    FEATURE_NAMES_PATH,
    NUMERICAL_FEATURES,
    CATEGORICAL_FEATURES,
    TARGET_COLUMN,
    TEST_SIZE,
    RANDOM_STATE,
)


class PlacementDataPreprocessor:
    """
    Handles data ingestion, cleaning, transformation, and train-test splitting
    for the XAI Placement Prediction System.
    """

    def __init__(self):
        self.numerical_features = NUMERICAL_FEATURES
        self.categorical_features = CATEGORICAL_FEATURES
        self.target_column = TARGET_COLUMN
        self.preprocessor_pipeline: Optional[ColumnTransformer] = None
        self.transformed_feature_names: list[str] = []

    def _generate_synthetic_data(self, n_samples: int = 1500) -> pd.DataFrame:
        """
        Fallback synthetic dataset generator matching the XAI placement feature schema.
        """
        np.random.seed(RANDOM_STATE)
        streams = ["CSE", "IT", "ECE", "EE", "Mechanical", "Civil"]

        cgpa = np.clip(np.random.normal(7.5, 1.1, n_samples), 5.0, 10.0)
        internships = np.random.poisson(1.2, n_samples).clip(0, 5)
        projects = np.random.poisson(2.5, n_samples).clip(0, 8)
        workshops = np.random.poisson(1.8, n_samples).clip(0, 6)
        aptitude = np.clip(np.random.normal(70, 15, n_samples), 30, 100)
        soft_skills = np.clip(np.random.normal(3.5, 0.8, n_samples), 1.0, 5.0)
        hackathons = np.random.poisson(1.0, n_samples).clip(0, 6)
        coding_score = np.clip(np.random.normal(65, 18, n_samples), 20, 100)
        primary_stream = np.random.choice(
            streams, n_samples, p=[0.35, 0.25, 0.15, 0.1, 0.1, 0.05]
        )

        # Placement Probability Logic (Log-Odds)
        z = (
            0.65 * (cgpa - 7.0)
            + 0.55 * internships
            + 0.40 * projects
            + 0.25 * workshops
            + 0.04 * (aptitude - 60)
            + 0.45 * (soft_skills - 3.0)
            + 0.35 * hackathons
            + 0.05 * (coding_score - 50)
            - 1.2
        )
        prob = 1 / (1 + np.exp(-z))
        placed = (np.random.rand(n_samples) < prob).astype(int)

        df = pd.DataFrame({
            "cgpa": np.round(cgpa, 2),
            "internships": internships,
            "projects": projects,
            "workshops_certifications": workshops,
            "aptitude_test_score": np.round(aptitude, 1),
            "soft_skills_rating": np.round(soft_skills, 1),
            "hackathons_participated": hackathons,
            "coding_test_score": np.round(coding_score, 1),
            "primary_stream": primary_stream,
            "placed": placed,
        })
        return df

    def load_data(self, file_path: Optional[str] = None) -> pd.DataFrame:
        """
        Loads raw dataset from disk or falls back to synthetic dataset.
        """
        path = Path(file_path) if file_path else RAW_DATA_PATH
        if path.exists():
            print(f"[INFO] Loading dataset from: {path}")
            df = pd.read_csv(path)
            # Normalize column names
            df.columns = [col.strip().lower().replace(" ", "_") for col in df.columns]
        else:
            print(f"[WARN] Raw file not found at {path}. Generating synthetic dataset...")
            df = self._generate_synthetic_data()
            RAW_DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
            df.to_csv(RAW_DATA_PATH, index=False)
            print(f"[INFO] Synthetic raw data saved to: {RAW_DATA_PATH}")

        return df

    def build_transformer(self) -> ColumnTransformer:
        """
        Constructs the transformation pipeline for numeric and categorical features.
        """
        numeric_pipeline = Pipeline(steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ])

        categorical_pipeline = Pipeline(steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ])

        self.preprocessor_pipeline = ColumnTransformer(
            transformers=[
                ("num", numeric_pipeline, self.numerical_features),
                ("cat", categorical_pipeline, self.categorical_features),
            ],
            remainder="drop",
        )
        return self.preprocessor_pipeline

    def fit_transform_and_split(
        self, df: pd.DataFrame
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Fits transformer on training data, transforms test data, and saves artifacts.
        """
        X = df[self.numerical_features + self.categorical_features]
        y = df[self.target_column].values

        X_train_raw, X_test_raw, y_train, y_test = train_test_split(
            X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
        )

        self.build_transformer()
        X_train_transformed = self.preprocessor_pipeline.fit_transform(X_train_raw)
        X_test_transformed = self.preprocessor_pipeline.transform(X_test_raw)

        # Extract transformed column names
        cat_encoder = self.preprocessor_pipeline.named_transformers_["cat"].named_steps["encoder"]
        encoded_cat_cols = list(cat_encoder.get_feature_names_out(self.categorical_features))
        self.transformed_feature_names = self.numerical_features + encoded_cat_cols

        # Save processed splits and preprocessor objects
        self._save_artifacts(X_train_transformed, X_test_transformed, y_train, y_test)

        return X_train_transformed, X_test_transformed, y_train, y_test

    def transform_single_input(self, input_dict: dict) -> np.ndarray:
        """
        Transforms a single inference dictionary payload for web/API predictions.
        """
        if self.preprocessor_pipeline is None:
            if PREPROCESSOR_PATH.exists():
                self.preprocessor_pipeline = joblib.load(PREPROCESSOR_PATH)
            else:
                raise FileNotFoundError("Preprocessor artifact not found. Train the model first.")

        df_single = pd.DataFrame([input_dict])
        return self.preprocessor_pipeline.transform(df_single)

    def _save_artifacts(
        self,
        X_train: np.ndarray,
        X_test: np.ndarray,
        y_train: np.ndarray,
        y_test: np.ndarray,
    ) -> None:
        """
        Saves transformed data and preprocessor artifacts to disk.
        """
        # Save Preprocessor Pipeline and Feature Names
        joblib.dump(self.preprocessor_pipeline, PREPROCESSOR_PATH)
        joblib.dump(self.transformed_feature_names, FEATURE_NAMES_PATH)

        # Save Processed CSVs
        train_df = pd.DataFrame(X_train, columns=self.transformed_feature_names)
        train_df[self.target_column] = y_train
        train_df.to_csv(PROCESSED_TRAIN_PATH, index=False)

        test_df = pd.DataFrame(X_test, columns=self.transformed_feature_names)
        test_df[self.target_column] = y_test
        test_df.to_csv(PROCESSED_TEST_PATH, index=False)

        print(f"[INFO] Preprocessing complete. Pipeline saved to: {PREPROCESSOR_PATH}")
        print(f"[INFO] Transformed features: {self.transformed_feature_names}")


if __name__ == "__main__":
    preprocessor = PlacementDataPreprocessor()
    raw_df = preprocessor.load_data()
    X_train, X_test, y_train, y_test = preprocessor.fit_transform_and_split(raw_df)
    print(f"[SUCCESS] Train shape: {X_train.shape}, Test shape: {X_test.shape}")