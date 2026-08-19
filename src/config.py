import os
import sys
from pathlib import Path

# Base Paths and Environment Setup
BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

# Data Directories and File Paths
DATA_DIR = BASE_DIR / "data"
RAW_DATA_PATH = DATA_DIR / "raw" / "placement_data.csv"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
PROCESSED_TRAIN_PATH = PROCESSED_DATA_DIR / "train.csv"
PROCESSED_TEST_PATH = PROCESSED_DATA_DIR / "test.csv"

# Artifacts Directories (Models, Scalers, Visualizations)
ARTIFACTS_DIR = BASE_DIR / "artifacts"
MODELS_DIR = ARTIFACTS_DIR / "models"
SCALERS_DIR = ARTIFACTS_DIR / "scalers"
PLOTS_DIR = ARTIFACTS_DIR / "plots"

# Ensure all runtime artifact directories exist
for folder in [PROCESSED_DATA_DIR, MODELS_DIR, SCALERS_DIR, PLOTS_DIR]:
    folder.mkdir(parents=True, exist_ok=True)

# Feature Schema Definitions
NUMERICAL_FEATURES = [
    "cgpa",
    "internships",
    "projects",
    "workshops_certifications",
    "aptitude_test_score",
    "soft_skills_rating",
    "hackathons_participated",
    "coding_test_score"
]

CATEGORICAL_FEATURES = [
    "primary_stream"  # e.g., CSE, IT, ECE, EE, Mechanical, Civil
]

TARGET_COLUMN = "placed"  # Binary: 1 = Placed, 0 = Not Placed

# Model Training & Evaluation Configuration
RANDOM_STATE = 42
TEST_SIZE = 0.20
CV_FOLDS = 5

# Serialized Artifact Paths
BEST_MODEL_PATH = MODELS_DIR / "best_model.joblib"
PREPROCESSOR_PATH = SCALERS_DIR / "preprocessor.joblib"
FEATURE_NAMES_PATH = SCALERS_DIR / "feature_names.joblib"