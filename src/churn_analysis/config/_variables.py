"""Configuration constants for data paths, schemas, and model selection."""

from collections.abc import Hashable, Mapping
from pathlib import Path
from types import MappingProxyType
from typing import Literal

# Path files to be used
ROOT_PATH = Path(__file__).resolve().parent.parent.parent.parent
RAW_DATA_PATH = ROOT_PATH / "data" / "raw_data" / r"Telco-Customer-Churn.csv"
DB_PATH = ROOT_PATH / "data" / "processed_data" / "churn_warehouse.db"
DB_TABLE_NAME = "customer_churn_records"
TARGET_COLUMN_NAME = "churn"
SCHEMA_MAP: Mapping[Hashable, str] = MappingProxyType(
    {
        "customer_id": "string",
        "gender": "string",
        "senior_citizen": "boolean",
        "partner": "boolean",
        "dependents": "boolean",
        "tenure": "Float64",
        "phone_service": "boolean",
        "multiple_lines": "string",
        "internet_services": "string",
        "online_security": "boolean",
        "online_backup": "boolean",
        "device_protection": "boolean",
        "tech_support": "boolean",
        "streaming_tv": "boolean",
        "streaming_movies": "boolean",
        "contract": "string",
        "paper_less_billing": "boolean",
        "payment_method": "string",
        "monthly_charges": "Float64",
        "total_charges": "Float64",
        "churn": "boolean",
    }
)
ESTIMATOR_MODELS: dict[Literal["Tree_models", "Linear_distance_models"], list[str]] = {
    "Tree_models": ["xgboost", "random_forest"],
    "Linear_distance_models": ["logistic_regression", "k_neighbors"],
}
MODEL_NAME_TO_SAVE = "churn_prediction_model"
RANDOM_STATE = 123
