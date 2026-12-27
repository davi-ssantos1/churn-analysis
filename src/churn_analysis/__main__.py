"""Command-line interface for orchestrating the Churn Analysis pipeline."""

import argparse
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path

import uvicorn

from churn_analysis.config import DB_PATH, DB_TABLE_NAME, RAW_DATA_PATH
from churn_analysis.etl import extract_transform_load
from churn_analysis.feature_eng import get_train_test_split
from churn_analysis.models import ModelsPipeline


def main(argv: Sequence[str] | None = None) -> int:
    """Command-line interface for orchestrating Churn Analysis pipeline.

    Args:
        argv: Optional list of command-line arguments (used for testing). Defaults to None.

    Returns:
        0 in case of successful execution.
    """
    parser = argparse.ArgumentParser(
        prog="Churn Analysis Pipeline", description="Churn Analysis CLI."
    )
    parser.add_argument(
        "--pipeline",
        type=str,
        required=True,
        choices=["etl", "models", "backend", "frontend"],
        help="Select the pipeline to be executed.",
    )

    args = parser.parse_args(args=argv)

    match args.pipeline:
        case "etl":
            extract_transform_load(
                db_path=DB_PATH,
                db_table_name=DB_TABLE_NAME,
                raw_data_path=RAW_DATA_PATH,
            )
            print("ETL phase was executed successfully.")
        case "models":
            x_train, x_test, y_train, y_test = get_train_test_split()
            models_pipeline = ModelsPipeline(
                x_train=x_train, x_test=x_test, y_train=y_train, y_test=y_test
            )
            best_model_name, flatted_metrics = models_pipeline.run()
            print(
                f"Winner Model: {best_model_name}\nFlatted Metrics: {flatted_metrics}"
            )
        case "backend":
            uvicorn.run("churn_analysis.backend.main:app", host="localhost", port=8000)
        case "frontend":
            app_path = Path(__file__).resolve().parent / "frontend" / "app.py"
            subprocess.run(
                [sys.executable, "-m", "streamlit", "run", str(app_path)],
                check=True,
            )
    return 0


if __name__ == "__main__":
    SystemExit(main())
