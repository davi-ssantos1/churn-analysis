"""Load stored model pipeline."""

import mlflow
from mlflow.pyfunc import PyFuncModel

from churn_analysis.config import MODEL_NAME_TO_SAVE


def load_model() -> PyFuncModel:
    """Load a model pipeline stored in MLflow database.

    Raises:
        RuntimeError: If the model couldn't be located in MLflow database.

    Returns:
        The PyFuncModel loaded from mlflow database.
    """
    model_uri = f"models:/{MODEL_NAME_TO_SAVE}/Production"

    try:
        model: PyFuncModel = mlflow.sklearn.load_model(model_uri=model_uri)
        return model
    except Exception as e:
        raise RuntimeError(
            f"Error: Could not load Production model. Details {e}."
        ) from e
