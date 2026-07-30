"""FastAPI application entry point and lifespan manager."""

import gc
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager

from fastapi import FastAPI
from mlflow.pyfunc import PyFuncModel

from churn_analysis.backend._routes import router
from churn_analysis.models import load_model


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[dict[str, PyFuncModel], None]:
    """Manage application startup and shutdown events.

    Args:
        app: The FastAPI application instance.

    Raises:
        RuntimeError: If the model cannot be loaded into memory.

    Returns:
        None

    Yields:
        Application state dictionary containing the loaded model.
    """
    print("Booting up: Loading Machine Learning model into the memory...")
    try:
        model: PyFuncModel = load_model()
        print("The model was loaded successfully.")
    except Exception as e:
        raise RuntimeError(f"Could not load the model. Details: {e}") from e
    yield {"churn_model": model}

    del model
    gc.collect()
    print("The prediction model was removed from memory...")


app = FastAPI(title="Customer Churn Prediction API", lifespan=lifespan)
app.include_router(router=router)
