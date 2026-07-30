"""Customer churn prediction router module."""

from typing import Any

import pandas as pd
from fastapi import APIRouter, Request

from churn_analysis.backend._schemas import ChurnAnalysisRequest, ChurnAnalysisResponse
from churn_analysis.models._predict import predict

router = APIRouter(prefix="/v1/customers")


@router.post(
    path="/predict_churn",
    tags=["Machine Learning"],
    response_model=ChurnAnalysisResponse,
)
async def execute_model_prediction(
    payload: ChurnAnalysisRequest,
    request: Request,
) -> dict[str, Any]:
    """Predict customer churn based on the provided request data.

    Args:
        payload: Validated customer data required for the prediction model.
        request: The FastAPI HTTP request object. It's used to access application-level state (Churn Prediction Model).

    Returns:
        A dictionary containing the calculated churn probability and class prediction (0 or 1).
    """
    model = request.state.churn_model
    dataframe = pd.DataFrame(data=[payload.model_dump()])
    churn_pred, churn_prob = predict(model_pipeline=model, X=dataframe)
    response = {
        "probability": churn_prob.flatten()[0],
        "churn": churn_pred.flatten()[0],
    }
    return response
