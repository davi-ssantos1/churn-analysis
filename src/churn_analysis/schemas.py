"""Pydantic schemas for the churn prediction API."""

from typing import Literal

from pydantic import BaseModel, Field


class ChurnAnalysisRequest(BaseModel):
    """Request schema containing customer features for churn prediction."""

    gender: Literal["Male", "Female"]
    senior_citizen: bool
    partner: bool
    dependents: bool
    tenure: float = Field(ge=0, le=100)
    phone_service: bool
    multiple_lines: Literal["No phone service", "No", "Yes"]
    internet_services: Literal["DSL", "Fiber optic", "No"]
    online_security: bool
    online_backup: bool
    device_protection: bool
    tech_support: bool
    streaming_tv: bool
    streaming_movies: bool
    contract: Literal["Month-to-month", "One year", "Two year"]
    paper_less_billing: bool
    payment_method: Literal[
        "Electronic check",
        "Mailed check",
        "Bank transfer (automatic)",
        "Credit card (automatic)",
    ]
    monthly_charges: float = Field(ge=0, le=200)
    total_charges: float = Field(ge=0, le=15000)


class ChurnAnalysisResponse(BaseModel):
    """Response schema containing the churn prediction results."""

    probability: float
    churn: int
