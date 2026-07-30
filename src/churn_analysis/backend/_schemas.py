"""Pydantic schemas for the churn prediction API."""

from pydantic import BaseModel


class ChurnAnalysisRequest(BaseModel):
    """Request schema containing customer features for churn prediction."""

    gender: str
    senior_citizen: bool
    partner: bool
    dependents: bool
    tenure: float
    phone_service: bool
    multiple_lines: str
    internet_services: str
    online_security: bool
    online_backup: bool
    device_protection: bool
    tech_support: bool
    streaming_tv: bool
    streaming_movies: bool
    contract: str
    paper_less_billing: bool
    payment_method: str
    monthly_charges: float
    total_charges: float | None


class ChurnAnalysisResponse(BaseModel):
    """Response schema containing the churn prediction results."""

    probability: float
    churn: int
