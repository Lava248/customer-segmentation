
from pydantic import BaseModel, Field


class CustomerInput(BaseModel):
    annual_income: float = Field(ge=15, le=100)
    spending_score: float = Field(ge=1, le=100)
