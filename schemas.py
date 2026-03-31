"""Response models."""

from pydantic import BaseModel, Field
from typing import Any, Dict, List, Optional


class FieldConfidence(BaseModel):
    field: str = Field(..., description="Name of the extracted field")
    value: Any = Field(None, description="Extracted value")
    confidence: float = Field(..., ge=0.0, le=1.0, description="Confidence score 0.0 to 1.0")
    reasoning: Optional[str] = Field(None, description="Why this confidence was assigned")


class ExtractResponse(BaseModel):
    status: str
    message: Optional[str] = None
    extracted_data: Optional[Any] = None
    field_confidence: Optional[List[FieldConfidence]] = Field(
        None,
        description="Per-field confidence scores for each extracted entity",
    )
    overall_confidence: Optional[float] = Field(
        None, ge=0.0, le=1.0,
        description="Overall extraction confidence (average of field scores)",
    )
    llm_raw_response: Optional[str] = None
    provider_used: Optional[str] = None
    model_used: Optional[str] = None
