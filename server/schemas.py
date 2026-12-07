import re
from typing import Literal

from pydantic import BaseModel, Field, field_validator


class ModerationRequest(BaseModel):
    text: str = Field(
        ...,
        min_length=2,
        max_length=500,
        description="Content to moderate.",
    )

    @field_validator("text", mode="before")
    @classmethod
    def strip_whitespace(cls, value: str) -> str:
        if isinstance(value, str):
            return value.strip()
        return value

    @field_validator("text", mode="after")
    @classmethod
    def reject_blank_or_spam_links(cls, value: str) -> str:
        if not value:
            raise ValueError("Text cannot be empty or whitespace only.")
        if re.search(r"https?://\S+", value):
            raise ValueError("URLs are not permitted in moderated content.")
        if len(set(value.lower())) <= 1 and len(value) > 5:
            raise ValueError("Text appears to be repetitive spam.")
        return value


class ModerationResponse(BaseModel):
    user_id: int
    sentiment: Literal["POSITIVE", "NEGATIVE"]
    confidence: float = Field(..., ge=0.0, le=1.0)
    decision: Literal["approved", "flagged"]


class UsageResponse(BaseModel):
    user_id: int
    total_requests: int


class HealthResponse(BaseModel):
    status: Literal["healthy", "degraded"]
    model_loaded: bool
