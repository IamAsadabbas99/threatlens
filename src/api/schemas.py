"""Pydantic request schemas for model inference."""

from __future__ import annotations

from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, FiniteFloat, field_validator

FeatureMap = Annotated[dict[str, FiniteFloat], Field(min_length=1, max_length=200)]


class PredictionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    features: FeatureMap

    @field_validator("features")
    @classmethod
    def reject_blank_feature_names(cls, value: dict[str, float]) -> dict[str, float]:
        if any(not name.strip() for name in value):
            raise ValueError("feature names cannot be blank")
        return value
