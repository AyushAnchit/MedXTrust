# src/contracts/image_record.py

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class ValidationStatus(str, Enum):
    PASS = "PASS"
    WARNING = "WARNING"
    FAIL = "FAIL"


@dataclass
class Metadata:
    """
    Context describing an image across both training and inference.

    Medical fields are optional because inference uploads usually do not
    include a confirmed diagnosis or ground-truth label.
    """

    # Identity
    image_id: str
    filename: str

    # Source
    source: str

    # Technical
    file_format: str
    width: int
    height: int

    # Medical / dataset context (optional)
    patient_id: str | None = None
    study_id: str | None = None
    pair_id: str | None = None
    split: str | None = None
    labels: list[str] | None = None


@dataclass
class ValidationReport:
    """
    Result returned by the Validator.

    This is deliberately separate from ImageRecord: validation is a
    Validator responsibility, not an image-data responsibility.
    """

    status: ValidationStatus
    warnings: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)

     # Observability fields: optional for now
    execution_time_ms: float | None = None
    validator_version: str | None = None


@dataclass
class ImageRecord:
    """
    The image data contract passed between pipeline modules.
    """

    original_image: Any
    processed_image: Any | None
    metadata: Metadata