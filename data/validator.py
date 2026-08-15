"""
Purpose: checks requirements in the raw image: image mode, size, and other checks.
"""
from __future__ import annotations
from PIL import Image
from contracts.image_record import ValidationReport, ValidationStatus

class Validator:
    def __init__(
        self,
        allowed_modes: set[str] | None = None,
        min_width: int = 224,
        min_height: int = 224,
        max_width: int = 1024,
        max_height: int = 1024,
    ):
        self.allowed_modes = allowed_modes if allowed_modes is not None else {"RGB", "RGBA", "L", "LA"}
        self.min_width = min_width
        self.min_height = min_height
        self.max_width = max_width
        self.max_height = max_height

    def validate(self, image: Image.Image) -> ValidationReport:
        errors = []
        self._check_mode(image, errors)
        self._check_dims(image, errors)
        return self._update_report(errors)

    def _check_mode(self, image: Image.Image, errors: list[str]) -> None:
        if image.mode not in self.allowed_modes:
            errors.append(f"Invalid image mode: {image.mode}. Allowed: {self.allowed_modes}")

    def _check_dims(self, image: Image.Image, errors: list[str]) -> None:
        width, height = image.size
        if width < self.min_width or height < self.min_height:
            errors.append(
                f"Image dimensions ({width}x{height}) are below the minimum threshold ({self.min_width}x{self.min_height})"
            )
        if width > self.max_width or height > self.max_height:
            errors.append(
                f"Image dimensions ({width}x{height}) exceed the maximum threshold ({self.max_width}x{self.max_height})"
            )

    def _update_report(self, errors: list[str]) -> ValidationReport:
        status = ValidationStatus.FAIL if errors else ValidationStatus.PASS
        return ValidationReport(status=status, errors=errors)