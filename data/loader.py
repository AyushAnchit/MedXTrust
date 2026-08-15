"""
Purpose: converts image source into a raw image

Responsibilities:read->locate->which decoder?->decode->raw image

Inputs:Image source

Outputs:Raw image

Failure Cases:
Unsupported extension
Missing file
corrupted file/image
"""

from __future__ import annotations

from pathlib import Path
from io import BytesIO
from PIL import Image, UnidentifiedImageError
from data.exceptions import LoadingError

class Loader:
    def load(self,image_path:str|Path)->Image.Image:
        path=self._locate(image_path)
        image_bytes=self._read(path)
        return self._decode(image_bytes)

    def _locate(self,image_path:str|Path)->Path:
        path=Path(image_path)
        if not path.exists():
            raise FileNotFoundError("Image not found:",path)
        if path.suffix.lower() not in {'.png', '.jpg', '.jpeg'}:
            raise ValueError("Only PNG ,JPG and JPEG are supported")
        return path
    
    def _read(self,path:Path)-> bytes:
        return path.read_bytes()

    def _decode(self,image_bytes:bytes)->Image.Image:
        try:
            with Image.open(BytesIO(image_bytes)) as image:
                return image.copy()
        except UnidentifiedImageError as e:
            raise LoadingError(f"Failed to decode image: {e}") from e
