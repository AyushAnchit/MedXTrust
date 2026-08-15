"""
Purpose:
Preprocesses raw images into normalized tensors ready for model inference.

Responsibilities:
- Resize image to target dimensions (e.g., 224x224)
- Convert PIL Image to PyTorch Tensor
- Normalize tensor values based on selected mode (ImageNet or TorchXRayVision)

Inputs: Raw image (PIL.Image.Image)

Outputs: torch.Tensor
"""

from typing import Tuple, Union
import torch
from torchvision import transforms
from PIL import Image

# Standard ImageNet normalization stats
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

class Preprocessor:
    """
    Preprocessor class to transform PIL Images into normalized PyTorch Tensors.
    """
    def __init__(self, target_size: Union[int, Tuple[int, int]] = (224, 224), mode: str = "xrv"):
        if isinstance(target_size, int):
            self.target_size = (target_size, target_size)
        else:
            self.target_size = target_size
        
        self.mode = mode.lower()
        
        if self.mode == "xrv":
            # TorchXRayVision expects single-channel images scaled to [-1024, 1024]
            self.transform = transforms.Compose([
                transforms.Resize(self.target_size),
                transforms.ToTensor(),
                transforms.Lambda(lambda x: x * 2048 - 1024)
            ])
        elif self.mode == "imagenet":
            # Standard ImageNet models expect 3-channel RGB images
            self.transform = transforms.Compose([
                transforms.Resize(self.target_size),
                transforms.ToTensor(),
                transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)
            ])
        else:
            raise ValueError(f"Unsupported preprocessing mode: {mode}. Must be 'xrv' or 'imagenet'.")

    def preprocess(self, image: Image.Image) -> torch.Tensor:
        """
        Applies resize, tensor conversion, and normalization to the input image.
        """
        if self.mode == "xrv":
            # XRV models expect single-channel grayscale input
            if image.mode != "L":
                image = image.convert("L")
        else:
            # ImageNet models expect 3-channel RGB input
            if image.mode != "RGB":
                image = image.convert("RGB")
                
        return self.transform(image)
