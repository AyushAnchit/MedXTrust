"""
Purpose:
Generates Grad-CAM visual explanations (heatmaps) highlighting where the DenseNet121 model focuses.

Responsibilities:
- Map a pathology name to its classification target index
- Generate a grayscale activation map (CAM)
- Overlay the activation heatmap onto the original input image

Inputs:
- image_tensor: torch.Tensor of shape [1, 1, 224, 224]
- target_pathology: str (name of the disease to explain, e.g., "Pneumonia")
- original_image: PIL.Image.Image (the original raw/loaded image to overlay onto)

Outputs:
- PIL.Image.Image (RGB image with heatmap overlay)
"""

import numpy as np
import torch
from PIL import Image
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
from pytorch_grad_cam.utils.image import show_cam_on_image

class GradCAMService:
    """
    Service to generate and overlay Grad-CAM heatmaps for DenseNet model decisions.
    """
    def __init__(self, model):
        self.model = model
        # Target the last feature layer (BatchNorm2d/norm5 in DenseNet121)
        self.target_layers = [self.model.features[-1]]
        self.cam = GradCAM(model=self.model, target_layers=self.target_layers)

    def generate(self, image_tensor: torch.Tensor, target_pathology: str, original_image: Image.Image) -> Image.Image:
        """
        Generates a Grad-CAM heatmap for the specified target pathology and overlays it on the original image.
        """
        # Ensure we have a batch dimension [1, C, H, W]
        if len(image_tensor.shape) == 3:
            image_tensor = image_tensor.unsqueeze(0)

        # Get index of the target pathology class
        if target_pathology not in self.model.pathologies:
            raise ValueError(f"Pathology '{target_pathology}' not supported by the model.")
        class_index = self.model.pathologies.index(target_pathology)

        # Generate grayscale CAM mask
        targets = [ClassifierOutputTarget(class_index)]
        grayscale_cam = self.cam(input_tensor=image_tensor, targets=targets)
        # grayscale_cam is shape [1, H, W], squeeze to [H, W]
        grayscale_cam = grayscale_cam[0, :]

        # Prepare original image for overlay: resize to match tensor size and convert to RGB float [0, 1]
        target_h, target_w = image_tensor.shape[2], image_tensor.shape[3]
        resized_original = original_image.resize((target_w, target_h)).convert("RGB")
        img_np = np.array(resized_original, dtype=np.float32) / 255.0

        # Overlay heatmap on the original image
        cam_image = show_cam_on_image(img_np, grayscale_cam, use_rgb=True)
        
        # Convert back to PIL Image
        return Image.fromarray(cam_image)
