"""
Purpose:
Wraps the pre-trained DenseNet121 model to run inference on preprocessed X-ray images.

Responsibilities:
- Load the pre-trained DenseNet121 model weights
- Execute forward pass on input tensors
- Map raw outputs to pathology probabilities

Inputs: preprocessed torch.Tensor

Outputs: PredictionResult
"""

from dataclasses import dataclass
from typing import Dict
import torch
import torchxrayvision as xrv

@dataclass
class PredictionResult:
    """
    Contract representing the results of model inference.
    """
    probabilities: Dict[str, float]

    def __repr__(self) -> str:
        # Format probabilities for cleaner printing
        probs_str = ", ".join([f"{k}: {v:.4f}" for k, v in self.probabilities.items()])
        return f"PredictionResult(probabilities={{{probs_str}}})"


class PredictionService:
    """
    Service to run image predictions using a pre-trained DenseNet121 model.
    """
    def __init__(self, weights: str = "densenet121-res224-all"):
        self.weights = weights
        self.model = None

    def _load_model(self) -> None:
        """
        Loads the pre-trained model and sets it to evaluation mode.
        """
        if self.model is None:
            self.model = xrv.models.DenseNet(weights=self.weights)
            self.model.eval()

    def predict(self, tensor: torch.Tensor) -> PredictionResult:
        """
        Runs model inference on the input tensor and returns the probabilities.
        """
        self._load_model()
        
        # Ensure we have a batch dimension [1, C, H, W]
        if len(tensor.shape) == 3:
            tensor = tensor.unsqueeze(0)
            
        with torch.no_grad():
            outputs = self.model(tensor)
            
        # outputs shape is [1, num_pathologies]
        probabilities = self._postprocess(outputs[0])
        return PredictionResult(probabilities)

    def _postprocess(self, raw_outputs: torch.Tensor) -> Dict[str, float]:
        """
        Maps raw output logits to pathology names with probability scores.
        """
        # Apply sigmoid to logits to get probabilities
        probabilities = torch.sigmoid(raw_outputs)
        
        probs_dict = {}
        for name, value in zip(self.model.pathologies, probabilities.tolist()):
            probs_dict[name] = float(value)
        return probs_dict
