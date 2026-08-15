import unittest
import torch
from PIL import Image
import torchxrayvision as xrv
from explainability.gradcam import GradCAMService

class TestGradCAMService(unittest.TestCase):
    def setUp(self):
        # Load a model for testing
        self.model = xrv.models.DenseNet(weights="densenet121-res224-all")
        self.service = GradCAMService(self.model)

    def test_generate_success(self):
        # Create a dummy preprocessed X-ray image tensor of shape [1, 224, 224]
        dummy_tensor = torch.zeros(1, 224, 224)
        original_img = Image.new("RGB", (300, 400), color="gray")
        
        # Generate Grad-CAM for Atelectasis
        cam_img = self.service.generate(
            image_tensor=dummy_tensor,
            target_pathology="Atelectasis",
            original_image=original_img
        )
        
        # Verify output is a PIL Image
        self.assertIsInstance(cam_img, Image.Image)
        # Verify dimensions match the target tensor dimensions (224x224)
        self.assertEqual(cam_img.size, (224, 224))
        # Verify output is RGB
        self.assertEqual(cam_img.mode, "RGB")

    def test_invalid_pathology_raises_error(self):
        dummy_tensor = torch.zeros(1, 224, 224)
        original_img = Image.new("RGB", (300, 400), color="gray")
        
        with self.assertRaises(ValueError):
            self.service.generate(
                image_tensor=dummy_tensor,
                target_pathology="NonExistentDisease",
                original_image=original_img
            )

if __name__ == "__main__":
    unittest.main()
