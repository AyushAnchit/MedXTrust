import unittest
import torch
from models.predictor import PredictionService, PredictionResult

class TestPredictionService(unittest.TestCase):
    def setUp(self):
        self.service = PredictionService(weights="densenet121-res224-all")

    def test_load_model_private(self):
        self.service._load_model()
        self.assertIsNotNone(self.service.model)
        self.assertTrue(hasattr(self.service.model, "pathologies"))
        self.assertGreater(len(self.service.model.pathologies), 0)

    def test_predict_success(self):
        # Create a dummy preprocessed X-ray image tensor of shape [1, 224, 224] (like XRV expects)
        dummy_tensor = torch.zeros(1, 224, 224)
        
        result = self.service.predict(dummy_tensor)
        self.assertIsInstance(result, PredictionResult)
        
        # Verify pathologies are in the output dictionary
        self.assertIn("Atelectasis", result.probabilities)
        self.assertIn("Cardiomegaly", result.probabilities)
        
        # Verify probability bounds [0.0, 1.0]
        for prob in result.probabilities.values():
            self.assertGreaterEqual(prob, 0.0)
            self.assertLessEqual(prob, 1.0)

if __name__ == "__main__":
    unittest.main()
