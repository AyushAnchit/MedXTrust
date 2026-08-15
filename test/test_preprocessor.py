import unittest
import torch
from PIL import Image
from data.preprocessor import Preprocessor

class TestPreprocessor(unittest.TestCase):
    def test_preprocess_xrv_mode(self):
        # Default mode should be xrv
        preprocessor = Preprocessor(target_size=(224, 224), mode="xrv")
        img = Image.new("RGB", (300, 400), color="red")
        tensor = preprocessor.preprocess(img)
        
        # Verify shape is [1, 224, 224] for single-channel grayscale input
        self.assertEqual(tensor.shape, (1, 224, 224))
        self.assertEqual(tensor.dtype, torch.float32)
        
        # Verify scaling range (flat color red transforms to a specific value in [-1024, 1024])
        self.assertTrue(torch.all(tensor >= -1024.0))
        self.assertTrue(torch.all(tensor <= 1024.0))

    def test_preprocess_imagenet_mode(self):
        preprocessor = Preprocessor(target_size=(224, 224), mode="imagenet")
        img = Image.new("L", (256, 256), color=128)
        tensor = preprocessor.preprocess(img)
        
        # ImageNet models expect 3 channels
        self.assertEqual(tensor.shape, (3, 224, 224))
        self.assertEqual(tensor.dtype, torch.float32)

    def test_preprocess_int_target_size(self):
        preprocessor = Preprocessor(target_size=256, mode="xrv")
        img = Image.new("RGB", (300, 400), color="blue")
        tensor = preprocessor.preprocess(img)
        self.assertEqual(tensor.shape, (1, 256, 256))

    def test_unsupported_mode(self):
        with self.assertRaises(ValueError):
            Preprocessor(mode="invalid_mode")

if __name__ == "__main__":
    unittest.main()
