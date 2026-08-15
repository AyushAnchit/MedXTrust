import unittest
import tempfile
from pathlib import Path
from PIL import Image
from data.loader import Loader
from data.exceptions import LoadingError

class TestLoader(unittest.TestCase):
    def setUp(self):
        self.loader = Loader()
        self.temp_dir = tempfile.TemporaryDirectory()
        self.temp_dir_path = Path(self.temp_dir.name)

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_load_valid_png(self):
        # Arrange
        png_path = self.temp_dir_path / "valid.png"
        img = Image.new("RGB", (10, 10), color="red")
        img.save(png_path, "PNG")

        # Act
        loaded_img = self.loader.load(png_path)

        # Assert
        self.assertIsInstance(loaded_img, Image.Image)
        self.assertEqual(loaded_img.size, (10, 10))
        self.assertEqual(loaded_img.mode, "RGB")

    def test_load_valid_jpg(self):
        # Arrange
        jpg_path = self.temp_dir_path / "valid.jpg"
        img = Image.new("RGB", (10, 10), color="blue")
        img.save(jpg_path, "JPEG")

        # Act
        loaded_img = self.loader.load(jpg_path)

        # Assert
        self.assertIsInstance(loaded_img, Image.Image)
        self.assertEqual(loaded_img.size, (10, 10))
        self.assertEqual(loaded_img.mode, "RGB")

    def test_load_missing_file(self):
        # Arrange
        missing_path = self.temp_dir_path / "missing.png"

        # Act & Assert
        with self.assertRaises(FileNotFoundError):
            self.loader.load(missing_path)

    def test_load_unsupported_extension(self):
        # Arrange
        unsupported_path = self.temp_dir_path / "test.gif"
        unsupported_path.write_text("dummy gif data")

        # Act & Assert
        with self.assertRaises(ValueError):
            self.loader.load(unsupported_path)

    def test_load_corrupted_image(self):
        # Arrange
        corrupt_path = self.temp_dir_path / "corrupt.jpg"
        corrupt_path.write_text("Hello World")

        # Act & Assert
        with self.assertRaises(LoadingError):
            self.loader.load(corrupt_path)

if __name__ == "__main__":
    unittest.main()