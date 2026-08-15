import unittest
from PIL import Image
from data.validator import Validator
from contracts.image_record import ValidationReport, ValidationStatus

class TestValidator(unittest.TestCase):
    def setUp(self):
        self.validator = Validator(
            allowed_modes={"RGB", "L"},
            min_width=224,
            min_height=224,
            max_width=1024,
            max_height=1024
        )

    def test_validate_valid_image(self):
        # Create a valid 256x256 RGB image
        img = Image.new("RGB", (256, 256), color="red")
        report = self.validator.validate(img)
        self.assertEqual(report.status, ValidationStatus.PASS)
        self.assertEqual(len(report.errors), 0)

    def test_validate_invalid_mode(self):
        # Create a CMYK image (unsupported mode)
        img = Image.new("CMYK", (256, 256), color=(0, 0, 0, 0))
        report = self.validator.validate(img)
        self.assertEqual(report.status, ValidationStatus.FAIL)
        self.assertTrue(any("Invalid image mode" in err for err in report.errors))

    def test_validate_dimensions_too_small(self):
        # Create a small 100x100 RGB image
        img = Image.new("RGB", (100, 100), color="blue")
        report = self.validator.validate(img)
        self.assertEqual(report.status, ValidationStatus.FAIL)
        self.assertTrue(any("below the minimum" in err for err in report.errors))

    def test_validate_dimensions_too_large(self):
        # Create a large 2000x2000 RGB image
        img = Image.new("RGB", (2000, 2000), color="blue")
        report = self.validator.validate(img)
        self.assertEqual(report.status, ValidationStatus.FAIL)
        self.assertTrue(any("exceed the maximum" in err for err in report.errors))

    def test_validate_multiple_errors_collected(self):
        # An image that is CMYK (invalid mode) and 100x100 (too small)
        img = Image.new("CMYK", (100, 100), color=(0, 0, 0, 0))
        report = self.validator.validate(img)
        self.assertEqual(report.status, ValidationStatus.FAIL)
        self.assertEqual(len(report.errors), 2)
        self.assertTrue(any("mode" in err for err in report.errors))
        self.assertTrue(any("dimensions" in err for err in report.errors))

    def test_default_validator_allows_rgba_and_la(self):
        default_validator = Validator()
        img_rgba = Image.new("RGBA", (256, 256), color=(255, 0, 0, 255))
        img_la = Image.new("LA", (256, 256), color=(128, 255))
        
        report_rgba = default_validator.validate(img_rgba)
        report_la = default_validator.validate(img_la)
        
        self.assertEqual(report_rgba.status, ValidationStatus.PASS)
        self.assertEqual(report_la.status, ValidationStatus.PASS)

if __name__ == "__main__":
    unittest.main()
