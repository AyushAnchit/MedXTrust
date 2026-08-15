"""
Pipeline integration script for end-to-end ML inference with Grad-CAM explainability.
Loads, validates, preprocesses, predicts pathologies, and generates Grad-CAM visualizations.
"""

import os
import urllib.request
from PIL import Image

from data.loader import Loader
from data.validator import Validator
from data.preprocessor import Preprocessor
from models.predictor import PredictionService
from explainability.gradcam import GradCAMService
from contracts.image_record import ValidationStatus

SAMPLE_IMAGE_URL = "https://raw.githubusercontent.com/ieee8023/covid-chestxray-dataset/master/images/000001-1.jpg"
SAMPLE_IMAGE_PATH = "sample_xray.jpg"

def download_sample_image(url: str, dest_path: str):
    """
    Downloads a real chest X-ray image for testing.
    """
    print(f"Downloading real sample X-ray image from {url}...")
    headers = {"User-Agent": "Mozilla/5.0"}
    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req) as response, open(dest_path, "wb") as out_file:
        out_file.write(response.read())
    print(f"Saved real X-ray to: {dest_path}")

def main():
    if not os.path.exists(SAMPLE_IMAGE_PATH):
        download_sample_image(SAMPLE_IMAGE_URL, SAMPLE_IMAGE_PATH)
        
    print("\n--- Starting Medical AI Inference Pipeline ---")
    
    # 1. Loader
    print("[1/5] Loading real chest X-ray image...")
    loader = Loader()
    image = loader.load(SAMPLE_IMAGE_PATH)
    
    # 2. Validator
    print("[2/5] Validating image...")
    validator = Validator()
    report = validator.validate(image)
    print(f"      Validation Status: {report.status}")
    if report.status == ValidationStatus.FAIL:
        print(f"      Validation Failed! Errors: {report.errors}")
        return
        
    # 3. Preprocessor
    print("[3/5] Preprocessing image for DenseNet...")
    preprocessor = Preprocessor(target_size=(224, 224), mode="xrv")
    tensor = preprocessor.preprocess(image)
    print(f"      Tensor shape: {tensor.shape}")
    
    # 4. Predictor
    print("[4/5] Running DenseNet121 Inference...")
    predictor = PredictionService()
    result = predictor.predict(tensor)
    
    # Process predictions: Sort descending and display Top 5 Findings
    sorted_probs = sorted(result.probabilities.items(), key=lambda item: item[1], reverse=True)
    top_5 = sorted_probs[:5]
    
    print("\n--- Top 5 Findings ---")
    for pathology, probability in top_5:
        print(f"      {pathology:<30} {probability * 100:.2f}%")
            
    # 5. Grad-CAM Explainability
    # We will generate a heatmap for the highest probability prediction
    top_pathology, top_prob = sorted_probs[0]
    print(f"\n[5/5] Generating Grad-CAM explanation for top prediction: '{top_pathology}' ({top_prob * 100:.2f}%)...")
    
    # Share the preloaded model from the predictor to avoid loading it twice
    gradcam = GradCAMService(model=predictor.model)
    heatmap_img = gradcam.generate(
        image_tensor=tensor,
        target_pathology=top_pathology,
        original_image=image
    )
    
    output_path = "gradcam_heatmap.png"
    heatmap_img.save(output_path)
    print(f"      Grad-CAM heatmap overlay saved successfully to: {output_path}")

    # Display Trust Indicators Card
    print("\n" + "=" * 41)
    print("             TRUST INDICATORS")
    print("=" * 41)
    print(f"  Validation check        : {report.status.value}")
    print(f"  Model execution         : PASS")
    print(f"  Grad-CAM explanation   : PASS")
    print(f"  Prediction confidence   : {top_prob * 100:.2f}%")
    print("=" * 41 + "\n")

if __name__ == "__main__":
    main()