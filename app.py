"""
Streamlit Web Application for CheXTrust MVP.
Provides an interactive GUI to load chest X-ray images, validate them,
predict findings with DenseNet121, view model trust indicators, and explain model decisions using Grad-CAM.
"""

import os
import tempfile
import streamlit as st
from PIL import Image
import numpy as np

from data.loader import Loader
from data.validator import Validator
from data.preprocessor import Preprocessor
from models.predictor import PredictionService
from explainability.gradcam import GradCAMService
from contracts.image_record import ValidationStatus

# Set page config
st.set_page_config(
    page_title="CheXTrust MVP - Trustworthy X-Ray Diagnostics",
    page_icon="🧬",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for premium dark UI styling
st.markdown("""
<style>
    /* Import modern typography */
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;600;700;800&display=swap');
    
    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }
    
    /* Sleek gradient background for title */
    .title-text {
        font-weight: 800;
        font-size: 2.8rem !important;
        background: linear-gradient(90deg, #3b82f6, #8b5cf6, #ec4899);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.2rem;
    }
    .subtitle-text {
        color: #9ca3af;
        font-size: 1.1rem;
        margin-bottom: 1.8rem;
    }
    
    /* Premium glassmorphic metric card */
    .metric-card {
        background: rgba(31, 41, 55, 0.4);
        padding: 1.2rem;
        border-radius: 12px;
        border: 1px solid rgba(75, 85, 99, 0.3);
        box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.1), 0 2px 4px -1px rgba(0, 0, 0, 0.06);
        margin-bottom: 0.8rem;
    }
    .metric-title {
        color: #9ca3af;
        font-size: 0.8rem;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        font-weight: 700;
    }
    .metric-value {
        font-size: 1.35rem;
        font-weight: 700;
        color: #f3f4f6;
        margin-top: 0.2rem;
    }
    .check-pass {
        color: #10b981;
    }
    .check-fail {
        color: #ef4444;
    }
    .footer-text {
        color: #6b7280;
        font-size: 0.85rem;
        text-align: center;
        margin-top: 3rem;
        padding-top: 1rem;
        border-top: 1px solid rgba(75, 85, 99, 0.2);
    }
    
    /* Styled action button container */
    .stButton>button {
        background: linear-gradient(90deg, #3b82f6, #8b5cf6);
        color: white;
        border: none;
        padding: 0.6rem 2rem;
        font-weight: bold;
        border-radius: 8px;
        box-shadow: 0 4px 12px rgba(59, 130, 246, 0.3);
        transition: transform 0.2s ease;
    }
    .stButton>button:hover {
        transform: translateY(-2px);
        box-shadow: 0 6px 16px rgba(59, 130, 246, 0.4);
    }
</style>
""", unsafe_allow_html=True)

# Sidebar About Section
with st.sidebar:
    st.markdown("### About CheXTrust MVP")
    st.markdown("""
    This prototype implements a trust-enhanced pipeline for chest X-ray diagnostics:
    - **Architecture**: DenseNet-121 model wrapper.
    - **Weights**: Pre-trained on X-ray datasets via `TorchXRayVision`.
    - **Explainability**: Heatmap localization using `Grad-CAM`.
    - **Interface**: Custom `Streamlit` dashboard.
    """)
    st.markdown("---")
    st.markdown("**Version**: 1.0.0 (Research MVP)")

# Main Title Header
st.markdown("<div class='title-text'>CheXTrust MVP</div>", unsafe_allow_html=True)
st.markdown("<div class='subtitle-text'>Trustworthy Chest X-Ray Diagnostics with Deep Learning and Grad-CAM Explanations</div>", unsafe_allow_html=True)

# File uploader
uploaded_file = st.file_uploader("Upload a Chest X-ray Image (PNG, JPG, JPEG)", type=["png", "jpg", "jpeg"])

# Session State for interactive presentation flow
if "analyzed" not in st.session_state:
    st.session_state.analyzed = False
if "last_uploaded" not in st.session_state:
    st.session_state.last_uploaded = None

if uploaded_file is not None:
    # Reset analyzed flag if a new file is uploaded
    if st.session_state.last_uploaded != uploaded_file.name:
        st.session_state.analyzed = False
        st.session_state.last_uploaded = uploaded_file.name

    # Save uploaded file using a safe temporary file wrapper
    with tempfile.NamedTemporaryFile(delete=False, suffix=".jpg") as temp_file:
        temp_file.write(uploaded_file.getbuffer())
        temp_path = temp_file.name

    try:
        # Load image into memory
        loader = Loader()
        image = loader.load(temp_path)
    except Exception as e:
        st.error(f"Failed to load image: {e}")
        st.stop()
    finally:
        # Clean up temporary file immediately
        if os.path.exists(temp_path):
            os.remove(temp_path)

    # Layout Columns
    col_left, col_right = st.columns([1, 1], gap="large")

    with col_left:
        st.subheader("Uploaded Chest X-ray")
        st.image(image, use_container_width=True)

    with col_right:
        st.write("### Diagnostics & Pipeline Execution")
        st.write("Press the button below to initiate the validation and diagnostic pipeline.")
        
        # Action button to trigger pipeline run manually
        if st.button("Analyze Image"):
            st.session_state.analyzed = True

    # If analyzed, run validation and prediction steps
    if st.session_state.analyzed:
        # Run Validator
        validator = Validator()
        report = validator.validate(image)

        if report.status == ValidationStatus.FAIL:
            with col_right:
                st.error("Validation Failed!")
                st.write("The uploaded image does not meet the diagnostic requirements:")
                for err in report.errors:
                    st.markdown(f"- **Error**: {err}")
        else:
            with st.spinner("Running AI diagnostic pipeline..."):
                # Preprocess tensor
                preprocessor = Preprocessor(target_size=(224, 224), mode="xrv")
                tensor = preprocessor.preprocess(image)

                # Load model & Predict using cached resource
                @st.cache_resource
                def get_predictor():
                    return PredictionService()

                predictor = get_predictor()
                result = predictor.predict(tensor)

                # Sort findings descending
                sorted_probs = sorted(result.probabilities.items(), key=lambda item: item[1], reverse=True)
                top_5 = sorted_probs[:5]
                top_pathology, top_prob = sorted_probs[0]

            with col_right:
                st.subheader("Top Predicted Findings")
                for pathology, prob in top_5:
                    col_name, col_bar = st.columns([2, 3])
                    with col_name:
                        st.write(f"**{pathology}**")
                    with col_bar:
                        st.progress(float(prob))
                        st.caption(f"Prediction Score: {prob * 100:.1f}%")

                st.markdown("---")

                # Trust Indicators Grid
                st.subheader("Trust Indicators")
                
                col_t1, col_t2 = st.columns(2)
                with col_t1:
                    st.markdown(
                        f"<div class='metric-card'>"
                        f"<div class='metric-title'>Validation</div>"
                        f"<div class='metric-value check-pass'>✅ Passed</div>"
                        f"</div>",
                        unsafe_allow_html=True
                    )
                    st.markdown(
                        f"<div class='metric-card'>"
                        f"<div class='metric-title'>Model</div>"
                        f"<div class='metric-value check-pass'>✅ Executed</div>"
                        f"</div>",
                        unsafe_allow_html=True
                    )
                with col_t2:
                    st.markdown(
                        f"<div class='metric-card'>"
                        f"<div class='metric-title'>Explainability</div>"
                        f"<div class='metric-value check-pass'>✅ Available</div>"
                        f"</div>",
                        unsafe_allow_html=True
                    )
                    st.markdown(
                        f"<div class='metric-card'>"
                        f"<div class='metric-title'>Top Score</div>"
                        f"<div class='metric-value'>🎯 {top_prob * 100:.1f}%</div>"
                        f"</div>",
                        unsafe_allow_html=True
                    )

            # Grad-CAM Explainability Section
            st.markdown("---")
            st.subheader("Grad-CAM Explainability Heatmap")
            
            # Interactive selector for choosing which pathology explanation to display
            explain_pathology = st.selectbox(
                "Select pathology to explain with Grad-CAM:",
                options=[path for path, _ in top_5],
                index=0
            )

            # Load and cache the Grad-CAM explainer mapping class
            @st.cache_resource
            def get_gradcam(_model):
                return GradCAMService(_model)

            gradcam = get_gradcam(predictor.model)
            heatmap_img = gradcam.generate(
                image_tensor=tensor,
                target_pathology=explain_pathology,
                original_image=image
            )

            # Compare side-by-side
            col_c1, col_c2 = st.columns(2, gap="medium")
            with col_c1:
                st.markdown(f"**Original Chest X-ray**")
                st.image(image, use_container_width=True)
            with col_c2:
                st.markdown(f"**Grad-CAM Heatmap overlay for '{explain_pathology}'**")
                st.image(heatmap_img, use_container_width=True)
                st.info(
                    f"The highlighted regions indicate the areas of the chest X-ray "
                    f"that contributed most heavily to predicting the presence of **{explain_pathology}**."
                )
else:
    # Welcome/Instructions state
    st.info("Please upload a chest X-ray image (PNG, JPG, or JPEG) to begin the diagnostic pipeline.")
    
    # Show a premium card design for features
    st.markdown("""
    <div style='display: flex; gap: 1rem; margin-top: 1rem;'>
        <div class='metric-card' style='flex: 1;'>
            <div class='metric-title'>1. Automated Validation</div>
            <div style='color: #d1d5db; font-size: 0.9rem; margin-top: 0.5rem;'>
                Validates image format, channels, and dimensions to ensure diagnostic viability.
            </div>
        </div>
        <div class='metric-card' style='flex: 1;'>
            <div class='metric-title'>2. DenseNet-121 Inference</div>
            <div style='color: #d1d5db; font-size: 0.9rem; margin-top: 0.5rem;'>
                Runs an AI model pre-trained on over 100,000 chest X-ray scans to output pathology prediction scores.
            </div>
        </div>
        <div class='metric-card' style='flex: 1;'>
            <div class='metric-title'>3. Grad-CAM Explanations</div>
            <div style='color: #d1d5db; font-size: 0.9rem; margin-top: 0.5rem;'>
                Generates a visual heatmap highlighting the key anatomical areas influencing the classification.
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)

# Footer/Disclaimer
st.markdown(
    "<div class='footer-text'>Research Prototype &bull; Not intended for clinical use &bull; Educational demonstration only</div>",
    unsafe_allow_html=True
)