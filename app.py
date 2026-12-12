import streamlit as st
import io
import gdown
import zipfile
import torch
import cv2
import numpy as np
from pathlib import Path
from PIL import Image

from config import (
    DEVICE, MODEL_PATH, IMAGE_SIZE,
    IMAGENET_MEAN, IMAGENET_STD
)
from model import build_model


st.set_page_config(
    page_title="Polyp Detection System",
    page_icon="🔬",
    layout="wide"
)

def download_model():
    zip_path = MODEL_PATH.parent / "model.zip"
    file_id = "1ndhdIddF0YsSpfrz7X7EDfvV5iwLga16"

    if MODEL_PATH.exists():
        return

    with st.spinner("Downloading AI model..."):
        downloaded = gdown.download(
            id=file_id,
            output=str(zip_path),
            quiet=False
        )

        if not downloaded:
            raise RuntimeError("Model download failed.")

        with zipfile.ZipFile(zip_path, "r") as archive:
            model_file = next(
                (
                    name for name in archive.namelist()
                    if Path(name).name == MODEL_PATH.name
                ),
                None
            )
   
            if model_file is None:
                raise RuntimeError("Model file not found inside ZIP.")

            with archive.open(model_file) as source:
                with open(MODEL_PATH, "wb") as target:
                    target.write(source.read())

        zip_path.unlink()

@st.cache_resource
def load_model():
    download_model()

    checkpoint = torch.load(
        MODEL_PATH,
        map_location=DEVICE
    )

    model = build_model(pretrained=False).to(DEVICE)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    return model


def predict(image, threshold):
    resized = cv2.resize(
        image, (IMAGE_SIZE, IMAGE_SIZE)
    )

    x = resized.astype(np.float32) / 255.0
    x = (x - np.array(IMAGENET_MEAN)) / np.array(IMAGENET_STD)

    tensor = torch.from_numpy(
        x.transpose(2, 0, 1)
    ).float().unsqueeze(0).to(DEVICE)

    model = load_model()

    with torch.no_grad():
        probability = torch.sigmoid(model(tensor))[0, 0].cpu().numpy()

    mask = (probability >= threshold).astype(np.uint8)

    mask = cv2.resize(
        mask,
        (image.shape[1], image.shape[0]),
        interpolation=cv2.INTER_NEAREST
    )

    overlay = image.copy()
    red = np.zeros_like(image)
    red[:, :, 0] = 255

    overlay[mask == 1] = (
        0.5 * image[mask == 1] +
        0.5 * red[mask == 1]
    ).astype(np.uint8)

    return mask, overlay


st.markdown("""
<style>
/* Detection Threshold */
[data-testid="stSlider"] label,
[data-testid="stSlider"] label p,
[data-testid="stSlider"] [data-testid="stWidgetLabel"] {
    color: #FF1744 !important;
    opacity: 1 !important;
}

/* Upload section */
[data-testid="stFileUploader"] label,
[data-testid="stFileUploader"] label p,
[data-testid="stFileUploader"] section,
[data-testid="stFileUploader"] button {
    color: #FF1744 !important;
}

/* Upload border */
[data-testid="stFileUploader"] section {
    border-color: #FF1744 !important;
}

/* Upload button */
[data-testid="stFileUploader"] button {
    background-color: #FF1744 !important;
    border-color: #FF1744 !important;
    color: white !important;
}
/* Validation Results */
[data-testid="stMetricLabel"],
[data-testid="stMetricLabel"] p,
[data-testid="stMetricValue"],
[data-testid="stMetricValue"] div {
    color: #FF1744 !important;
}

/* Slider */
[data-testid="stSlider"] [role="slider"] {
    background-color: #FF1744 !important;
    border-color: #FF1744 !important;
}

/* Buttons */
.stButton > button {
    border-color: #FF1744 !important;
}
.stApp {
    background: linear-gradient(135deg, #101c2c, #172b3b);
    color: #f1f5f9;
}
h1, h2, h3 {
    color: #65d6c4 !important;
}
.stButton > button {
    background-color: #159e91;
    color: white;
    border-radius: 12px;
    border: none;
    padding: 10px 24px;
    font-weight: bold;
}
.stButton > button:hover {
    background-color: #117c73;
    color: white;
}
section[data-testid="stSidebar"] {
    background-color: #132536;
}
div[data-testid="stMetric"] {
    background-color: #1d3448;
    padding: 15px;
    border-radius: 12px;
}
</style>
""", unsafe_allow_html=True)
st.markdown("""
<div style="
    background: linear-gradient(120deg, #123b50, #176b70);
    padding: 28px;
    border-radius: 18px;
    margin-bottom: 25px;
    border-left: 5px solid #65d6c4;
">
    <h1 style="color: white; margin: 0;">
        🔬 POLYP DETECTION SYSTEM
    </h1>
    <p style="color: #c8eeee;">
        AI-Powered Colonoscopy Image Segmentation
    </p>
    <hr style="border-color: #65d6c4;">
    <p style="color: white;">
        <b>Developed by:</b> Shirin Aliakbari
    </p>
    <p style="color: white;">
        <b>Project Supervisor:</b> Dr. Sabzevari
    </p>
    <p style="color: #a9d8d8; font-size: 13px;">
        U-Net Architecture | ResNet18 Encoder
    </p>
</div>
""", unsafe_allow_html=True)
st.subheader("Colonoscopy Image Segmentation")
st.write(
    "AI-based detection of colorectal polyps "
    "using U-Net with ResNet18 encoder."
)

st.divider()

st.info("Upload a colonoscopy image to start the analysis.")

uploaded_file = st.file_uploader(
    "Choose a colonoscopy image",
    type=["jpg", "jpeg", "png"]
)

threshold = st.sidebar.slider(
    "Detection Threshold",
    min_value=0.1,
    max_value=0.9,
    value=0.5,
    step=0.05
)

if uploaded_file is not None:

    image = Image.open(uploaded_file).convert("RGB")
    original = np.array(image)

    st.subheader("Input Image")
    st.image(original, use_container_width=True)

    if st.button("Analyze Image", type="primary"):

        with st.spinner("Analyzing image..."):

            try:
                mask, overlay = predict(original, threshold)

                st.success("Analysis completed successfully!")

                col1, col2, col3 = st.columns(3)

                with col1:
                    st.image(
                        original,
                        caption="Original Image",
                        use_container_width=True
                    )

                with col2:
                    st.image(
                        mask * 255,
                        caption="Predicted Mask",
                        clamp=True,
                        use_container_width=True
                    )

                with col3:
                    st.image(
                        overlay,
                        caption="Detection Overlay",
                        use_container_width=True
                    )
           
                st.write("### Model Information")
                st.write("Architecture: U-Net + ResNet18")
                st.write(f"Device: {DEVICE}")
                st.write(f"Threshold: {threshold}")

            except Exception as e:
                st.error(f"Error during analysis: {e}")

st.divider()

st.write("### Validation Results")

c1, c2, c3 = st.columns(3)
c4, c5, c6 = st.columns(3)

c1.metric("Dice", "87.05%")
c2.metric("IoU", "77.07%")
c3.metric("Accuracy", "95.96%")
c4.metric("Precision", "89.85%")
c5.metric("Sensitivity", "84.42%")
c6.metric("Loss", "0.1066")

st.caption(
    "Metrics are from the validation split used during training, "
    "not an independent test set."
)
