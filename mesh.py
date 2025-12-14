import streamlit as st
import torch
import cv2
import numpy as np
from PIL import Image
import plotly.graph_objects as go
import tempfile
import os

st.set_page_config(page_title="EduVision", layout="wide")
st.title("EduVision — AI-based 2D to 3D Educational Image Converter")

# Load MiDaS model
@st.cache_resource
def load_midas():
    model_type = "MiDaS_small"  # MiDaS v3 - Hybrid model
    midas = torch.hub.load("intel-isl/MiDaS", model_type, trust_repo=True)
    transforms = torch.hub.load("intel-isl/MiDaS", "transforms", trust_repo=True)

    if model_type in ["DPT_Large", "DPT_Hybrid"]:
        transform = transforms.dpt_transform
    else:
        transform = transforms.small_transform

    return midas, transform

midas, transform = load_midas()

# Upload image
uploaded_file = st.file_uploader("Upload an image", type=["jpg", "png", "jpeg"])

if uploaded_file is not None:
    # Load image and ensure RGB
    img = Image.open(uploaded_file).convert("RGB")
    st.image(img, caption="Uploaded Image", use_column_width=False, width=400)

    # Apply MiDaS transform (expects PIL Image)
    img_np = np.array(img)  
    input_batch = transform(img_np)

    with torch.no_grad():
        prediction = midas(input_batch)

        depth = prediction.squeeze().cpu().numpy()

    # Normalize depth map safely
    depth = np.array(depth, dtype=np.float32)
    depth_min, depth_max = depth.min(), depth.max()
    depth_normalized = (depth - depth_min) / (depth_max - depth_min + 1e-8)


    # Create 3D surface (x, y, depth)
    h, w = depth_normalized.shape
    x = np.linspace(0, 1, w)
    y = np.linspace(0, 1, h)
    X, Y = np.meshgrid(x, y)

    Z = depth_normalized  # depth as height

    # Use original image as texture
    img_array = np.array(img.resize((w, h)))

    # Plot 3D with Plotly
    fig = go.Figure(data=[go.Surface(
        x=X, y=Y, z=Z,
        surfacecolor=cv2.cvtColor(img_array, cv2.COLOR_RGB2GRAY),  # grayscale as surface shading
        colorscale="Viridis",
        cmin=0, cmax=255
    )])

    fig.update_layout(
        title="3D Reconstruction",
        autosize=True,
        scene=dict(
            xaxis=dict(visible=False),
            yaxis=dict(visible=False),
            zaxis=dict(visible=False),
        )
    )

    st.plotly_chart(fig, use_container_width=True)


    # Save depth-based 3D mesh as OBJ
    tmp_dir = tempfile.mkdtemp()
    obj_path = os.path.join(tmp_dir, "eduvision_model.obj")

    # Save OBJ file manually
    with open(obj_path, "w") as f:
        for i in range(h):
            for j in range(w):
                f.write(f"v {X[i,j]} {Y[i,j]} {Z[i,j]}\n")

    st.download_button(
        "Download 3D Model (OBJ)",
        data=open(obj_path, "rb"),
        file_name="eduvision_model.obj",
        mime="model/obj"
    )

    st.success("3D model generated successfully!")
    