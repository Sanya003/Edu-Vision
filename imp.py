# eduvision_streamlit.py
import streamlit as st
import numpy as np
from PIL import Image
import io, os, tempfile
import torch
import trimesh
import plotly.graph_objects as go

st.set_page_config(page_title="EduVision - 2D→3D (Textured + Closed)", layout="wide")
st.title("EduVision — 2D → 3D (textured & closed)")

# -------------------------
# Helpers
# -------------------------
@st.cache_resource
def load_midas_model():
    """Load MiDaS small model + transform (use trust_repo=True for hub)."""
    model_type = "MiDaS_small"
    midas = torch.hub.load("intel-isl/MiDaS", model_type, trust_repo=True)
    midas.eval()
    transforms = torch.hub.load("intel-isl/MiDaS", "transforms", trust_repo=True)
    transform = transforms.small_transform
    return midas, transform

def compute_depth(midas, transform, pil_image):
    """Run MiDaS on a PIL image and return a normalized depth numpy array."""
    img_np = np.array(pil_image)  # transform expects numpy
    input_tensor = transform(img_np)  # already batched tensor [1,3,H,W]
    with torch.no_grad():
        prediction = midas(input_tensor)
        depth = prediction.squeeze().cpu().numpy()
    # normalize to 0..1
    depth = depth.astype(np.float32)
    depth = (depth - depth.min()) / (depth.max() - depth.min() + 1e-8)
    return depth

def build_heightmap_mesh(depth, img_rgb, downsample=1, depth_scale=0.6, back_thickness=0.1):
    """
    Build a watertight mesh from depth (H x W) and an RGB image (HxWx3).
    - downsample: integer stride to reduce resolution for speed.
    - depth_scale: scales the depth heights.
    - back_thickness: how much to extrude backwards to make a closed object.
    Returns: trimesh.Trimesh (textured).
    """
    # optionally downsample for speed
    depth_ds = depth[::downsample, ::downsample]
    h, w = depth_ds.shape
    img_ds = np.array(Image.fromarray(img_rgb).resize((w, h), Image.LANCZOS))

    # Create XY grid in [0,1]x[0,1]
    xs = np.linspace(0.0, 1.0, w)
    ys = np.linspace(0.0, 1.0, h)
    X, Y = np.meshgrid(xs, ys)

    Z = depth_ds * depth_scale  # scale depth into z-height

    # Create vertices: front vertices (x,y,z)
    verts_front = np.column_stack((X.flatten(), (1.0 - Y).flatten(), Z.flatten()))  # flip Y for more natural orientation

    # Duplicate for back vertices (extruded back)
    z_back = Z.min() - back_thickness
    verts_back = np.column_stack((X.flatten(), (1.0 - Y).flatten(), np.full(Z.size, z_back)))

    # Combine verts: front then back
    verts = np.vstack((verts_front, verts_back))

    # Faces: two triangles per quad for front surface
    faces = []
    for i in range(h - 1):
        for j in range(w - 1):
            idx = i * w + j
            # front
            faces.append([idx, idx + 1, idx + w])
            faces.append([idx + 1, idx + w + 1, idx + w])
            # back (use indices offset by +w*h), note reverse winding for back face
            off = w * h
            a = off + idx
            faces.append([a, a + w, a + 1])        # reverse orientation to keep normals outward
            faces.append([a + 1, a + w, a + w + 1])

    # Sides: connect perimeter edges between front and back
    # top & bottom rows, left & right columns
    def add_side_quad(i1, i2, i3, i4):
        faces.append([i1, i2, i3])
        faces.append([i1, i3, i4])

    # top row (i=0)
    for j in range(w - 1):
        f0 = 0 * w + j
        f1 = 0 * w + (j + 1)
        b0 = w * h + f0
        b1 = w * h + f1
        add_side_quad(f0, f1, b1, b0)
    # bottom row (i=h-1)
    for j in range(w - 1):
        f0 = (h - 1) * w + j
        f1 = (h - 1) * w + (j + 1)
        b0 = w * h + f0
        b1 = w * h + f1
        add_side_quad(f1, f0, b0, b1)  # careful winding
    # left column (j=0)
    for i in range(h - 1):
        f0 = i * w + 0
        f1 = (i + 1) * w + 0
        b0 = w * h + f0
        b1 = w * h + f1
        add_side_quad(f1, f0, b0, b1)
    # right column (j=w-1)
    for i in range(h - 1):
        f0 = i * w + (w - 1)
        f1 = (i + 1) * w + (w - 1)
        b0 = w * h + f0
        b1 = w * h + f1
        add_side_quad(f0, f1, b1, b0)

    faces = np.array(faces, dtype=np.int64)

    # UVs: map each vertex to (u,v) from image coordinates
    u = np.linspace(0.0, 1.0, w)
    v = np.linspace(0.0, 1.0, h)
    U, V = np.meshgrid(u, v)
    uv_front = np.column_stack((U.flatten(), 1.0 - V.flatten()))  # flip v
    uv_back = uv_front.copy()
    uv = np.vstack((uv_front, uv_back))

    # Create trimesh
    mesh = trimesh.Trimesh(vertices=verts, faces=faces, process=False)

    # Attach UVs and texture
    # Convert image to PIL for trimesh material
    pil_img = Image.fromarray(img_ds)
    material = trimesh.visual.texture.SimpleMaterial(image=pil_img)
    visual = trimesh.visual.texture.TextureVisuals(uv=uv, image=pil_img)
    mesh.visual = visual

    # Many exporters expect material name
    mesh.visual.material.name = "texture_material"

    return mesh

# -------------------------
# Main UI
# -------------------------
st.sidebar.markdown("## Settings")
downsample = st.sidebar.slider("Downsample stride (↑ speed, ↓ detail)", min_value=1, max_value=8, value=2, step=1)
depth_scale = st.sidebar.slider("Depth scale (height exaggeration)", min_value=0.05, max_value=2.0, value=0.6, step=0.05)
back_thickness = st.sidebar.slider("Back extrude thickness", min_value=0.01, max_value=0.5, value=0.12, step=0.01)

midas, transform = load_midas_model()

uploaded = st.file_uploader("Upload an image (jpg/png)", type=["jpg", "jpeg", "png"])
if not uploaded:
    st.info("Upload an image to generate a textured 3D model.")
    st.stop()

# Read image
pil = Image.open(uploaded).convert("RGB")
max_width=400
st.image(pil, caption="Uploaded image", use_column_width=False, width=max_width)

with st.spinner("Estimating depth (MiDaS)..."):
    depth = compute_depth(midas, transform, pil)

# Optionally smooth depth to reduce noise
if st.checkbox("Apply depth median filter (reduce noise)", value=True):
    import cv2
    depth = cv2.medianBlur((depth * 255).astype(np.uint8), 5).astype(np.float32) / 255.0

# Build mesh
with st.spinner("Building 3D mesh and texturing..."):
    img_rgb = np.array(pil)
    mesh = build_heightmap_mesh(depth, img_rgb, downsample=downsample, depth_scale=depth_scale, back_thickness=back_thickness)

# Quick Plotly preview (approximate)
with st.expander("Preview (Plotly)"):
    # For preview we can show a lighter decimated surface using Z heights and per-vertex color (approx)
    # # We'll sample vertices to create a grid for plotly surface (use front Z)
    # verts = mesh.vertices
    # # first half are front vertices
    # half = verts.shape[0] // 2
    # front = verts[:half]
    # # vertex_colors = mesh.visual.vertex_colors

    # # we know dims from downsample
    # h = int(np.sqrt(front.shape[0] + 0.0001))
    # w = h if h*h == front.shape[0] else None
    # if w is None:
    #     # fallback: just show mesh as scatter
    #     fig = go.Figure(data=[go.Mesh3d(
    #         x=verts[:,0], y=verts[:,1], z=verts[:,2],
    #         i=mesh.faces[:,0], j=mesh.faces[:,1], k=mesh.faces[:,2],
    #         color='lightblue', opacity=0.8  # simple color
    #     )])
    # else:
    #     # reconstruct grids
    #     Z = front[:,2].reshape(h, h)
    #     # image for shading (resize original)
    #     img_for_plot = np.array(Image.fromarray(img_rgb).resize((h, h)))
    #     intensity = img_for_plot.mean(axis=2)
    #     fig = go.Figure(data=[go.Surface(x=front[:,0].reshape(h,h), y=front[:,1].reshape(h,h), z=Z, surfacecolor=intensity, cmin=0, cmax=255)])
    #     fig.update_traces(showscale=False)
    # fig.update_layout(scene=dict(aspectmode='auto'), margin=dict(l=0,r=0,t=20,b=0))
    # st.plotly_chart(fig, use_container_width=True)

    # -------------------------
# Robust Plotly preview with original colors
# -------------------------
    verts = mesh.vertices
    half = verts.shape[0] // 2
    front = verts[:half]

    # Get UVs for front vertices
    uv = mesh.visual.uv[:half]  # shape: (num_vertices, 2)

    # Convert PIL image to numpy array (normalized)
    img_np = np.array(pil) / 255.0
    h_img, w_img = img_np.shape[:2]

    # Sample RGB for each vertex using UV
    vertex_colors = np.zeros((uv.shape[0], 3))
    for i, (u, v) in enumerate(uv):
        x = min(int(u * (w_img - 1)), w_img - 1)
        y = min(int((1 - v) * (h_img - 1)), h_img - 1)  # flip v
        vertex_colors[i] = img_np[y, x, :3]

    # Plotly Mesh3d expects vertices and faces
    fig = go.Figure(data=[go.Mesh3d(
        x=verts[:,0],
        y=verts[:,1],
        z=verts[:,2],
        i=mesh.faces[:,0],
        j=mesh.faces[:,1],
        k=mesh.faces[:,2],
        vertexcolor=np.vstack([vertex_colors, vertex_colors]),  # front + back
        flatshading=True,
    )])

    fig.update_layout(
        scene=dict(aspectmode='auto'),
        margin=dict(l=0, r=0, t=20, b=0)
    )

    st.plotly_chart(fig, use_container_width=True)


# Export to GLB
tmpdir = tempfile.mkdtemp()
glb_path = os.path.join(tmpdir, "eduvision_model.glb")
with st.spinner("Exporting GLB..."):
    try:
        mesh.export(glb_path)
    except Exception as e:
        st.error(f"Export failed: {e}")
        st.stop()

st.success("3D model (GLB) ready ✅")
with open(glb_path, "rb") as f:
    glb_bytes = f.read()

st.download_button("⬇ Download GLB (for AR / viewers)", data=glb_bytes, file_name="eduvision_model.glb", mime="model/gltf-binary")

# Optional: show inline model-viewer (requires the file to be accessible via URL).
# Streamlit cannot directly serve local files to <model-viewer> easily. If you run behind a proper webserver
# you can embed <model-viewer src='/path/to/eduvision_model.glb' ar ...> via st.components.v1.html
st.info("Tip: Download the GLB and open it on your phone using model-viewer, or drop it into https://gltf-viewer.donmccurdy.com/ to inspect.")
