import streamlit as st
import PIL.Image
from ultralytics import YOLO
import pandas as pd

# Page Configuration
st.set_page_config(
    page_title="Road Damage Detection",
    page_icon="🛣️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom Styling
st.markdown("""
<style>
    [data-testid="stAppViewContainer"] {
        background-color: #0e1117;
    }
    [data-testid="stHeader"] {
        background-color: rgba(0,0,0,0);
    }
    .main-title {
        font-size: 3.5rem;
        font-weight: 700;
        color: #FFFFFF;
        text-align: center;
        margin-bottom: 30px;
        background: -webkit-linear-gradient(45deg, #00C9FF, #92FE9D);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }
    .sub-title {
        font-size: 1.5rem;
        color: #A0A0A0;
        text-align: center;
        margin-bottom: 50px;
    }
    .stButton>button {
        background: linear-gradient(45deg, #00C9FF, #92FE9D);
        border: none;
        color: #000000;
        font-weight: bold;
        padding: 0.5rem 2rem;
        border-radius: 10px;
        transition: all 0.3s ease;
    }
    .stButton>button:hover {
        transform: scale(1.05);
        box-shadow: 0 0 15px rgba(0, 201, 255, 0.5);
    }
    .stat-box {
        background-color: #1E1E1E;
        padding: 20px;
        border-radius: 10px;
        border-left: 5px solid #00C9FF;
        margin-bottom: 10px;
    }
</style>
""", unsafe_allow_html=True)

# Application Header
st.markdown('<p class="main-title">Road Damage Detection</p>', unsafe_allow_html=True)
st.markdown('<p class="sub-title">Advanced AI-powered analysis for infrastructure maintenance</p>', unsafe_allow_html=True)

# Sidebar
with st.sidebar:
    st.image("https://img.icons8.com/color/96/000000/road-worker.png", width=80)
    st.title("Settings")
    
    confidence_threshold = st.slider(
        "Confidence Threshold",
        min_value=0.0,
        max_value=1.0,
        value=0.25,
        step=0.05,
        help="Adjust the sensitivity of the detection model."
    )
    
    st.markdown("---")
    st.markdown("### Model Info")
    st.info("Using YOLOv8 custom trained on RDD2022 dataset.")

# ============================================
# CUSTOM MODULES DEFINITION
# (Required for loading the model trained with these custom classes)
# ============================================
import torch
import torch.nn as nn
import torch.nn.functional as F
import ultralytics.nn.tasks as tasks

class GhostModule(nn.Module):
    def __init__(self, c1, c2, k=1, s=1, g=1, act=True):
        super().__init__()
        c_ = c2 // 2
        self.cv1 = nn.Sequential(
            nn.Conv2d(c1, c_, k, s, k // 2, groups=g, bias=False),
            nn.BatchNorm2d(c_),
            nn.SiLU() if act else nn.Identity()
        )
        self.cv2 = nn.Sequential(
            nn.Conv2d(c_, c_, 5, 1, 2, groups=c_, bias=False),
            nn.BatchNorm2d(c_),
            nn.SiLU() if act else nn.Identity()
        )
    def forward(self, x):
        y = self.cv1(x)
        return torch.cat([y, self.cv2(y)], 1)

class GhostConv(nn.Module):
    def __init__(self, c1, c2, k=1, s=1, g=1, act=True):
        super().__init__()
        self.conv = GhostModule(c1, c2, k, s, g, act)
    def forward(self, x):
        return self.conv(x)

class SimAM(nn.Module):
    def __init__(self, c1=None, e_lambda=1e-4):
        super().__init__()
        self.e_lambda = e_lambda
    def forward(self, x):
        b, c, h, w = x.size()
        n = h * w - 1
        x_minus_mu_square = (x - x.mean(dim=[2, 3], keepdim=True)).pow(2)
        v = x_minus_mu_square.sum(dim=[2, 3], keepdim=True) / n
        E_inv = x_minus_mu_square / (4 * (v + self.e_lambda)) + 0.5
        return x * torch.sigmoid(E_inv)

class AFF(nn.Module):
    def __init__(self, c1=None, r=4):
        super().__init__()
        self.r = r
        self.cv1 = None
        self.cv2 = None
    def forward(self, x):
        if isinstance(x, (list, tuple)): x = sum(x)
        if self.cv1 is None:
            c = x.shape[1]
            mid = max(c // self.r, 8)
            self.cv1 = nn.Conv2d(c, mid, 1).to(x.device)
            self.cv2 = nn.Conv2d(mid, c, 1).to(x.device)
        w = torch.sigmoid(self.cv2(F.relu(self.cv1(x))))
        return x * w

# Register modules for Ultralytics
tasks.GhostConv = GhostConv
tasks.SimAM = SimAM
tasks.AFF = AFF

# Model Loading
@st.cache_resource
def load_model():
    try:
        # Load the model. verify "custom_objects" or direct definition matches
        model = YOLO('last.pt')  
        return model
    except AttributeError as e:
        # Fallback: Sometimes definitions need to be in sys.modules['__main__'] explicitly if not found
        import sys
        current_module = sys.modules[__name__]
        setattr(current_module, 'GhostConv', GhostConv)
        setattr(current_module, 'SimAM', SimAM)
        setattr(current_module, 'AFF', AFF)
        # Try loading again or let the error propagate if it persists
        return YOLO('best.pt')
    except Exception as e:
        st.error(f"Error loading model: {e}")
        return None

try:
    model = load_model()
except Exception as e:
    st.error(f"Model loading failed. Please ensure 'best.pt' is in the directory. Error: {e}")
    model = None

# Main Content
col1, col2 = st.columns([1, 1], gap="large")

with col1:
    st.markdown("### 📤 Upload Image")
    uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "jpeg", "png"])

    if uploaded_file is not None:
        image = PIL.Image.open(uploaded_file)
        st.image(image, caption="Original Image", use_container_width=True)

if uploaded_file is not None and model is not None:
    with col1:
        analyze_button = st.button("🔍 Run Analysis", use_container_width=True)

    if analyze_button:
        with st.spinner("Analyzing road surface..."):
            # Inference
            results = model.predict(image, conf=confidence_threshold)
            result = results[0]
            
            # Visualization
            res_plotted = result.plot()  # Returns BGR numpy array
            res_image = PIL.Image.fromarray(res_plotted[..., ::-1])  # RGB conversion

        with col2:
            st.markdown("### 🎯 Detection Results")
            st.image(res_image, caption="Annotated Image", use_container_width=True)
            
            # Results Summary
            st.markdown("#### Detected Damage")
            
            if len(result.boxes) > 0:
                detections = []
                for box in result.boxes:
                    cls_id = int(box.cls[0])
                    class_name = result.names[cls_id]
                    conf = float(box.conf[0])
                    detections.append({"Class": class_name, "Confidence": round(conf * 100, 2)})
                
                df = pd.DataFrame(detections)
                st.dataframe(
                    df, 
                    use_container_width=True,
                    hide_index=True,
                    column_config={
                        "Class": st.column_config.TextColumn(
                            "Damage Type",
                            help="Category of road damage detected"
                        ),
                        "Confidence": st.column_config.ProgressColumn(
                            "Confidence Score",
                            format="%.2f%%",
                            min_value=0,
                            max_value=100,
                        )
                    }
                )
                
                # Metrics Summary
                count = len(detections)
                st.markdown(f"""
                <div class="stat-box">
                    <h4>Analysis Summary</h4>
                    <p>Found <b>{count}</b> damage instance{'s' if count != 1 else ''} in this image.</p>
                </div>
                """, unsafe_allow_html=True)
                
            else:
                st.success("No road damage detected in this image! ✅")

elif model is None:
    st.warning("⚠️ Model not found. Please upload 'best.pt' to the root directory.")
