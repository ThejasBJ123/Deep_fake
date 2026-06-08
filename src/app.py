import os
import sys
import json
import torch
import pandas as pd
from PIL import Image
import streamlit as st

# Setup path to import config, dataset, model, train, evaluate, explain
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src import config
from src import dataset
from src import model
from src import train
from src import evaluate
from src import explain

# Set page config
st.set_page_config(
    page_title="DeepFake Identification Dashboard",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for rich aesthetics
st.markdown("""
<style>
    /* Main body background styling */
    .stApp {
        background-color: #0f111a;
        color: #e2e8f0;
    }
    
    /* Title and headers */
    h1, h2, h3 {
        font-family: 'Outfit', 'Inter', sans-serif;
        color: #ffffff !important;
        font-weight: 700;
    }
    
    /* Metrics panel cards */
    .metric-card {
        background: rgba(30, 41, 59, 0.7);
        border: 1px solid rgba(255, 255, 255, 0.1);
        border-radius: 12px;
        padding: 20px;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
        margin-bottom: 15px;
    }
    
    /* Status indicators */
    .status-real {
        background-color: rgba(16, 185, 129, 0.2);
        border: 2px solid #10b981;
        color: #10b981;
        padding: 15px;
        border-radius: 8px;
        font-weight: bold;
        font-size: 24px;
        text-align: center;
    }
    
    .status-fake {
        background-color: rgba(239, 68, 68, 0.2);
        border: 2px solid #ef4444;
        color: #ef4444;
        padding: 15px;
        border-radius: 8px;
        font-weight: bold;
        font-size: 24px;
        text-align: center;
    }
    
    /* Subtitle styling */
    .subtitle {
        color: #94a3b8;
        font-size: 16px;
        margin-top: -10px;
        margin-bottom: 25px;
    }
    
    /* Highlight container */
    .highlight-box {
        background: linear-gradient(135deg, #1e1b4b 0%, #311042 100%);
        border-radius: 12px;
        padding: 25px;
        border: 1px solid #4338ca;
        margin-bottom: 25px;
    }
</style>
""", unsafe_allow_html=True)

# App Title
st.title("🛡️ DeepFake Identification & Validation Platform")
st.markdown("<div class='subtitle'>Design, Develop and Validate a Deep Learning Model for DeepFake Detection on Image Datasets</div>", unsafe_allow_html=True)

# Initialize Session State
if 'model_trained' not in st.session_state:
    st.session_state['model_trained'] = os.path.exists(config.MODEL_PATH)

def render_training_curves():
    """
    Renders the three training curves (Loss, Accuracy, Learning Rate) dynamically using matplotlib.
    """
    history_file = os.path.join(config.OUTPUT_DIR, "history.json")
    if not os.path.exists(history_file):
        st.info("No training history data found yet. Train the model first to see these graphs.")
        return
        
    try:
        import matplotlib.pyplot as plt
        with open(history_file, "r") as f:
            history = json.load(f)
        
        epochs = list(range(1, len(history["train_loss"]) + 1))
        if "lr" not in history:
            history["lr"] = [config.LEARNING_RATE] * len(history["train_loss"])
        
        th_col1, th_col2, th_col3 = st.columns(3)
        
        with th_col1:
            fig, ax = plt.subplots(figsize=(6, 5))
            ax.plot(epochs, history["train_loss"], 'bo-', label='Training Loss')
            ax.plot(epochs, history["val_loss"], 'ro-', label='Validation Loss')
            ax.set_title('Training and Validation Loss')
            ax.set_xlabel('Epochs')
            ax.set_ylabel('Loss')
            ax.legend()
            ax.grid(True)
            plt.tight_layout()
            st.pyplot(fig)
            plt.close(fig)
            
        with th_col2:
            fig, ax = plt.subplots(figsize=(6, 5))
            ax.plot(epochs, [x * 100 for x in history["train_acc"]], 'bo-', label='Training Accuracy')
            ax.plot(epochs, [x * 100 for x in history["val_acc"]], 'ro-', label='Validation Accuracy')
            ax.set_title('Training and Validation Accuracy')
            ax.set_xlabel('Epochs')
            ax.set_ylabel('Accuracy (%)')
            ax.legend()
            ax.grid(True)
            plt.tight_layout()
            st.pyplot(fig)
            plt.close(fig)
            
        with th_col3:
            fig, ax = plt.subplots(figsize=(6, 5))
            ax.plot(epochs, history["lr"], 'go-', label='Learning Rate')
            ax.set_title('Learning Rate over Epochs')
            ax.set_xlabel('Epochs')
            ax.set_ylabel('Learning Rate')
            ax.legend()
            ax.grid(True)
            plt.tight_layout()
            st.pyplot(fig)
            plt.close(fig)
    except Exception as e:
        st.error(f"Error loading or plotting training curves: {e}")

# ==========================================
# SIDEBAR - CONFIGURATION & CONTROLS
# ==========================================
st.sidebar.image("https://img.icons8.com/nolan/128/artificial-intelligence.png", width=80)
st.sidebar.header("🔬 Project Dashboard Controls")

st.sidebar.markdown(f"**Device Detected:** `{config.DEVICE.type.upper()}`")

# Dataset Check/Generate
st.sidebar.subheader("📂 Step 1: Prepare Dataset")
dataset_status = st.sidebar.empty()

# Calculate existing dataset images
real_dir = config.RAW_DIRS["real"]
fake_dir = config.RAW_DIRS["fake"]
num_real = len([f for f in os.listdir(real_dir) if f.endswith(('.png', '.jpg', '.jpeg'))]) if os.path.exists(real_dir) else 0
num_fake = len([f for f in os.listdir(fake_dir) if f.endswith(('.png', '.jpg', '.jpeg'))]) if os.path.exists(fake_dir) else 0

if num_real > 0 and num_fake > 0:
    dataset_status.success(f"Dataset Ready: {num_real+num_fake} images found ({num_real} Real / {num_fake} Fake).")
else:
    dataset_status.warning("No dataset found. Ready to generate synthetic dataset.")

if st.sidebar.button("Generate/Update Sample Dataset", use_container_width=True):
    with st.spinner("Generating sample dataset..."):
        from src.download_sample_data import create_dataset
        create_dataset()
        # Recalculate
        num_real = len([f for f in os.listdir(real_dir) if f.endswith(('.png', '.jpg', '.jpeg'))])
        num_fake = len([f for f in os.listdir(fake_dir) if f.endswith(('.png', '.jpg', '.jpeg'))])
        dataset_status.success(f"Dataset Ready: {num_real+num_fake} images generated.")
        st.rerun()

# Training Control Form
st.sidebar.subheader("⚙️ Step 2: Model Training")
train_epochs = st.sidebar.slider("Epochs", min_value=1, max_value=30, value=config.EPOCHS)
train_lr = st.sidebar.selectbox("Learning Rate", options=[1e-5, 5e-5, 1e-4, 3e-4, 5e-4], index=2)

if st.sidebar.button("🚀 Train Detector Model", use_container_width=True):
    if num_real == 0 or num_fake == 0:
        st.sidebar.error("Error: Please generate a dataset first!")
    else:
        # Update config dynamically
        config.EPOCHS = train_epochs
        config.LEARNING_RATE = train_lr
        
        training_progress = st.sidebar.progress(0)
        status_text = st.sidebar.empty()
        
        status_text.info("Training started. Inspect terminal/logs for epoch progress...")
        try:
            # Run training
            with st.spinner("Training Model (using ResNet-18 Transfer Learning)..."):
                train.train_model(epochs=train_epochs)
            
            status_text.info("Generating Evaluation Metrics & Charts...")
            # Run evaluation
            with st.spinner("Evaluating model and creating plots..."):
                evaluate.plot_training_history()
                evaluate.evaluate_model()
                
            status_text.success("Model Training & Evaluation Completed!")
            st.session_state['model_trained'] = True
            st.rerun()
        except Exception as e:
            status_text.error(f"Training failed: {e}")

# ==========================================
# MAIN DASHBOARD TABS
# ==========================================
tab1, tab2, tab3 = st.tabs([
    "🛡️ DeepFake Detection & Grad-CAM", 
    "📊 Model Validation Metrics", 
    "📂 Dataset Explorer"
])

# ------------------------------------------
# TAB 1: DETECTION & GRAD-CAM
# ------------------------------------------
with tab1:
    st.markdown("<div class='highlight-box'><h3>Upload and Inspect Images</h3>"
                "Upload a facial image to predict if it is authentic or synthetically generated. "
                "The system uses **Grad-CAM** (Gradient-weighted Class Activation Mapping) to highlight anomalous "
                "regions that led to a 'Fake' classification (e.g. asymmetrical facial structures or digital artifacts).</div>", 
                unsafe_allow_html=True)
                
    col1, col2 = st.columns([1, 1])
    
    with col1:
        st.subheader("📤 Input Image")
        uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "png", "jpeg"])
        
        if uploaded_file is not None:
            image = Image.open(uploaded_file).convert("RGB")
            st.image(image, caption="Uploaded Image", use_container_width=True)
            
            # Predict Button
            predict_button = st.button("🛡️ Run DeepFake Analysis", type="primary", use_container_width=True)
        else:
            st.info("Please upload an image to begin the analysis.")
            predict_button = False
            
    with col2:
        st.subheader("🔬 Analysis Results")
        
        if predict_button:
            if not st.session_state['model_trained']:
                st.error("Error: Model weights not found. You must train the model using the controls in the sidebar before running analysis.")
            else:
                with st.spinner("Analyzing image structure and extracting Grad-CAM gradients..."):
                    # Load model
                    try:
                        net = model.get_model(pretrained=False)
                        net.load_state_dict(torch.load(config.MODEL_PATH, map_location=config.DEVICE))
                        net.eval()
                        
                        _, transform = dataset.get_transforms()
                        
                        # Run explainability pipeline
                        pred_idx, confidence, overlaid_img, heatmap_img = explain.get_gradcam_visualization(
                            net, image, transform, device=config.DEVICE
                        )
                        
                        pred_class = config.CLASSES[pred_idx]
                        
                        # Display classification status card
                        if pred_class == "real":
                            st.markdown(f"<div class='status-real'>✓ AUTHENTIC (REAL)<br><span style='font-size: 14px; font-weight: normal;'>Confidence: {confidence*100:.2f}%</span></div>", unsafe_allow_html=True)
                        else:
                            st.markdown(f"<div class='status-fake'>⚠️ MANIPULATED (FAKE)<br><span style='font-size: 14px; font-weight: normal;'>Confidence: {confidence*100:.2f}%</span></div>", unsafe_allow_html=True)
                            
                        st.markdown("<br>", unsafe_allow_html=True)
                        
                        # Display classification probability bar chart
                        st.markdown("#### 📊 Classification Probabilities")
                        prob_real = confidence if pred_class == "real" else (1.0 - confidence)
                        prob_fake = confidence if pred_class == "fake" else (1.0 - confidence)
                        
                        import matplotlib.pyplot as plt
                        fig, ax = plt.subplots(figsize=(6, 1.8))
                        classes = ["FAKE", "REAL"]
                        probs = [prob_fake * 100, prob_real * 100]
                        colors = ["#ef4444", "#10b981"]
                        
                        bars = ax.barh(classes, probs, color=colors, height=0.5)
                        ax.set_xlim(0, 100)
                        ax.set_xlabel("Probability (%)", color="white", fontsize=10)
                        ax.tick_params(colors="white", labelsize=10)
                        ax.spines['bottom'].set_color((1.0, 1.0, 1.0, 0.2))
                        ax.spines['top'].set_visible(False)
                        ax.spines['right'].set_visible(False)
                        ax.spines['left'].set_color((1.0, 1.0, 1.0, 0.2))
                        ax.set_facecolor((30/255, 41/255, 59/255, 0.7))
                        fig.patch.set_facecolor("#0f111a")
                        
                        for bar in bars:
                            width = bar.get_width()
                            ax.text(width + 2, bar.get_y() + bar.get_height()/2, f"{width:.1f}%", 
                                    va='center', ha='left', color='white', fontweight='bold', fontsize=10)
                                    
                        plt.tight_layout()
                        st.pyplot(fig)
                        plt.close(fig)
                        
                        st.markdown("<br>", unsafe_allow_html=True)
                        
                        # Side by side display of outputs
                        c1, c2 = st.columns(2)
                        with c1:
                            st.image(heatmap_img, caption="Grad-CAM Hotspots (Attention Map)", use_container_width=True)
                        with c2:
                            st.image(overlaid_img, caption="Explainable Overlay (Attention Map on Image)", use_container_width=True)
                            
                        # Detail text explanation
                        if pred_class == "fake":
                            st.warning("🔍 **Explainable AI Insights:** The red/warm zones in the heatmap represent structural boundaries and pixel discrepancies where the neural network detected significant high-frequency irregularities or feature mismatches (common GAN/diffusion artifacts) that are rare in authentic photographs.")
                        else:
                            st.success("🔍 **Explainable AI Insights:** The network scanned the key facial zones and found clean symmetry and structural consistency, resulting in a high authenticity confidence score.")
                            
                    except Exception as e:
                        st.error(f"Error executing model inference: {e}")
                        
    # Display training curves directly on Tab 1 if history exists
    history_file = os.path.join(config.OUTPUT_DIR, "history.json")
    if os.path.exists(history_file):
        st.markdown("---")
        st.subheader("📈 Model Training History (Loss, Accuracy, Learning Rate)")
        render_training_curves()

# ------------------------------------------
# TAB 2: MODEL VALIDATION METRICS
# ------------------------------------------
with tab2:
    history_file = os.path.join(config.OUTPUT_DIR, "history.json")
    summary_path = os.path.join(config.OUTPUT_DIR, "evaluation_summary.json")
    if not os.path.exists(history_file) and not os.path.exists(summary_path):
        st.warning("⚠️ No training metrics available. Please train the model using the sidebar controls first.")
    else:
        st.subheader("📈 Scientific Performance Validation")
        st.write("Below are the standard classification metrics computed on the split validation/testing partition of the dataset.")
        
        # Load JSON metrics if they exist
        summary_path = os.path.join(config.OUTPUT_DIR, "evaluation_summary.json")
        if os.path.exists(summary_path):
            with open(summary_path, "r") as f:
                metrics = json.load(f)
                
            c_acc, c_auc, c_ap = st.columns(3)
            with c_acc:
                st.metric("Test Accuracy", f"{metrics['accuracy']*100:.2f}%")
            with c_auc:
                st.metric("ROC-AUC Score", f"{metrics['auc_roc']:.4f}")
            with c_ap:
                st.metric("Average Precision (AP)", f"{metrics['average_precision']:.4f}")
                
            # Display detailed classification report
            st.markdown("### 📋 Class-Wise Metrics (Precision, Recall, F1)")
            rep_data = metrics['report']
            
            # Form clean dataframe
            rows = []
            for cls in config.CLASSES:
                rows.append({
                    "Class": cls.upper(),
                    "Precision": f"{rep_data[cls]['precision']:.4f}",
                    "Recall": f"{rep_data[cls]['recall']:.4f}",
                    "F1-Score": f"{rep_data[cls]['f1-score']:.4f}",
                    "Support": int(rep_data[cls]['support'])
                })
            st.dataframe(pd.DataFrame(rows), use_container_width=True)
            
        # Display training history curves
        st.markdown("### 📈 Training History Curves")
        render_training_curves()

        st.markdown("### 🖼️ Test Set Evaluation Visualizations")
        te_col1, te_col2, te_col3 = st.columns(3)
        
        with te_col1:
            cm_path = os.path.join(config.METRICS_DIR, "confusion_matrix.png")
            if os.path.exists(cm_path):
                st.image(cm_path, caption="Confusion Matrix", use_container_width=True)
                
        with te_col2:
            roc_path = os.path.join(config.METRICS_DIR, "roc_curve.png")
            if os.path.exists(roc_path):
                st.image(roc_path, caption="Receiver Operating Characteristic (ROC) Curve", use_container_width=True)
                
        with te_col3:
            pr_path = os.path.join(config.METRICS_DIR, "precision_recall_curve.png")
            if os.path.exists(pr_path):
                st.image(pr_path, caption="Precision-Recall Curve", use_container_width=True)

# ------------------------------------------
# TAB 3: DATASET EXPLORER
# ------------------------------------------
with tab3:
    st.subheader("📂 Image Dataset Explorer")
    st.write("Visualize samples from the dataset to inspect differences between authentic photographs and deepfake images.")
    
    if num_real == 0 or num_fake == 0:
        st.info("No images generated yet. Please click 'Generate/Update Sample Dataset' in the sidebar.")
    else:
        c_real, c_fake = st.columns(2)
        
        with c_real:
            st.markdown("#### 🟢 Real Samples (Symmetrical, Clean)")
            real_files = [f for f in os.listdir(real_dir) if f.endswith(('.png', '.jpg', '.jpeg'))][:4]
            if real_files:
                for rf in real_files:
                    r_img = Image.open(os.path.join(real_dir, rf))
                    st.image(r_img, caption=rf, width=120, use_container_width=False)
                    
        with c_fake:
            st.markdown("#### 🔴 Fake Samples (With Noise/Mismatched Features)")
            fake_files = [f for f in os.listdir(fake_dir) if f.endswith(('.png', '.jpg', '.jpeg'))][:4]
            if fake_files:
                for ff in fake_files:
                    f_img = Image.open(os.path.join(fake_dir, ff))
                    st.image(f_img, caption=ff, width=120, use_container_width=False)
