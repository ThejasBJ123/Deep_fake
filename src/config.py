import os
import torch

# Base Directories
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Detect user dataset directory (supports direct or nested folder structures)
real_and_fake_face_dir = os.path.join(BASE_DIR, "real_and_fake_face")
detection_subdir = os.path.join(BASE_DIR, "real_and_fake_face_detection", "real_and_fake_face")

if os.path.exists(real_and_fake_face_dir):
    DATA_DIR = real_and_fake_face_dir
elif os.path.exists(detection_subdir):
    DATA_DIR = detection_subdir
else:
    DATA_DIR = os.path.join(BASE_DIR, "data")

# Splits should go to the workspace data/dataset_splits to keep raw dataset folders clean
SPLIT_DATA_DIR = os.path.join(BASE_DIR, "data", "dataset_splits")

# Raw directories inside DATA_DIR
RAW_DIRS = {
    "real": os.path.join(DATA_DIR, "training_real") if os.path.exists(os.path.join(DATA_DIR, "training_real")) else os.path.join(DATA_DIR, "real"),
    "fake": os.path.join(DATA_DIR, "training_fake") if os.path.exists(os.path.join(DATA_DIR, "training_fake")) else os.path.join(DATA_DIR, "fake")
}

# Splits paths
TRAIN_DIR = os.path.join(SPLIT_DATA_DIR, "train")
VAL_DIR = os.path.join(SPLIT_DATA_DIR, "val")
TEST_DIR = os.path.join(SPLIT_DATA_DIR, "test")

# Outputs
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")
MODEL_PATH = os.path.join(OUTPUT_DIR, "best_model.pth")
METRICS_DIR = os.path.join(OUTPUT_DIR, "metrics")

# Ensure directories exist
os.makedirs(SPLIT_DATA_DIR, exist_ok=True)
for directory in [OUTPUT_DIR, METRICS_DIR]:
    os.makedirs(directory, exist_ok=True)

# Training Hyperparameters
IMAGE_SIZE = 224
BATCH_SIZE = 16
EPOCHS = 10
LEARNING_RATE = 1e-4
VAL_SPLIT = 0.15
TEST_SPLIT = 0.15

# Class names
CLASSES = ["fake", "real"]

# Device configuration
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {DEVICE}")
