# DeepFake Image Identification & Validation Platform

A robust Deep Learning and Explainable AI (XAI) system designed for identifying synthetically generated (DeepFake) images vs. authentic human face photographs. 

This platform leverages **Transfer Learning on a pre-trained ResNet-18 model** in PyTorch, evaluates predictions with scientific validation metrics, and features a **custom Grad-CAM explainability module** showing heatmaps of the facial regions the network analyzed. Everything is packaged in a modern, interactive web dashboard built with **Streamlit**.

---

## 📂 Project Structure

```text
PHD project/
│
├── requirements.txt            # Python dependencies
├── run_pipeline.py             # Automation script to run dataset-split, training, and evaluation
├── README.md                   # Installation and usage instructions
│
├── real_and_fake_face/         # Your raw dataset (or real_and_fake_face_detection/)
│   ├── training_real/          # Authentic face photographs (e.g. real_00001.jpg)
│   └── training_fake/          # AI-generated synthetic faces (e.g. easy_100_1111.jpg)
│
├── data/
│   └── dataset_splits/         # Training/Validation/Testing split directories (Auto-generated)
│       ├── train/              # 70% of images split into real/ and fake/
│       ├── val/                # 15% of images split into real/ and fake/
│       └── test/               # 15% of images split into real/ and fake/
│
├── outputs/                    # Output logs, reports, and weight checkpoints
│   ├── best_model.pth          # Best performing model weights checkpoint
│   ├── history.json            # Training/Validation loss and accuracy metrics over epochs
│   ├── evaluation_summary.json # Final validation statistics (Accuracy, ROC-AUC, PR curve stats)
│   ├── classification_report.txt # Textual precision, recall, and f1 report
│   └── metrics/                # Performance graphs (Loss curves, Confusion Matrix, ROC-AUC)
│
└── src/                        # Core codebase modules
    ├── config.py               # Hyperparameters, directory path configs, and device routing
    ├── download_sample_data.py # Dataset check / fallback synthetic image generator
    ├── dataset.py              # Data partitioning, loading, and transformations (augmentations)
    ├── model.py                # CNN model class definition (ResNet-18 + custom MLP head)
    ├── train.py                # Model training optimization loop (AdamW + scheduler + early stopping)
    ├── evaluate.py             # Validation loop, metrics calculations, and plot generators
    ├── explain.py              # Hook-based custom Grad-CAM explainable AI (XAI) implementation
    └── app.py                  # Streamlit Web App Dashboard
```

---

## ⚙️ Prerequisites & Installation

To run this project on any other system, make sure the system has **Python 3.8 or higher** installed.

### 1. Clone or Copy the Project
Copy the `PHD project` folder to the target computer.

### 2. Install Dependencies
Open a terminal (Command Prompt or PowerShell on Windows, Terminal on macOS/Linux) inside the project directory and run:
```bash
pip install -r requirements.txt
```

*Note: The system will automatically detect if a CUDA-enabled GPU is available. If not, it will run training and predictions on the CPU.*

---

## 📊 Dataset Preparation

### Using Your Real Face Photos:
Place your face dataset directory in the root of the project folder named:
*   `real_and_fake_face/`

Ensure the folder contains these two subdirectories:
*   `real_and_fake_face/training_real/` (contains real photos)
*   `real_and_fake_face/training_fake/` (contains fake/synthetic photos)

### Using the Synthetic Fallback:
If you run the project on a system without your face dataset, the system will automatically create a sample synthetic drawing dataset under `data/` to ensure the pipeline is immediately runnable out-of-the-box.

---

## 🚀 How to Run the Project

You can run the project in two ways: using the automated command-line pipeline or using the interactive web dashboard.

### Method A: Automated Command Line Pipeline
To split the dataset, train the model, and generate evaluation plots in one command:
```bash
python run_pipeline.py
```
*   By default, this will run for 10 epochs. You can customize the epochs count using:
    ```bash
    python run_pipeline.py --epochs 5
    ```

### Method B: Interactive Web Dashboard (Recommended)
To start the graphic interface where you can configure training, upload images, and view Grad-CAM explainability in real-time:
```bash
streamlit run src/app.py
```

---

## 🔬 Using the Web Dashboard

Once you run the Streamlit command, your default browser will open the app at `http://localhost:8501`.

1.  **Sidebar Controls:**
    *   Inspect if your dataset is successfully prepared (it will show the file count).
    *   Set the **Epochs** slider (e.g. `3` or `5` epochs for CPU training to keep it fast).
    *   Click **`🚀 Train Detector Model`** to train the neural network. Wait for the process to complete (the loading spinner at the top right will disappear).
2.  **Model Validation Metrics (Tab 2):**
    *   Click this tab after training to view the training accuracy and loss curves, confusion matrix, and ROC-AUC curve.
3.  **Real-Time Detection & Grad-CAM (Tab 1):**
    *   Upload any photo from `real_and_fake_face/training_real/` or `real_and_fake_face/training_fake/`.
    *   Click **`🛡️ Run DeepFake Analysis`**.
    *   The model will output an authenticity classification card (Green for Authentic, Red for Manipulated) along with the **Grad-CAM attention heatmap** overlays highlighting where the GAN/diffusion artifacts are located.
