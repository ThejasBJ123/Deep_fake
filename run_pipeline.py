import os
import sys
import argparse

# Ensure src path is included
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from src import config
from src.download_sample_data import create_dataset
from src.train import train_model
from src.evaluate import plot_training_history, evaluate_model

def run_full_pipeline(epochs=None):
    """
    Executes the entire DeepFake Identification pipeline:
    1. Generate sample dataset (if not present)
    2. Train deep learning model (ResNet-18 Transfer Learning)
    3. Generate validation curves and test metrics
    """
    print("=" * 60)
    print("🛡️  STARTING DEEPFAKE IDENTIFICATION PIPELINE  🛡️")
    print("=" * 60)
    
    # Step 1: Dataset Setup
    print("\n--- PHASE 1: DATASET ACQUISITION/GENERATION ---")
    create_dataset()
    
    # Step 2: Model Training
    print("\n--- PHASE 2: MODEL TRAINING (TRANSFER LEARNING) ---")
    train_model(epochs=epochs)
    
    # Step 3: Evaluation & Visualization
    print("\n--- PHASE 3: SCIENTIFIC VALIDATION & PLOTTING ---")
    plot_training_history()
    evaluate_model()
    
    print("\n" + "=" * 60)
    print("🛡️  PIPELINE COMPLETION SUMMARY  🛡️")
    print("=" * 60)
    print(f"Model saved to:       {config.MODEL_PATH}")
    print(f"Evaluation summary:  {os.path.join(config.OUTPUT_DIR, 'evaluation_summary.json')}")
    print(f"Metrics plots saved: {config.METRICS_DIR}")
    print("\nTo launch the interactive Web Dashboard, run:")
    print("streamlit run src/app.py")
    print("=" * 60)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="DeepFake Identification Pipeline")
    parser.add_argument("--epochs", type=int, default=None, help="Override training epochs count")
    args = parser.parse_args()
    
    run_full_pipeline(epochs=args.epochs)
