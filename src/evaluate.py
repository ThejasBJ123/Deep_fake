import os
import sys
import json
import torch
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    classification_report, confusion_matrix, roc_curve, auc, 
    precision_recall_curve, average_precision_score
)
from tqdm import tqdm

# Import config, dataset, model
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src import config
from src import dataset
from src import model

def plot_training_history():
    """
    Plots training and validation loss, accuracy, and learning rate curves from history.json.
    """
    history_file = os.path.join(config.OUTPUT_DIR, "history.json")
    if not os.path.exists(history_file):
        print(f"No history file found at {history_file}. Skipping history plotting.")
        return

    with open(history_file, "r") as f:
        history = json.load(f)

    epochs = list(range(1, len(history["train_loss"]) + 1))

    # Gracefully handle missing "lr" key in older history files
    if "lr" not in history:
        history["lr"] = [config.LEARNING_RATE] * len(history["train_loss"])

    # 1. Loss Curve
    plt.figure(figsize=(6, 5))
    plt.plot(epochs, history["train_loss"], 'bo-', label='Training Loss')
    plt.plot(epochs, history["val_loss"], 'ro-', label='Validation Loss')
    plt.title('Training and Validation Loss')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    loss_path = os.path.join(config.METRICS_DIR, "loss_curve.png")
    plt.savefig(loss_path, dpi=300)
    plt.close()
    print(f"Saved loss curve to: {loss_path}")

    # 2. Accuracy Curve
    plt.figure(figsize=(6, 5))
    plt.plot(epochs, [x * 100 for x in history["train_acc"]], 'bo-', label='Training Accuracy')
    plt.plot(epochs, [x * 100 for x in history["val_acc"]], 'ro-', label='Validation Accuracy')
    plt.title('Training and Validation Accuracy')
    plt.xlabel('Epochs')
    plt.ylabel('Accuracy (%)')
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    acc_path = os.path.join(config.METRICS_DIR, "accuracy_curve.png")
    plt.savefig(acc_path, dpi=300)
    plt.close()
    print(f"Saved accuracy curve to: {acc_path}")

    # 3. Learning Rate Curve
    plt.figure(figsize=(6, 5))
    plt.plot(epochs, history["lr"], 'go-', label='Learning Rate')
    plt.title('Learning Rate over Epochs')
    plt.xlabel('Epochs')
    plt.ylabel('Learning Rate')
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    lr_path = os.path.join(config.METRICS_DIR, "learning_rate_curve.png")
    plt.savefig(lr_path, dpi=300)
    plt.close()
    print(f"Saved learning rate curve to: {lr_path}")

    # Also keep combined curves for backward compatibility if any parts of Streamlit look for it
    plt.figure(figsize=(12, 5))
    plt.subplot(1, 2, 1)
    plt.plot(epochs, history["train_loss"], 'bo-', label='Training Loss')
    plt.plot(epochs, history["val_loss"], 'ro-', label='Validation Loss')
    plt.title('Training and Validation Loss')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.legend()
    plt.grid(True)

    plt.subplot(1, 2, 2)
    plt.plot(epochs, history["train_acc"], 'bo-', label='Training Accuracy')
    plt.plot(epochs, history["val_acc"], 'ro-', label='Validation Accuracy')
    plt.title('Training and Validation Accuracy')
    plt.xlabel('Epochs')
    plt.ylabel('Accuracy')
    plt.legend()
    plt.grid(True)

    plt.tight_layout()
    plot_path = os.path.join(config.METRICS_DIR, "loss_accuracy_curves.png")
    plt.savefig(plot_path, dpi=300)
    plt.close()
    print(f"Saved combined loss and accuracy curves to: {plot_path}")

def evaluate_model():
    """
    Evaluates the model on the test dataset and generates metrics, confusion matrix, and ROC curve.
    """
    # 1. Load Data
    _, _, test_loader, _, _, _ = dataset.get_dataloaders()
    
    # 2. Get Model and Load Weights
    net = model.get_model(pretrained=False)
    if not os.path.exists(config.MODEL_PATH):
        raise FileNotFoundError(f"Trained model checkpoint not found at {config.MODEL_PATH}. Please run train.py first.")
    
    net.load_state_dict(torch.load(config.MODEL_PATH, map_location=config.DEVICE))
    net.eval()
    
    print("\nRunning evaluation on test set...")
    
    all_preds = []
    all_probs = []
    all_labels = []
    
    with torch.no_grad():
        for images, labels in tqdm(test_loader, desc="Testing"):
            images = images.to(config.DEVICE)
            outputs = net(images)
            
            # Get probabilities using Softmax
            probs = torch.softmax(outputs, dim=1)
            _, predicted = torch.max(outputs, 1)
            
            all_preds.extend(predicted.cpu().numpy())
            all_probs.extend(probs.cpu().numpy())
            all_labels.extend(labels.numpy())
            
    all_preds = np.array(all_preds)
    all_probs = np.array(all_probs)
    all_labels = np.array(all_labels)
    
    # Probability of being class 'fake'
    fake_idx = config.CLASSES.index("fake")
    fake_probs = all_probs[:, fake_idx]
    
    # --- METRICS CALCULATIONS ---
    # Classification report
    rep = classification_report(all_labels, all_preds, target_names=config.CLASSES, output_dict=True)
    rep_txt = classification_report(all_labels, all_preds, target_names=config.CLASSES)
    print("\n--- Test Classification Report ---")
    print(rep_txt)
    
    # Save text report
    with open(os.path.join(config.OUTPUT_DIR, "classification_report.txt"), "w") as f:
        f.write(rep_txt)
        
    # 1. Plot Confusion Matrix
    cm = confusion_matrix(all_labels, all_preds)
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=config.CLASSES, yticklabels=config.CLASSES)
    plt.title('Confusion Matrix')
    plt.ylabel('True Class')
    plt.xlabel('Predicted Class')
    plt.tight_layout()
    cm_path = os.path.join(config.METRICS_DIR, "confusion_matrix.png")
    plt.savefig(cm_path, dpi=300)
    plt.close()
    print(f"Saved confusion matrix heatmap to: {cm_path}")
    
    # 2. Plot ROC Curve
    fpr, tpr, _ = roc_curve(all_labels, fake_probs)
    roc_auc = auc(fpr, tpr)
    
    plt.figure(figsize=(6, 5))
    plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (AUC = {roc_auc:.4f})')
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('Receiver Operating Characteristic (ROC) Curve')
    plt.legend(loc="lower right")
    plt.grid(True)
    plt.tight_layout()
    roc_path = os.path.join(config.METRICS_DIR, "roc_curve.png")
    plt.savefig(roc_path, dpi=300)
    plt.close()
    print(f"Saved ROC curve plot to: {roc_path}")
    
    # 3. Plot Precision-Recall Curve
    precision_vals, recall_vals, _ = precision_recall_curve(all_labels, fake_probs)
    avg_precision = average_precision_score(all_labels, fake_probs)
    
    plt.figure(figsize=(6, 5))
    plt.plot(recall_vals, precision_vals, color='green', lw=2, label=f'PR curve (AP = {avg_precision:.4f})')
    plt.xlabel('Recall')
    plt.ylabel('Precision')
    plt.title('Precision-Recall Curve')
    plt.legend(loc="lower left")
    plt.grid(True)
    plt.tight_layout()
    pr_path = os.path.join(config.METRICS_DIR, "precision_recall_curve.png")
    plt.savefig(pr_path, dpi=300)
    plt.close()
    print(f"Saved Precision-Recall curve to: {pr_path}")
    
    # Save overall evaluation report to JSON
    eval_report = {
        "accuracy": rep["accuracy"],
        "auc_roc": roc_auc,
        "average_precision": avg_precision,
        "confusion_matrix": cm.tolist(),
        "report": rep
    }
    
    report_json = os.path.join(config.OUTPUT_DIR, "evaluation_summary.json")
    with open(report_json, "w") as f:
        json.dump(eval_report, f, indent=4)
    print(f"Saved validation summary to JSON: {report_json}")

if __name__ == "__main__":
    # Run evaluation
    plot_training_history()
    evaluate_model()
