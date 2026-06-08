import os
import sys
import json
import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm

# Import config, dataset, model
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src import config
from src import dataset
from src import model

def train_model(epochs=None):
    if epochs is None:
        epochs = config.EPOCHS

    print(f"Beginning DeepFake model training for {epochs} epochs...")
    
    # 1. Load Data
    train_loader, val_loader, _, _, _, _ = dataset.get_dataloaders()
    
    # 2. Get Model
    net = model.get_model(pretrained=True)
    
    # 3. Define Loss, Optimizer and Scheduler
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(net.parameters(), lr=config.LEARNING_RATE, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', patience=2, factor=0.5)
    
    # 4. Initialize logs and tracking
    history = {
        "train_loss": [], "train_acc": [],
        "val_loss": [], "val_acc": [],
        "lr": []
    }
    
    best_val_loss = float('inf')
    patience = 5
    patience_counter = 0
    
    # Ensure output directory exists
    os.makedirs(config.OUTPUT_DIR, exist_ok=True)
    
    for epoch in range(1, epochs + 1):
        print(f"\n--- Epoch {epoch}/{epochs} ---")
        
        # --- TRAINING PHASE ---
        net.train()
        running_loss = 0.0
        correct = 0
        total = 0
        
        for images, labels in tqdm(train_loader, desc="Training"):
            images, labels = images.to(config.DEVICE), labels.to(config.DEVICE)
            
            # Zero gradients
            optimizer.zero_grad()
            
            # Forward pass
            outputs = net(images)
            loss = criterion(outputs, labels)
            
            # Backward pass and optimization
            loss.backward()
            optimizer.step()
            
            # Record statistics
            running_loss += loss.item() * images.size(0)
            _, predicted = torch.max(outputs, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
            
        epoch_train_loss = running_loss / total
        epoch_train_acc = correct / total
        
        # --- VALIDATION PHASE ---
        net.eval()
        running_val_loss = 0.0
        val_correct = 0
        val_total = 0
        
        with torch.no_grad():
            for images, labels in tqdm(val_loader, desc="Validation"):
                images, labels = images.to(config.DEVICE), labels.to(config.DEVICE)
                
                outputs = net(images)
                loss = criterion(outputs, labels)
                
                running_val_loss += loss.item() * images.size(0)
                _, predicted = torch.max(outputs, 1)
                val_total += labels.size(0)
                val_correct += (predicted == labels).sum().item()
                
        epoch_val_loss = running_val_loss / val_total
        epoch_val_acc = val_correct / val_total
        
        # Step LR scheduler
        scheduler.step(epoch_val_loss)
        
        # Log values
        current_lr = optimizer.param_groups[0]['lr']
        history["train_loss"].append(epoch_train_loss)
        history["train_acc"].append(epoch_train_acc)
        history["val_loss"].append(epoch_val_loss)
        history["val_acc"].append(epoch_val_acc)
        history["lr"].append(current_lr)
        
        print(f"Train Loss: {epoch_train_loss:.4f} | Train Acc: {epoch_train_acc*100:.2f}%")
        print(f"Val Loss:   {epoch_val_loss:.4f} | Val Acc:   {epoch_val_acc*100:.2f}%")
        
        # --- MODEL CHECKPOINTING & EARLY STOPPING ---
        if epoch_val_loss < best_val_loss:
            best_val_loss = epoch_val_loss
            patience_counter = 0
            torch.save(net.state_dict(), config.MODEL_PATH)
            print(f"--> Saved new best model weights to {config.MODEL_PATH}")
        else:
            patience_counter += 1
            print(f"--> No validation improvement for {patience_counter} epoch(s).")
            
        if patience_counter >= patience:
            print(f"--> Early stopping triggered after {epoch} epochs.")
            break
            
    # Save training history file
    history_file = os.path.join(config.OUTPUT_DIR, "history.json")
    with open(history_file, "w") as f:
        json.dump(history, f, indent=4)
        
    print(f"\nTraining completed! Best Validation Loss: {best_val_loss:.4f}")
    print(f"History logged to {history_file}")

if __name__ == "__main__":
    # Standard training execution
    import argparse
    parser = argparse.ArgumentParser(description="Train DeepFake Identification Model")
    parser.add_argument("--epochs", type=int, default=None, help="Number of training epochs")
    args = parser.parse_args()
    
    # Ensure data is generated before training
    from src.download_sample_data import create_dataset
    create_dataset()
    
    train_model(epochs=args.epochs)
