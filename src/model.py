import torch
import torch.nn as nn
from torchvision import models
import sys
import os

# Import config
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src import config

class DeepFakeDetector(nn.Module):
    def __init__(self, pretrained=True):
        super(DeepFakeDetector, self).__init__()
        
        print("Initializing DeepFake Detector Model (ResNet-18)...")
        # Load pre-trained ResNet-18 backbone with compatibility safety
        try:
            # Modern torchvision API (>= 0.13)
            weights = models.ResNet18_Weights.DEFAULT if pretrained else None
            self.backbone = models.resnet18(weights=weights)
            print("Successfully loaded pre-trained ResNet-18 backbone using modern API.")
        except Exception as e:
            try:
                # Older torchvision API
                self.backbone = models.resnet18(pretrained=pretrained)
                print("Successfully loaded pre-trained ResNet-18 backbone using legacy API.")
            except Exception as e_legacy:
                # Fallback to un-pretrained model in case of network issues
                print(f"Warning: Could not download pretrained weights (Network/API issue: {e_legacy}). Loading random-initialized weights.")
                self.backbone = models.resnet18(pretrained=False)
        
        # Modify the fully connected layer for binary classification
        in_features = self.backbone.fc.in_features
        self.backbone.fc = nn.Sequential(
            nn.Linear(in_features, 256),
            nn.ReLU(),
            nn.Dropout(0.4),
            nn.Linear(256, len(config.CLASSES)) # Outputs: 2 classes (Real vs Fake)
        )
        
    def forward(self, x):
        return self.backbone(x)

def get_model(pretrained=True):
    model = DeepFakeDetector(pretrained=pretrained)
    model = model.to(config.DEVICE)
    return model

if __name__ == "__main__":
    # Test model shape consistency
    model = get_model(pretrained=False)
    x = torch.randn(2, 3, config.IMAGE_SIZE, config.IMAGE_SIZE).to(config.DEVICE)
    out = model(x)
    print(f"Test input shape: {x.shape}")
    print(f"Test output shape: {out.shape}")
    assert out.shape == (2, 2), "Output shape should be (batch_size, num_classes)"
    print("Success! Model architecture is correctly configured.")
