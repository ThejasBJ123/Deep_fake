import os
import sys
import torch
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt

# Import config
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src import config

class GradCAM:
    def __init__(self, model, target_layer):
        self.model = model
        self.target_layer = target_layer
        self.gradients = None
        self.activations = None
        self.handlers = []
        
        # Register hooks
        self.handlers.append(target_layer.register_forward_hook(self._save_activation))
        self.handlers.append(target_layer.register_backward_hook(self._save_gradient))
        
    def _save_activation(self, module, input, output):
        self.activations = output.detach()
        
    def _save_gradient(self, module, grad_input, grad_output):
        self.gradients = grad_output[0].detach()
        
    def generate_heatmap(self, input_tensor, class_idx=None):
        """
        Generates a 2D heatmap corresponding to the class_idx activation.
        """
        self.model.eval()
        
        # Forward pass
        output = self.model(input_tensor)
        
        if class_idx is None:
            class_idx = output.argmax(dim=1).item()
            
        # Backward pass
        self.model.zero_grad()
        loss = output[0, class_idx]
        loss.backward()
        
        # Fetch captured features and gradients
        # Shape of gradients: [batch, channels, height, width]
        gradients = self.gradients
        activations = self.activations
        
        # Global Average Pooling of gradients
        # Shape of weights: [batch, channels, 1, 1]
        weights = torch.mean(gradients, dim=(2, 3), keepdim=True)
        
        # Weighted combination of activation maps
        # Shape: [height, width]
        cam = torch.sum(weights * activations, dim=1).squeeze(0)
        
        # Apply ReLU to keep only positive contributions
        cam = torch.relu(cam)
        
        # Normalize between 0 and 1
        cam_min, cam_max = cam.min(), cam.max()
        if cam_max > cam_min:
            cam = (cam - cam_min) / (cam_max - cam_min + 1e-8)
        else:
            cam = torch.zeros_like(cam)
            
        return cam.cpu().numpy(), class_idx
        
    def remove_hooks(self):
        """
        Cleanup hooks to avoid memory leaks.
        """
        for handler in self.handlers:
            handler.remove()

def overlay_heatmap(img_pil, heatmap, alpha=0.4):
    """
    Overlays the 2D heatmap onto the PIL image using matplotlib colormaps.
    """
    # 1. Resize heatmap to match original image size
    img_w, img_h = img_pil.size
    
    # 2. Map 2D heatmap into RGB colormap (Jet)
    colormap = plt.colormaps.get_cmap('jet')
    heatmap_colored = colormap(heatmap)[:, :, :3] # Keep RGB, drop Alpha
    
    # Convert heatmap to PIL Image
    heatmap_img = Image.fromarray((heatmap_colored * 255).astype(np.uint8))
    heatmap_img = heatmap_img.resize((img_w, img_h), Image.Resampling.BILINEAR)
    
    # 3. Blend original image with colorized heatmap
    overlaid_img = Image.blend(img_pil.convert("RGB"), heatmap_img, alpha=alpha)
    return overlaid_img, heatmap_img

def get_gradcam_visualization(model, img_pil, transform, device=config.DEVICE):
    """
    Full pipeline to explain model prediction using Grad-CAM.
    Returns: Predicted Class ID, Prediction Confidence, and PIL Overlaid Image.
    """
    # Find last convolutional layer in ResNet-18
    # resnet18 architecture puts the last conv inside backbone.layer4[1].conv2
    # But layer4[-1] (the final residual block) is a robust hook target
    target_layer = model.backbone.layer4[-1]
    
    cam_extractor = GradCAM(model, target_layer)
    
    # Preprocess image
    input_tensor = transform(img_pil).unsqueeze(0).to(device)
    
    # Generate heatmap
    heatmap, pred_idx = cam_extractor.generate_heatmap(input_tensor)
    
    # Make sure we clean up hooks immediately
    cam_extractor.remove_hooks()
    
    # Run evaluation forward pass to get confidence
    model.eval()
    with torch.no_grad():
        output = model(input_tensor)
        probs = torch.softmax(output, dim=1)
        confidence = probs[0, pred_idx].item()
        
    # Overlay heatmap
    overlaid_img, heatmap_img = overlay_heatmap(img_pil, heatmap)
    
    return pred_idx, confidence, overlaid_img, heatmap_img

if __name__ == "__main__":
    # Test execution
    from src.model import get_model
    from src.dataset import get_transforms
    
    net = get_model(pretrained=False)
    _, test_transform = get_transforms()
    
    # Create a random image and run
    dummy_img = Image.fromarray(np.random.randint(0, 255, (256, 256, 3), dtype=np.uint8))
    pred_idx, conf, overlaid, heatmap_img = get_gradcam_visualization(net, dummy_img, test_transform)
    print(f"Test prediction class index: {pred_idx} with confidence: {conf*100:.2f}%")
    print(f"Overlaid image size: {overlaid.size}")
    print("Success! Grad-CAM is functional.")
