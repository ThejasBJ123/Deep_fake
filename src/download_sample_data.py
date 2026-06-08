import os
import random
import numpy as np
from PIL import Image, ImageDraw
import sys

# Import config
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src import config

def generate_synthetic_face(is_fake=False):
    """
    Generates a synthetic face-like image.
    If is_fake is True, injects simulated GAN artifacts (e.g., color banding, asymmetric features, noise block).
    """
    # 1. Create base image
    img = Image.new("RGB", (256, 256), color=(240, 240, 240))
    draw = ImageDraw.Draw(img)
    
    # 2. Draw a face background (gradient-like background or plain skin tone)
    skin_colors = [
        (255, 224, 189), (255, 205, 148), (234, 192, 134), 
        (255, 220, 178), (224, 172, 105), (198, 134, 66)
    ]
    skin_color = random.choice(skin_colors)
    
    # Draw face oval
    draw.ellipse([40, 40, 216, 216], fill=skin_color, outline=(180, 140, 100))
    
    # Draw eyes
    eye_y = 100
    eye_size = 15
    eye_color = (random.randint(50, 150), random.randint(100, 200), random.randint(150, 255))
    
    left_eye_center = (95, eye_y)
    right_eye_center = (160, eye_y)
    
    # Left eye
    draw.ellipse([left_eye_center[0] - eye_size, left_eye_center[1] - eye_size,
                  left_eye_center[0] + eye_size, left_eye_center[1] + eye_size], 
                 fill=(255, 255, 255), outline=(0, 0, 0))
    draw.ellipse([left_eye_center[0] - 6, left_eye_center[1] - 6,
                  left_eye_center[0] + 6, left_eye_center[1] + 6], 
                 fill=eye_color)
    
    # Right eye
    if is_fake and random.random() > 0.5:
        # Fake artifact: Asymmetric/distorted right eye (size, position, or color mismatch)
        right_eye_size = eye_size + random.choice([-8, 8])
        right_eye_y = eye_y + random.randint(-10, 10)
        right_eye_color = (random.randint(150, 255), random.randint(50, 150), random.randint(50, 150))
    else:
        right_eye_size = eye_size
        right_eye_y = eye_y
        right_eye_color = eye_color
        
    draw.ellipse([right_eye_center[0] - right_eye_size, right_eye_y - right_eye_size,
                  right_eye_center[0] + right_eye_size, right_eye_y + right_eye_size], 
                 fill=(255, 255, 255), outline=(0, 0, 0))
    draw.ellipse([right_eye_center[0] - 6, right_eye_y - 6,
                  right_eye_center[0] + 6, right_eye_y + 6], 
                 fill=right_eye_color)
    
    # Draw mouth
    mouth_y = 170
    draw.chord([80, mouth_y - 15, 176, mouth_y + 15], start=0, end=180, fill=(200, 50, 50))
    
    # Convert to numpy array for noise injection
    img_arr = np.array(img)
    
    # 3. Add DeepFake specific artifacts if is_fake
    if is_fake:
        # Type of artifact
        artifact_type = random.choice(["noise_block", "checkerboard", "color_banding"])
        
        if artifact_type == "noise_block":
            # Add a localized high-frequency noise block (common in copy-paste fakes)
            x_start = random.randint(50, 180)
            y_start = random.randint(50, 180)
            h, w = 30, 30
            noise = np.random.randint(0, 256, (h, w, 3), dtype=np.uint8)
            img_arr[y_start:y_start+h, x_start:x_start+w] = noise
            
        elif artifact_type == "checkerboard":
            # Add a grid/checkerboard overlay simulating GAN upsampling artifacts
            x_start = random.randint(60, 170)
            y_start = random.randint(110, 200)
            h, w = 40, 40
            for i in range(h):
                for j in range(w):
                    if (i + j) % 2 == 0:
                        img_arr[y_start + i, x_start + j] = [0, 0, 255] # Blue grid artifact
                        
        elif artifact_type == "color_banding":
            # Add color banding on a region
            x_start = random.randint(40, 150)
            y_start = random.randint(40, 150)
            h, w = 40, 40
            img_arr[y_start:y_start+h, x_start:x_start+w, 0] = (img_arr[y_start:y_start+h, x_start:x_start+w, 0] * 1.5).clip(0, 255)
            img_arr[y_start:y_start+h, x_start:x_start+w, 1] = (img_arr[y_start:y_start+h, x_start:x_start+w, 1] * 0.5).clip(0, 255)
            
    # Convert back to PIL image
    img = Image.fromarray(img_arr)
    return img

def create_dataset():
    """
    Creates real/fake folders and generates sample images.
    """
    real_dir = config.RAW_DIRS["real"]
    fake_dir = config.RAW_DIRS["fake"]
    
    os.makedirs(real_dir, exist_ok=True)
    os.makedirs(fake_dir, exist_ok=True)
    
    # Check if we already have sufficient images
    num_existing_real = len([f for f in os.listdir(real_dir) if f.endswith(('.jpg', '.png', '.jpeg'))]) if os.path.exists(real_dir) else 0
    num_existing_fake = len([f for f in os.listdir(fake_dir) if f.endswith(('.jpg', '.png', '.jpeg'))]) if os.path.exists(fake_dir) else 0
    
    if num_existing_real >= 100 and num_existing_fake >= 100:
        print(f"Found existing dataset. Real: {num_existing_real}, Fake: {num_existing_fake}. Skipping generation.")
        return
        
    print("Generating synthetic face dataset for DeepFake Identification...")
    num_samples = 150
    
    # Generate Real Images
    for i in range(num_samples):
        img = generate_synthetic_face(is_fake=False)
        img.save(os.path.join(real_dir, f"real_{i:04d}.png"))
        
    # Generate Fake Images
    for i in range(num_samples):
        img = generate_synthetic_face(is_fake=True)
        img.save(os.path.join(fake_dir, f"fake_{i:04d}.png"))
        
    print(f"Successfully generated {num_samples} Real images in: {real_dir}")
    print(f"Successfully generated {num_samples} Fake images in: {fake_dir}")

if __name__ == "__main__":
    create_dataset()
