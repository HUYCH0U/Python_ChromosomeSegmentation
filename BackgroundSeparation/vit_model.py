import os
import torch
import numpy as np
from PIL import Image
import segmentation_models_pytorch as smp
from torchvision import transforms
import cv2
import time

# ==== Cấu hình ====
IMG_SIZE = 512
THRESHOLD = 0.5
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {DEVICE}")
# ==== Model ====
def get_vit_unet_model(img_channels=3, num_classes=1):
    model = smp.Unet(
        encoder_name="mit_b5",
        encoder_weights=None,
        in_channels=img_channels,
        classes=num_classes
    )
    return model
# ==== Load model ====
def load_model(checkpoint_path):
    """Load model từ checkpoint"""
    print("Loading model...")
    model = get_vit_unet_model(img_channels=3, num_classes=1)
  
    # Load checkpoint
    checkpoint = torch.load(checkpoint_path, map_location=DEVICE)
  
    # Xử lý state_dict
    if isinstance(checkpoint, dict) and 'state_dict' in checkpoint:
        state_dict = checkpoint['state_dict']
    else:
        state_dict = checkpoint
  
    # Load state_dict vào model
    model.load_state_dict(state_dict)
    model.to(DEVICE)
    model.eval()
  
    print("Model loaded successfully!")
    return model
# ==== Preprocessing ====
def preprocess_image(image_path, img_size=512):
    """Tiền xử lý ảnh đầu vào"""
    image = Image.open(image_path).convert('RGB')
    original_size = image.size
  
    transform = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
  
    image_tensor = transform(image).unsqueeze(0)
    return image_tensor, original_size, image
def postprocess_mask(mask_tensor, original_size, threshold=0.5):
    """Hậu xử lý mask"""
    mask = torch.sigmoid(mask_tensor).squeeze().cpu().numpy()
    mask = (mask > threshold).astype(np.uint8) * 255
  
    mask_pil = Image.fromarray(mask)
    mask_pil = mask_pil.resize(original_size, Image.Resampling.LANCZOS)
  
    return mask_pil

# Wrapper class
class ViTSeparator:
    def __init__(self):
        checkpoint_path = "vit_unet_chromosome.pth"
        self.model = load_model(checkpoint_path)
    
    def separate(self, image_path):
        start_time = time.time()
        image_tensor, original_size, original_image = preprocess_image(image_path, IMG_SIZE)
        image_tensor = image_tensor.to(DEVICE)
        
        with torch.no_grad():
            output = self.model(image_tensor)
        
        mask_pil = postprocess_mask(output, original_size, THRESHOLD)
        mask = np.array(mask_pil)
        
        end_time = time.time()
        
        # Overlay
        original_np = np.array(original_image)
        overlay_np = original_np.copy()
        overlay_np[mask > 0] = [255, 0, 0]  # Red overlay
        alpha = 0.5
        overlay = cv2.addWeighted(original_np, 1 - alpha, overlay_np, alpha, 0)
        overlay = cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR)
        
        return mask, overlay, end_time - start_time