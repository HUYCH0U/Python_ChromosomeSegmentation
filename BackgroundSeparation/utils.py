import os
import cv2
import numpy as np
from tkinter import filedialog, messagebox
import tkinter as tk
from PIL import Image, ImageTk

def save_results(output_dir, img_name, model_name, mask, overlay):
    sub_dir = os.path.join(output_dir, img_name)
    os.makedirs(sub_dir, exist_ok=True)
    
    model_names = {
        "HRNet": "1_HRNet+OCR",
        "Swin": "2_SwinTransformer", 
        "UNet": "3_UNet",
        "ViT": "4_VisionTransformer"
    }
    prefix = model_names.get(model_name, model_name)
    
    cv2.imwrite(os.path.join(sub_dir, f"{prefix}_mask.png"), mask)
    cv2.imwrite(os.path.join(sub_dir, f"{prefix}_overlay.png"), overlay)

def display_preview(canvas, img_np, size=(260, 260)):
    canvas.delete("all")
    
    if img_np is None or img_np.size == 0:
        canvas.create_text(size[0]//2, size[1]//2, text="No Image", fill="gray", font=("Helvetica", 12))
        return

    try:
        if len(img_np.shape) == 2:  
            img_rgb = cv2.cvtColor(img_np, cv2.COLOR_GRAY2RGB)
        elif img_np.shape[2] == 3:
            img_rgb = cv2.cvtColor(img_np, cv2.COLOR_BGR2RGB)
        elif img_np.shape[2] == 4: 
            img_rgb = cv2.cvtColor(img_np, cv2.COLOR_BGRA2RGB)
        else:
            img_rgb = img_np

        pil_img = Image.fromarray(img_rgb)

        pil_img.thumbnail(size, Image.LANCZOS) 

        background = Image.new("RGB", size, (245, 245, 245)) 
        offset = ((size[0] - pil_img.width) // 2, (size[1] - pil_img.height) // 2)
        background.paste(pil_img, offset)

        photo = ImageTk.PhotoImage(background)
        canvas.create_image(size[0]//2, size[1]//2, image=photo)
        canvas.image = photo 

    except Exception as e:
        canvas.create_text(size[0]//2, size[1]//2, text="Error", fill="red", font=("Helvetica", 10))
        print(f"Display error: {e}")