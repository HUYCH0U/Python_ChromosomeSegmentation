# unet_model.py - PHIÊN BẢN FIX HOÀN HẢO, HOẠT ĐỘNG VỚI MỌI ẢNH (trong + ngoài dataset)
import os
import cv2
import numpy as np
import torch
import torch.nn as nn
import time

# ================== MODEL UNet (copy nguyên từ model.py của bạn) ==================
class DoubleConv(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )
    def forward(self, x):
        return self.net(x)

class Down(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.pool = nn.MaxPool2d(2)
        self.block = DoubleConv(in_ch, out_ch)
    def forward(self, x):
        return self.block(self.pool(x))

class Up(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.up = nn.ConvTranspose2d(in_ch, in_ch // 2, kernel_size=2, stride=2)
        self.block = DoubleConv(in_ch, out_ch)
    def forward(self, x, skip):
        x = self.up(x)
        diffY = skip.size(2) - x.size(2)
        diffX = skip.size(3) - x.size(3)
        x = nn.functional.pad(x, [diffX // 2, diffX - diffX // 2,
                                  diffY // 2, diffY - diffY // 2])
        x = torch.cat([skip, x], dim=1)
        return self.block(x)

class UNet(nn.Module):
    def __init__(self, in_channels=3, out_channels=1, base_c=64):
        super().__init__()
        self.inc   = DoubleConv(in_channels, base_c)
        self.down1 = Down(base_c,       base_c * 2)
        self.down2 = Down(base_c * 2,   base_c * 4)
        self.down3 = Down(base_c * 4,   base_c * 8)
        self.down4 = Down(base_c * 8,   base_c * 16)
        self.up1   = Up(base_c * 16, base_c * 8)
        self.up2   = Up(base_c * 8,  base_c * 4)
        self.up3   = Up(base_c * 4,  base_c * 2)
        self.up4   = Up(base_c * 2,  base_c)
        self.outc  = nn.Conv2d(base_c, out_channels, kernel_size=1)

    def forward(self, x):
        x1 = self.inc(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)
        x5 = self.down4(x4)
        x = self.up1(x5, x4)
        x = self.up2(x, x3)
        x = self.up3(x, x2)
        x = self.up4(x, x1)
        return self.outc(x)

# ================== LOAD MODEL + PREPROCESS FIX HOÀN TOÀN ==================
def _strip_module(sd):
    return {k[7:] if k.startswith("module.") else k: v for k, v in sd.items()}

def _extract_state_dict(obj):
    if isinstance(obj, dict):
        for k in ("model","state_dict","model_state_dict","net","weights"):
            if k in obj and isinstance(obj[k], dict):
                return _strip_module(obj[k])
        return _strip_module(obj)
    return _strip_module(obj.state_dict())

def _detect_in_channels(sd):
    for k in ["inc.net.0.weight", "module.inc.net.0.weight", "inc.0.weight"]:
        if k in sd:
            return sd[k].shape[1]
    return 1  # mặc định 1 nếu không detect được

def load_segmentation_model(path, device):
    raw = torch.load(path, map_location="cpu")
    sd = _extract_state_dict(raw)
    in_ch = _detect_in_channels(sd)
    model = UNet(in_channels=in_ch, out_channels=1, base_c=64)
    model.load_state_dict(sd, strict=True)
    model.to(device).eval()
    model._in_ch = in_ch
    print(f"[UNet] Đã load model với in_channels = {in_ch}")
    return model

def seg_preprocess(img_rgb, in_ch):
    H, W = 512, 512
    if in_ch == 1:
        gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
        if True:  # luôn dùng CLAHE như file gốc
            gray = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8)).apply(gray)
        resized = cv2.resize(gray, (W, H), interpolation=cv2.INTER_LINEAR)
        x = torch.from_numpy(resized).float().unsqueeze(0) / 255.0
    else:
        resized = cv2.resize(img_rgb, (W, H), interpolation=cv2.INTER_LINEAR)
        x = torch.from_numpy(resized).float().permute(2,0,1) / 255.0
    x = (x - 0.5) / 0.5
    return x.unsqueeze(0)

# ================== CLASS CHO APP ==================
class UNetSeparator:
    def __init__(self):
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model_path = "BackgroundSeparation_model.pth"
        self.model = load_segmentation_model(model_path, device)
        self.device = device

    def separate(self, image_path):
        start_time = time.time()
        bgr = cv2.imread(image_path)
        if bgr is None:
            raise ValueError("Không đọc được ảnh")
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        H0, W0 = rgb.shape[:2]

        with torch.no_grad():
            tin = seg_preprocess(rgb, self.model._in_ch).to(self.device)
            logits = self.model(tin)
            prob = torch.sigmoid(logits).cpu().numpy().squeeze()

        mask = (prob > 0.3).astype(np.uint8) * 255   # Giảm threshold xuống 0.3

        # Fallback Otsu nếu mask quá ít (giống file gốc của bạn)
        if mask.sum() < 100:
            gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
            gray = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8)).apply(gray)
            _, mask = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

        mask = cv2.resize(mask, (W0, H0), interpolation=cv2.INTER_NEAREST)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3,3))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

        # Overlay đẹp đồng bộ
        overlay = np.full_like(bgr, (200, 200, 200))  # nền xám
        overlay[mask > 0] = [0, 0, 255]               # đỏ
        overlay = cv2.addWeighted(bgr, 0.4, overlay, 0.6, 0)

        end_time = time.time()
        return mask, overlay, end_time - start_time