import os
import glob
import cv2
import numpy as np
import torch
import torch.nn as nn
import torchvision.models as models
import torchvision.transforms as transforms

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
INPUT_DIR = os.path.join(BASE_DIR, "input_cluster")
OUT_DIR = os.path.join(BASE_DIR, "output")
os.makedirs(OUT_DIR, exist_ok=True)

MODELS_DIR = os.path.join(BASE_DIR, "models")

MODEL_PATHS = {
    "unet": os.path.join(MODELS_DIR, "Classify_model1.0.pth"),
    "vit":  os.path.join(MODELS_DIR, "best_vit.pth"),
}

CLASSES = ["overlapping", "single", "touching"]

CLASSES = ["overlapping", "single", "touching"]

def _strip_module(sd):
    return {(k[7:] if k.startswith("module.") else k): v for k, v in sd.items()}

def _extract_state_dict(obj):
    if isinstance(obj, nn.Module): return _strip_module(obj.state_dict())
    if isinstance(obj, dict):
        for k in ("model","state_dict","model_state_dict","net","weights"):
            if k in obj and isinstance(obj[k], dict): return _strip_module(obj[k])
        return _strip_module(obj)
    return obj

def _detect_in_channels_from_sd(sd, keys):
    for k in keys:
        if k in sd: return int(sd[k].shape[1])
    for k,v in sd.items():
        if isinstance(v, torch.Tensor) and v.ndim==4 and v.shape[2]==3 and v.shape[3]==3:
            return int(v.shape[1])
    return 1

class _ClsDoubleConv(nn.Module):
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
    def forward(self, x): return self.net(x)

class _ClsDown(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.pool = nn.MaxPool2d(2)
        self.block = _ClsDoubleConv(in_ch, out_ch)
    def forward(self, x): return self.block(self.pool(x))

class UNetEncoder(nn.Module):
    def __init__(self, in_ch=1, base=64):
        super().__init__()
        self.inc   = _ClsDoubleConv(in_ch, base)
        self.down1 = _ClsDown(base,   base*2)
        self.down2 = _ClsDown(base*2, base*4)
        self.down3 = _ClsDown(base*4, base*8)
        self.down4 = _ClsDown(base*8, base*16)
    def forward(self, x):
        x1=self.inc(x); x2=self.down1(x1); x3=self.down2(x2); x4=self.down3(x3); x5=self.down4(x4)
        return x5

class UNetClassifier(nn.Module):
    def __init__(self, in_ch=1, num_classes=3):
        super().__init__()
        self.encoder = UNetEncoder(in_ch)
        self.pool    = nn.AdaptiveAvgPool2d((1,1))
        self.dropout = nn.Dropout(0.5)
        self.fc      = nn.Linear(1024, num_classes)
    def forward(self, x):
        x = self.encoder(x); x = self.pool(x); x = torch.flatten(x,1); x = self.dropout(x)
        return self.fc(x)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])

# ================= HÀM XỬ LÝ ẢNH =================
def letterbox_gray(img_gray, side):
    h, w = img_gray.shape[:2]
    s = side / max(h, w)
    nh, nw = int(round(h*s)), int(round(w*s))
    im = cv2.resize(img_gray, (nw, nh), interpolation=cv2.INTER_AREA if s<1 else cv2.INTER_LINEAR)
    canvas = np.zeros((side, side), dtype=im.dtype)
    y0 = (side-nh)//2; x0 = (side-nw)//2
    canvas[y0:y0+nh, x0:x0+nw] = im
    return canvas

def prep_rgb_imagenet(img_bgr, size):
    rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    img = cv2.resize(rgb, (size, size), interpolation=cv2.INTER_LINEAR)
    x = torch.from_numpy(img).float().permute(2, 0, 1) / 255.0
    x = normalize(x)
    return x

def prep_for_classifier(img_bgr, img_size, in_ch):
    rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    if in_ch == 3:
        return prep_rgb_imagenet(img_bgr, img_size)
    else:
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        ximg = letterbox_gray(gray, img_size)
        x = torch.from_numpy(ximg).float().unsqueeze(0)/255.0
        x = (x - 0.5) / 0.5
        return x

def load_unet(path):
    ckpt = torch.load(path, map_location="cpu")
    state = ckpt.get("model", None) or ckpt.get("state_dict", None) or ckpt
    sd = state if isinstance(state, dict) else _extract_state_dict(state)
    in_ch = _detect_in_channels_from_sd(sd, ["encoder.inc.net.0.weight","inc.net.0.weight","module.encoder.inc.net.0.weight"])
    
    model = UNetClassifier(in_ch=in_ch, num_classes=3)
    try: model.load_state_dict(state, strict=True)
    except: model.load_state_dict(_strip_module(state), strict=True)
    
    model.to(device).eval()
    img_size = ckpt.get("img_size", 256)
    prep_func = lambda img: prep_for_classifier(img, img_size, in_ch)
    return model, prep_func

def load_vit(path):
    model = models.vit_b_16(weights=None, num_classes=3)
    ckpt = torch.load(path, map_location="cpu")
    model.load_state_dict(_extract_state_dict(ckpt), strict=False)
    model.to(device).eval()
    prep_func = lambda img: prep_rgb_imagenet(img, 224)
    return model, prep_func

def draw_result(img_bgr, filename, ens_label, ens_conf, detailed_stats):
    """
    Hàm vẽ kết quả chi tiết lên ảnh.
    - img_bgr: Ảnh gốc
    - filename: Tên file
    - ens_label: Nhãn dự đoán cuối cùng (Ensemble)
    - ens_conf: Độ tin cậy tổng hợp
    - detailed_stats: Dictionary chứa xác suất chi tiết của từng model
      Format: {'unet': [p1, p2, p3], 'vit': [p1, p2, p3], ...}
    """
    display_h = 750  
    h, w = img_bgr.shape[:2]
    scale = display_h / h
    display_w = int(w * scale)
    resized_img = cv2.resize(img_bgr, (display_w, display_h), interpolation=cv2.INTER_LINEAR)

    panel_w = 550 
    bg_color = (35, 35, 35) 
    final_img = np.full((display_h, display_w + panel_w, 3), bg_color, dtype=np.uint8)
    
    final_img[:, :display_w] = resized_img
    cv2.line(final_img, (display_w, 0), (display_w, display_h), (80, 80, 80), 2)

    font = cv2.FONT_HERSHEY_SIMPLEX
    x_start = display_w + 20
    y_curr = 40
    white = (220, 220, 220)
    green = (100, 255, 100)
    yellow = (0, 200, 255)
    gray = (150, 150, 150)
    red = (100, 100, 255)

    cv2.putText(final_img, "FILENAME:", (x_start, y_curr), font, 0.5, gray, 1, cv2.LINE_AA)
    y_curr += 25
    display_name = filename if len(filename) < 30 else filename[:27] + "..."
    cv2.putText(final_img, display_name, (x_start, y_curr), font, 0.7, white, 1, cv2.LINE_AA)
    
    y_curr += 30
    cv2.line(final_img, (x_start, y_curr), (display_w + panel_w - 20, y_curr), (80, 80, 80), 1)
    y_curr += 30

    cv2.putText(final_img, "FINAL PREDICTION:", (x_start, y_curr), font, 0.5, gray, 1, cv2.LINE_AA)
    y_curr += 35
    cv2.putText(final_img, ens_label.upper(), (x_start, y_curr), font, 1.2, green, 2, cv2.LINE_AA)
    y_curr += 25
    
    bar_w_total = 350
    cv2.rectangle(final_img, (x_start, y_curr), (x_start + bar_w_total, y_curr + 12), (60, 60, 60), -1)
    cv2.rectangle(final_img, (x_start, y_curr), (x_start + int(bar_w_total * ens_conf), y_curr + 12), green, -1)
    cv2.putText(final_img, f"{ens_conf:.1%}", (x_start + bar_w_total + 10, y_curr + 10), font, 0.5, white, 1, cv2.LINE_AA)

    y_curr += 40
    cv2.line(final_img, (x_start, y_curr), (display_w + panel_w - 20, y_curr), (80, 80, 80), 1)
    y_curr += 30

    cv2.putText(final_img, "DETAILED PROBABILITIES:", (x_start, y_curr), font, 0.5, gray, 1, cv2.LINE_AA)
    y_curr += 10

    for model_name, probs in detailed_stats.items():
        y_curr += 35
        cv2.putText(final_img, f"> {model_name.upper()}", (x_start, y_curr), font, 0.65, yellow, 2, cv2.LINE_AA)
        y_curr += 15
        
        for i, cls_name in enumerate(CLASSES):
            prob_val = probs[i]
            y_curr += 22
            
            txt = f"{cls_name.capitalize()}"
            cv2.putText(final_img, txt, (x_start + 20, y_curr), font, 0.5, white, 1, cv2.LINE_AA)
            
            pct_txt = f"{prob_val:.1%}"
            color_pct = green if prob_val > 0.5 else white
            cv2.putText(final_img, pct_txt, (x_start + 140, y_curr), font, 0.5, color_pct, 1, cv2.LINE_AA)
            
            bar_x = x_start + 210
            bar_w_max = 200
            cv2.rectangle(final_img, (bar_x, y_curr - 8), (bar_x + bar_w_max, y_curr), (60, 60, 60), -1)
            cv2.rectangle(final_img, (bar_x, y_curr - 8), (bar_x + int(bar_w_max * prob_val), y_curr), color_pct, -1)

        y_curr += 15 

    return final_img

def main():
    print(f"Đang load models trên thiết bị: {device}...")
    
    loaded_models = {}
    
    if os.path.exists(MODEL_PATHS["unet"]):
        try:
            m, p = load_unet(MODEL_PATHS["unet"])
            loaded_models["unet"] = {"model": m, "prep": p}
            print("Đã Loaded UNet")
        except Exception as e: print(f"Lỗi load UNet: {e}")
            
    if os.path.exists(MODEL_PATHS["vit"]):
        try:
            m, p = load_vit(MODEL_PATHS["vit"])
            loaded_models["vit"] = {"model": m, "prep": p}
            print("Đã Loaded ViT")
        except Exception as e: print(f"Lỗi load ViT: {e}")

    if not loaded_models:
        print("Không load được model nào!")
        return

    image_paths = []
    for ext in ["*.jpg", "*.png", "*.jpeg", "*.bmp", "*.tif", "*.tiff"]:
        image_paths.extend(glob.glob(os.path.join(INPUT_DIR, ext)))
    
    if not image_paths:
        print("Thư mục input trống!")
        return
        
    total_imgs = len(image_paths)
    print(f"Tìm thấy {total_imgs} ảnh. Đang xử lý và lưu ảnh kết quả...")
    print("-" * 50)

    with torch.no_grad():
        for idx, img_path in enumerate(image_paths, 1):
            img_bgr = cv2.imread(img_path)
            if img_bgr is None:
                print(f"[Warn] Không đọc được: {img_path}")
                continue

            probs_list = []
            detailed_stats = {}

            for name, info in loaded_models.items():
                x = info["prep"](img_bgr).unsqueeze(0).to(device)
                logits = info["model"](x)
                
                prob = torch.softmax(logits, dim=1).cpu().numpy()[0]
                
                probs_list.append(prob)
                
                detailed_stats[name] = prob 

            if probs_list:
                avg_prob = np.mean(probs_list, axis=0)
                ens_idx = np.argmax(avg_prob)
                ens_conf = avg_prob[ens_idx]
                ens_label = CLASSES[ens_idx]
                
                detailed_stats["Average"] = avg_prob
            else:
                ens_label = "Error"
                ens_conf = 0.0

            final_img = draw_result(
                img_bgr, 
                os.path.basename(img_path), 
                ens_label, 
                ens_conf, 
                detailed_stats 
            )

            base_name = os.path.splitext(os.path.basename(img_path))[0]
            save_path = os.path.join(OUT_DIR, f"{base_name}_result.png")
            cv2.imwrite(save_path, final_img)
            
            print(f"[{idx}/{total_imgs}] {base_name} -> {ens_label.upper()} ({ens_conf:.1%}) | Đã lưu")

    print("-" * 50)

if __name__ == "__main__":
    main()