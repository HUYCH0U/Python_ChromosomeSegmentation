import os, glob, csv
import numpy as np
import cv2
import torch
import torch.nn as nn
import torchvision.models as models
import torchvision.transforms as transforms
from tqdm import tqdm
from collections import defaultdict
import gc     
import time   
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

DATA_ROOT = os.path.join(BASE_DIR, "input")
MODELS_DIR = os.path.join(BASE_DIR, "models")

MODEL_PATHS = {
    "unet": os.path.join(MODELS_DIR, "Classify_model1.0.pth"),
    "vit":  os.path.join(MODELS_DIR, "best_vit.pth"),
}

OUT_DIR = os.path.join(BASE_DIR, "output")

def _strip_module(sd):
    return {(k[7:] if k.startswith("module.") else k): v for k, v in sd.items()}

def _extract_state_dict(obj):
    if isinstance(obj, nn.Module):
        return _strip_module(obj.state_dict())
    if isinstance(obj, dict):
        for k in ("model","state_dict","model_state_dict","net","weights"):
            if k in obj and isinstance(obj[k], dict):
                return _strip_module(obj[k])
        return _strip_module(obj)
    return obj

def _detect_in_channels_from_sd(sd, keys):
    for k in keys:
        if k in sd:
            return int(sd[k].shape[1])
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

# Chuẩn hóa ImageNet (dùng cho ViT)
normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                 std=[0.229, 0.224, 0.225])

# Classes chuẩn
CLASSES = ["overlapping", "single", "touching"]
CLS_TO_IDX = {c: i for i, c in enumerate(CLASSES)}

# ===================== UTILITIES =====================
def canonical_cls(name: str) -> str:
    s = name.strip().lower()
    if s.startswith("overlap"): return "overlapping"
    if s.startswith("touch") or s.startswith("toch"): return "touching"
    return "single"

def collect_paths(root):
    exts = (".png",".jpg",".jpeg",".bmp",".tif",".tiff",".webp")
    items = []
    for sub in os.listdir(root):
        subdir = os.path.join(root, sub)
        if not os.path.isdir(subdir): continue
        cls = canonical_cls(sub)
        for ext in exts:
            for p in glob.glob(os.path.join(subdir, f"*{ext}")):
                items.append((p, cls))
    return items

def confusion_matrix(y_true, y_pred, ncls):
    cm = np.zeros((ncls, ncls), dtype=np.int64)
    for t, p in zip(y_true, y_pred):
        cm[t, p] += 1
    return cm

def pr_rc_f1_from_cm(cm):
    eps = 1e-12
    tp = np.diag(cm).astype(np.float64)
    fp = cm.sum(axis=0) - tp
    fn = cm.sum(axis=1) - tp
    prec = tp / np.maximum(tp + fp, eps)
    rec  = tp / np.maximum(tp + fn, eps)
    f1   = 2*prec*rec / np.maximum(prec+rec, eps)
    return prec, rec, f1

# ===================== PREPROCESSING =====================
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

# ===================== LOAD MODELS =====================
def load_classifier(path, device):
    ckpt = torch.load(path, map_location="cpu")
    classes = ckpt.get("classes", None) or ["overlapping","single","touching"]
    img_size = ckpt.get("img_size", None)
    arch = ckpt.get("arch", None)
    state = ckpt.get("model", None) or ckpt.get("state_dict", None) or ckpt

    clf, clf_type = None, None
    if clf is None:
        sd = state if isinstance(state, dict) else _extract_state_dict(state)
        in_ch = _detect_in_channels_from_sd(sd, [
            "encoder.inc.net.0.weight","inc.net.0.weight",
            "module.encoder.inc.net.0.weight","module.inc.net.0.weight"
        ])
        m = UNetClassifier(in_ch=in_ch, num_classes=len(classes))
        try: m.load_state_dict(state, strict=True)
        except: m.load_state_dict(_strip_module(state), strict=True)
        clf, clf_type = m, "unet"

    clf.to(device).eval()
    if img_size is None:
        img_size = 256
    clf._in_ch = in_ch if clf_type == "unet" else 3
    return clf, classes, img_size, clf_type

def load_unet(path):
    clf, classes, img_size, clf_type = load_classifier(path, device)
    in_ch = clf._in_ch
    prep_func = lambda img: prep_for_classifier(img, img_size, in_ch)
    return clf, classes, img_size, "unet", prep_func

def load_vit(path):
    model = models.vit_b_16(weights=None, num_classes=3)
    ckpt = torch.load(path, map_location="cpu")
    sd = _extract_state_dict(ckpt)
    model.load_state_dict(sd, strict=False)
    model.to(device).eval()
    prep_func = lambda img: prep_rgb_imagenet(img, 224)
    return model, CLASSES, 224, "vit", prep_func

# ===================== MAIN =====================
def main():
    import gc
    os.makedirs(OUT_DIR, exist_ok=True)

    # ===================== LOAD MODELS =====================
    loaded_models = {}
    for name, path in MODEL_PATHS.items():
        if not os.path.exists(path):
            print(f"Warning: Không tìm thấy {name}: {path}")
            continue
        try:
            if name == "unet":
                model, classes, size, _, prep_func = load_unet(path)
            elif name == "vit":
                model, classes, size, _, prep_func = load_vit(path)
            loaded_models[name] = {"model": model, "classes": classes, "size": size, "prep": prep_func}
            print(f"Loaded {name.upper()} - Input size: {size}")
        except Exception as e:
            print(f"Error: Lỗi load {name}: {e}")

    if not loaded_models:
        print("Không load được model nào!")
        return

    items = collect_paths(DATA_ROOT)
    if not items:
        print("Không tìm ảnh trong:", DATA_ROOT)
        return

    print(f"Tìm thấy {len(items):,} ảnh. Bắt đầu xử lý (tối ưu CPU)...")

    # ===================== KẾT QUẢ =====================
    results = defaultdict(list)
    y_true_idx = []
    y_pred_per_model = defaultdict(list)
    ensemble_probs = np.zeros((len(items), len(CLASSES)), dtype=np.float16)  # tiết kiệm RAM

    total = len(items)
    start_time = time.time()

    # ===================== VÒNG LẶP TỐI ƯU =====================
    with torch.no_grad():
        for idx in tqdm(range(total), desc="Predicting", unit="img", smoothing=0.1):
            p, true_cls_str = items[idx]
            img = cv2.imread(p)
            if img is None:
                continue

            t_idx = CLS_TO_IDX.get(true_cls_str)
            if t_idx is None:
                continue
            y_true_idx.append(t_idx)

            probs_per_model = {}
            for name, info in loaded_models.items():
                x = info["prep"](img).unsqueeze(0).to(device)
                logits = info["model"](x)
                prob = torch.softmax(logits, dim=1).cpu().numpy().astype(np.float16)  # giảm RAM
                pred_i = int(np.argmax(prob))
                conf = float(prob[0, pred_i])

                row = {
                    "image": os.path.abspath(p),
                    "true_label": true_cls_str,
                    "pred_label": info["classes"][pred_i],
                    "confidence": conf,
                }
                for i, c in enumerate(info["classes"]):
                    row[f"prob_{c}"] = float(prob[0, i])
                results[name].append(row)

                y_pred_per_model[name].append(pred_i)
                probs_per_model[name] = prob[0]

                # Giải phóng bộ nhớ ngay lập tức
                del x, logits, prob
                if device.type == "cuda":
                    torch.cuda.empty_cache()

            # Ensemble
            if probs_per_model:
                avg_prob = np.mean(list(probs_per_model.values()), axis=0)
                ensemble_probs[idx] = avg_prob

            # Giải phóng ảnh gốc
            del img
            gc.collect()  # cực kỳ quan trọng với dataset lớn

            # In tiến độ mỗi 1000 ảnh
            if (idx + 1) % 1000 == 0:
                elapsed = time.time() - start_time
                speed = (idx + 1) / elapsed
                eta = (total - idx - 1) / speed if speed > 0 else 0
                print(f" → Đã xử lý {idx+1:,}/{total:,} | "
                      f"Tốc độ: {speed:.1f} img/s | "
                      f"ETA: {eta/60:.1f} phút")

    print("Hoàn thành inference! Đang ghi file...")

    # ===================== GHI CSV DỰ ĐOÁN =====================
    for name, rows in results.items():
        out_path = os.path.join(OUT_DIR, f"{name}_predictions.csv")
        with open(out_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=["image","true_label","pred_label","confidence"] + [f"prob_{c}" for c in CLASSES])
            writer.writeheader()
            writer.writerows(rows)
        print(f"Đã lưu: {out_path} ({len(rows)} ảnh)")

    # Ensemble CSV
    ensemble_pred_idx = np.argmax(ensemble_probs[:len(y_true_idx)], axis=1)
    ensemble_rows = []
    for i in range(len(y_true_idx)):
        prob = ensemble_probs[i]
        pred_i = ensemble_pred_idx[i]
        row = {
            "image": os.path.abspath(items[i][0]),
            "true_label": items[i][1],
            "pred_label": CLASSES[pred_i],
            "confidence": float(np.max(prob)),
        }
        for j, c in enumerate(CLASSES):
            row[f"prob_{c}"] = float(prob[j])
        ensemble_rows.append(row)

    ens_path = os.path.join(OUT_DIR, "ensemble_predictions.csv")
    with open(ens_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["image","true_label","pred_label","confidence"] + [f"prob_{c}" for c in CLASSES])
        writer.writeheader()
        writer.writerows(ensemble_rows)
    print(f"ENSEMBLE saved: {ens_path}")

    # ===================== ĐÁNH GIÁ & BẢNG TỔNG HỢP =====================
    y_true_np = np.array(y_true_idx, dtype=np.int64)

    # Ghi confusion matrix + metrics
    for name in list(loaded_models.keys()) + ["ensemble"]:
        if name == "ensemble":
            y_pred_np = ensemble_pred_idx
            prefix = "ensemble"
        else:
            y_pred_np = np.array(y_pred_per_model[name], dtype=np.int64)
            prefix = name

        cm = confusion_matrix(y_true_np, y_pred_np, len(CLASSES))
        np.savetxt(os.path.join(OUT_DIR, f"{prefix}_confusion_matrix.csv"), cm, delimiter=",", fmt="%d",
                   header="," + ",".join([f"pred_{c}" for c in CLASSES]), comments="")

        acc = np.mean(y_true_np == y_pred_np)
        _, _, f1 = pr_rc_f1_from_cm(cm)
        macro_f1 = np.mean(f1)

        with open(os.path.join(OUT_DIR, f"{prefix}_metrics.txt"), "w", encoding="utf-8") as f:
            f.write(f"Samples: {len(y_true_np)}\nAccuracy: {acc:.5f}\nMacro-F1: {macro_f1:.5f}\n")
            for i, c in enumerate(CLASSES):
                f.write(f"{c}: F1 = {f1[i]:.5f}\n")

    # Bảng tổng hợp đẹp (đã tối ưu)
    print("\n" + "="*120)
    print("TỔNG HỢP KẾT QUẢ CUỐI CÙNG (16.500+ ảnh)")
    print("="*120)
    print(f"{'Model':<10} {'Accuracy':>10} {'Macro-F1':>10} {'F1-over':>10} {'F1-single':>10} {'F1-touch':>10} {'Images':>8}")
    print("-"*120)

    for name in list(loaded_models.keys()) + ["ensemble"]:
        if name == "ensemble":
            y_pred_np = ensemble_pred_idx
            acc = np.mean(y_true_np == y_pred_np)
            _, _, f1 = pr_rc_f1_from_cm(confusion_matrix(y_true_np, y_pred_np, len(CLASSES)))
            macro_f1 = np.mean(f1)
        else:
            y_pred_np = np.array(y_pred_per_model[name])
            acc = np.mean(y_true_np == y_pred_np)
            _, _, f1 = pr_rc_f1_from_cm(confusion_matrix(y_true_np, y_pred_np, len(CLASSES)))
            macro_f1 = np.mean(f1)

        f1_over = f1[0] if len(f1)>0 else 0
        f1_single = f1[1] if len(f1)>1 else 0
        f1_touch = f1[2] if len(f1)>2 else 0

        print(f"{name.upper():<10} {acc:10.5f} {macro_f1:10.5f} {f1_over:10.5f} {f1_single:10.5f} {f1_touch:10.5f} {len(y_true_np):8,}")

    total_time = time.time() - start_time
    print("-"*120)
    print(f"HOÀN TẤT! Tổng thời gian: {total_time/60:.1f} phút | "
          f"Tốc độ trung bình: {total/len(y_true_idx):.1f} ảnh/giây")
    print(f"Tất cả file đã lưu tại: {OUT_DIR}")
    print("Chúc mừng! Bạn đã xử lý thành công 16.500+ ảnh mà CPU vẫn mát")
    # ===================== BẢNG TỔNG HỢP SIÊU CHI TIẾT =====================
    import psutil
    import gc

    def count_parameters(model):
        return sum(p.numel() for p in model.parameters() if p.requires_grad) / 1e6

    def get_memory_usage():
        if torch.cuda.is_available():
            return torch.cuda.max_memory_allocated(device) / 1024**2  # MB
        else:
            process = psutil.Process()
            return process.memory_info().rss / 1024**2  # MB

    def measure_inference_time(model, prep_func, img_bgr, device, repeats=200):
        if img_bgr is None:
            return "-", "-"
        x = prep_func(img_bgr).unsqueeze(0).to(device)
        torch.cuda.reset_peak_memory_stats(device) if device.type == "cuda" else None

        # Warm-up
        with torch.no_grad():
            for _ in range(20):
                _ = model(x)
        if device.type == "cuda":
            torch.cuda.synchronize()

        start_time = time.time()
        with torch.no_grad():
            for _ in range(repeats):
                _ = model(x)
                if device.type == "cuda":
                    torch.cuda.synchronize()
        total_time = (time.time() - start_time) * 1000  # ms
        avg_time = total_time / repeats
        throughput = 1000 / avg_time  # img/s

        peak_mem = torch.cuda.max_memory_allocated(device) / 1024**2 if device.type == "cuda" else get_memory_usage()
        return f"{avg_time:.1f}", f"{throughput:.1f}", f"{peak_mem:.0f}"

    # Lấy ảnh mẫu
    sample_img = None
    if items:
        for path, _ in items:
            img = cv2.imread(path)
            if img is not None:
                sample_img = img
                break

    total_images = len(y_true_np)
    total_start_time = time.time()

    print("\n" + "="*130)
    print("BẢNG ĐÁNH GIÁ CHI TIẾT CÁC MÔ HÌNH - 2025")
    print("="*130)
    header = f"{'Model':<12} {'Acc':>6} {'MacroF1':>8} {'F1-over':>9} {'F1-sin':>8} {'F1-tou':>8} {'Params(M)':>10} {'Size':>6} {'Time(ms)':>9} {'Throughput':>10} {'Memory(MB)':>11} {'TotalTime(s)':>12}"
    print(header)
    print("-"*130)

    summary_lines = [
        "="*130,
        "BẢNG ĐÁNH GIÁ CHI TIẾT CÁC MÔ HÌNH - CHROMOSOME CLASSIFICATION",
        f"Thời gian chạy: {time.strftime('%Y-%m-%d %H:%M:%S')}",
        f"Số ảnh kiểm thử: {total_images}",
        f"Thiết bị: {device}",
        "="*130,
        header.replace('>', '').replace('<', ''),
        "-"*130
    ]

    best_acc = best_f1 = 0
    best_line = ""

    for name in list(loaded_models.keys()) + ["ensemble"]:
        if name == "ensemble":
            y_pred_np = ensemble_pred_idx
            acc = np.mean(y_true_np == y_pred_np)
            cm = confusion_matrix(y_true_np, y_pred_np, len(CLASSES))
            prec, rec, f1 = pr_rc_f1_from_cm(cm)
            macro_f1 = np.mean(f1)
            params = size_in = "-"
            time_ms = throughput = memory_mb = "-"
            total_t = 0.0
            if sample_img is not None and len(loaded_models) >= 2:
                for mname, info in loaded_models.items():
                    t, thr, mem = measure_inference_time(info["model"], info["prep"], sample_img, device)
                    total_t += float(t or 0)
                time_ms = f"{total_t:.1f}"
                throughput = f"{1000/total_t:.1f}"
                total_t_sec = total_t * total_images / 1000
                total_time_str = f"{total_t_sec:.1f}"
            else:
                total_time_str = "-"
        else:
            info = loaded_models[name]
            model = info["model"]
            y_pred_np = np.array(y_pred_per_model[name], dtype=np.int64)
            acc = np.mean(y_true_np == y_pred_np)
            cm = confusion_matrix(y_true_np, y_pred_np, len(CLASSES))
            prec, rec, f1 = pr_rc_f1_from_cm(cm)
            macro_f1 = np.mean(f1)

            params = f"{count_parameters(model):.2f}"
            size_in = info["size"]

            if sample_img is not None:
                time_ms, throughput, memory_mb = measure_inference_time(model, info["prep"], sample_img, device)
                total_t_sec = float(time_ms) * total_images / 1000
                total_time_str = f"{total_t_sec:.1f}"
            else:
                time_ms = throughput = memory_mb = total_time_str = "-"

        f1_over  = f1[CLASSES.index("overlapping")]  if "overlapping"  in CLASSES else 0.0
        f1_single = f1[CLASSES.index("single")]       if "single"       in CLASSES else 0.0
        f1_touch  = f1[CLASSES.index("touching")]     if "touching"     in CLASSES else 0.0

        line = f"{name.upper():<12} {acc:6.4f} {macro_f1:8.4f} {f1_over:9.4f} {f1_single:8.4f} {f1_touch:8.4f} " \
               f"{params:>10} {size_in:>6} {time_ms:>9} {throughput:>10} {memory_mb:>11} {total_time_str:>12}"

        print(line)
        summary_lines.append(line.lstrip())

        if acc > best_acc or (acc == best_acc and macro_f1 > best_f1):
            best_acc = acc
            best_f1 = macro_f1
            best_line = line

    print("-"*130)
    print(f"Best model → {best_line}")
    print("="*130)

    # Ghi ra file đầy đủ
    summary_path = os.path.join(OUT_DIR, "FINAL_MODEL_COMPARISON_DETAILED.txt")
    with open(summary_path, "w", encoding="utf-8") as f:
        f.write("\n".join(summary_lines) + "\n")
        f.write("-"*130 + "\n")
        f.write(f"Best model → {best_line}\n")
        f.write(f"Thời gian hoàn thành: {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
    print(f"Đã lưu bảng siêu chi tiết → {summary_path}")

    total_end_time = time.time()
    print(f"Hoàn thành đánh giá {total_images} ảnh trong {total_end_time - total_start_time:.1f}s")
    # =====================================================================
    print("Done. Tất cả file nằm trong thư mục output")

if __name__ == "__main__":
    main()