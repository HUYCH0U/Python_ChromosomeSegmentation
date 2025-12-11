
import os
import time
import cv2
import numpy as np
from datetime import datetime
from utils import save_results
from hrnet_model import HRNetSeparator
from swin_model import SwinSeparator
from unet_model import UNetSeparator
from vit_model import ViTSeparator

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
INPUT_DIR = os.path.join(BASE_DIR, "input")
OUTPUT_DIR = os.path.join(BASE_DIR, "output")
os.makedirs(OUTPUT_DIR, exist_ok=True)

print("Đang khởi tạo 4 model chuyên sâu...")
hrnet = HRNetSeparator()
swin = SwinSeparator()
unet = UNetSeparator()
vit = ViTSeparator()
print("Tất cả model đã sẵn sàng!\n")

MODELS = {
    "HRNet": ("HRNet+OCR", hrnet),
    "Swin": ("Swin Transformer", swin),
    "UNet": ("UNet", unet),
    "ViT": ("Vision Transformer", vit)
}

def process_folder(input_path):
    if input_path.endswith(".txt"):
        with open(input_path, "r", encoding="utf-8") as f:
            paths = [line.strip() for line in f if line.strip()]
    else:
        paths = []
        for root, _, files in os.walk(input_path):
            for f in files:
                if f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff')):
                    paths.append(os.path.join(root, f))

    if not paths:
        print("Không tìm thấy ảnh nào!")
        return

    print(f"Tìm thấy {len(paths)} ảnh. Bắt đầu xử lý...\n")
    total_start = time.time()

    processed_data = []

    for idx, path in enumerate(paths):
        img_name = os.path.splitext(os.path.basename(path))[0]
        img_folder = os.path.join(OUTPUT_DIR, img_name)
        os.makedirs(img_folder, exist_ok=True)

        orig = cv2.imread(path)
        if orig is None:
            print(f"[{idx+1}] Không đọc được: {path}")
            continue
        h, w = orig.shape[:2]

        print(f"[{idx+1}/{len(paths)}] {os.path.basename(path)} ({w}×{h})")

        perf_details = {}
        results = {}

        for key, (pretty, model) in MODELS.items():
            start = time.time()
            try:
                mask, overlay, _ = model.separate(path)
                t = time.time() - start
                fps = 1/t if t > 0 else 0
                fg_pixels = np.sum(mask > 0)
                ratio = (fg_pixels / mask.size) * 100

                perf_details[key] = {
                    'time': t,
                    'fps': fps,
                    'fg_pixels': fg_pixels,
                    'ratio': ratio
                }
                save_results(OUTPUT_DIR, img_name, key, mask, overlay)
                results[key] = (mask, overlay)
                print(f"  {pretty}: {t:.3f}s ({fps:.1f} FPS) | NST: {ratio:.2f}%")
            except Exception as e:
                print(f"  {pretty}: LỖI → {e}")
                perf_details[key] = {'time': 0, 'fps': 0, 'fg_pixels': 0, 'ratio': 0}

        valid = {k: v['time'] for k, v in perf_details.items() if v['time'] > 0}
        best = min(valid, key=valid.get) if valid else "None"

        processed_data.append({
            'name': os.path.basename(path),
            'orig_size': (h, w),
            'perf': perf_details,
            'folder': img_folder,
            'best_model': best
        })

        if (idx + 1) % 50 == 0 or idx == len(paths) - 1:
            elapsed = time.time() - total_start
            speed = (idx + 1) / elapsed
            print(f"\nĐÃ XỬ LÝ {idx+1}/{len(paths)} ảnh | "
                  f"Tốc độ: {speed:.2f} ảnh/giây | "
                  f"Thời gian đã chạy: {elapsed:.1f}s\n")

    total_time = time.time() - total_start
    print(f"\nHOÀN TẤT {len(paths)} ảnh trong {total_time:.2f}s")
    generate_report(processed_data, total_time)

def generate_report(data, total_time):
    if not data:
        return

    import numpy as np
    stats = {"HRNet": [], "Swin": [], "UNet": [], "ViT": []}
    ratios = {"HRNet": [], "Swin": [], "UNet": [], "ViT": []}

    for item in data:
        for k in stats:
            p = item['perf'][k]
            if p['time'] > 0:
                stats[k].append(p['time'])
                ratios[k].append(p['ratio'])

    report = []
    report.append("="*80)
    report.append("BÁO CÁO HIỆU SUẤT CHI TIẾT - 4 MODEL TÁCH NỀN NHIỄM SẮC THỂ")
    report.append(f"Thời gian: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    report.append(f"Tổng số ảnh đã xử lý: {len(data)}")
    report.append(f"Tổng thời gian xử lý: {total_time:.2f} giây ({total_time/60:.1f} phút)")
    report.append(f"Tốc độ trung bình: {len(data)/total_time:.2f} ảnh/giây")
    report.append("="*80)
    report.append("")

    final_stats = {}
    for k in stats:
        times = np.array(stats[k])
        r = np.array(ratios[k])
        if len(times) > 0:
            final_stats[k] = {
                'count': len(times),
                'success': len(times)/len(data)*100,
                'avg': times.mean(),
                'std': times.std(),
                'min': times.min(),
                'max': times.max(),
                'median': np.median(times),
                'fps': 1/times.mean(),
                'ratio_avg': r.mean(),
                'ratio_std': r.std()
            }

    ranking = sorted(final_stats.items(), key=lambda x: x[1]['avg'] if x[1]['avg'] > 0 else 999)

    report.append("XẾP HẠNG TỐC ĐỘ TRUNG BÌNH")
    report.append("-" * 80)
    for rank, (key, s) in enumerate(ranking, 1):
        name = {"HRNet":"HRNet+OCR", "Swin":"Swin Transformer", "UNet":"UNet", "ViT":"Vision Transformer"}[key]
        badge = "" if rank == 1 else ""
        badge += "  " if s['std'] == min(v['std'] for v in final_stats.values() if v['std'] > 0) else ""
        report.append(f"#{rank} {name:<20} | {s['avg']:.3f}s ±{s['std']:.3f} | "
                      f"FPS: {s['fps']:.1f} | NST: {s['ratio_avg']:.2f}% | "
                      f"Thành công: {s['success']:.1f}% {badge}")

    if ranking:
        best_avg = ranking[0][1]['avg']
        theoretical = best_avg * len(data)
        saved = total_time - theoretical
        report.append("")
        report.append(f"Nếu dùng 100% {ranking[0][0]}: chỉ mất {theoretical:.1f}s")
        report.append(f"→ Tiết kiệm được: {saved:.1f}s ({saved/total_time*100:.1f}%)")

    report.append("\nChi tiết từng model:")
    for key, s in final_stats.items():
        name = {"HRNet":"HRNet+OCR", "Swin":"Swin Transformer", "UNet":"UNet", "ViT":"Vision Transformer"}[key]
        report.append(f"\n{name}")
        report.append(f"   Thành công: {s['count']}/{len(data)} ({s['success']:.1f}%)")
        report.append(f"   Thời gian TB: {s['avg']:.3f}s | FPS: {s['fps']:.1f}")
        report.append(f"   Độ lệch chuẩn: ±{s['std']:.3f}s (càng thấp càng ổn định)")
        report.append(f"   Nhanh nhất: {s['min']:.3f}s | Chậm nhất: {s['max']:.3f}s")
        report.append(f"   Diện tích NST TB: {s['ratio_avg']:.2f}% ± {s['ratio_std']:.2f}%")

    report_path = os.path.join(OUTPUT_DIR, "BÁO CÁO HIỆU SUẤT CHI TIẾT.txt")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("\n".join(report))

if __name__ == "__main__":
    user_input = INPUT_DIR

    if not user_input or not os.path.exists(user_input):
        print("Đường dẫn không hợp lệ")
    else:
        process_folder(user_input)
    