import os
import tkinter as tk
from tkinter import ttk, messagebox, scrolledtext, Toplevel, filedialog
from utils import save_results, display_preview
from hrnet_model import HRNetSeparator
from swin_model import SwinSeparator
from unet_model import UNetSeparator
from vit_model import ViTSeparator
import time
from PIL import Image, ImageTk
import cv2
import numpy as np

OUTPUT_DIR = os.path.abspath("output")
os.makedirs(OUTPUT_DIR, exist_ok=True)

class ResultViewer:
    def __init__(self, parent, processed_images):
        self.window = Toplevel(parent)
        self.window.title("CHROMOSOME SEGMENTATION - BÁO CÁO HIỆU SUẤT SIÊU CHI TIẾT")
        self.window.geometry("1700x1000")
        self.window.configure(bg='#1e1e2e')
        self.window.state('zoomed')

        self.processed_images = processed_images
        self.num_images = len(processed_images)

        # Main container
        main_container = tk.Frame(self.window, bg='#1e1e2e')
        main_container.pack(fill="both", expand=True, padx=15, pady=10)

        # Tiêu đề chính
        tk.Label(main_container, text="BÁO CÁO HIỆU SUẤT CHI TIẾT - 4 MÔ HÌNH AI", 
                font=("Helvetica", 26, "bold"), fg="#00cec9", bg='#1e1e2e').pack(pady=(10,5))
        tk.Label(main_container, text=f"Đã xử lý thành công {self.num_images} ảnh • Phân tích chuyên sâu 4 model", 
                font=("Helvetica", 14), fg="#b2bec3", bg='#1e1e2e').pack(pady=(0,20))

        # Canvas + Scroll
        canvas = tk.Canvas(main_container, bg='#1e1e2e', highlightthickness=0)
        scrollbar = ttk.Scrollbar(main_container, orient="vertical", command=canvas.yview)
        scrollable_frame = tk.Frame(canvas, bg='#1e1e2e')
        scrollable_frame.bind("<Configure>", lambda e: canvas.configure(scrollregion=canvas.bbox("all")))
        canvas.create_window((0, 0), window=scrollable_frame, anchor="nw")
        canvas.configure(yscrollcommand=scrollbar.set)

        # ==================== PHẦN 1: TỔNG HỢP HIỆU SUẤT SIÊU CHI TIẾT ====================
        summary_frame = tk.LabelFrame(scrollable_frame, 
                                    text="TỔNG HỢP & SO SÁNH HIỆU SUẤT 4 MODEL", 
                                    font=("Helvetica", 18, "bold"), fg="#00ff9d", bg='#2d2d44', 
                                    padx=30, pady=25, relief="flat", bd=4)
        summary_frame.pack(fill="x", padx=25, pady=15)

        # Thu thập dữ liệu
        import numpy as np
        data = {"HRNet": [], "Swin": [], "UNet": [], "ViT": []}
        ratios = {"HRNet": [], "Swin": [], "UNet": [], "ViT": []}
        
        for item in processed_images:
            for key in data:
                perf = item['perf'].get(key, {'time': 0, 'ratio': 0})
                if perf['time'] > 0:
                    data[key].append(perf['time'])
                    ratios[key].append(perf['ratio'])

        stats = {}
        for key in data:
            times = np.array(data[key])
            r = np.array(ratios[key])
            if len(times) > 0:
                stats[key] = {
                    'count': len(times),
                    'success_rate': len(times) / self.num_images * 100,
                    'avg': times.mean(),
                    'median': np.median(times),
                    'std': times.std(),
                    'min': times.min(),
                    'max': times.max(),
                    'fps_avg': 1 / times.mean(),
                    'ratio_avg': r.mean(),
                    'ratio_std': r.std()
                }
            else:
                stats[key] = {k: 0 for k in ['count','success_rate','avg','median','std','min','max','fps_avg','ratio_avg','ratio_std']}
                stats[key]['success_rate'] = 0

        # Xác định model tốt nhất
        valid = {k: v for k, v in stats.items() if v['count'] > 0}
        fastest_model = min(valid, key=lambda x: valid[x]['avg']) if valid else None
        most_stable = min(valid, key=lambda x: valid[x]['std']) if valid else None

        # Tính tiết kiệm thời gian
        total_real_time = sum(max(item['perf'][k]['time'] for k in item['perf'] if item['perf'][k]['time'] > 0) for item in processed_images)
        if fastest_model and stats[fastest_model]['avg'] > 0:
            theoretical_best = stats[fastest_model]['avg'] * self.num_images
            time_saved = total_real_time - theoretical_best
            saved_percent = (time_saved / total_real_time) * 100 if total_real_time > 0 else 0
        else:
            theoretical_best = time_saved = saved_percent = 0

        # Header tổng quan
        tk.Label(summary_frame, text=f"Tổng thời gian thực tế: {total_real_time:.2f}s", 
                font=("Consolas", 14, "bold"), fg="#fdcb6e", bg='#2d2d44').grid(row=0, column=0, columnspan=6, pady=(0,10), sticky="w")
        if fastest_model:
            tk.Label(summary_frame, text=f"Nếu dùng {fastest_model} cho tất cả → chỉ mất {theoretical_best:.2f}s → Tiết kiệm {time_saved:.2f}s ({saved_percent:.1f}%)", 
                    font=("Consolas", 13, "italic"), fg="#55efc4", bg='#2d2d44').grid(row=1, column=0, columnspan=10, pady=(0,20))

        # Bảng siêu chi tiết
        headers = ["Xếp hạng", "Model", "Thành công", "TB (s)", "Median", "±Std", "Min", "Max", "FPS TB", "NST TB (%)", "Ghi chú"]
        for i, h in enumerate(headers):
            tk.Label(summary_frame, text=h, font=("Consolas", 11, "bold"), fg="#ffe66d", bg='#2d2d44', padx=10).grid(row=3, column=i, sticky="w", pady=5)

        row = 4
        model_names = {"HRNet": "HRNet+OCR", "Swin": "Swin Transformer", "UNet": "UNet", "ViT": "Vision Transformer"}
        colors = ["#ff6b6b", "#4ecdc4", "#45b7d1", "#a29bfe"]

        ranking = sorted(valid.items(), key=lambda x: x[1]['avg'])

        for rank, (key, st) in enumerate(ranking, 1):
            color = colors[list(model_names.keys()).index(key)]
            badge = []
            if key == fastest_model: badge.append("NHANH NHẤT")
            if key == most_stable: badge.append("ỔN ĐỊNH NHẤT")
            badge_text = " | ".join(badge) if badge else "-"

            tk.Label(summary_frame, text=f"#{rank}", font=("Helvetica", 14, "bold"), fg="#ffd93d", bg='#2d2d44').grid(row=row, column=0, padx=10)
            tk.Label(summary_frame, text=f"  {model_names[key]}", font=("Helvetica", 13, "bold"), fg=color, bg='#2d2d44').grid(row=row, column=1, sticky="w", padx=5)
            tk.Label(summary_frame, text=f"{st['count']}/{self.num_images}\n({st['success_rate']:.1f}%)", 
                    fg="#55efc4" if st['success_rate']==100 else "#fdcb6e", font=("Consolas", 11), bg='#2d2d44').grid(row=row, column=2, padx=10)
            tk.Label(summary_frame, text=f"{st['avg']:.3f}", font=("Consolas", 12, "bold"), 
                    fg="#fd79a8" if rank == len(ranking) else "#ffffff", bg='#2d2d44').grid(row=row, column=3, padx=10)
            tk.Label(summary_frame, text=f"{st['median']:.3f}", font=("Consolas", 11), bg='#2d2d44').grid(row=row, column=4, padx=10)
            tk.Label(summary_frame, text=f"±{st['std']:.3f}", fg="#81ecec" if st['std'] == min(v['std'] for v in valid.values()) else "#ffffff", 
                    font=("Consolas", 11), bg='#2d2d44').grid(row=row, column=5, padx=10)
            tk.Label(summary_frame, text=f"{st['min']:.3f}", fg="#55efc4", font=("Consolas", 11), bg='#2d2d44').grid(row=row, column=6, padx=10)
            tk.Label(summary_frame, text=f"{st['max']:.3f}", fg="#fd79a8", font=("Consolas", 11), bg='#2d2d44').grid(row=row, column=7, padx=10)
            tk.Label(summary_frame, text=f"{st['fps_avg']:.1f}", fg="#74b9ff", font=("Consolas", 12, "bold"), bg='#2d2d44').grid(row=row, column=8, padx=10)
            tk.Label(summary_frame, text=f"{st['ratio_avg']:.2f}±{st['ratio_std']:.2f}", font=("Consolas", 11), fg="#a29bfe", bg='#2d2d44').grid(row=row, column=9, padx=10)
            tk.Label(summary_frame, text=badge_text, font=("Consolas", 11, "bold"), fg="#ffd93d", bg='#2d2d44').grid(row=row, column=10, padx=10, sticky="e")
            row += 1

        tk.Label(summary_frame, text="Std = Độ lệch chuẩn (càng thấp càng ổn định) • NST = Diện tích nhiễm sắc thể trung bình", 
                font=("Helvetica", 10, "italic"), fg="#636e72", bg='#2d2d44').grid(row=row, column=0, columnspan=11, pady=(20,0), sticky="w")

        # ==================== PHẦN 2: CHI TIẾT TỪNG ẢNH ====================
        tk.Label(scrollable_frame, text="CHI TIẾT KẾT QUẢ TỪNG ẢNH", 
                font=("Helvetica", 18, "bold"), fg="#fd79a8", bg='#1e1e2e').pack(pady=(30,10))

        for idx, item in enumerate(processed_images):
            frame = tk.LabelFrame(scrollable_frame, text=f"Ảnh {idx+1}: {item['name']}", 
                                font=("Helvetica", 13, "bold"), padx=20, pady=15, bg='#2d2d44', fg="#fd79a8")
            frame.pack(fill="x", padx=25, pady=8)

            tk.Label(frame, text=f"Kích thước: {item['orig_size'][1]}×{item['orig_size'][0]} px", 
                    font=("Consolas", 11), fg="#74b9ff", bg='#2d2d44').pack(anchor="w", padx=15, pady=(5,8))

            for model_key, pretty in [("HRNet","HRNet+OCR"), ("Swin","Swin Transformer"), ("UNet","UNet"), ("ViT","Vision Transformer")]:
                d = item['perf'].get(model_key, {'time':0, 'fps':0, 'fg_pixels':0, 'ratio':0})
                ratio = d['ratio']
                color = "#55efc4" if ratio > 5 else "#fdcb6e" if ratio > 2 else "#fd79a8"
                line = f"  • {pretty:20}: {d['time']:.3f}s | {d['fps']:5.1f} FPS | {d['fg_pixels']:,} px | {ratio:5.2f}% diện tích NST"
                tk.Label(frame, text=line, font=("Consolas", 11), fg=color, bg='#2d2d44').pack(anchor="w", padx=30, pady=1)

            valid_perfs = {k: v for k, v in item['perf'].items() if v['time'] > 0}
            if valid_perfs:
                best = min(valid_perfs, key=lambda x: valid_perfs[x]['time'])
                tk.Label(frame, text=f"NHANH NHẤT: {best} ({item['perf'][best]['time']:.3f}s)", 
                        font=("Consolas", 11, "bold"), fg="#ffd93d", bg='#2d2d44').pack(anchor="w", padx=15, pady=(10,5))

            # Preview 4 ảnh
            preview_frame = tk.Frame(frame, bg='#2d2d44')
            preview_frame.pack(pady=12)
            row1 = tk.Frame(preview_frame, bg='#2d2d44'); row1.pack()
            row2 = tk.Frame(preview_frame, bg='#2d2d44'); row2.pack(pady=8)

            previews = [
                ("1_HRNet+OCR", "HRNet+OCR", row1),
                ("2_SwinTransformer", "Swin", row1),
                ("3_UNet", "UNet", row2),
                ("4_VisionTransformer", "ViT", row2)
            ]

            for prefix, name, parent in previews:
                col = tk.Frame(parent, bg='#2d2d44')
                col.pack(side="left", padx=35)
                path = os.path.join(item['folder'], f"{prefix}_overlay.png")
                if os.path.exists(path):
                    try:
                        img = Image.open(path).resize((170, 170), Image.Resampling.LANCZOS)
                        photo = ImageTk.PhotoImage(img)
                        lbl = tk.Label(col, image=photo, bg='white', relief='solid', bd=1)
                        lbl.image = photo
                        lbl.pack()
                        tk.Label(col, text=name, font=("Helvetica", 9, "bold"), fg="#a29bfe", bg='#2d2d44').pack(pady=3)
                    except:
                        self._error_box(col, prefix)
                else:
                    self._error_box(col, prefix)

        # Footer
        footer = tk.Frame(self.window, bg='#1e1e2e')
        footer.pack(pady=20)
        ttk.Button(footer, text="MỞ THƯ MỤC OUTPUT", command=lambda: os.startfile(OUTPUT_DIR)).pack(side="left", padx=30)
        ttk.Button(footer, text="ĐÓNG BÁO CÁO", command=self.window.destroy).pack(side="right", padx=30)

        canvas.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")
        canvas.yview_moveto(0)

    def _error_box(self, parent, text):
        box = tk.Frame(parent, width=170, height=170, bg='white', relief='solid', bd=1)
        box.pack()
        box.pack_propagate(False)
        tk.Label(box, text=f"Không có\n{text}", fg="gray", bg='white', font=("Helvetica", 8)).pack(expand=True)

    def _create_error_box(self, parent, text):
        box = tk.Frame(parent, width=170, height=170, bg='white', relief='solid', bd=1)
        box.pack()
        box.pack_propagate(False)
        tk.Label(box, text=f"Không có\n{text}", fg="gray", bg='white', font=("Helvetica", 8)).pack(expand=True)

class App:
    def __init__(self, root):
        self.root = root
        self.root.title("🔬 Chromosome Segmentation Pro - 4 Models")
        self.root.configure(bg='#f0f0f0')
        
        # BẬT FULLSCREEN KHI MỞ APP
        self.root.attributes('-fullscreen', True)
        
        # Phím tắt
        self.root.bind("<F11>", self.toggle_fullscreen)
        self.root.bind("<Escape>", self.exit_fullscreen)

        # ================== SCROLL DỌC + CĂN GIỮA (KHÔNG CÓ SCROLL NGANG) ==================
        main_canvas = tk.Canvas(root, bg='#f0f0f0')
        main_canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        # Chỉ giữ lại scrollbar dọc
        v_scrollbar = ttk.Scrollbar(root, orient="vertical", command=main_canvas.yview)
        v_scrollbar.pack(side=tk.RIGHT, fill=tk.Y)

        # BỎ HOÀN TOÀN scroll ngang
        main_canvas.configure(yscrollcommand=v_scrollbar.set)  # chỉ có y, không có x nữa

        # Frame chứa nội dung
        self.main_frame = tk.Frame(main_canvas, bg='#f0f0f0')
        self.window_id = main_canvas.create_window((0, 0), window=self.main_frame, anchor="nw")

        # Tự động căn giữa ngang
        def center_content(event=None):
            canvas_width = event.width if event else main_canvas.winfo_width()
            frame_width = self.main_frame.winfo_reqwidth()
            padding = max(0, (canvas_width - frame_width) // 2)
            main_canvas.coords(self.window_id, padding, 0)

        main_canvas.bind("<Configure>", center_content)
        self.main_frame.bind("<Configure>", center_content)

        # Cập nhật vùng cuộn
        self.main_frame.bind("<Configure>", lambda e: main_canvas.configure(scrollregion=main_canvas.bbox("all")))

        # Mouse wheel
        main_canvas.bind_all("<MouseWheel>", lambda e: main_canvas.yview_scroll(-1*(e.delta//120), "units"))
        main_canvas.bind_all("<Button-4>", lambda e: main_canvas.yview_scroll(-1, "units"))
        main_canvas.bind_all("<Button-5>", lambda e: main_canvas.yview_scroll(1, "units"))
        # ============================================================================

        # Từ đây trở xuống bạn chỉ cần thay "root" bằng "self.main_frame"
        header_frame = tk.Frame(self.main_frame, bg='#f0f0f0')
        header_frame.pack(pady=25)
        
        tk.Label(header_frame, text="CHROMOSOME SEGMENTATION PROFESSIONAL", 
                 font=("Helvetica", 22, "bold"), fg="#2c3e50", bg='#f0f0f0').pack()
        tk.Label(header_frame, text="(HRNet + Swin + UNet + ViT)", 
                 font=("Helvetica", 16), fg="#7f8c8d", bg='#f0f0f0').pack(pady=5)

        # 3 nút chọn input
        btn_frame = tk.Frame(self.main_frame, bg='#f0f0f0')
        btn_frame.pack(pady=15)
        ttk.Button(btn_frame, text="📷  Chọn 1 ảnh", width=30, command=self.select_one).grid(row=0, column=0, padx=30)
        ttk.Button(btn_frame, text="🖼️  Chọn nhiều ảnh", width=30, command=self.select_multi).grid(row=0, column=1, padx=30)
        ttk.Button(btn_frame, text="📁  Chọn folder", width=30, command=self.select_folder).grid(row=0, column=2, padx=30)

        # Nút thoát fullscreen
        ttk.Button(btn_frame, text="⛶ Thoát Fullscreen (Esc)", width=30, 
                  command=self.exit_fullscreen).grid(row=1, column=1, pady=10)

        self.btn_view_results = ttk.Button(self.main_frame, text="📊 XEM CHI TIẾT TẤT CẢ KẾT QUẢ", state="disabled", command=self.open_results)
        self.btn_view_results.pack(pady=15)

        self.progress = ttk.Progressbar(self.main_frame, length=1200, mode='determinate')
        self.progress.pack(pady=10)

        # PHẦN LOG - vẫn dùng ScrolledText (đã có scroll riêng)
        self.log_text = scrolledtext.ScrolledText(self.main_frame, height=10, font=("Consolas", 11), bg="#2f3542", fg="#a29bfe")
        self.log_text.pack(pady=10, fill=tk.BOTH, expand=True, padx=30)

        preview_frame = tk.Frame(self.main_frame, bg='#f0f0f0')
        preview_frame.pack(pady=20)

        self.canvases_mask = {}
        self.canvases_overlay = {}
        models = ["HRNet+OCR", "Swin Transformer", "UNet", "Vision Transformer"]

        for i, name in enumerate(models):
            frame = tk.LabelFrame(preview_frame, text=name, font=("Helvetica", 12, "bold"))
            frame.grid(row=0, column=i, padx=20, pady=10)

            c_mask = tk.Canvas(frame, width=260, height=260, bg='white')
            c_mask.pack()
            tk.Label(frame, text="Mask", font=12, fg="#636e72").pack()
            self.canvases_mask[name] = c_mask

            c_overlay = tk.Canvas(frame, width=260, height=260, bg='white')
            c_overlay.pack(pady=10)
            tk.Label(frame, text="Overlay", font=12, fg="#3498db").pack()
            self.canvases_overlay[name] = c_overlay

        self.processed_images = []

        self.log("🔄 Đang khởi tạo 4 model chuyên sâu...")
        self.hrnet = HRNetSeparator()
        self.swin = SwinSeparator()
        self.unet = UNetSeparator()
        self.vit = ViTSeparator()
        self.log("✅ Tất cả model đã sẵn sàng! Chọn ảnh để bắt đầu phân tích.\n")

    def toggle_fullscreen(self, event=None):
        self.root.attributes('-fullscreen', not self.root.attributes('-fullscreen'))

    def exit_fullscreen(self, event=None):
        self.root.attributes('-fullscreen', False)

    def log(self, text):
        self.log_text.insert(tk.END, text + "\n")
        self.log_text.see(tk.END)
        self.root.update_idletasks()

    def open_results(self):
        if self.processed_images:
            ResultViewer(self.root, self.processed_images)

    def select_one(self):
        p = filedialog.askopenfilename(title="Chọn 1 ảnh", filetypes=[("Images", "*.png *.jpg *.jpeg *.bmp *.tif *.tiff")])
        if p: self.process_images([p])

    def select_multi(self):
        p = filedialog.askopenfilenames(title="Chọn nhiều ảnh", filetypes=[("Images", "*.png *.jpg *.jpeg *.bmp *.tif *.tiff")])
        if p: self.process_images(list(p))

    def select_folder(self):
        f = filedialog.askdirectory(title="Chọn folder")
        if f:
            paths = [os.path.join(f, x) for x in os.listdir(f) if x.lower().endswith(('.png','.jpg','.jpeg','.bmp','.tif','.tiff'))]
            if paths:
                self.process_images(paths)
            else:
                messagebox.showwarning("Rỗng", "Không tìm thấy ảnh nào!")

    def process_images(self, image_paths):
        if not image_paths: return

        self.processed_images = []
        total_start = time.time()
        self.progress['maximum'] = len(image_paths)
        self.progress['value'] = 0

        for idx, path in enumerate(image_paths):
            img_name = os.path.splitext(os.path.basename(path))[0]
            img_folder = os.path.join(OUTPUT_DIR, img_name)
            os.makedirs(img_folder, exist_ok=True)

            orig_img = cv2.imread(path)
            if orig_img is None:
                self.log(f"❌ Không thể đọc ảnh: {path}")
                continue
                
            h, w = orig_img.shape[:2]

            self.log(f"\n🔬 [{idx+1}/{len(image_paths)}] {os.path.basename(path)} ({w}×{h})")

            models_dict = {
                "HRNet": ("HRNet+OCR", self.hrnet),
                "Swin": ("Swin Transformer", self.swin),
                "UNet": ("UNet", self.unet),
                "ViT": ("Vision Transformer", self.vit)
            }

            times = {}
            results = {}
            perf_details = {}

            for key, (pretty_name, model) in models_dict.items():
                start = time.time()
                try:
                    mask, overlay, _ = model.separate(path)
                    end = time.time()
                    t = end - start
                    fps = 1/t if t > 0 else 0

                    # Tính % diện tích nhiễm sắc thể
                    fg_pixels = np.sum(mask > 0)
                    total_pixels = mask.size
                    ratio = (fg_pixels / total_pixels) * 100

                    times[key] = t
                    results[key] = (mask, overlay)
                    perf_details[key] = {
                        'time': t,
                        'fps': fps,
                        'fg_pixels': fg_pixels,
                        'ratio': ratio
                    }
                    save_results(OUTPUT_DIR, img_name, key, mask, overlay)
                    self.log(f"  ✅ {pretty_name}: {t:.3f}s")
                except Exception as e:
                    self.log(f"  ❌ {pretty_name}: {e}")
                    perf_details[key] = {'time': 0, 'fps': 0, 'fg_pixels': 0, 'ratio': 0}

            # Hiển thị preview
            for key, (pretty_name, _) in models_dict.items():
                mask, overlay = results.get(key, (None, None))
                if mask is not None:
                    mask_rgb = cv2.cvtColor(mask, cv2.COLOR_GRAY2RGB) if len(mask.shape) == 2 else mask
                    display_preview(self.canvases_mask[pretty_name], mask_rgb)
                    display_preview(self.canvases_overlay[pretty_name], overlay)

            # Log chi tiết
            self.log("  📊 HIỆU SUẤT CHI TIẾT:")
            for key in ["HRNet", "Swin", "UNet", "ViT"]:
                d = perf_details[key]
                color_text = "xanh" if d['ratio'] > 3 else "đỏ" if d['ratio'] < 1 else "vàng"
                self.log(f"     • {key:12} {d['time']:.3f}s | {d['fps']:5.1f} FPS | {d['fg_pixels']:8,} px | {d['ratio']:5.2f}% diện tích")

            best = min(perf_details, key=lambda x: perf_details[x]['time'])
            self.log(f"  🚀 NHANH NHẤT: {best} ({perf_details[best]['time']:.3f}s)")

            self.processed_images.append({
                'name': os.path.basename(path),
                'orig_size': (h, w),
                'perf': perf_details,
                'folder': img_folder
            })

            self.progress['value'] = idx + 1
            self.root.update_idletasks()

        total_time = time.time() - total_start
        self.log(f"\n🎉 HOÀN TẤT {len(image_paths)} ảnh trong {total_time:.2f}s!")
        self.btn_view_results.config(state="normal")
        messagebox.showinfo("HOÀN TẤT!", f"Đã xử lý xong {len(image_paths)} ảnh!\nNhấn nút xanh để xem báo cáo chi tiết.")

if __name__ == "__main__":
    root = tk.Tk()
    app = App(root)
    root.mainloop()