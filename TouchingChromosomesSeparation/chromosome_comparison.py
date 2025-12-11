import time
import os
import csv
from glob import glob
import shutil
import re
import math 

try:
    from Least_Square_Fitting import process_touching_chromosome as lsf_separation_func
    from WatershedSegmentation_and_DistanceTransform import watershed_separation as ws_separation_func
except ImportError:
    print("Loi: Khong the import file.")
    exit()

def get_ground_truth_count(filename):
    match = re.search(r'cl(\d+)', filename, re.IGNORECASE)
    if match:
        try:
            return int(match.group(1))
        except ValueError:
            return 0
    return 0

def calculate_accuracy(predicted_count, ground_truth_count):
    if ground_truth_count <= 0:
        return 0, -1.0

    absolute_error = abs(predicted_count - ground_truth_count)
    accuracy = 1.0 - (absolute_error / ground_truth_count)
    accuracy = max(0.0, accuracy)

    return absolute_error, accuracy

def get_file_count(directory):
    count = 0
    if not os.path.exists(directory):
        return 0
    for filename in os.listdir(directory):
        if (filename.endswith(".png") or filename.endswith(".jpg") or filename.endswith(".jpeg")) and "separated" in filename:
            count += 1
    return count

def run_and_measure(separation_function, image_path, method_name, output_folder):
    method_output_dir = os.path.join(output_folder, method_name)
    os.makedirs(method_output_dir, exist_ok=True)
    
    filename_base = os.path.splitext(os.path.basename(image_path))[0]
    final_output_dir = os.path.join(method_output_dir, filename_base)
    
    if os.path.exists(final_output_dir):
        shutil.rmtree(final_output_dir)
    os.makedirs(final_output_dir, exist_ok=True)

    start_time = time.time()
    
    try:
        separation_function(image_path, final_output_dir)
    except Exception as e:
        elapsed_time = time.time() - start_time
        print(f"Loi khi chay {method_name} tren {os.path.basename(image_path)}: {e}")
        return -1, elapsed_time
        
    elapsed_time = time.time() - start_time
    
    count = get_file_count(final_output_dir)
    
    return count, elapsed_time

def main_interface():
    print("--- Giao dien So sanh Hieu suat Tach Nhiem sac the ---")
    current_dir = os.path.dirname(os.path.abspath(__file__)) 
    input_folder = os.path.join(current_dir, "input")
    output_folder = os.path.join(current_dir, "output")

    print(f"Duong dan Input: {input_folder}")
    print(f"Duong dan Output: {output_folder}")
    
    if not os.path.exists(input_folder):
        print(f"Loi: Thu muc dau vao khong ton tai: {input_folder}")
        return

    image_files = []
    for ext in ['*.png', '*.jpg', '*.jpeg']:
        image_files.extend(sorted(glob(os.path.join(input_folder, ext))))

    if not image_files:
        print(f"Khong tim thay tep anh nao trong thu muc: {input_folder}")
        return

    os.makedirs(output_folder, exist_ok=True)
    
    num_files = len(image_files)
    print(f"Bat dau xu ly {num_files} anh tu thu muc: {input_folder}")
    
    report_path_csv = os.path.join(output_folder, "Performance_Comparison_Report.csv")
    report_data_csv = []
    
    report_data_csv.append([
        "File_Name", "GT_Count",
        "LSF_Count", "LSF_Error", "LSF_Accuracy", "LSF_Time_s",
        "WS_Count", "WS_Error", "WS_Accuracy", "WS_Time_s",
        "Fastest_Method", "Time_Difference_s"
    ])
    
    total_lsf_time = 0
    total_ws_time = 0
    total_lsf_accuracy = 0
    total_ws_accuracy = 0
    files_with_gt = 0
    
    for i, image_path in enumerate(image_files):
        filename = os.path.basename(image_path)
        
        gt_count = get_ground_truth_count(filename)
        
        if gt_count > 0:
            if files_with_gt == 0:
                print("\n GT duoc tim thay trong ten file, Accuracy se duoc tinh.")
            files_with_gt += 1

        print(f"\n[{i+1}/{num_files}] Xu ly: {filename} (GT: {gt_count})")
        
        lsf_count, lsf_time = run_and_measure(lsf_separation_func, image_path, "LSF_Output", output_folder)
        total_lsf_time += lsf_time
        
        ws_count, ws_time = run_and_measure(ws_separation_func, image_path, "WS_Output", output_folder)
        total_ws_time += ws_time
        
        lsf_error, lsf_accuracy = calculate_accuracy(lsf_count, gt_count)
        ws_error, ws_accuracy = calculate_accuracy(ws_count, gt_count)
        
        if gt_count > 0:
            total_lsf_accuracy += lsf_accuracy
            total_ws_accuracy += ws_accuracy
        
        if lsf_time < ws_time:
            fastest_method = "LSF"
            time_diff = ws_time - lsf_time
        elif ws_time < lsf_time:
            fastest_method = "WS"
            time_diff = lsf_time - ws_time
        else:
            fastest_method = "Equal"
            time_diff = 0
            
        report_data_csv.append([
            filename, gt_count,
            lsf_count, lsf_error, f"{lsf_accuracy:.4f}", f"{lsf_time:.4f}",
            ws_count, ws_error, f"{ws_accuracy:.4f}", f"{ws_time:.4f}",
            fastest_method, f"{time_diff:.4f}"
        ])

    with open(report_path_csv, 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerows(report_data_csv)
        
    avg_lsf_time = total_lsf_time / num_files if num_files > 0 else 0
    avg_ws_time = total_ws_time / num_files if num_files > 0 else 0
    
    avg_lsf_accuracy = total_lsf_accuracy / files_with_gt if files_with_gt > 0 else 0
    avg_ws_accuracy = total_ws_accuracy / files_with_gt if files_with_gt > 0 else 0
    
    if total_lsf_time < total_ws_time:
        overall_fastest = "LSF"
        overall_time_diff = abs(total_ws_time - total_lsf_time)
    elif total_ws_time < total_lsf_time:
        overall_fastest = "WS"
        overall_time_diff = abs(total_lsf_time - total_ws_time)
    else:
        overall_fastest = "TUONG DUONG"
        overall_time_diff = 0
    
    if avg_lsf_accuracy > avg_ws_accuracy:
        overall_best_acc = "LSF"
        overall_acc_diff = abs(avg_lsf_accuracy - avg_ws_accuracy)
    elif avg_ws_accuracy > avg_lsf_accuracy:
        overall_best_acc = "WS"
        overall_acc_diff = abs(avg_lsf_accuracy - avg_ws_accuracy)
    else:
        overall_best_acc = "TUONG DUONG"
        overall_acc_diff = 0
        
    txt_content = []
    txt_content.append("=============================================================================================")
    txt_content.append("                       BAO CAO TONG HOP SO SANH HIEU SUAT TACH NHIEM SAC THE")
    txt_content.append("=============================================================================================")
    txt_content.append(f"Ngay xuat: {time.strftime('%Y-%m-%d %H:%M:%S')}")
    txt_content.append(f"Tong so luong anh da xu ly: {num_files}")
    txt_content.append(f"So luong anh co Ground Truth (GT): {files_with_gt}")
    txt_content.append(f"Thu muc anh goc (Input Folder): {input_folder}")
    txt_content.append(f"Thu muc luu ket qua (Output Folder): {output_folder}")
    
    txt_content.append("\n=============================================================================================")
    txt_content.append("                           I. TONG KET HIỆU SUẤT ĐỘ CHÍNH XÁC")
    txt_content.append("=============================================================================================")
    txt_content.append(f"Do chinh xac trung binh LSF (Least Square Fitting): {avg_lsf_accuracy:.2%} ")
    txt_content.append(f"Do chinh xac trung binh WS (Watershed + DT):         {avg_ws_accuracy:.2%}")
    
    txt_content.append("\n==> KET LUAN TONG THE VE ĐỘ CHÍNH XÁC:")
    if files_with_gt > 0:
        if overall_best_acc == "TUONG DUONG":
            txt_content.append("Do chinh xac cua hai phuong phap la tuong duong nhau.")
        else:
            txt_content.append(f"Phuong phap CHINH XAC NHAT tong the la: {overall_best_acc}")
            txt_content.append(f"Phuong phap {overall_best_acc} chinh xac hon {('WS' if overall_best_acc == 'LSF' else 'LSF')} mot khoang: {overall_acc_diff:.2%}")
    else:
        txt_content.append("Khong the tinh Accuracy do thieu Ground Truth (GT) trong ten file.")

    txt_content.append("\n=============================================================================================")
    txt_content.append("                             II. TONG KET HIỆU SUẤT TỐC ĐỘ (SECONDS)")
    txt_content.append("=============================================================================================")
    txt_content.append(f"Tong thoi gian LSF:  {total_lsf_time:.4f}s")
    txt_content.append(f"Tong thoi gian WS:   {total_ws_time:.4f}s")
    txt_content.append(f"Toc do xu ly TB LSF: {avg_lsf_time:.4f}s/anh")
    txt_content.append(f"Toc do xu ly TB WS:  {avg_ws_time:.4f}s/anh")
    
    txt_content.append("\n==> KET LUAN TONG THE VE TỐC ĐỘ:")
    if overall_fastest == "TUONG DUONG":
        txt_content.append("Toc do xu ly cua hai phuong phap la tuong duong nhau.")
    else:
        txt_content.append(f"Phuong phap NHANH NHAT tong the la: {overall_fastest}")
        txt_content.append(f"Phuong phap {overall_fastest} nhanh hon {('WS' if overall_fastest == 'LSF' else 'LSF')} mot khoang: {overall_time_diff:.4f}s")

    txt_content.append("\n=============================================================================================")
    txt_content.append("                      III. CHI TIET SO SANH KET QUA TUNG TEP ANH")
    txt_content.append("=============================================================================================")
    
    detail_header = f"{'File Name':<30} | {'GT':<4} | {'LSF (NST/Acc/Time)':<25} | {'WS (NST/Acc/Time)':<25} | {'Fastest':<10}"
    txt_content.append(detail_header)
    txt_content.append("-" * len(detail_header))
    
    for row in report_data_csv[1:]:
        filename = row[0]
        gt_count = row[1]
        lsf_count = row[2]
        lsf_accuracy = float(row[4])
        lsf_time = row[5]
        ws_count = row[6]
        ws_accuracy = float(row[8])
        ws_time = row[9]
        fastest = row[10]
        
        lsf_summary = f"{lsf_count}/{lsf_accuracy:.2%}/{lsf_time}s"
        ws_summary = f"{ws_count}/{ws_accuracy:.2%}/{ws_time}s"
        
        detail_line = f"{filename:<30} | {gt_count:<4} | {lsf_summary:<25} | {ws_summary:<25} | {fastest:<10}"
        txt_content.append(detail_line)

    txt_content.append("\n=============================================================================================")
    txt_content.append("Ghi chu:")
    txt_content.append(" - GT: Ground Truth (Số lượng NST thực tế).")
    txt_content.append(" - Acc: Accuracy (Độ chính xác) được tính bằng 1 - (|Count_Predicted - GT| / GT).")
    txt_content.append(" - LSF: Least Square Fitting. WS: Watershed Segmentation.")
    
    txt_report_path = os.path.join(output_folder, "Performance_Comparison_Summary.txt")
    
    try:
        with open(txt_report_path, 'w', encoding='utf-8') as f:
            f.write('\n'.join(txt_content))
        print(f"✅ Da luu bao cao tong hop TXT tai: {txt_report_path}")
    except Exception as e:
        print(f"❌ Loi khi ghi bao cao TXT: {e}")
        
    print(f"\n--- TONG KET HIỆU SUẤT TRÊN {num_files} ẢNH ---")
    print(f"Do chinh xac TB (tren {files_with_gt} anh co GT): LSF {avg_lsf_accuracy:.2%} | WS {avg_ws_accuracy:.2%}")
    print(f"Tong thoi gian: LSF {total_lsf_time:.2f} giay | WS {total_ws_time:.2f} giay")
    
    print(f"\nBao cao chi tiet (CSV) tai: {report_path_csv}")
    print(f"Bao cao tong hop (TXT) tai: {txt_report_path}")


if __name__ == "__main__":
    main_interface()