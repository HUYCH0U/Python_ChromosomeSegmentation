import cv2
import numpy as np
import os
from glob import glob

MIN_CHROMOSOME_AREA = 500 

def process_touching_chromosome(image_path, output_dir):
    filename = os.path.basename(image_path)
    base_name = os.path.splitext(filename)[0]
    
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if img is None: 
        print(f"Lỗi: Không đọc được ảnh {filename}")
        return
    
    color_img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    
    _, thresh = cv2.threshold(img, 10, 255, cv2.THRESH_BINARY)
    
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours: return
        
    cnt = max(contours, key=cv2.contourArea)
    
    try:
        hull = cv2.convexHull(cnt, returnPoints=False)
        defects = cv2.convexityDefects(cnt, hull)
        
        if defects is None: return

        valid_defects = []
        for i in range(defects.shape[0]):
            s, e, f, d = defects[i, 0]
            if d > 500:
                valid_defects.append((d, f)) 
        
        valid_defects.sort(key=lambda x: x[0], reverse=True)
        
        if len(valid_defects) < 2:
            print(f"Skipping {filename}: Không tìm đủ 2 điểm cắt rõ ràng.")
            return

        m = tuple(cnt[valid_defects[0][1]][0])
        n = tuple(cnt[valid_defects[1][1]][0])
        
    except Exception as e:
        print(f"Lỗi ở bước tìm điểm cắt trong {filename}: {e}")
        return

    mask_line = np.zeros_like(img)
    cv2.line(mask_line, m, n, 255, 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7))
    junction_area = cv2.dilate(mask_line, kernel, iterations=1)
    
    pixels_in_area = img[junction_area == 255]
    if len(pixels_in_area) == 0: return
    avg_val = np.mean(pixels_in_area)
    
    candidate_mask = np.zeros_like(img)
    candidate_mask[(junction_area == 255) & (img < avg_val) & (img > 10)] = 255
    
    y_coords, x_coords = np.where(candidate_mask == 255)
    
    separation_path = []
    if len(x_coords) >= 5: 
        try:
            z = np.polyfit(y_coords, x_coords, 2) 
            p = np.poly1d(z)
            min_y, max_y = min(y_coords), max(y_coords)
            separation_path = [(int(p(y)), y) for y in range(min_y, max_y + 1)]
        except:
            separation_path = [m, n]
    else:
        separation_path = [m, n]

    result_img = img.copy()
    
    if len(separation_path) > 2 and separation_path[0] != separation_path[-1]:
        pts = np.array(separation_path, np.int32)
        pts = pts.reshape((-1, 1, 2))
        cv2.polylines(result_img, [pts], False, 0, 3) 
    else:
        cv2.line(result_img, m, n, 0, 3)

    _, separated_thresh = cv2.threshold(result_img, 10, 255, cv2.THRESH_BINARY)
    
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(separated_thresh, 8, cv2.CV_32S)
    
    count = 0
    
    for i in range(1, num_labels):
        x = stats[i, cv2.CC_STAT_LEFT]
        y = stats[i, cv2.CC_STAT_TOP]
        w = stats[i, cv2.CC_STAT_WIDTH]
        h = stats[i, cv2.CC_STAT_HEIGHT]
        area = stats[i, cv2.CC_STAT_AREA]
        
        if area >= MIN_CHROMOSOME_AREA:
            count += 1
            
            component_mask = (labels == i).astype(np.uint8) * 255
            
            cropped_img = result_img[y:y+h, x:x+w]
            cropped_mask = component_mask[y:y+h, x:x+w]
            final_chromosome = cv2.bitwise_and(cropped_img, cropped_img, mask=cropped_mask)
            
            output_filename_img = f"{base_name}_separated_{count}.png"
            output_path_img = os.path.join(output_dir, output_filename_img)
            cv2.imwrite(output_path_img, final_chromosome)
            
            contours_separated, _ = cv2.findContours(component_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            
            cv2.drawContours(color_img, contours_separated, -1, (0, 255, 0), 2)

    if count > 0:
        output_filename_bordered_original = f"{base_name}_bordered_on_original.png"
        output_path_bordered_original = os.path.join(output_dir, output_filename_bordered_original)
        cv2.imwrite(output_path_bordered_original, color_img)
        print(f"Đã xử lý {filename} và lưu {count} NST riêng lẻ.")
        print(f"Đã lưu ảnh gốc có border tại: {output_path_bordered_original}")
    else:
        print(f"Không tìm thấy đủ NST riêng lẻ sau khi cắt trong {filename}.")
if __name__ == "__main__":
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    
    input_folder = os.path.join(BASE_DIR, "input")
    output_folder = os.path.join(BASE_DIR, "output")  
    if not os.path.exists(output_folder):
        os.makedirs(output_folder)

    image_files = glob(os.path.join(input_folder, "*.png")) + glob(os.path.join(input_folder, "*.jpg"))

    print(f"Tìm thấy {len(image_files)} ảnh cụm NST.")

    for img_path in image_files:
        process_touching_chromosome(img_path, output_dir=output_folder)

    print("Hoàn tất quy trình xử lý.")