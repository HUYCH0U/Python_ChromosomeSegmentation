import cv2
import numpy as np
import os
from glob import glob

MIN_CHROMOSOME_AREA = 500 

def watershed_separation(image_path, output_dir):
    filename = os.path.basename(image_path)
    base_name = os.path.splitext(filename)[0]
    
    original_img_color = cv2.imread(image_path, cv2.IMREAD_COLOR)
    if original_img_color is None:
        print(f"Lỗi: Không thể đọc file ảnh {filename}")
        return
        
    original_img_gray = cv2.cvtColor(original_img_color, cv2.COLOR_BGR2GRAY)
    
    _, thresh = cv2.threshold(original_img_gray, 10, 255, cv2.THRESH_BINARY)
    
    kernel = np.ones((3,3),np.uint8)
    opening = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel, iterations = 2)
    sure_bg = cv2.dilate(opening, kernel, iterations=3)
    
    dist_transform = cv2.distanceTransform(opening, cv2.DIST_L2, 5)
    ret, sure_fg = cv2.threshold(dist_transform, 0.4 * dist_transform.max(), 255, 0)
    
    sure_fg = np.uint8(sure_fg)
    unknown = cv2.subtract(sure_bg, sure_fg)
    
    ret, markers = cv2.connectedComponents(sure_fg)
    markers = markers + 1
    markers[unknown == 255] = 0
    
    img_for_watershed = original_img_color.copy()
    markers = cv2.watershed(img_for_watershed, markers)
    
    count = 0
    
    for i in range(2, ret + 1):
        component_mask = (markers == i).astype(np.uint8) * 255
        
        contours, _ = cv2.findContours(component_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours: continue
        
        cnt = max(contours, key=cv2.contourArea)
        x, y, w, h = cv2.boundingRect(cnt)
        area = cv2.contourArea(cnt)
        
        if area >= MIN_CHROMOSOME_AREA:
            count += 1
            
            cropped_mask = component_mask[y:y+h, x:x+w]
            cropped_img_gray = original_img_gray[y:y+h, x:x+w]
            final_chromosome = cv2.bitwise_and(cropped_img_gray, cropped_img_gray, mask=cropped_mask)
            
            output_filename_img = f"{base_name}_separated_watershed_{count}.png"
            cv2.imwrite(os.path.join(output_dir, output_filename_img), final_chromosome)
            
            cv2.drawContours(original_img_color, [cnt], -1, (0, 255, 0), 2)
            
    if count > 0:
        output_filename_bordered_original = f"{base_name}_bordered_on_original_watershed.png"
        cv2.imwrite(os.path.join(output_dir, output_filename_bordered_original), original_img_color)
        print(f"Đã xử lý {base_name} bằng Watershed và tách thành {count} NST riêng lẻ.")
    else:
        print(f"Không tìm thấy NST riêng lẻ sau khi tách Watershed trong {base_name}.")
if __name__ == "__main__":
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    
    input_folder = os.path.join(BASE_DIR, "input")
    output_folder = os.path.join(BASE_DIR, "output")        

    if not os.path.exists(output_folder):
        os.makedirs(output_folder)

    image_files = [f for f in glob(os.path.join(input_folder, "*.png")) + glob(os.path.join(input_folder, "*.jpg"))
                if "separated" not in f and "bordered" not in f]

    print(f"Tìm thấy {len(image_files)} ảnh cụm NST gốc cần xử lý.")

    for img_path in image_files:
        watershed_separation(img_path, output_dir=output_folder)

    print("Hoàn tất quy trình xử lý tách bằng Watershed.")