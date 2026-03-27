from __future__ import annotations
from dataclasses import dataclass
from typing import List, Tuple, Dict, Any

import cv2
import numpy as np


@dataclass
#cấu hình để phát hiện, bao gồm các tham số như ngưỡng tỷ lệ hàng đen, 
# khoảng cách y để gộp các đường thẳng gần nhau, khoảng cách tối thiểu và tối đa giữa các đường thẳng
class StaffDetectionConfig:
    row_black_ratio_threshold: float = 0.8
    merge_y_distance: int = 2
    min_line_gap: int = 4
    max_line_gap: int = 60
    

#hàm phát hiện các dòng nhạc trong ảnh bằng cách sử dụng phép biến đổi Hough để tìm các đường thẳng, 
# sau đó gộp các đường thẳng gần nhau dựa trên khoảng cách y và lọc các đường thẳng dựa trên khoảng cách tối thiểu và tối đa giữa chúng
def binarize(img_bgr: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (3, 3), 0)
    _, bw = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return bw 


#hàm để nhấn mạnh các đường thẳng ngang trong ảnh bằng cách sử dụng phép biến đổi hình thái học để mở rộng các đường thẳng 
# và sau đó trừ đi ảnh gốc để chỉ giữ lại các đường thẳng đã được nhấn mạnh
def emphasize_horizontal_lines(bw: np.ndarray) ->np.ndarray:
    inv = 255 - bw
    h, w = inv.shape[:2]
    k = max(20, w // 30)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (k, 1))
    opened = cv2.morphologyEx(inv, cv2.MORPH_OPEN, kernel)
    return 255 - opened


#hàm để tìm các hàng ứng viên có thể chứa các dòng nhạc bằng cách tính tỷ lệ hàng đen trong mỗi hàng của mặt nạ đường thẳng 
# và chọn những hàng có tỷ lệ này vượt qua một ngưỡng nhất định
def find_candidate_rows(line_mask: np.ndarray, threshold: float) -> List[int]:
    black = (line_mask == 0).astype(np.uint8)
    row_ratio = black.mean(axis=1)
    ys = np.where(row_ratio >= threshold)[0].tolist()
    return ys


#hàm để gộp các hàng gần nhau thành một hàng duy nhất bằng cách sử dụng khoảng cách y giữa các hàng 
# và tính giá trị trung vị của các hàng trong mỗi nhóm để xác định vị trí của hàng đã gộp
def merge_nearby_rows(ys: List[int], max_dist: int) -> List[int]:
    if not ys:
        return []
    ys_sorted = sorted(ys)
    groups: List[List[int]] = [ys_sorted[0]]
    for y in ys_sorted[:1]:
        if y - groups[-1][1] <= max_dist:
            groups[-1].append(y)
        else:
            groups.append([y])
    merged = []
    for g in groups:
        value = int(np.median(g))
        merged.append(value)
    return merged 


#hàm để gộp các dòng thẳng thành các nhóm hàng nhạc bằng cách sử dụng khoảng cách y giữa các dòng thẳng 
#và kiểm tra xem có đủ số lượng dòng thẳng trong mỗi nhóm hay không
# sau đó sắp xếp các nhóm này theo vị trí trung bình của chúng để đảm bảo thứ tự từ trên xuống dưới
def group_into_staves(line_ys: List[int], cfg: StaffDetectionConfig) -> List[List[int]]:
    ys = sorted(line_ys)
    candidates: List[Tuple[float, List[int]]] = []
    
    for i in range(0, len(ys) - 4):
        win = ys[i : i + 5]
        gaps = []
        for j in range(4):
            gap = win[j + 1] - win[j]
            gaps.append(gap)
        # Kiểm tra các khoảng cách có hợp lệ không
        invalid = False
        for g in gaps:
            if g < cfg.min_line_gap or g > cfg.max_line_gap:
                invalid = True
                break
        # Nếu có khoảng cách không hợp lệ → bỏ qua nhóm này
        if invalid:
            continue
        # Nếu hợp lệ → tính độ đều của các khoảng cách
        score = float(np.var(gaps))
        # Lưu lại nhóm này để xét tiếp
        candidates.append((score, win))
    candidates.sort(key=lambda x: x[0])
        
    picked: List[List[int]] = []
    for _, win in candidates:
        if len(picked) >= 2:
            break
        overlap = False
        for p  in picked:
            if len(set(p).intersection(set(win))) >=2:
                overlap = True
                break
        if not overlap:
            picked.append(win)
    def get_position(g):
        if len(g) > 0:
            return np.mean(g)
        else:
            return 1e9

    picked.sort(key=get_position) 
    return picked
   
   
#hàm chính để phát hiện các dòng nhạc trong ảnh, bao gồm các bước như nhị phân hóa ảnh, 
#nhấn mạnh các đường thẳng ngang, tìm các hàng ứng viên, gộp các hàng gần nhau 
#và cuối cùng gộp các dòng thẳng thành các nhóm hàng nhạc
def detect_staff_lines(img_bgr: np.ndarray, cfg: StaffDetectionConfig) ->Dict[str, Any]:
    bw = binarize(img_bgr)
    line_mask = emphasize_horizontal_lines(bw)
    
    cand_rows = find_candidate_rows(line_mask, cfg.row_black_ratio_threshold)
    merged_ys = merge_nearby_rows(cand_rows, cfg.merge_y_distance)
    satves = group_into_staves(merged_ys, cfg)
    
    return {
        "line_ys": merged_ys,
        "staves": satves,
    }