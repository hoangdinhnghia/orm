from __future__ import annotations
from typing import List
import cv2
import numpy as np

def draw_staff_lines(img_bgr: np.ndarray, staves: List[List[int]]) -> np.ndarray:
    out = img_bgr.copy()
    h, w = out.shape[:2]
    
    colors = [
        (0, 0, 255),   # đỏ - treble
        (0, 128, 255),   # cam - bass 
    ]
    
    for staff_index, staff in enumerate(staves):
        # chọn màu cho khuông
        if staff_index < len(colors):
            color = colors[staff_index]
        else:
            color = (0, 255, 255)  # màu mặc định

        # vẽ từng dòng trong khuông
        for y in staff:
            start_point = (0, int(y))
            end_point = (w - 1, int(y))

            cv2.line(out, start_point, end_point, color, 2)
            
    return out