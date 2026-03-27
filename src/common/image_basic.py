from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

@dataclass
#cấu hình để tiền xử lý ảnh, bao gồm các tham số như tỷ lệ thay đổi kích thước, độ tương phản, độ sáng và tùy chọn khử nhiễu ánh sáng
class PreprocessConfig:
    resize_scale: float = 1.0
    contrast: float = 1.0
    brightness: int = 0
    denoise_light: bool = True
    
    
#hàm đọc ảnh từ đường dẫn và trả về một mảng numpy chứa dữ liệu ảnh ở định dạng BGR (Blue, Green, Red)
def read_bgr(image_path: Path) -> np.ndarray:
    img = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"Không thể đọc hình ảnh: {image_path}")
    return img


#hàm thay đổi kích thước ảnh dựa trên tỷ lệ đã cho, nếu tỷ lệ là 1.0 hoặc gần bằng 1.0, hàm sẽ trả về ảnh gốc mà không thay đổi
def resize_by_scale(img_bgr: np.ndarray, scale: float) -> np.ndarray:
    if scale is None or abs(scale - 1.0) < 1e-6:
        return img_bgr
    h, w = img_bgr.shape[:2]
    new_size = (int(w * scale), int(h * scale))
    return cv2.resize(img_bgr, new_size, interpolation=cv2.INTER_AREA) 


#hàm điều chỉnh độ tương phản và độ sáng của ảnh dựa trên các tham số đã cho, sau đó áp dụng bộ lọc bilateral nếu tùy chọn khử nhiễu ánh sáng được bật
def adjust_contrast_brightness(
    img_bgr: np.ndarray,
    contrast: float,
    brightness: int,
    denoise_light: bool,
) -> np.ndarray:
    out = img_bgr.astype(np.float32)
    out = out * float(contrast) + float(brightness)
    out = np.clip(out, 0, 255).astype(np.uint8)
    
    #nếu tùy chọn khử nhiễu ánh sáng được bật, hàm sẽ áp dụng bộ lọc bilateral để giảm nhiễu trong ảnh mà vẫn giữ được chi tiết và cạnh sắc nét
    if denoise_light:
        out = cv2.bilateralFilter(out, d=5, sigmaColor=50, sigmaSpace=50)
        
    return out
     
     
#hàm tổng hợp để thực hiện toàn bộ quá trình tiền xử lý ảnh, bao gồm thay đổi kích thước, điều chỉnh độ tương phản và độ sáng, và khử nhiễu ánh sáng nếu được cấu hình
def preprocess_basic(img_bgr: np.ndarray, cfg: PreprocessConfig) -> np.ndarray:
    img = resize_by_scale(img_bgr, cfg.resize_scale)
    img = adjust_contrast_brightness(
        img, cfg.contrast, cfg.brightness, cfg.denoise_light
    )
    return img