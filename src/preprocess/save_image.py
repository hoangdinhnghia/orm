from __future__ import annotations
from pathlib import Path
import cv2
import numpy as np

def save_png(path: Path, img_bgr: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    # Save as JPEG with quality 85 to reduce file size (PNG was 20-50x larger)
    ok = cv2.imwrite(str(path), img_bgr, [cv2.IMWRITE_JPEG_QUALITY, 85])
    
    if not ok:
        raise ValueError(f"Không thể lưu hình ảnh: {path}")