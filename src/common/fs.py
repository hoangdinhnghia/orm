from __future__ import annotations
from pathlib import Path
from typing import List

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".gif", ".bmp", ".tiff", ".tif"}

#hàm để lấy tất cả các file trong một thư mục cụ thể
def ensuare_dir(path: str | Path) -> Path:
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p
#hàm để liệt kê tất cả các file ảnh trong một thư mục cụ thể
def list_images(root_dir: Path) -> List[Path]:
    inmages = [p for p in root_dir.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTS]
    return sorted(inmages)