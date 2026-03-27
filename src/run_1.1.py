from __future__ import annotations

import os
from dataclasses import asdict
from functools import partial
from multiprocessing import Pool, cpu_count
from pathlib import Path
from typing import Dict, Tuple

import yaml
from tqdm import tqdm

from common.logger import log
from common.fs import ensuare_dir, list_images
from common.image_basic import PreprocessConfig, read_bgr, preprocess_basic
from preprocess.save_image import save_png


def load_config(path: Path) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def relative_stem(path: Path, root: Path) -> str:
    rel = path.relative_to(root)
    return str(rel.with_suffix("")).replace("\\", "/")


def build_preprocess_config(cfg: dict) -> PreprocessConfig:
    pp_cfg = cfg["preprocess"]
    return PreprocessConfig(
        resize_scale=float(pp_cfg.get("resize_scale", 1.0)),
        contrast=float(pp_cfg.get("contrast", 1.0)),
        brightness=int(pp_cfg.get("brightness", 0)),
        denoise_light=bool(pp_cfg.get("denoise_light", True)),
    )


def process_one(
    img_path_str: str,
    raw_dir_str: str,
    out_dir_str: str,
    pp_dict: Dict,
    skip_existing: bool,
) -> Tuple[bool, str]:
    """
    Returns (ok, message). message is error text if failed, or info if skipped.
    """
    img_path = Path(img_path_str)
    raw_dir = Path(raw_dir_str)
    out_dir = Path(out_dir_str)

    stem = relative_stem(img_path, raw_dir)
    out_path = (out_dir / stem).with_suffix(".jpg")

    if skip_existing and out_path.exists():
        return True, "SKIP"

    try:
        pp = PreprocessConfig(**pp_dict)
        img = read_bgr(img_path)
        img2 = preprocess_basic(img, pp)
        save_png(out_path, img2)
        return True, "OK"
    except Exception as e:
        return False, f"{img_path} :: {repr(e)}"


def main() -> None:
    project_root = Path(__file__).resolve().parents[1]
    cfg = load_config(project_root / "src" / "config.yaml")

    raw_dir = project_root / cfg["paths"]["images_raw_dir"]
    out_dir = ensuare_dir(project_root / cfg["paths"]["images_preprocessed_dir"])
    logs_dir = ensuare_dir(project_root / cfg["paths"]["logs_dir"])
    log_path = logs_dir / "week01_cached.log"

    images = list_images(raw_dir)
    if not images:
        log(f"No images found in: {raw_dir}")
        return

    # Controls (safe defaults)
    skip_existing = True
    # Use (CPU cores - 1) to keep system responsive; minimum 1
    workers = max(1, (cpu_count() or 1) - 1)

    pp = build_preprocess_config(cfg)
    pp_dict = asdict(pp)

    log(f"Week01 cached: total images={len(images)}")
    log(f"Output dir: {out_dir}")
    log(f"skip_existing={skip_existing}")
    log(f"workers={workers}")
    log(f"Log file: {log_path}")

    ok = 0
    failed = 0
    skipped = 0

    # Write header
    with open(log_path, "w", encoding="utf-8") as f:
        f.write("WEEK01 CACHED LOG\n\n")
        f.write(f"Total images: {len(images)}\n")
        f.write(f"skip_existing: {skip_existing}\n")
        f.write(f"workers: {workers}\n")
        f.write(f"preprocess: {pp_dict}\n\n")

    fn = partial(
        process_one,
        raw_dir_str=str(raw_dir),
        out_dir_str=str(out_dir),
        pp_dict=pp_dict,
        skip_existing=skip_existing,
    )

    # Important for Windows: multiprocessing must be under __main__ guard (we are)
    with Pool(processes=workers) as pool:
        for ok_flag, msg in tqdm(pool.imap_unordered(fn, [str(p) for p in images], chunksize=50), total=len(images)):
            if ok_flag and msg == "OK":
                ok += 1
            elif ok_flag and msg == "SKIP":
                skipped += 1
            else:
                failed += 1
                with open(log_path, "a", encoding="utf-8") as f:
                    f.write(f"{msg}\n")

    log(f"Done. ok={ok}, skipped={skipped}, failed={failed}")
    log(f"See: {log_path}")


if __name__ == "__main__":
    main()