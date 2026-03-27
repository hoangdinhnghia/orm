from __future__ import annotations
from pathlib import Path
import json
import yaml
from tqdm import tqdm

from common.logger import log
from common.fs import ensuare_dir, list_images
from common.image_basic import read_bgr
import preprocess.save_image

from staff.staff_detect import StaffDetectionConfig, detect_staff_lines
from staff.debug_draw import draw_staff_lines


def load_config(path: Path) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def relative_stem(path: Path, root: Path) -> str:
    rel = path.relative_to(root)
    return str(rel.with_suffix("")).replace("\\", "/")


def main() -> None:
    project_root = Path(__file__).resolve().parents[1]
    cfg = load_config(project_root / "src" / "config.yaml")

    pre_dir = project_root / cfg["paths"]["images_preprocessed_dir"]
    debug_dir = ensuare_dir(project_root / cfg["paths"]["debug_dir"])
    artifacts_dir = ensuare_dir(project_root / cfg["paths"]["artifacts_dir"])
    logs_dir = ensuare_dir(project_root / cfg["paths"]["logs_dir"])

    images = list_images(pre_dir)
    if not images:
        log(f"No preprocessed images found in: {pre_dir}")
        log("Run week01 first: python src/run_1.1.py")
        return

    sd_raw = cfg.get("staff_detection", {})
    sd_cfg = StaffDetectionConfig(
        row_black_ratio_threshold=float(sd_raw.get("row_black_ratio_threshold", 0.08)),
        merge_y_distance=int(sd_raw.get("merge_y_distance", 2)),
        min_line_gap=int(sd_raw.get("min_line_gap", 4)),
        max_line_gap=int(sd_raw.get("max_line_gap", 60)),
    )

    log_path = logs_dir / "week02.log"
    with open(log_path, "w", encoding="utf-8") as f:
        f.write("WEEK02 LOG\n\n")
        f.write(f"Total images: {len(images)}\n\n")

    log(f"Week02: staff detection on {len(images)} images...")

    for img_path in tqdm(images, desc="Week02 staff detection"):
        stem = relative_stem(img_path, pre_dir)

        try:
            img = read_bgr(img_path)
            result = detect_staff_lines(img, sd_cfg)

            # save artifact json
            art_path = (artifacts_dir / stem).with_suffix(".staff.json")
            art_path.parent.mkdir(parents=True, exist_ok=True)
            with open(art_path, "w", encoding="utf-8") as f:
                json.dump(result, f, ensure_ascii=False, indent=2)

            # save debug overlay
            dbg = draw_staff_lines(img, result.get("staves", []))
            dbg_path = (debug_dir / stem).with_suffix(".staff.jpg")
            preprocess.save_image.save_jpg(dbg_path, dbg)

        except Exception as e:
            with open(log_path, "a", encoding="utf-8") as f:
                f.write(f"ERROR: {img_path}\n{repr(e)}\n\n")

    log(f"Week02 done.")
    log(f"Debug images: {debug_dir}")
    log(f"Artifacts: {artifacts_dir}")
    log(f"Log: {log_path}")


if __name__ == "__main__":
    main()