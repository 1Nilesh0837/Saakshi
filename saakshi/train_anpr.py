"""Fine-tune YOLOv8n Indian plate detector on witvix/indian-truck-license-plates-sample (CC-BY-NC-4.0).

Splits 470 real Indian vehicle images into SHA-256 deduplicated train (75%) / val (10%) / test (15%)
strictly under E:/Saakshi/data/anpr/witvix_yolo_split/, trains on GPU (RTX 4050), exports both
D:/Projects/Saakshi/models/yolo_plate.pt and D:/Projects/Saakshi/models/yolo_plate.onnx (CPU runtime).

Attribution: witvix/indian-truck-license-plates-sample (CC-BY-NC-4.0, Hugging Face) — non-commercial
non-commercial research use only. Never redistribute or track/contact vehicle owners.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import random
import shutil
from collections import defaultdict
from pathlib import Path
from typing import Any

from saakshi.config import load_config
from saakshi.env import configure_runtime_env

DATASET_ID = "witvix/indian-truck-license-plates-sample"
DATASET_LICENSE = "CC-BY-NC-4.0"


def prepare_witvix_split(
    src_dir: Path,
    split_dir: Path,
    seed: int = 42,
    val_frac: float = 0.10,
    test_frac: float = 0.15,
) -> tuple[Path, dict[str, Any]]:
    """Create SHA-256 deduplicated YOLO train/val/test folders + test ground-truth JSON."""
    img_dir = src_dir / "images"
    lbl_dir = src_dir / "labels"
    if not img_dir.is_dir() or not lbl_dir.is_dir():
        raise FileNotFoundError(f"Expected images/ and labels/ inside {src_dir}")

    # Load ground-truth OCR plate metadata (one image can have multiple plates).
    gt_by_image: dict[str, list[dict[str, Any]]] = defaultdict(list)
    plates_csv = src_dir / "plates.csv"
    if plates_csv.is_file():
        for r in csv.DictReader(plates_csv.open(encoding="utf-8")):
            name = Path(r["image"]).name
            gt_by_image[name].append(
                {
                    "bbox": [int(float(r["x_min"])), int(float(r["y_min"])), int(float(r["x_max"])), int(float(r["y_max"]))],
                    "number": (r.get("plate_text") or "").strip(),
                    "plate_type": (r.get("layout") or "UNKNOWN").strip().upper(),
                }
            )

    # Deduplicate by SHA-256 so identical images never leak across train/val/test.
    groups: dict[str, list[Path]] = defaultdict(list)
    for p in sorted(img_dir.glob("*")):
        if not p.is_file() or p.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
            continue
        if not (lbl_dir / f"{p.stem}.txt").is_file():
            continue
        groups[hashlib.sha256(p.read_bytes()).hexdigest()].append(p)

    group_keys = sorted(groups)
    rng = random.Random(seed)
    rng.shuffle(group_keys)

    n = len(group_keys)
    n_test = max(1, round(n * test_frac))
    n_val = max(1, round(n * val_frac))
    split_assign: dict[str, str] = {}
    for i, gk in enumerate(group_keys):
        if i < n_test:
            split_assign[gk] = "test"
        elif i < n_test + n_val:
            split_assign[gk] = "val"
        else:
            split_assign[gk] = "train"

    if split_dir.exists():
        shutil.rmtree(split_dir)
    counts = {"train": 0, "val": 0, "test": 0}
    test_records: list[dict[str, Any]] = []
    for gk, paths in groups.items():
        sp = split_assign[gk]
        out_img_d = split_dir / "images" / sp
        out_lbl_d = split_dir / "labels" / sp
        out_img_d.mkdir(parents=True, exist_ok=True)
        out_lbl_d.mkdir(parents=True, exist_ok=True)
        for p in paths:
            shutil.copy2(p, out_img_d / p.name)
            shutil.copy2(lbl_dir / f"{p.stem}.txt", out_lbl_d / f"{p.stem}.txt")
            counts[sp] += 1
            if sp == "test":
                test_records.append(
                    {
                        "inspection_id": p.stem,
                        "image_path": str(out_img_d / p.name),
                        "plates": gt_by_image.get(p.name, []),
                    }
                )

    data_yaml = split_dir / "data.yaml"
    data_yaml.write_text(
        "\n".join(
            [
                f"path: {split_dir.as_posix()}",
                "train: images/train",
                "val: images/val",
                "test: images/test",
                "nc: 1",
                "names: ['license_plate']",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    (split_dir / "test_plate_gt.json").write_text(json.dumps(test_records, indent=2), encoding="utf-8")
    summary = {
        "unique_sha256_groups": n,
        "dup_extra_copies": sum(len(v) - 1 for v in groups.values()),
        "split_counts": counts,
        "test_plate_annotations": sum(len(r["plates"]) for r in test_records),
    }
    return data_yaml, summary


def train_and_export(
    epochs: int = 40,
    imgsz: int = 640,
    batch: int = 16,
    base_model: str = "yolov8n.pt",
    device: str = "0",
) -> dict[str, Any]:
    configure_runtime_env()
    cfg = load_config()
    data_root = Path(cfg["paths"]["data_dir"])
    models_root = Path(cfg["paths"]["models_dir"])
    cache_root = Path(cfg["paths"]["cache_dir"])

    src_dir = data_root / "anpr" / "indian_plates_witvix"
    split_dir = data_root / "anpr" / "witvix_yolo_split"
    runs_dir = cache_root / "yolo_runs"
    base_weight_path = models_root / base_model
    final_pt = models_root / "yolo_plate.pt"
    final_onnx = models_root / "yolo_plate.onnx"
    models_root.mkdir(parents=True, exist_ok=True)
    runs_dir.mkdir(parents=True, exist_ok=True)
    os.environ["YOLO_CONFIG_DIR"] = str(cache_root / "ultralytics")
    os.environ["ULTRALYTICS_HOME"] = str(cache_root / "ultralytics")

    data_yaml, split_summary = prepare_witvix_split(src_dir, split_dir)
    print("SPLIT_SUMMARY:", json.dumps(split_summary), flush=True)

    # Installed in .venv_train (GPU training env), not in lightweight CPU .venv.
    from ultralytics import YOLO  # pyrefly: ignore[missing-import]

    # Download base yolov8n.pt strictly into D:/Projects/Saakshi/models/
    model = YOLO(str(base_weight_path))
    model.train(
        data=str(data_yaml),
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        device=device,
        workers=2,
        patience=12,
        project=str(runs_dir),
        name="saakshi_witvix_v1",
        exist_ok=True,
        plots=False,
    )

    best_pt = runs_dir / "saakshi_witvix_v1" / "weights" / "best.pt"
    if not best_pt.is_file():
        raise FileNotFoundError(f"Missing trained checkpoint: {best_pt}")
    shutil.copy2(best_pt, final_pt)

    trained = YOLO(str(final_pt))
    test_metrics = trained.val(data=str(data_yaml), split="test", device=device, imgsz=imgsz, plots=False)

    # Export ONNX for CPU inference inside lean .venv (no PyTorch required!).
    exported = trained.export(format="onnx", imgsz=imgsz, opset=17, simplify=False)
    if Path(exported).resolve() != final_onnx.resolve():
        shutil.copy2(Path(exported), final_onnx)

    report = {
        "dataset": DATASET_ID,
        "license": DATASET_LICENSE,
        "base_model": base_model,
        "epochs": epochs,
        "imgsz": imgsz,
        "split": split_summary,
        "exported_pt": str(final_pt),
        "exported_onnx": str(final_onnx),
        "heldout_test_detection": {
            "precision": round(float(test_metrics.box.mp), 4),
            "recall": round(float(test_metrics.box.mr), 4),
            "map50": round(float(test_metrics.box.map50), 4),
            "map50_95": round(float(test_metrics.box.map), 4),
        },
    }
    meta_out = data_root / "saakshi_meta" / "yolo_plate_eval.json"
    meta_out.parent.mkdir(parents=True, exist_ok=True)
    meta_out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Train YOLOv8n Indian plate detector on witvix dataset.")
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--device", default="0")
    args = parser.parse_args(argv)
    print(json.dumps(train_and_export(epochs=args.epochs, imgsz=args.imgsz, batch=args.batch, device=args.device), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
