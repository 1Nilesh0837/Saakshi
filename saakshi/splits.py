"""Deduplicated train/val/test split and hand-labelling template generator.

Writes manifests and CSV templates inside E:/Saakshi/data/saakshi_meta/ (outside git)
so raw filenames and personal data never enter the repository.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from saakshi.config import load_config

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}
ORIENT_TAG_ID = 274

RC_LABEL_COLUMNS = [
    "sample_id",
    "rel_path",
    "folder",
    "doc_type",
    "state",
    "rc_number",
    "registration_date",
    "registration_validity",
    "chassis_number",
    "engine_number",
    "owner_name",
    "owner_serial",
    "fuel",
    "maker_model",
    "vehicle_class",
    "emission_norms",
    "financer",
    "address",
    "is_screenshot",
    "rotated_deg",
    "quality_notes",
]

ODO_LABEL_COLUMNS = [
    "sample_id",
    "rel_path",
    "split",
    "slot",
    "reading_km",
    "meter_type",
    "geo_tag_present",
    "lat",
    "long",
    "timestamp",
    "notes",
]

PLATE_LABEL_COLUMNS = [
    "sample_id",
    "rel_path",
    "plate_type",
    "plate_number",
    "bbox_x1",
    "bbox_y1",
    "bbox_x2",
    "bbox_y2",
]


def _odo_bucket(filename: str) -> str:
    low = filename.lower()
    for kw in ("odometer_reading", "odo_rpm", "bonnet", "damage", "dicky", "rc"):
        if kw in low:
            return kw
    return "other"


def _read_image_meta(path: Path) -> tuple[int | None, int | None, int | None]:
    """Read dimensions and EXIF orientation without loading pixels into logs/UI."""
    try:
        from PIL import Image  # optional in minimal venv
    except ImportError:
        return None, None, None
    try:
        with Image.open(path) as im:
            w, h = im.size
            exif = im.getexif()
            orient = int(exif[ORIENT_TAG_ID]) if exif and ORIENT_TAG_ID in exif else None
            return w, h, orient
    except Exception:
        return None, None, None


def _orientation_bucket(w: int | None, h: int | None) -> str:
    if w is None or h is None:
        return "unknown"
    return "portrait" if h > w else "landscape_or_sq"


def _assign_group_splits(
    groups: list[dict[str, Any]],
    val_ratio: float,
    seed: int,
    train_name: str,
    val_name: str,
) -> dict[str, str]:
    """Stratified split by primary stratum so duplicate groups never cross splits."""
    rng = random.Random(seed)
    by_stratum: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for g in groups:
        by_stratum[g["stratum"]].append(g)

    mapping: dict[str, str] = {}
    for stratum in sorted(by_stratum):
        bucket = list(by_stratum[stratum])
        bucket.sort(key=lambda x: x["group_id"])
        rng.shuffle(bucket)
        if len(bucket) == 1:
            n_val = 0
        else:
            n_val = max(1, round(len(bucket) * val_ratio))
            if n_val >= len(bucket):
                n_val = len(bucket) - 1
        for i, g in enumerate(bucket):
            mapping[g["group_id"]] = val_name if i < n_val else train_name
    return mapping


def _select_rc_label_sample(rows: list[dict[str, Any]], target: int, seed: int) -> list[dict[str, Any]]:
    """Round-robin across (folder, orientation) strata so val labels stay balanced."""
    rng = random.Random(seed)
    val_canonical = [r for r in rows if r["split"] == "val" and r["is_canonical"]]
    by_stratum: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for r in val_canonical:
        by_stratum[(r["folder"], r["orient_bucket"])].append(r)
    for k in by_stratum:
        by_stratum[k].sort(key=lambda x: x["sha256"])
        rng.shuffle(by_stratum[k])

    selected: list[dict[str, Any]] = []
    keys = sorted(by_stratum)
    while len(selected) < target and keys:
        next_keys: list[tuple[str, str]] = []
        for k in keys:
            if by_stratum[k] and len(selected) < target:
                selected.append(by_stratum[k].pop())
            if by_stratum[k]:
                next_keys.append(k)
        keys = next_keys
    return selected


def build_splits(
    dataset_root: Path,
    out_dir: Path,
    val_ratio: float = 0.20,
    seed: int = 42,
    rc_label_target: int = 180,
) -> dict[str, Any]:
    """Scan dataset_root, enforce zero leakage into RCTest, and write manifests/templates."""
    if not dataset_root.is_dir():
        raise FileNotFoundError(f"Dataset directory not found: {dataset_root}")

    records: list[dict[str, Any]] = []
    by_sha: dict[str, list[dict[str, Any]]] = defaultdict(list)

    for p in sorted(dataset_root.rglob("*")):
        if not p.is_file() or p.suffix.lower() not in IMAGE_EXTS:
            continue
        rel = str(p.relative_to(dataset_root)).replace("\\", "/")
        folder = str(p.parent.relative_to(dataset_root)).replace("\\", "/")
        raw = p.read_bytes()
        sha = hashlib.sha256(raw).hexdigest()
        w, h, orient = _read_image_meta(p)
        top_folder = folder.split("/")[0]
        rec = {
            "rel_path": rel,
            "folder": folder,
            "top_folder": top_folder,
            "sha256": sha,
            "size_bytes": len(raw),
            "ext": p.suffix.lower(),
            "width": w,
            "height": h,
            "orientation_exif": orient,
            "orient_bucket": _orientation_bucket(w, h),
            "bucket": _odo_bucket(p.name) if top_folder == "odo_rpm" else _orientation_bucket(w, h),
        }
        records.append(rec)
        by_sha[sha].append(rec)

    if not records:
        raise ValueError(f"No images found under {dataset_root}")

    # Hard leakage check: RCTest must never share exact bytes with any other folder.
    for sha, grp in by_sha.items():
        tops = {r["top_folder"] for r in grp}
        if "RCTest" in tops and len(tops) > 1:
            raise ValueError(f"Leakage detected: RCTest shares SHA-256 {sha[:12]} with {sorted(tops)}")

    rc_groups: list[dict[str, Any]] = []
    odo_groups: list[dict[str, Any]] = []
    group_id_by_sha: dict[str, str] = {}

    for idx, sha in enumerate(sorted(by_sha), start=1):
        grp = by_sha[sha]
        gid = f"g{idx:04d}"
        group_id_by_sha[sha] = gid
        tops = {r["top_folder"] for r in grp}
        if "RCTest" in tops:
            continue
        primary = grp[0]
        if primary["top_folder"] == "odo_rpm":
            odo_groups.append({"group_id": gid, "stratum": primary["bucket"]})
        else:
            rc_groups.append({"group_id": gid, "stratum": f"{primary['folder']}|{primary['orient_bucket']}"})

    rc_split_map = _assign_group_splits(rc_groups, val_ratio=val_ratio, seed=seed, train_name="train", val_name="val")
    odo_split_map = _assign_group_splits(odo_groups, val_ratio=val_ratio, seed=seed, train_name="odo_train", val_name="odo_val")

    seen_sha: set[str] = set()
    counts_by_folder_split: Counter[str] = Counter()
    dup_groups_count = sum(1 for grp in by_sha.values() if len(grp) > 1)
    dup_extra_count = sum(len(grp) - 1 for grp in by_sha.values() if len(grp) > 1)

    manifest_rows: list[dict[str, Any]] = []
    rc_idx = odo_idx = test_idx = 0
    for rec in sorted(records, key=lambda r: (r["folder"], r["sha256"], r["rel_path"])):
        sha = rec["sha256"]
        gid = group_id_by_sha[sha]
        is_canon = sha not in seen_sha
        seen_sha.add(sha)

        if rec["top_folder"] == "RCTest":
            split = "test"
            test_idx += 1
            sid = f"test_{test_idx:03d}"
        elif rec["top_folder"] == "odo_rpm":
            split = odo_split_map[gid]
            odo_idx += 1
            sid = f"odo_{odo_idx:03d}"
        else:
            split = rc_split_map[gid]
            rc_idx += 1
            sid = f"rc_{rc_idx:04d}"

        counts_by_folder_split[f"{rec['folder']}|{split}"] += 1
        manifest_rows.append(
            {
                "sample_id": sid,
                "rel_path": rec["rel_path"],
                "folder": rec["folder"],
                "split": split,
                "dup_group_id": gid,
                "is_canonical": is_canon,
                "sha256": sha,
                "size_bytes": rec["size_bytes"],
                "ext": rec["ext"],
                "bucket": rec["bucket"],
                "orient_bucket": rec["orient_bucket"],
                "width": rec["width"] if rec["width"] is not None else "",
                "height": rec["height"] if rec["height"] is not None else "",
                "orientation_exif": rec["orientation_exif"] if rec["orientation_exif"] is not None else "",
            }
        )

    out_dir.mkdir(parents=True, exist_ok=True)

    manifest_cols = list(manifest_rows[0].keys())
    with (out_dir / "manifest.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=manifest_cols)
        w.writeheader()
        w.writerows(manifest_rows)

    rc_sample = _select_rc_label_sample(manifest_rows, target=rc_label_target, seed=seed)
    with (out_dir / "label_template_rc.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=RC_LABEL_COLUMNS)
        w.writeheader()
        for r in rc_sample:
            w.writerow({"sample_id": r["sample_id"], "rel_path": r["rel_path"], "folder": r["folder"]})

    odo_rows = [r for r in manifest_rows if r["split"] in ("odo_train", "odo_val")]
    with (out_dir / "label_template_odo.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=ODO_LABEL_COLUMNS)
        w.writeheader()
        for r in odo_rows:
            w.writerow({"sample_id": r["sample_id"], "rel_path": r["rel_path"], "split": r["split"]})

    with (out_dir / "label_template_plate.csv").open("w", newline="", encoding="utf-8") as f:
        csv.DictWriter(f, fieldnames=PLATE_LABEL_COLUMNS).writeheader()

    split_totals = Counter(r["split"] for r in manifest_rows)
    canonical_totals = Counter(r["split"] for r in manifest_rows if r["is_canonical"])
    summary = {
        "seed": seed,
        "val_ratio": val_ratio,
        "total_images": len(manifest_rows),
        "unique_sha256": len(by_sha),
        "dup_groups": dup_groups_count,
        "dup_extra_copies": dup_extra_count,
        "splits_total": dict(sorted(split_totals.items())),
        "splits_canonical": dict(sorted(canonical_totals.items())),
        "by_folder_and_split": dict(sorted(counts_by_folder_split.items())),
        "label_template_rc_rows": len(rc_sample),
        "label_template_odo_rows": len(odo_rows),
        "rctest_leakage_detected": False,
        "output_dir": str(out_dir),
    }
    (out_dir / "split_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main(argv: list[str] | None = None) -> int:
    cfg = load_config()
    default_dataset = Path(cfg["paths"]["data_dir"]) / "Theme1 -Vehicle" / "dataset"
    default_out = Path(cfg["paths"]["data_dir"]) / "saakshi_meta"

    parser = argparse.ArgumentParser(description="Build deduplicated splits and label templates.")
    parser.add_argument("--dataset-root", type=Path, default=default_dataset)
    parser.add_argument("--out-dir", type=Path, default=default_out)
    parser.add_argument("--val-ratio", type=float, default=0.20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--rc-label-target", type=int, default=180)
    args = parser.parse_args(argv)

    summary = build_splits(
        args.dataset_root,
        args.out_dir,
        val_ratio=args.val_ratio,
        seed=args.seed,
        rc_label_target=args.rc_label_target,
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
