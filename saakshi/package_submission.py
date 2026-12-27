"""Build a clean, leak-checked archive for sharing Saakshi.

Includes code, tests, config, pinned requirements, our docs, and outputs/predictions.json
(if present). Strictly excludes data/, .env, .venv/, caches, weights, raw images, and private docs.
"""

from __future__ import annotations

import json
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT_ZIP = ROOT / "outputs" / "saakshi_submission.zip"

INCLUDE_FILES = [
    "app.py",
    "assets/style.css",
    "README.md",
    "requirements.txt",
    ".env.example",
    ".gitignore",
    "config/rules.toml",
    ".streamlit/config.toml",
    "docs/facts.md",
    "docs/ppt_content.md",
    "docs/video_script.md",
    "outputs/Saakshi_Velocity_Trackers.pptx",
    "outputs/predictions.json",
    "outputs/Saakshi.mp4",
    "models/yolo_plate.onnx",
]
INCLUDE_DIRS = ["saakshi", "tests", "tools"]

FORBIDDEN_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".docx", ".pt", ".pth", ".pyc"}
FORBIDDEN_PARTS = {".env", ".venv", ".venv_train", "venv", "data", "__pycache__", ".pytest_cache"}


def build_submission_zip(root: Path = ROOT, out_zip: Path = OUT_ZIP) -> dict:
    files_to_add: list[tuple[Path, str]] = []
    for rel in INCLUDE_FILES:
        p = root / rel
        if p.is_file():
            files_to_add.append((p, rel.replace("\\", "/")))

    # Include only synthetic UI screenshots in assets/ (verified zero PII, referenced by README.md).
    assets_dir = root / "assets"
    if assets_dir.is_dir():
        for p in sorted(assets_dir.glob("Screenshot *.png")):
            files_to_add.append((p, p.relative_to(root).as_posix()))

    for dname in INCLUDE_DIRS:
        dpath = root / dname
        if not dpath.is_dir():
            continue
        for p in sorted(dpath.rglob("*")):
            if not p.is_file():
                continue
            rel = p.relative_to(root).as_posix()
            parts = set(p.relative_to(root).parts)
            if parts & FORBIDDEN_PARTS or p.suffix.lower() in FORBIDDEN_EXTS:
                continue
            files_to_add.append((p, rel))

    # Safety assertions before creating archive
    for _, arcname in files_to_add:
        arc_parts = set(arcname.split("/"))
        ext = Path(arcname).suffix.lower()
        assert arcname != ".env" and not arcname.endswith("/.env"), f"Secret leaked: {arcname}"
        assert not (arc_parts & {"data", ".venv", ".venv_train", "venv"}), f"Forbidden dir leaked: {arcname}"
        is_allowed_ui_shot = arcname.startswith("assets/Screenshot ") and ext == ".png"
        if not is_allowed_ui_shot:
            assert ext not in FORBIDDEN_EXTS, f"Forbidden extension leaked: {arcname}"

    out_zip.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for src, arcname in files_to_add:
            zf.write(src, arcname)

    with zipfile.ZipFile(out_zip, "r") as zf:
        bad = zf.testzip()
        assert bad is None, f"Corrupt zip entry: {bad}"
        entries = zf.namelist()

    return {
        "zip_path": str(out_zip),
        "size_kb": round(out_zip.stat().st_size / 1024, 1),
        "file_count": len(entries),
        "includes_predictions_json": "outputs/predictions.json" in entries,
        "entries": entries,
    }


def main() -> int:
    print(json.dumps(build_submission_zip(), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
