"""Pin caches/temp to E:/Saakshi and model weights to D:/Projects/Saakshi/models.

Call configure_runtime_env() before importing CV, OCR, Torch, or HF libraries
so nothing spills onto C:.
"""

from __future__ import annotations

import os
from pathlib import Path

from saakshi.config import load_config


def configure_runtime_env(config: dict | None = None) -> dict[str, str]:
    cfg = config if config is not None else load_config()
    paths = cfg["paths"]
    cache_root = Path(paths.get("cache_dir", "E:/Saakshi/cache"))
    tmp_root = Path(paths.get("tmp_dir", "E:/Saakshi/tmp"))
    models_root = Path(paths.get("models_dir", "models"))

    # On Linux/cloud deployments where E:/ does not exist, leave OS temp/cache defaults untouched.
    if str(cache_root).upper().startswith("E:") and not Path("E:/").is_dir():
        return {}
    if not models_root.is_absolute():
        models_root = Path(__file__).resolve().parent.parent / models_root

    targets = {
        "TMP": str(tmp_root),
        "TEMP": str(tmp_root),
        "PIP_CACHE_DIR": str(cache_root / "pip"),
        "XDG_CACHE_HOME": str(cache_root),
        "HF_HOME": str(models_root / "hf"),
        "TORCH_HOME": str(models_root / "torch"),
        "YOLO_CONFIG_DIR": str(cache_root / "ultralytics"),
        "PADDLE_HOME": str(models_root / "paddle"),
        "PADDLE_PDX_CACHE_HOME": str(models_root / "paddlex"),
        "MODELSCOPE_CACHE": str(cache_root / "modelscope"),
        "AISTUDIO_CACHE": str(cache_root / "aistudio"),
        "PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK": "True",
    }
    for key, val in targets.items():
        Path(val).mkdir(parents=True, exist_ok=True)
        os.environ.setdefault(key, val)
    return targets
