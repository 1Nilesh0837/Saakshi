"""One-command CLI entrypoint for Saakshi (Phase 1 skeleton)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Sequence

from saakshi import __version__
from saakshi.config import DEFAULT_CONFIG_PATH, load_config
from saakshi.models import EvidencePassport, Verdict


def build_skeleton_passport(config: dict, project_root: Path) -> EvidencePassport:
    """Report workspace readiness without guessing a verdict on missing evidence."""
    required = list(config["verdict"]["require_key_inputs"])
    return EvidencePassport(
        verdict=Verdict(config["verdict"]["insufficient"]),
        trust_score=None,
        score_note=config["trust_score"]["score_note"],
        fields={},
        findings=[],
        next_photo=None,
        missing_inputs=required,
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="saakshi",
        description="Saakshi vehicle evidence checker (Phase 1 skeleton).",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG_PATH,
        help="Path to rules TOML file.",
    )
    args = parser.parse_args(argv)

    config = load_config(args.config)
    root = args.config.resolve().parent.parent
    docs_dir = root / config["paths"]["docs_dir"]
    data_dir = root / config["paths"]["data_dir"]

    # shortcut: Phase 1 reports skeleton readiness only; OCR/ANPR/API readers arrive in Phases 3-7.
    passport = build_skeleton_passport(config, root)
    payload = {
        "app": "Saakshi",
        "version": __version__,
        "phase": 10,
        "commands": {
            "predict": "python -m saakshi.predict --input-dir <dir> --out outputs/predictions.json",
            "evaluate": "python -m saakshi.evaluate --pred outputs/predictions.json --check-schema",
            "ui": "streamlit run app.py",
            "mock_api": "uvicorn saakshi.mock_api:app --port 8000",
        },
        "workspace": {
            "docs_present": docs_dir.is_dir() and any(docs_dir.iterdir()),
            "data_present": data_dir.is_dir() and any(data_dir.iterdir()),
        },
        "passport": passport.to_dict(),
    }
    print(json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
