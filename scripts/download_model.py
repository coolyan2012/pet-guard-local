#!/usr/bin/env python3
"""Download a YOLO nano checkpoint and export ONNX.

The .pt download and the .onnx file stay on your machine. Do not commit them.

Requires the export extra::

    pip install -r requirements-export.txt
    python scripts/download_model.py

Default model is ``yolo11n.pt``. ``yolov8n.pt`` uses the same ONNX layout.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Export a YOLO nano model to ONNX.")
    parser.add_argument(
        "--model",
        default="yolo11n.pt",
        help="Ultralytics model name or a local .pt path (default: yolo11n.pt)",
    )
    parser.add_argument(
        "--output",
        default="models/yolo11n.onnx",
        help="where to write the ONNX file",
    )
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--opset", type=int, default=12)
    args = parser.parse_args(argv)

    try:
        from ultralytics import YOLO
    except ImportError:
        print(
            "ultralytics is not installed.\n"
            "  pip install -r requirements-export.txt\n"
            "Then re-run this script. It downloads the .pt from Ultralytics and "
            "writes an ONNX file. Neither file is committed by this repository.",
            file=sys.stderr,
        )
        return 1

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    model = YOLO(args.model)
    exported = Path(model.export(format="onnx", imgsz=args.imgsz, opset=args.opset, simplify=True))
    if exported.resolve() != output.resolve():
        exported.replace(output)
    print(f"Wrote {output.resolve()}")
    print("This file is gitignored. Point detector.model_path at it.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
