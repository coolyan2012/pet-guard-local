#!/usr/bin/env python3
"""Convert YOLO ONNX to RKNN. UNTESTED on real RK3588 hardware.

Run this on an x86 Linux build machine where rknn-toolkit2 is installed.
The toolkit version must match the librknnrt on the board. The board itself
uses rknn-toolkit-lite2, which is a different package. See docs/rk3588.md.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pet_guard.rknn_export import convert_onnx_to_rknn  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Convert ONNX to RKNN. UNTESTED on real RK3588 hardware."
    )
    parser.add_argument("--onnx", required=True, help="path to the YOLO ONNX file")
    parser.add_argument("--out", required=True, help="path to write the .rknn file")
    parser.add_argument("--platform", default="rk3588")
    parser.add_argument(
        "--quantize",
        action="store_true",
        help="INT8 quantization (needs --dataset). Also UNTESTED.",
    )
    parser.add_argument(
        "--dataset",
        default=None,
        help="text file of calibration image paths, one per line",
    )
    args = parser.parse_args(argv)
    return convert_onnx_to_rknn(
        args.onnx,
        args.out,
        platform=args.platform,
        quantize=args.quantize,
        dataset=args.dataset,
    )


if __name__ == "__main__":
    sys.exit(main())
