"""Convert YOLO ONNX to RKNN with rknn-toolkit2.

UNTESTED on real RK3588 hardware. This module is the build-machine side.
The device side is ``rknn_detect.py`` (rknn-toolkit-lite2). The two packages
are different and their versions need to match the board's librknnrt.
"""

from __future__ import annotations

UNTESTED_NOTICE = "RKNN conversion is UNTESTED on real RK3588 hardware."


def convert_onnx_to_rknn(
    onnx_path: str,
    out_path: str,
    *,
    platform: str = "rk3588",
    quantize: bool = False,
    dataset: str | None = None,
) -> int:
    """Return 0 on export, 2 when the toolkit or dataset is missing, 1 on failure.

    The conversion itself has not been run on RK3588 hardware in this project.
    """
    print(f"NOTE: {UNTESTED_NOTICE}")
    try:
        from rknn.api import RKNN
    except ImportError:
        print(
            "rknn-toolkit2 is not installed (import rknn.api failed). "
            "Install the toolkit wheel that matches your board firmware on an "
            "x86 Linux build machine, then re-run. "
            f"{UNTESTED_NOTICE} See docs/rk3588.md."
        )
        return 2
    if quantize and not dataset:
        print("Quantization was requested but no --dataset file was given.")
        return 2

    rknn = RKNN(verbose=True)
    try:
        # mean 0 / std 255 matches letterbox_rgb_uint8 in rknn_detect.py.
        rknn.config(
            mean_values=[[0, 0, 0]],
            std_values=[[255, 255, 255]],
            target_platform=platform,
        )
        loaded = rknn.load_onnx(model=str(onnx_path))
        if loaded != 0:
            print(f"load_onnx failed ({loaded}). {UNTESTED_NOTICE}")
            return 1
        built = rknn.build(do_quantization=bool(quantize), dataset=dataset)
        if built != 0:
            print(f"rknn.build failed ({built}). {UNTESTED_NOTICE}")
            return 1
        exported = rknn.export_rknn(str(out_path))
        if exported != 0:
            print(f"export_rknn failed ({exported}). {UNTESTED_NOTICE}")
            return 1
    finally:
        release = getattr(rknn, "release", None)
        if callable(release):
            release()
    print(f"Wrote {out_path}. {UNTESTED_NOTICE}")
    return 0
