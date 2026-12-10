"""The RKNN path must say it is untested and must not pretend the toolkit exists."""

import importlib.util
from pathlib import Path

import pytest

from pet_guard.rknn_detect import RknnDetector
from pet_guard.rknn_export import convert_onnx_to_rknn

ROOT = Path(__file__).resolve().parents[1]


def test_docs_and_export_say_untested(capsys):
    text = (ROOT / "docs" / "rk3588.md").read_text(encoding="utf-8")
    assert "UNTESTED" in text
    assert "rknn-toolkit2" in text
    assert "rknn-toolkit-lite2" in text
    if importlib.util.find_spec("rknn") is not None:
        pytest.skip("rknn-toolkit2 is installed; conversion itself was not run")
    code = convert_onnx_to_rknn("missing.onnx", "missing.rknn")
    assert code == 2
    assert "UNTESTED" in capsys.readouterr().out


def test_detector_refuses_to_start_without_lite_runtime():
    if importlib.util.find_spec("rknnlite") is not None:
        pytest.skip("rknn-toolkit-lite2 is installed; hardware init was not run")
    with pytest.raises(RuntimeError, match="UNTESTED"):
        RknnDetector("models/yolo11n.rknn")


def test_download_script_reports_missing_ultralytics(monkeypatch, capsys):
    import importlib.util

    script = ROOT / "scripts" / "download_model.py"
    spec = importlib.util.spec_from_file_location("download_model_script", script)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    real_import = __import__

    def _blocked(name, globals=None, locals=None, fromlist=(), level=0):
        if name == "ultralytics" or name.startswith("ultralytics."):
            raise ImportError("blocked for the test")
        return real_import(name, globals, locals, fromlist, level)

    monkeypatch.setattr("builtins.__import__", _blocked)
    code = module.main(["--output", "models/yolo11n.onnx"])
    assert code == 1
    assert "ultralytics" in capsys.readouterr().err
