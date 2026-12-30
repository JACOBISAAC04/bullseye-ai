import pytest

from app.analysis import hoop_detector
import math
from pathlib import Path

from app.analysis.hoop_detector import (
    DEFAULT_IMGSZ,
    DEFAULT_WEIGHTS,
    LEGACY_HOOP_WEIGHTS,
    RIM_TOP_BAND_H_OVER_W,
    HoopDetector,
    box_mode_for_classes,
    imgsz_from_env,
    rim_top_band,
    validate_imgsz,
)


def test_default_imgsz_is_original_960():
    assert DEFAULT_IMGSZ == 960
    assert imgsz_from_env({}) == 960
    assert imgsz_from_env({"BULLSEYE_HOOP_IMGSZ": "  "}) == 960


def test_env_imgsz_accepts_valid_sizes():
    assert imgsz_from_env({"BULLSEYE_HOOP_IMGSZ": "1280"}) == 1280
    assert imgsz_from_env({"BULLSEYE_HOOP_IMGSZ": " 640 "}) == 640


@pytest.mark.parametrize("raw", ["abc", "-960", "960.0", "1e3", "1000", "0", "4096"])
def test_env_imgsz_rejects_invalid(raw):
    with pytest.raises(ValueError):
        imgsz_from_env({"BULLSEYE_HOOP_IMGSZ": raw})


@pytest.mark.parametrize("value", [960.0, True, "960", None, 300, 1953])
def test_validate_imgsz_rejects_non_int_or_out_of_range(value):
    with pytest.raises(ValueError):
        validate_imgsz(value)


class _FakeResult:
    boxes = []


class _FakeModel:
    def __init__(self, names=None):
        self.names = names if names is not None else {0: "rim"}
        self.calls = []

    def __call__(self, frame, **kwargs):
        self.calls.append(kwargs)
        return [_FakeResult()]


def test_detector_passes_imgsz_to_model(monkeypatch):
    fake = _FakeModel()
    monkeypatch.setattr(hoop_detector, "YOLO", lambda weights: fake)
    assert HoopDetector()._detect(object()) is None
    assert HoopDetector(imgsz=1280)._detect(object()) is None
    assert [call["imgsz"] for call in fake.calls] == [960, 1280]


def test_detector_rejects_bad_imgsz_before_loading_weights(monkeypatch):
    def _fail(weights):
        raise AssertionError("weights must not load")

    monkeypatch.setattr(hoop_detector, "YOLO", _fail)
    with pytest.raises(ValueError):
        HoopDetector(imgsz=1000)


# --- rim model swap (owner-approved 2026-12-05, config c) ---


class _Tensor:
    def __init__(self, values):
        self._values = values

    def __getitem__(self, index):
        return self

    def tolist(self):
        return list(self._values)

    def __float__(self):
        return float(self._values[0])


class _Box:
    def __init__(self, conf, xyxy):
        self.conf = [conf]
        self.xyxy = _Tensor(xyxy)


class _BoxResult:
    def __init__(self, boxes):
        self.boxes = boxes


class _BoxModel:
    def __init__(self, names, boxes):
        self.names = names
        self._boxes = boxes

    def __call__(self, frame, **kwargs):
        return [_BoxResult(self._boxes)]


def _detector(monkeypatch, names, boxes):
    model = _BoxModel(names, boxes)
    monkeypatch.setattr(hoop_detector, "YOLO", lambda weights: model)
    return HoopDetector()


def test_default_weights_are_the_rim_model_and_legacy_is_kept():
    assert DEFAULT_WEIGHTS == "app/models/hoop_detector/rim_yolo26s.pt"
    assert LEGACY_HOOP_WEIGHTS == "app/models/hoop_detector/best.pt"
    assert RIM_TOP_BAND_H_OVER_W == 0.32


def test_default_weights_load_as_rim_top_band_and_legacy_as_full_box():
    for weights, mode in ((DEFAULT_WEIGHTS, "top_band"), (LEGACY_HOOP_WEIGHTS, "full_box")):
        path = Path(weights)
        if not path.is_file() or path.stat().st_size < 1_000_000:
            pytest.skip("model weights not present (run git lfs pull)")
        assert HoopDetector(weights=weights).box_mode == mode


@pytest.mark.parametrize(
    "names, mode",
    [({0: "rim"}, "top_band"), ({0: "hoop"}, "full_box"), (["rim"], "top_band"), (("hoop",), "full_box")],
)
def test_box_mode_for_classes(names, mode):
    assert box_mode_for_classes(names) == mode


@pytest.mark.parametrize(
    "names",
    [{}, {0: "ball"}, {0: "rim", 1: "hoop"}, ["Rim"], "rim", None, {0: None}],
)
def test_box_mode_for_classes_rejects_other_models(names):
    with pytest.raises(ValueError):
        box_mode_for_classes(names)


def test_detector_rejects_weights_with_other_classes_on_load(monkeypatch):
    monkeypatch.setattr(hoop_detector, "YOLO", lambda weights: _FakeModel(names={0: "ball"}))
    with pytest.raises(ValueError):
        HoopDetector()


def test_rim_top_band_keeps_top_edge_x_w_and_conf():
    box = {"x": 100.0, "y": 200.0, "w": 50.0, "h": 100.0, "conf": 0.8}
    band = rim_top_band(box)
    assert band["x"] == 100.0 and band["w"] == 50.0 and band["conf"] == 0.8
    assert math.isclose(band["h"], 16.0)
    assert math.isclose(band["y"] - band["h"] / 2, 150.0)  # top edge unchanged
    assert math.isclose(band["y"], 158.0)
    assert box == {"x": 100.0, "y": 200.0, "w": 50.0, "h": 100.0, "conf": 0.8}  # input not mutated


@pytest.mark.parametrize(
    "change",
    [{"w": 0.0}, {"h": -1.0}, {"x": float("nan")}, {"y": float("inf")}, {"w": True}, {"h": "10"}, {"y": None}],
)
def test_rim_top_band_rejects_bad_boxes(change):
    box = {"x": 100.0, "y": 200.0, "w": 50.0, "h": 100.0, "conf": 0.8, **change}
    with pytest.raises(ValueError):
        rim_top_band(box)


def test_rim_detection_reports_top_band_of_highest_confidence_box(monkeypatch):
    detector = _detector(
        monkeypatch,
        {0: "rim"},
        [_Box(0.4, [0, 0, 10, 10]), _Box(0.9, [75.0, 150.0, 125.0, 250.0])],
    )
    box = detector._detect(object())
    assert box["conf"] == 0.9
    assert (box["x"], box["w"]) == (100.0, 50.0)
    assert math.isclose(box["h"], 16.0) and math.isclose(box["y"], 158.0)
    assert detector.detect_frame(object()) == box


def test_hoop_detection_keeps_full_box(monkeypatch):
    detector = _detector(monkeypatch, {0: "hoop"}, [_Box(0.9, [75.0, 150.0, 125.0, 250.0])])
    assert detector._detect(object()) == {"x": 100.0, "y": 200.0, "w": 50.0, "h": 100.0, "conf": 0.9}


def test_no_detection_stays_none_for_rim(monkeypatch):
    assert _detector(monkeypatch, {0: "rim"}, [])._detect(object()) is None
