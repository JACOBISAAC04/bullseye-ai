import cv2
import numpy as np
import pytest

from app.analysis import input_quality as iq
from app.analysis.input_quality import VideoQualityError


def _probe(width=1280, height=720, fps=30.0, frame_count=100):
    return {"width": width, "height": height, "fps": fps, "frame_count": frame_count}


def _codes(warnings):
    return [item["code"] for item in warnings]


def test_good_video_has_no_format_warnings():
    assert iq.check_video_format(_probe()) == []
    assert iq.check_video_format(_probe(width=720, height=1280)) == []


def test_dev_reference_resolution_warns_but_passes():
    assert _codes(iq.check_video_format(_probe(768, 432, 24.0))) == ["low_resolution"]


@pytest.mark.parametrize("probe,code", [
    (_probe(320, 240, 30.0), "resolution_too_low"),
    (_probe(1280, 720, 7.5), "frame_rate_too_low"),
    (_probe(0, 720), "unreadable_video"),
    (_probe(1280, 720, float("nan")), "unreadable_video"),
    (_probe(1280, 720, 0.0), "unreadable_video"),
])
def test_unusable_video_is_rejected(probe, code):
    with pytest.raises(VideoQualityError) as caught:
        iq.check_video_format(probe)
    assert caught.value.code == code
    assert "How to film" in caught.value.user_message or code == "unreadable_video"


def test_low_frame_rate_warning():
    assert _codes(iq.check_video_format(_probe(fps=20.0))) == ["low_frame_rate"]


def test_sample_frame_indices_even_and_bounded():
    assert iq.sample_frame_indices(300, 30) == list(range(5, 300, 10))
    assert iq.sample_frame_indices(5, 30) == [0, 1, 2, 3, 4]
    with pytest.raises(ValueError):
        iq.sample_frame_indices(0, 30)
    with pytest.raises(ValueError):
        iq.sample_frame_indices(10, 0)


@pytest.mark.parametrize("fraction,warns", [(0.0, True), (0.19, True), (0.2, False), (1.0, False)])
def test_rim_presence_only_warns(fraction, warns):
    sample = {"sampled_frames": 12, "rim_found_frames": round(fraction * 12), "rim_fraction": fraction}
    warnings = iq.check_rim_presence(sample)
    assert _codes(warnings) == (["rim_hard_to_find"] if warns else [])


def test_rim_presence_with_no_readable_frames_is_rejected():
    with pytest.raises(VideoQualityError):
        iq.check_rim_presence({"sampled_frames": 0, "rim_found_frames": 0, "rim_fraction": 0.0})


def _write_video(path, frames=12, size=(64, 48), fps=30.0):
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    for index in range(frames):
        writer.write(np.full((size[1], size[0], 3), index * 10, dtype=np.uint8))
    writer.release()


def test_probe_and_sample_on_real_file(tmp_path):
    path = tmp_path / "clip.mp4"
    _write_video(path)
    probe = iq.probe_video(path)
    assert (probe["width"], probe["height"], probe["frame_count"]) == (64, 48, 12)
    seen = []

    def detect(frame):
        seen.append(frame.shape)
        return {"x": 1.0} if len(seen) % 2 else None

    sample = iq.sample_rim_presence(path, detect, samples=4)
    assert sample["sampled_frames"] == 4
    assert sample["rim_found_frames"] == 2
    assert sample["rim_fraction"] == 0.5


def test_probe_rejects_missing_file(tmp_path):
    with pytest.raises(ValueError):
        iq.probe_video(tmp_path / "missing.mp4")


def test_coverage_warnings():
    rims = [None] * 6 + [{"x": 1}] * 4
    assert _codes(iq.coverage_warnings(rims, 0.1, 0)) == ["low_rim_coverage", "low_ball_coverage", "no_shots"]
    assert iq.coverage_warnings([{"x": 1}] * 10, 0.9, 2) == []
    assert iq.coverage_warnings([], float("nan"), 1) == []


def test_report_shape():
    report = iq.build_report(_probe(), [{"code": "a", "message": "m"}],
                             {"sampled_frames": 30, "rim_found_frames": 30, "rim_fraction": 1.0},
                             [{"code": "b", "message": "n"}])
    assert report["schema_version"] == "1.0"
    assert _codes(report["warnings"]) == ["a", "b"]
    assert report["limitations"]
    assert report["thresholds"]["min_fps"] == 20.0


def _duration_probe(fps=30.0, frame_count=900):
    return {"width": 1280, "height": 720, "fps": fps, "frame_count": frame_count}


def test_upload_duration_within_limit_returns_seconds():
    assert iq.check_upload_duration(_duration_probe(frame_count=900), 30) == pytest.approx(30.0)


def test_upload_duration_over_limit_is_rejected():
    with pytest.raises(VideoQualityError) as err:
        iq.check_upload_duration(_duration_probe(frame_count=901), 30)
    assert err.value.code == "video_too_long"
    assert "30 seconds" in err.value.user_message


@pytest.mark.parametrize("probe", [
    _duration_probe(frame_count=0), _duration_probe(frame_count=-5), _duration_probe(frame_count=10.0),
    _duration_probe(fps=0.0), _duration_probe(fps=float("nan")),
])
def test_upload_duration_unreadable_is_rejected(probe):
    with pytest.raises(VideoQualityError) as err:
        iq.check_upload_duration(probe, 30)
    assert err.value.code == "unreadable_video"


def test_max_upload_seconds_from_env():
    assert iq.max_upload_seconds_from_env({}) == iq.DEFAULT_MAX_UPLOAD_SECONDS
    assert iq.max_upload_seconds_from_env({"BULLSEYE_MAX_VIDEO_SECONDS": ""}) == iq.DEFAULT_MAX_UPLOAD_SECONDS
    assert iq.max_upload_seconds_from_env({"BULLSEYE_MAX_VIDEO_SECONDS": "45"}) == 45.0
    for bad in ("abc", "0", "601", "nan", "inf"):
        with pytest.raises(ValueError):
            iq.max_upload_seconds_from_env({"BULLSEYE_MAX_VIDEO_SECONDS": bad})
