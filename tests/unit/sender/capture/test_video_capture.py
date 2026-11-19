from fractions import Fraction
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from rtp_live_streaming.sender.capture.video import (
    VideoCaptureError,
    WebcamCapture,
)


class FakeFrame(SimpleNamespace):
    def __init__(self, pts=None, time_base=None):
        super().__init__()
        self.pts = pts
        self.time_base = time_base


def make_stream(width=1280, height=720):
    return SimpleNamespace(
        codec_context=SimpleNamespace(width=width, height=height),
        thread_type=None,
    )


def make_container(streams, frames):
    container = MagicMock()
    container.streams.video = streams
    container.decode = MagicMock(return_value=iter(frames))
    return container


def make_fake_av(container):
    return SimpleNamespace(open=MagicMock(return_value=container))


def install_fake_av(monkeypatch, container):
    import rtp_live_streaming.sender.capture.video as module

    fake_av = make_fake_av(container)
    monkeypatch.setattr(
        module.WebcamCapture, "_import_av", staticmethod(lambda: fake_av)
    )
    return fake_av


def make_capture(monkeypatch, container=None, **overrides):
    if container is None:
        container = make_container([make_stream()], [])
    fake_av = install_fake_av(monkeypatch, container)
    overrides.setdefault("input_format", "v4l2")
    overrides.setdefault("device", "/dev/video0")
    capture = WebcamCapture(**overrides)
    return capture, fake_av


@pytest.mark.parametrize("bad", [0, -1, 1.5, True, "10", None])
def test_constructor_invalid_width_raises(monkeypatch, bad):
    with pytest.raises(ValueError):
        WebcamCapture(width=bad, input_format="v4l2", device="/dev/video0")


@pytest.mark.parametrize("bad", [0, -1, 1.5, True, "10", None])
def test_constructor_invalid_height_raises(monkeypatch, bad):
    with pytest.raises(ValueError):
        WebcamCapture(height=bad, input_format="v4l2", device="/dev/video0")


@pytest.mark.parametrize("bad", [0, -1, 1.5, True, "10", None])
def test_constructor_invalid_fps_raises(monkeypatch, bad):
    with pytest.raises(ValueError):
        WebcamCapture(fps=bad, input_format="v4l2", device="/dev/video0")


@pytest.mark.parametrize("bad", ["not a dict", 123, []])
def test_constructor_invalid_options_raises(monkeypatch, bad):
    with pytest.raises(TypeError):
        WebcamCapture(options=bad, input_format="v4l2", device="/dev/video0")


@pytest.mark.parametrize("bad", ["", 123])
def test_constructor_invalid_input_format_raises(monkeypatch, bad):
    with pytest.raises(ValueError):
        WebcamCapture(input_format=bad, device="/dev/video0")


@pytest.mark.parametrize("bad", [1.5, True, ["a"], {"a": 1}])
def test_constructor_invalid_device_raises(monkeypatch, bad):
    with pytest.raises(TypeError):
        WebcamCapture(device=bad, input_format="v4l2")


def test_constructor_unknown_platform_without_format_raises(monkeypatch):
    import rtp_live_streaming.sender.capture.video as module

    monkeypatch.setattr(module.sys, "platform", "freebsd")
    with pytest.raises(VideoCaptureError):
        WebcamCapture(device="/dev/video0")


def test_constructor_default_device_v4l2(monkeypatch):
    container = make_container([make_stream()], [])
    capture, fake_av = make_capture(monkeypatch, container, device=None)
    try:
        assert capture.device == "/dev/video0"
    finally:
        capture.close()


def test_constructor_default_device_avfoundation(monkeypatch):
    container = make_container([make_stream()], [])
    capture, _ = make_capture(
        monkeypatch, container, device=None, input_format="avfoundation"
    )
    try:
        assert capture.device == "0"
    finally:
        capture.close()


def test_constructor_default_device_dshow_raises(monkeypatch):
    with pytest.raises(ValueError):
        WebcamCapture(device=None, input_format="dshow")


def test_constructor_integer_device_converted_to_string(monkeypatch):
    capture, _ = make_capture(monkeypatch, device=0)
    try:
        assert capture.device == "0"
    finally:
        capture.close()


def test_constructor_default_platform_format_linux(monkeypatch):
    import rtp_live_streaming.sender.capture.video as module

    monkeypatch.setattr(module.sys, "platform", "linux")
    container = make_container([make_stream()], [])
    fake_av = install_fake_av(monkeypatch, container)
    capture = WebcamCapture()
    try:
        kwargs = fake_av.open.call_args.kwargs
        assert kwargs["format"] == "v4l2"
    finally:
        capture.close()


def test_constructor_pyav_missing_raises(monkeypatch):
    import rtp_live_streaming.sender.capture.video as module

    def missing():
        raise VideoCaptureError("PyAV is required")

    monkeypatch.setattr(module.WebcamCapture, "_import_av", staticmethod(missing))
    with pytest.raises(VideoCaptureError):
        WebcamCapture(input_format="v4l2", device="/dev/video0")


def test_open_passes_default_options(monkeypatch):
    container = make_container([make_stream()], [])
    capture, fake_av = make_capture(
        monkeypatch, container, width=640, height=480, fps=15
    )
    try:
        kwargs = fake_av.open.call_args.kwargs
        assert kwargs["options"]["video_size"] == "640x480"
        assert kwargs["options"]["framerate"] == "15"
    finally:
        capture.close()


def test_open_user_options_override_defaults(monkeypatch):
    container = make_container([make_stream()], [])
    capture, fake_av = make_capture(monkeypatch, container, options={"framerate": "60"})
    try:
        kwargs = fake_av.open.call_args.kwargs
        assert kwargs["options"]["framerate"] == "60"
    finally:
        capture.close()


def test_open_no_video_stream_raises(monkeypatch):
    container = make_container([], [])
    install_fake_av(monkeypatch, container)
    with pytest.raises(VideoCaptureError):
        WebcamCapture(input_format="v4l2", device="/dev/video0")
    container.close.assert_called_once()


def test_open_failure_wrapped(monkeypatch):
    import rtp_live_streaming.sender.capture.video as module

    fake_av = SimpleNamespace(open=MagicMock(side_effect=RuntimeError("boom")))
    monkeypatch.setattr(
        module.WebcamCapture, "_import_av", staticmethod(lambda: fake_av)
    )
    with pytest.raises(VideoCaptureError):
        WebcamCapture(input_format="v4l2", device="/dev/video0")


def test_properties(monkeypatch):
    container = make_container([make_stream(width=640, height=480)], [])
    capture, _ = make_capture(monkeypatch, container, fps=25)
    try:
        assert capture.width == 640
        assert capture.height == 480
        assert capture.fps == 25
        assert capture.is_closed is False
    finally:
        capture.close()


@pytest.mark.parametrize("prop", ["width", "height"])
def test_properties_raise_when_closed(monkeypatch, prop):
    capture, _ = make_capture(monkeypatch)
    capture.close()
    with pytest.raises(VideoCaptureError):
        getattr(capture, prop)


def test_fps_available_when_closed(monkeypatch):
    capture, _ = make_capture(monkeypatch, fps=24)
    capture.close()
    assert capture.fps == 24


def test_read_returns_frames_then_none(monkeypatch):
    frames = [FakeFrame(pts=0), FakeFrame(pts=1)]
    container = make_container([make_stream()], frames)
    capture, _ = make_capture(monkeypatch, container)
    try:
        assert capture.read() is frames[0]
        assert capture.read() is frames[1]
        assert capture.read() is None
    finally:
        capture.close()


def test_read_assigns_pts_when_missing(monkeypatch):
    frame = FakeFrame(pts=None)
    container = make_container([make_stream()], [frame])
    capture, _ = make_capture(monkeypatch, container, fps=30)
    try:
        result = capture.read()
        assert result.pts == 0
        assert result.time_base == Fraction(1, 30)
    finally:
        capture.close()


def test_read_increments_frame_index(monkeypatch):
    frames = [FakeFrame(pts=None), FakeFrame(pts=None)]
    container = make_container([make_stream()], frames)
    capture, _ = make_capture(monkeypatch, container)
    try:
        capture.read()
        capture.read()
        assert capture._frame_index == 2
    finally:
        capture.close()


def test_read_preserves_existing_pts(monkeypatch):
    frame = FakeFrame(pts=42)
    container = make_container([make_stream()], [frame])
    capture, _ = make_capture(monkeypatch, container)
    try:
        result = capture.read()
        assert result.pts == 42
    finally:
        capture.close()


def test_read_when_closed_raises(monkeypatch):
    capture, _ = make_capture(monkeypatch)
    capture.close()
    with pytest.raises(VideoCaptureError):
        capture.read()


def test_read_decode_error_wrapped(monkeypatch):
    def bad_iter():
        raise RuntimeError("decode failure")
        yield  # pragma: no cover

    container = MagicMock()
    container.streams.video = [make_stream()]
    container.decode = MagicMock(return_value=bad_iter())
    capture, _ = make_capture(monkeypatch, container)
    try:
        with pytest.raises(VideoCaptureError):
            capture.read()
    finally:
        capture.close()


def test_frames_iterates_all(monkeypatch):
    frames = [FakeFrame(), FakeFrame(), FakeFrame()]
    container = make_container([make_stream()], frames)
    capture, _ = make_capture(monkeypatch, container)
    try:
        assert list(capture.frames()) == frames
    finally:
        capture.close()


def test_iter_returns_frames_iterator(monkeypatch):
    frames = [FakeFrame()]
    container = make_container([make_stream()], frames)
    capture, _ = make_capture(monkeypatch, container)
    try:
        assert list(capture) == frames
    finally:
        capture.close()


def test_frames_stops_when_closed(monkeypatch):
    frames = [FakeFrame(), FakeFrame()]
    container = make_container([make_stream()], frames)
    capture, _ = make_capture(monkeypatch, container)
    try:
        gen = capture.frames()
        next(gen)
        capture.close()
        with pytest.raises(StopIteration):
            next(gen)
    finally:
        capture.close()


def test_close_closes_container(monkeypatch):
    container = make_container([make_stream()], [])
    capture, _ = make_capture(monkeypatch, container)
    capture.close()
    assert capture.is_closed is True
    container.close.assert_called_once()


def test_close_is_idempotent(monkeypatch):
    container = make_container([make_stream()], [])
    capture, _ = make_capture(monkeypatch, container)
    capture.close()
    capture.close()
    assert container.close.call_count == 1


def test_close_failure_wrapped(monkeypatch):
    container = make_container([make_stream()], [])
    container.close = MagicMock(side_effect=RuntimeError("close failed"))
    capture, _ = make_capture(monkeypatch, container)
    with pytest.raises(VideoCaptureError):
        capture.close()
    assert capture.is_closed is True


def test_stop_is_alias_for_close(monkeypatch):
    container = make_container([make_stream()], [])
    capture, _ = make_capture(monkeypatch, container)
    capture.stop()
    assert capture.is_closed is True
    container.close.assert_called_once()


def test_context_manager_closes(monkeypatch):
    container = make_container([make_stream()], [])
    capture, _ = make_capture(monkeypatch, container)
    with capture as c:
        assert c is capture
        assert c.is_closed is False
    assert capture.is_closed is True
    container.close.assert_called_once()


def test_context_manager_enter_when_closed_raises(monkeypatch):
    capture, _ = make_capture(monkeypatch)
    capture.close()
    with pytest.raises(VideoCaptureError):
        capture.__enter__()
