from __future__ import annotations

import threading
from typing import Any

import pytest

from rtp_live_streaming.common.payload_types import Codec
from rtp_live_streaming.common.rtp_packet import RTPPacket
from rtp_live_streaming.receiver import player as player_module
from rtp_live_streaming.receiver.decoding.video_decoder import (
    VideoDecoderError,
)
from rtp_live_streaming.receiver.depacketization.h264 import (
    H264DepacketizationError,
)
from rtp_live_streaming.receiver.player import (
    UnsupportedVideoCodecError,
    VideoPlayer,
    VideoPlayerError,
    VideoPlayerStats,
)
from rtp_live_streaming.receiver.rtp_receiver import (
    RTPReceiverError,
)


class FakeReceiver:
    instances: list[FakeReceiver] = []

    def __init__(
        self,
        bind_host: str,
        bind_port: int,
        *,
        jitter_buffer_ms: float = 50,
        max_datagram_size: int = 65507,
        socket_buffer_size: int = 1_048_576,
        receive_timeout: float = 0.02,
        on_packet: Any = None,
        on_error: Any = None,
        payload_type_map: Any = None,
        **_: Any,
    ) -> None:
        self.bind_host = bind_host
        self.bind_port = bind_port
        self.jitter_buffer_ms = jitter_buffer_ms
        self.max_datagram_size = max_datagram_size
        self.socket_buffer_size = socket_buffer_size
        self.receive_timeout = receive_timeout
        self.on_packet = on_packet
        self.on_error = on_error
        self.payload_type_map = payload_type_map
        self.address = (bind_host, bind_port)
        self.started = False
        self.daemon = None
        self.stop_calls: list[bool] = []
        self.closed = False
        self.codec_map: dict[int, Codec] = {}
        self.start_exc: Exception | None = None
        self.stop_exc: Exception | None = None
        FakeReceiver.instances.append(self)

    def codec_for_payload_type(self, payload_type: int) -> Codec:
        return self.codec_map.get(payload_type, Codec.H264)

    def start(self, *, daemon: bool = True) -> None:
        if self.start_exc is not None:
            raise self.start_exc
        self.started = True
        self.daemon = daemon

    def stop(self, *, flush: bool = False) -> None:
        self.stop_calls.append(flush)
        if self.stop_exc is not None:
            raise self.stop_exc

    def close(self) -> None:
        self.closed = True


class FakeDepacketizer:
    def __init__(self, *, codec_label: str = "h264") -> None:
        self.codec_label = codec_label
        self.pushed: list[tuple[bytes, bool]] = []
        self.reset_calls = 0
        self.queued: list[bytes] = []
        self.raise_exc: Exception | None = None

    def push(self, payload: bytes, *, marker: bool) -> bytes | None:
        if self.raise_exc is not None:
            raise self.raise_exc
        self.pushed.append((payload, marker))
        if self.queued:
            return self.queued.pop(0)
        return None

    def reset(self) -> None:
        self.reset_calls += 1


class FakeVideoDecoder:
    instances: list[FakeVideoDecoder] = []

    def __init__(self, codec: Codec, *, options: dict[str, str] | None = None) -> None:
        self.codec = codec
        self.options = dict(options or {})
        self.closed = False
        self.flushed: list[Any] = []
        self.flush_result: list[Any] = []
        self.decode_au_calls: list[tuple[bytes, int]] = []
        self.decode_frame_calls: list[tuple[bytes, int]] = []
        self.au_frames: list[Any] = []
        self.frame_frames: list[Any] = []
        self.flush_exc: Exception | None = None
        self.au_exc: Exception | None = None
        self.frame_exc: Exception | None = None
        FakeVideoDecoder.instances.append(self)

    def decode_access_unit(self, data: bytes, *, timestamp: int) -> list[Any]:
        self.decode_au_calls.append((data, timestamp))
        if self.au_exc is not None:
            raise self.au_exc
        return list(self.au_frames)

    def decode_frame(self, data: bytes, *, timestamp: int) -> list[Any]:
        self.decode_frame_calls.append((data, timestamp))
        if self.frame_exc is not None:
            raise self.frame_exc
        return list(self.frame_frames)

    def flush(self) -> list[Any]:
        if self.flush_exc is not None:
            raise self.flush_exc
        return list(self.flush_result)

    def close(self) -> None:
        self.closed = True


class FakeFrame:
    def __init__(self, name: str = "frame") -> None:
        self.name = name
        self.ndarray_calls: list[str] = []

    def to_ndarray(self, *, format: str) -> Any:
        self.ndarray_calls.append(format)
        return f"image:{self.name}"


class FakeCV2:
    def __init__(self) -> None:
        self.imshow_calls: list[tuple[str, Any]] = []
        self.waitkey_calls: list[int] = []
        self.destroy_calls: list[str] = []

    def imshow(self, window: str, image: Any) -> None:
        self.imshow_calls.append((window, image))

    def waitKey(self, ms: int) -> None:
        self.waitkey_calls.append(ms)

    def destroyWindow(self, window: str) -> None:
        self.destroy_calls.append(window)


def make_packet(
    *,
    payload_type: int = 96,
    ssrc: int = 1,
    payload: bytes = b"\x00",
    marker: bool = True,
    timestamp: int = 9000,
) -> RTPPacket:
    packet = RTPPacket.__new__(RTPPacket)
    object.__setattr__(packet, "payload_type", payload_type)
    object.__setattr__(packet, "ssrc", ssrc)
    object.__setattr__(packet, "payload", payload)
    object.__setattr__(packet, "marker", marker)
    object.__setattr__(packet, "timestamp", timestamp)
    return packet


@pytest.fixture(autouse=True)
def reset_fakes(monkeypatch: pytest.MonkeyPatch) -> None:
    FakeReceiver.instances.clear()
    FakeVideoDecoder.instances.clear()
    monkeypatch.setattr(player_module, "RTPReceiver", FakeReceiver)
    monkeypatch.setattr(player_module, "VideoDecoder", FakeVideoDecoder)
    monkeypatch.setattr(
        player_module,
        "H264Depacketizer",
        lambda: FakeDepacketizer(codec_label="h264"),
    )
    monkeypatch.setattr(
        player_module,
        "VP8Depacketizer",
        lambda: FakeDepacketizer(codec_label="vp8"),
    )


def make_player(*args: Any, **kwargs: Any) -> VideoPlayer:
    return VideoPlayer(*args, **kwargs)


def test_constructor_defaults():
    player = make_player()

    assert player.on_frame is None
    assert player.on_error is None
    assert player.display is False
    assert player.window_name == "RTP Video"
    assert player.is_closed is False
    receiver = FakeReceiver.instances[-1]
    assert receiver.bind_host == "0.0.0.0"
    assert receiver.bind_port == 5004
    assert receiver.on_packet == player._handle_packet
    assert receiver.on_error == player._report_error
    assert player.stats == VideoPlayerStats(0, 0, 0, 0, 0)


def test_constructor_passes_through_options():
    pt_map = {96: Codec.H264}
    player = make_player(
        "127.0.0.1",
        6000,
        jitter_buffer_ms=75.0,
        max_datagram_size=1000,
        socket_buffer_size=2000,
        receive_timeout=0.5,
        payload_type_map=pt_map,
    )

    receiver = FakeReceiver.instances[-1]
    assert receiver.bind_host == "127.0.0.1"
    assert receiver.bind_port == 6000
    assert receiver.jitter_buffer_ms == 75.0
    assert receiver.max_datagram_size == 1000
    assert receiver.socket_buffer_size == 2000
    assert receiver.receive_timeout == 0.5
    assert receiver.payload_type_map is pt_map
    assert player.address == ("127.0.0.1", 6000)


@pytest.mark.parametrize(
    "kwargs, exc_type",
    [
        ({"on_frame": 3}, TypeError),
        ({"on_error": "x"}, TypeError),
        ({"display": 1}, TypeError),
        ({"window_name": ""}, ValueError),
        ({"window_name": 5}, ValueError),
        ({"decoder_options": []}, TypeError),
    ],
)
def test_constructor_validation(kwargs: dict[str, Any], exc_type: type[Exception]):
    with pytest.raises(exc_type):
        make_player(**kwargs)


def test_constructor_wraps_receiver_init_failure(monkeypatch: pytest.MonkeyPatch):
    class BoomReceiver(FakeReceiver):
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            raise OSError("bind failed")

    monkeypatch.setattr(player_module, "RTPReceiver", BoomReceiver)
    with pytest.raises(VideoPlayerError, match="bind failed"):
        make_player()


def test_constructor_wraps_receiver_error(monkeypatch: pytest.MonkeyPatch):
    class BoomReceiver(FakeReceiver):
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            raise RTPReceiverError("bad config")

    monkeypatch.setattr(player_module, "RTPReceiver", BoomReceiver)
    with pytest.raises(VideoPlayerError, match="bad config"):
        make_player()


def test_constructor_display_requires_cv2(monkeypatch: pytest.MonkeyPatch):
    def boom() -> Any:
        raise VideoPlayerError("no cv2")

    monkeypatch.setattr(VideoPlayer, "_import_cv2", staticmethod(boom))
    with pytest.raises(VideoPlayerError, match="no cv2"):
        make_player(display=True)


def test_constructor_display_imports_cv2(monkeypatch: pytest.MonkeyPatch):
    fake = FakeCV2()
    monkeypatch.setattr(VideoPlayer, "_import_cv2", staticmethod(lambda: fake))
    player = make_player(display=True)
    assert player._cv2 is fake


def test_address_property():
    player = make_player("0.0.0.0", 0)
    receiver = FakeReceiver.instances[-1]
    receiver.address = ("0.0.0.0", 5555)
    assert player.address == ("0.0.0.0", 5555)


def test_start_delegates_to_receiver():
    player = make_player()
    player.start(daemon=False)
    receiver = FakeReceiver.instances[-1]
    assert receiver.started is True
    assert receiver.daemon is False


def test_start_on_closed_player_raises():
    player = make_player()
    player.close()
    with pytest.raises(VideoPlayerError, match="closed"):
        player.start()


def test_start_wraps_receiver_error():
    player = make_player()
    receiver = FakeReceiver.instances[-1]
    receiver.start_exc = RTPReceiverError("already running")
    with pytest.raises(VideoPlayerError, match="already running"):
        player.start()


def test_stats_is_snapshot():
    player = make_player()
    snapshot = player.stats
    player._packets_received = 5
    assert snapshot.packets_received == 0
    assert player.stats.packets_received == 5


def test_allow_codec_accepts_enum_and_string():
    player = make_player()
    player.allow_codec(Codec.VP8)
    player.allow_codec("vp8")
    assert Codec.VP8 in player._accepted_codecs


def test_allow_codec_rejects_non_video():
    player = make_player()
    with pytest.raises(ValueError):
        player.allow_codec(Codec.PCMU)
    with pytest.raises(ValueError):
        player.allow_codec("opus")


def test_get_source_rejects_non_video_codec():
    player = make_player()
    receiver = FakeReceiver.instances[-1]
    receiver.codec_map[111] = Codec.PCMU
    packet = make_packet(payload_type=111)
    with pytest.raises(UnsupportedVideoCodecError, match="non-video"):
        player._get_source(packet)


def test_get_source_rejects_unnegotiated_codec():
    player = make_player()
    player._accepted_codecs.discard(Codec.H264)
    with pytest.raises(UnsupportedVideoCodecError, match="not been negotiated"):
        player._get_source(make_packet())


def test_get_source_caches_per_ssrc_and_codec():
    player = make_player()
    packet = make_packet(ssrc=7)
    first = player._get_source(packet)
    second = player._get_source(packet)
    assert first is second
    assert isinstance(first.depacketizer, FakeDepacketizer)
    assert first.depacketizer.codec_label == "h264"
    assert first.decoder.codec is Codec.H264


def test_get_source_creates_vp8_pipeline():
    player = make_player()
    receiver = FakeReceiver.instances[-1]
    receiver.codec_map[96] = Codec.VP8
    player.allow_codec(Codec.VP8)
    source = player._get_source(make_packet())
    assert source.codec is Codec.VP8
    assert source.depacketizer.codec_label == "vp8"
    assert source.decoder.codec is Codec.VP8


def test_codec_switch_flushes_and_closes_old_source():
    player = make_player()
    receiver = FakeReceiver.instances[-1]
    old = player._get_source(make_packet(ssrc=3))
    old_frame = FakeFrame("old")
    old.decoder.flush_result = [old_frame]
    delivered: list[Any] = []
    player.on_frame = delivered.append

    receiver.codec_map[96] = Codec.VP8
    player.allow_codec(Codec.VP8)
    new = player._get_source(make_packet(ssrc=3))

    assert new is not old
    assert new.codec is Codec.VP8
    assert old.decoder.closed is True
    assert old.depacketizer.reset_calls == 1
    assert delivered == [old_frame]
    assert player.stats.frames_decoded == 1


def test_codec_switch_closes_old_source_on_flush_error():
    player = make_player()
    receiver = FakeReceiver.instances[-1]
    old = player._get_source(make_packet(ssrc=3))
    old.decoder.flush_exc = VideoDecoderError("flush failed")

    receiver.codec_map[96] = Codec.VP8
    player.allow_codec(Codec.VP8)
    with pytest.raises(VideoDecoderError):
        player._get_source(make_packet(ssrc=3))
    assert old.decoder.closed is True
    assert old.depacketizer.reset_calls == 1


def test_handle_packet_increments_counter_when_no_au():
    player = make_player()
    player._handle_packet(make_packet())
    assert player.stats.packets_received == 1
    assert player.stats.access_units_completed == 0


def test_handle_packet_decodes_h264_access_unit():
    player = make_player()
    source = player._get_source(make_packet(ssrc=1))
    source.depacketizer.queued = [b"au"]
    frame = FakeFrame("a")
    source.decoder.au_frames = [frame]
    delivered: list[Any] = []
    player.on_frame = delivered.append

    player._handle_packet(make_packet(ssrc=1, timestamp=42))

    assert player.stats.packets_received == 1
    assert player.stats.access_units_completed == 1
    assert player.stats.frames_decoded == 1
    assert source.decoder.decode_au_calls == [(b"au", 42)]
    assert delivered == [frame]


def test_handle_packet_decodes_vp8_frame():
    player = make_player()
    receiver = FakeReceiver.instances[-1]
    receiver.codec_map[96] = Codec.VP8
    player.allow_codec(Codec.VP8)
    source = player._get_source(make_packet(ssrc=1))
    source.depacketizer.queued = [b"vp8-frame"]
    frame = FakeFrame("v")
    source.decoder.frame_frames = [frame]
    delivered: list[Any] = []
    player.on_frame = delivered.append

    player._handle_packet(make_packet(ssrc=1, timestamp=99))

    assert source.decoder.decode_frame_calls == [(b"vp8-frame", 99)]
    assert source.decoder.decode_au_calls == []
    assert delivered == [frame]


@pytest.mark.parametrize(
    "exc",
    [
        H264DepacketizationError("bad"),
        VideoDecoderError("decode"),
        UnsupportedVideoCodecError("nope"),
        ValueError("weird"),
    ],
)
def test_handle_packet_counts_decode_errors_and_resets(exc: Exception):
    player = make_player()
    source = player._get_source(make_packet(ssrc=1))
    source.depacketizer.raise_exc = exc
    errors: list[Exception] = []
    player.on_error = errors.append

    player._handle_packet(make_packet(ssrc=1))

    assert player.stats.decode_errors == 1
    assert source.depacketizer.reset_calls >= 1
    assert errors and errors[0] is exc


def test_handle_packet_wraps_unexpected_errors():
    player = make_player()
    source = player._get_source(make_packet(ssrc=1))
    source.depacketizer.raise_exc = RuntimeError("boom")
    errors: list[Exception] = []
    player.on_error = errors.append

    player._handle_packet(make_packet(ssrc=1))

    assert player.stats.decode_errors == 1
    assert len(errors) == 1
    assert isinstance(errors[0], VideoPlayerError)
    assert "Unexpected" in str(errors[0])


def test_handle_packet_decoder_error_resets_depacketizer():
    player = make_player()
    source = player._get_source(make_packet(ssrc=1))
    source.depacketizer.queued = [b"au"]
    source.decoder.au_exc = VideoDecoderError("decode failed")
    errors: list[Exception] = []
    player.on_error = errors.append

    player._handle_packet(make_packet(ssrc=1))

    assert player.stats.decode_errors == 1
    assert source.depacketizer.reset_calls == 1
    assert isinstance(errors[0], VideoDecoderError)


def test_deliver_frame_on_frame_error_is_reported():
    player = make_player()
    errors: list[Exception] = []

    def bad_frame(_frame: Any) -> None:
        raise RuntimeError("callback boom")

    player.on_frame = bad_frame
    player.on_error = errors.append

    player._deliver_frame(FakeFrame("f"))

    assert player.stats.callback_errors == 1
    assert isinstance(errors[0], VideoPlayerError)
    assert "on_frame" in str(errors[0])


def test_deliver_frame_displays_when_enabled(monkeypatch: pytest.MonkeyPatch):
    fake_cv2 = FakeCV2()
    monkeypatch.setattr(VideoPlayer, "_import_cv2", staticmethod(lambda: fake_cv2))
    player = make_player(display=True, window_name="win")
    frame = FakeFrame("d")

    player._deliver_frame(frame)

    assert frame.ndarray_calls == ["bgr24"]
    assert fake_cv2.imshow_calls == [("win", "image:d")]
    assert fake_cv2.waitkey_calls == [1]
    assert player._window_created is True


def test_deliver_frame_display_error_is_reported(monkeypatch: pytest.MonkeyPatch):
    class BoomCV2(FakeCV2):
        def imshow(self, window: str, image: Any) -> None:
            raise RuntimeError("display broken")

    monkeypatch.setattr(VideoPlayer, "_import_cv2", staticmethod(BoomCV2))
    player = make_player(display=True)
    errors: list[Exception] = []
    player.on_error = errors.append

    player._deliver_frame(FakeFrame("d"))

    assert player.stats.callback_errors == 1
    assert isinstance(errors[0], VideoPlayerError)


def test_report_error_suppresses_callback_exceptions():
    player = make_player()

    def bad(_exc: Exception) -> None:
        raise RuntimeError("should be swallowed")

    player.on_error = bad
    player._report_error(ValueError("x"))


def test_stop_sets_event_and_calls_receiver():
    player = make_player()
    player.stop(flush=True)
    receiver = FakeReceiver.instances[-1]
    assert player._run_stop_event.is_set()
    assert receiver.stop_calls == [True]


def test_stop_after_close_is_noop():
    player = make_player()
    player.close()
    FakeReceiver.instances[-1].stop_calls.clear()
    player.stop()
    assert FakeReceiver.instances[-1].stop_calls == []


def test_stop_reports_receiver_errors():
    player = make_player()
    errors: list[Exception] = []
    player.on_error = errors.append
    FakeReceiver.instances[-1].stop_exc = RuntimeError("stop failed")
    player.stop()
    assert isinstance(errors[0], VideoPlayerError)


def test_close_flushes_decoders_and_releases_resources():
    player = make_player()
    source = player._get_source(make_packet(ssrc=1))
    frame = FakeFrame("tail")
    source.decoder.flush_result = [frame]
    delivered: list[Any] = []
    player.on_frame = delivered.append

    player.close()

    receiver = FakeReceiver.instances[-1]
    assert receiver.stop_calls == [True]
    assert receiver.closed is True
    assert source.decoder.closed is True
    assert delivered == [frame]
    assert player.stats.frames_decoded == 1
    assert player.is_closed is True
    assert player._sources == {}


def test_close_reports_flush_errors():
    player = make_player()
    source = player._get_source(make_packet(ssrc=1))
    source.decoder.flush_exc = VideoDecoderError("flush failed")
    errors: list[Exception] = []
    player.on_error = errors.append

    player.close()

    assert isinstance(errors[0], VideoDecoderError)
    assert player.is_closed is True


def test_close_reports_stop_errors():
    player = make_player()
    errors: list[Exception] = []
    player.on_error = errors.append
    FakeReceiver.instances[-1].stop_exc = RuntimeError("stop failed")
    player.close()
    assert isinstance(errors[0], VideoPlayerError)


def test_close_is_idempotent():
    player = make_player()
    player.close()
    receiver = FakeReceiver.instances[-1]
    receiver.stop_calls.clear()
    player.close()
    assert receiver.stop_calls == []


def test_close_destroys_window_when_created(monkeypatch: pytest.MonkeyPatch):
    fake_cv2 = FakeCV2()
    monkeypatch.setattr(VideoPlayer, "_import_cv2", staticmethod(lambda: fake_cv2))
    player = make_player(display=True, window_name="win")
    player._deliver_frame(FakeFrame("d"))

    player.close()

    assert fake_cv2.destroy_calls == ["win"]


def test_context_manager_closes():
    with make_player() as player:
        assert player.is_closed is False
    assert player.is_closed is True
    assert FakeReceiver.instances[-1].closed is True


def test_context_manager_refuses_closed_player():
    player = make_player()
    player.close()
    with pytest.raises(VideoPlayerError, match="closed"):
        with player:
            pass


def test_run_calls_close_on_keyboard_interrupt(monkeypatch: pytest.MonkeyPatch):
    player = make_player()
    closed: list[bool] = []
    monkeypatch.setattr(player, "close", lambda: closed.append(True))

    class InterruptingEvent:
        def wait(self, _timeout: float) -> bool:
            raise KeyboardInterrupt

        def clear(self) -> None:
            pass

    player._run_stop_event = InterruptingEvent()

    player.run()

    assert FakeReceiver.instances[-1].started is True
    assert closed == [True]


def test_run_exits_when_closed_flag_set():
    player = make_player()
    counter = {"n": 0}

    class ClosingEvent(threading.Event):
        def wait(self, _timeout: float) -> bool:
            counter["n"] += 1
            player._closed = True
            return False

    player._run_stop_event = ClosingEvent()
    player.close = lambda: None

    player.run()

    assert counter["n"] == 1
    assert FakeReceiver.instances[-1].started is True
