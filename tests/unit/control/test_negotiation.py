"""Unit tests for stream configuration and codec negotiation."""

from __future__ import annotations

import pytest

from rtp_live_streaming.common.config import AudioConfig, VideoConfig
from rtp_live_streaming.common.payload_types import Codec
from rtp_live_streaming.control.messages import StreamType
from rtp_live_streaming.control.negotiation import (
    NegotiationError,
    NegotiationManager,
    TransitionState,
)


@pytest.fixture
def manager() -> NegotiationManager:
    return NegotiationManager()


def test_default_configurations(manager: NegotiationManager) -> None:
    assert manager.get_current_config(StreamType.VIDEO) == VideoConfig()
    assert manager.get_current_config(StreamType.AUDIO) == AudioConfig()


@pytest.mark.parametrize(
    ("stream", "mapping", "expected"),
    [
        (
            StreamType.VIDEO,
            {
                "codec": "vp8",
                "bitrate_kbps": 2000,
                "width": 640,
                "height": 480,
                "fps": 15,
            },
            VideoConfig(
                codec=Codec.VP8, bitrate_kbps=2000, width=640, height=480, fps=15
            ),
        ),
        (
            StreamType.AUDIO,
            {"codec": "opus", "bitrate_kbps": 128, "channels": 2},
            AudioConfig(codec=Codec.OPUS, bitrate_kbps=128, channels=2),
        ),
    ],
)
def test_validate_config_normalizes_mapping(
    manager: NegotiationManager,
    stream: StreamType,
    mapping: dict[str, object],
    expected: VideoConfig | AudioConfig,
) -> None:
    assert manager.validate_config(stream, mapping) == expected


def test_validate_config_does_not_mutate_active_config(
    manager: NegotiationManager,
) -> None:
    original = manager.get_current_config(StreamType.VIDEO)
    manager.validate_config(
        StreamType.VIDEO,
        {"bitrate_kbps": 4000, "width": 640, "height": 480},
    )
    assert manager.get_current_config(StreamType.VIDEO) is original


def test_negotiate_config_updates_active_config(manager: NegotiationManager) -> None:
    updated = manager.negotiate_config(
        "video",
        {"codec": "vp8", "bitrate_kbps": 4000, "width": 1280, "height": 720, "fps": 30},
    )
    assert updated == VideoConfig(codec=Codec.VP8, bitrate_kbps=4000)
    assert manager.get_current_config("video") == updated


@pytest.mark.parametrize(
    ("stream", "config"),
    [
        ("unknown", {}),
        ("video", {"codec": "opus"}),
        ("audio", {"codec": "h264"}),
        ("video", {"bitrate_kbps": 123}),
        ("video", {"width": 1920, "height": 1080}),
        ("video", {"fps": 60}),
        ("audio", {"bitrate_kbps": 256}),
        ("audio", {"channels": 3}),
        ("audio", {"codec": "pcmu", "bitrate_kbps": 32}),
        ("audio", {"codec": "pcmu", "channels": 2}),
        ("video", {"unexpected_field": 1}),
    ],
)
def test_invalid_config_is_rejected(
    manager: NegotiationManager,
    stream: str,
    config: dict[str, object],
) -> None:
    with pytest.raises(NegotiationError):
        manager.validate_config(stream, config)


def test_non_mapping_config_is_rejected(manager: NegotiationManager) -> None:
    with pytest.raises(NegotiationError, match="must be a"):
        manager.validate_config("video", "not-a-config")  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("stream", "codec", "expected_payload_type"),
    [
        (StreamType.VIDEO, Codec.VP8, 97),
        (StreamType.AUDIO, Codec.PCMU, 0),
    ],
)
def test_prepare_transition_creates_preparing_transaction(
    manager: NegotiationManager,
    stream: StreamType,
    codec: Codec,
    expected_payload_type: int,
) -> None:
    transition = manager.prepare_transition(stream, codec, request_id="switch-1")

    assert transition.request_id == "switch-1"
    assert transition.stream is stream
    assert transition.new_codec is codec
    assert transition.payload_type == expected_payload_type
    assert transition.state is TransitionState.PREPARING
    assert manager.get_pending_transition("switch-1") == transition


def test_prepare_transition_generates_request_id(
    manager: NegotiationManager,
) -> None:
    transition = manager.prepare_transition(StreamType.VIDEO, Codec.VP8)
    assert transition.request_id
    assert manager.get_pending_transition(transition.request_id) == transition


@pytest.mark.parametrize(
    ("stream", "codec"),
    [
        (StreamType.VIDEO, Codec.OPUS),
        (StreamType.VIDEO, Codec.PCMU),
        (StreamType.AUDIO, Codec.H264),
        (StreamType.AUDIO, Codec.VP8),
    ],
)
def test_codec_not_allowed_for_stream_is_rejected(
    manager: NegotiationManager,
    stream: StreamType,
    codec: Codec,
) -> None:
    with pytest.raises(NegotiationError, match="not valid"):
        manager.prepare_transition(stream, codec)


def test_transition_rejects_unsupported_codec(manager: NegotiationManager) -> None:
    with pytest.raises(NegotiationError, match="Unsupported codec"):
        manager.prepare_transition("video", "av1")


def test_transition_rejects_invalid_stream(manager: NegotiationManager) -> None:
    with pytest.raises(NegotiationError, match="Unsupported stream"):
        manager.prepare_transition("data", Codec.VP8)


@pytest.mark.parametrize("payload_type", [-1, 128, 96])
def test_transition_rejects_invalid_or_mismatched_payload_type(
    manager: NegotiationManager,
    payload_type: int,
) -> None:
    with pytest.raises(NegotiationError):
        manager.prepare_transition(
            StreamType.VIDEO, Codec.VP8, payload_type=payload_type
        )


def test_transition_rejects_empty_request_id(manager: NegotiationManager) -> None:
    with pytest.raises(NegotiationError, match="request_id"):
        manager.prepare_transition(StreamType.VIDEO, Codec.VP8, request_id=" ")


def test_transition_rejects_duplicate_request_id(manager: NegotiationManager) -> None:
    manager.prepare_transition(StreamType.VIDEO, Codec.VP8, request_id="duplicate")
    with pytest.raises(NegotiationError, match="already pending"):
        manager.prepare_transition(StreamType.AUDIO, Codec.PCMU, request_id="duplicate")


def test_only_one_pending_transition_per_stream(
    manager: NegotiationManager,
) -> None:
    manager.prepare_transition(StreamType.VIDEO, Codec.VP8, request_id="video-1")
    with pytest.raises(NegotiationError, match="already pending"):
        manager.prepare_transition(StreamType.VIDEO, Codec.H264, request_id="video-2")


def test_audio_and_video_transitions_can_be_pending_together(
    manager: NegotiationManager,
) -> None:
    video = manager.prepare_transition(StreamType.VIDEO, Codec.VP8, request_id="video")
    audio = manager.prepare_transition(StreamType.AUDIO, Codec.PCMU, request_id="audio")
    assert video.state is TransitionState.PREPARING
    assert audio.state is TransitionState.PREPARING


def test_cannot_switch_to_current_codec(manager: NegotiationManager) -> None:
    with pytest.raises(NegotiationError, match="already using"):
        manager.prepare_transition(StreamType.VIDEO, Codec.H264)


def test_mark_ready_advances_state(manager: NegotiationManager) -> None:
    manager.prepare_transition(StreamType.VIDEO, Codec.VP8, request_id="switch")
    ready = manager.mark_ready("switch")

    assert ready.state is TransitionState.READY
    assert manager.get_pending_transition("switch") == ready


def test_commit_before_ready_is_rejected(manager: NegotiationManager) -> None:
    manager.prepare_transition(StreamType.VIDEO, Codec.VP8, request_id="switch")
    with pytest.raises(NegotiationError, match="not marked it ready"):
        manager.commit_transition("switch")


def test_commit_video_codec_updates_only_video_config(
    manager: NegotiationManager,
) -> None:
    original_audio = manager.get_current_config(StreamType.AUDIO)
    manager.prepare_transition(StreamType.VIDEO, Codec.VP8, request_id="video-switch")
    manager.mark_ready("video-switch")
    committed = manager.commit_transition("video-switch")

    assert committed.state is TransitionState.COMMITTED
    assert committed.old_codec is Codec.H264
    assert committed.new_codec is Codec.VP8
    assert manager.get_current_config(StreamType.VIDEO).codec is Codec.VP8
    assert manager.get_current_config(StreamType.AUDIO) == original_audio
    assert manager.get_pending_transition("video-switch") is None


def test_commit_opus_to_pcmu_applies_fixed_audio_parameters(
    manager: NegotiationManager,
) -> None:
    manager.negotiate_config(
        StreamType.AUDIO,
        AudioConfig(codec=Codec.OPUS, bitrate_kbps=128, channels=2),
    )
    manager.prepare_transition(StreamType.AUDIO, Codec.PCMU, request_id="audio-switch")
    manager.mark_ready("audio-switch")
    committed = manager.commit_transition("audio-switch")

    current = manager.get_current_config(StreamType.AUDIO)
    assert committed.state is TransitionState.COMMITTED
    assert current == AudioConfig(codec=Codec.PCMU, bitrate_kbps=64, channels=1)


def test_commit_pcmu_to_opus_restores_valid_opus_config(
    manager: NegotiationManager,
) -> None:
    manager.negotiate_config(
        StreamType.AUDIO,
        AudioConfig(codec=Codec.PCMU, bitrate_kbps=64, channels=1),
    )
    manager.prepare_transition(StreamType.AUDIO, Codec.OPUS, request_id="audio-switch")
    manager.mark_ready("audio-switch")
    manager.commit_transition("audio-switch")

    current = manager.get_current_config(StreamType.AUDIO)
    assert current.codec is Codec.OPUS
    assert current.bitrate_kbps == 64
    assert current.channels == 1


def test_abort_preserves_active_config_and_releases_stream_slot(
    manager: NegotiationManager,
) -> None:
    original = manager.get_current_config(StreamType.VIDEO)
    manager.prepare_transition(StreamType.VIDEO, Codec.VP8, request_id="abort-me")
    aborted = manager.abort_transition("abort-me", reason="peer rejected")

    assert aborted.state is TransitionState.ABORTED
    assert manager.get_current_config(StreamType.VIDEO) == original
    assert manager.get_pending_transition("abort-me") is None

    # A new transition for this stream can now be prepared.
    next_transition = manager.prepare_transition(
        StreamType.VIDEO, Codec.VP8, request_id="next"
    )
    assert next_transition.state is TransitionState.PREPARING


def test_abort_accepts_only_string_reason(manager: NegotiationManager) -> None:
    manager.prepare_transition(StreamType.VIDEO, Codec.VP8, request_id="abort-me")
    with pytest.raises(NegotiationError, match="reason"):
        manager.abort_transition("abort-me", reason=123)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "operation", ["mark_ready", "commit_transition", "abort_transition"]
)
def test_unknown_transition_id_is_rejected(
    manager: NegotiationManager,
    operation: str,
) -> None:
    with pytest.raises(NegotiationError, match="No pending"):
        getattr(manager, operation)("missing")


def test_cannot_mark_ready_twice(manager: NegotiationManager) -> None:
    manager.prepare_transition(StreamType.VIDEO, Codec.VP8, request_id="switch")
    manager.mark_ready("switch")
    with pytest.raises(NegotiationError, match="Cannot mark"):
        manager.mark_ready("switch")


def test_cannot_commit_twice(manager: NegotiationManager) -> None:
    manager.prepare_transition(StreamType.VIDEO, Codec.VP8, request_id="switch")
    manager.mark_ready("switch")
    manager.commit_transition("switch")
    with pytest.raises(NegotiationError, match="No pending"):
        manager.commit_transition("switch")


def test_non_string_pending_id_returns_none(manager: NegotiationManager) -> None:
    assert manager.get_pending_transition(None) is None  # type: ignore[arg-type]
