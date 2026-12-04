"""End-to-end tests for RTP media transport and control-plane coordination.

These tests use real localhost UDP and TCP sockets. They deliberately avoid
camera, microphone, encoder, decoder, and playback devices so they remain
repeatable in CI and on headless machines.
"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Iterator
from typing import Any

import pytest

from rtp_live_streaming.common.config import AudioConfig, VideoConfig
from rtp_live_streaming.common.payload_types import Codec
from rtp_live_streaming.control.control_client import ControlClient
from rtp_live_streaming.control.control_server import ControlServer
from rtp_live_streaming.control.messages import MessageType, StreamType
from rtp_live_streaming.control.negotiation import (
    NegotiationManager,
    TransitionState,
)
from rtp_live_streaming.receiver.depacketization.h264 import H264Depacketizer
from rtp_live_streaming.receiver.depacketization.opus import OpusDepacketizer
from rtp_live_streaming.receiver.rtp_receiver import RTPReceiver
from rtp_live_streaming.sender.rtp_sender import RTPSender

pytestmark = pytest.mark.integration


def run(coro: Awaitable[Any]) -> Any:
    """Run an async scenario without requiring pytest-asyncio."""
    return asyncio.run(coro)


@pytest.fixture
def media_receivers() -> Iterator[tuple[RTPReceiver, RTPReceiver]]:
    """Create independent ephemeral UDP receivers for video and audio."""
    video = RTPReceiver(
        bind_host="127.0.0.1",
        bind_port=0,
        jitter_buffer_ms=0,
        receive_timeout=0.01,
    )
    audio = RTPReceiver(
        bind_host="127.0.0.1",
        bind_port=0,
        jitter_buffer_ms=0,
        receive_timeout=0.01,
    )
    try:
        yield video, audio
    finally:
        video.close()
        audio.close()


def test_video_and_audio_media_round_trip(
    media_receivers: tuple[RTPReceiver, RTPReceiver],
) -> None:
    """Send packetized H.264 and Opus payloads over separate RTP sockets."""
    video_receiver, audio_receiver = media_receivers
    video_host, video_port = video_receiver.address
    audio_host, audio_port = audio_receiver.address

    video_sender = RTPSender(
        video_host,
        video_port,
        Codec.H264,
        ssrc=0x10203040,
        initial_sequence_number=100,
    )
    audio_sender = RTPSender(
        audio_host,
        audio_port,
        Codec.OPUS,
        ssrc=0x50607080,
        initial_sequence_number=200,
    )

    try:
        # A large NAL forces FU-A fragmentation across multiple RTP packets.
        nal_unit = b"\x65" + bytes(range(256)) * 8
        sent_video = video_sender.send_h264_access_unit(
            nal_unit,
            timestamp=90_000,
        )

        opus_packet = b"\xf8\xff\xfe\x01\x02\x03"
        sent_audio = audio_sender.send_payload(
            opus_packet,
            timestamp=48_000,
            marker=True,
        )

        received_video = [
            video_receiver.receive_once(timeout=0.1)[0] for _ in sent_video
        ]
        received_audio = audio_receiver.receive_once(timeout=0.1)[0]

        assert [packet.sequence_number for packet in received_video] == [
            packet.sequence_number for packet in sent_video
        ]
        assert all(packet.payload_type == 96 for packet in received_video)
        assert all(packet.ssrc == 0x10203040 for packet in received_video)
        assert received_video[-1].marker is True
        assert all(packet.marker is False for packet in received_video[:-1])

        h264_depacketizer = H264Depacketizer()
        completed_access_unit = None
        for packet in received_video:
            completed_access_unit = (
                h264_depacketizer.push(
                    packet.payload,
                    marker=packet.marker,
                )
                or completed_access_unit
            )
        assert completed_access_unit == (nal_unit,)

        assert received_audio.payload == sent_audio.payload == opus_packet
        assert received_audio.payload_type == 111
        assert received_audio.sequence_number == 200
        assert received_audio.timestamp == 48_000
        assert received_audio.ssrc == 0x50607080
        assert received_audio.marker is True
        assert (
            OpusDepacketizer().push(
                received_audio.payload,
                marker=received_audio.marker,
            )
            == opus_packet
        )

        # Receiving video must not affect audio counters or source state.
        assert video_receiver.stats.packets_delivered == len(sent_video)
        assert audio_receiver.stats.packets_delivered == 1
    finally:
        video_sender.close()
        audio_sender.close()


def test_control_negotiation_switches_live_rtp_senders(
    media_receivers: tuple[RTPReceiver, RTPReceiver],
) -> None:
    """Coordinate codec changes over TCP, then verify the next UDP packets."""
    video_receiver, audio_receiver = media_receivers
    video_host, video_port = video_receiver.address
    audio_host, audio_port = audio_receiver.address

    video_sender = RTPSender(
        video_host,
        video_port,
        Codec.H264,
        ssrc=0x11111111,
        initial_sequence_number=10,
    )
    audio_sender = RTPSender(
        audio_host,
        audio_port,
        Codec.OPUS,
        ssrc=0x22222222,
        initial_sequence_number=20,
    )
    manager = NegotiationManager()
    configured: list[tuple[StreamType, VideoConfig | AudioConfig]] = []
    transitions = []

    async def scenario() -> None:
        server = ControlServer(
            host="127.0.0.1",
            port=0,
            negotiation_manager=manager,
            on_configure=lambda stream, config: configured.append((stream, config)),
            on_codec_switch=transitions.append,
        )
        await server.start()
        assert server.address is not None
        client = ControlClient(*server.address)

        try:
            # Apply a runtime video configuration through the control channel.
            new_video_config = VideoConfig(
                bitrate_kbps=2000,
                width=640,
                height=480,
                fps=15,
            )
            config_response = await client.configure(
                StreamType.VIDEO,
                new_video_config,
                request_id="configure-video",
            )
            assert config_response.type is MessageType.CONFIGURE_ACK
            assert manager.get_current_config(StreamType.VIDEO) == new_video_config
            assert configured == [(StreamType.VIDEO, new_video_config)]

            # Negotiate H.264 -> VP8 and Opus -> PCMU before changing senders.
            video_response = await client.switch_codec(
                StreamType.VIDEO,
                Codec.VP8,
                payload_type=97,
                request_id="switch-video",
            )
            audio_response = await client.switch_codec(
                StreamType.AUDIO,
                Codec.PCMU,
                payload_type=0,
                request_id="switch-audio",
            )

            assert video_response.type is MessageType.CODEC_SWITCH_ACK
            assert audio_response.type is MessageType.CODEC_SWITCH_ACK
            assert video_response.payload["state"] == TransitionState.COMMITTED.value
            assert audio_response.payload["state"] == TransitionState.COMMITTED.value

            # The application applies the acknowledged changes to its senders.
            video_sender.set_codec(Codec.VP8)
            audio_sender.set_codec(Codec.PCMU)

            video_sent = video_sender.send_payload(
                b"vp8-frame-payload",
                timestamp=180_000,
                marker=True,
            )
            audio_sent = audio_sender.send_payload(
                b"pcmu-samples",
                timestamp=8_160,
                marker=True,
            )

            received_video = video_receiver.receive_once(timeout=0.1)[0]
            received_audio = audio_receiver.receive_once(timeout=0.1)[0]

            assert received_video.payload == b"vp8-frame-payload"
            assert received_video.payload_type == video_sent.payload_type == 97
            assert (
                video_receiver.codec_for_payload_type(received_video.payload_type)
                is Codec.VP8
            )
            assert received_video.sequence_number == 10
            assert received_video.ssrc == 0x11111111

            assert received_audio.payload == b"pcmu-samples"
            assert received_audio.payload_type == audio_sent.payload_type == 0
            assert (
                audio_receiver.codec_for_payload_type(received_audio.payload_type)
                is Codec.PCMU
            )
            assert received_audio.sequence_number == 20
            assert received_audio.ssrc == 0x22222222

            assert manager.get_current_config(StreamType.VIDEO).codec is Codec.VP8
            active_audio = manager.get_current_config(StreamType.AUDIO)
            assert isinstance(active_audio, AudioConfig)
            assert active_audio.codec is Codec.PCMU
            assert active_audio.bitrate_kbps == 64
            assert active_audio.channels == 1

            assert [item.request_id for item in transitions] == [
                "switch-video",
                "switch-audio",
            ]
            assert all(item.state is TransitionState.PREPARING for item in transitions)
        finally:
            await client.close()
            await server.close()

    try:
        run(scenario())
    finally:
        video_sender.close()
        audio_sender.close()


def test_rejected_codec_switch_does_not_change_media_sender(
    media_receivers: tuple[RTPReceiver, RTPReceiver],
) -> None:
    """A receiver preparation failure must NACK without changing RTP state."""
    video_receiver, _audio_receiver = media_receivers
    host, port = video_receiver.address
    sender = RTPSender(
        host,
        port,
        Codec.H264,
        ssrc=0xABCDEF01,
        initial_sequence_number=77,
    )
    manager = NegotiationManager()

    async def reject_switch(_transition: object) -> None:
        raise RuntimeError("decoder could not be prepared")

    async def scenario() -> None:
        server = ControlServer(
            host="127.0.0.1",
            port=0,
            negotiation_manager=manager,
            on_codec_switch=reject_switch,
        )
        await server.start()
        assert server.address is not None
        client = ControlClient(*server.address)
        try:
            response = await client.switch_codec(
                StreamType.VIDEO,
                Codec.VP8,
                payload_type=97,
                request_id="rejected-switch",
            )
            assert response.type is MessageType.CODEC_SWITCH_NACK
            assert "decoder could not be prepared" in response.payload["reason"]
            assert manager.get_current_config(StreamType.VIDEO).codec is Codec.H264
            assert manager.get_pending_transition("rejected-switch") is None

            # The sender remains on H.264 and its next RTP packet uses PT 96.
            sent = sender.send_payload(b"still-h264", timestamp=90_000)
            received = video_receiver.receive_once(timeout=0.1)[0]
            assert sender.codec is Codec.H264
            assert sent.payload_type == received.payload_type == 96
            assert received.payload == b"still-h264"
            assert received.sequence_number == 77
        finally:
            await client.close()
            await server.close()

    try:
        run(scenario())
    finally:
        sender.close()
