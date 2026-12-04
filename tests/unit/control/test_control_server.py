"""Tests for the asynchronous TCP control server."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable
from typing import Any

import pytest

from rtp_live_streaming.common.config import AudioConfig, VideoConfig
from rtp_live_streaming.common.payload_types import Codec
from rtp_live_streaming.control.control_client import ControlClient
from rtp_live_streaming.control.control_server import (
    ControlServer,
    ControlServerError,
)
from rtp_live_streaming.control.messages import (
    ControlMessage,
    MessageType,
    StreamType,
)
from rtp_live_streaming.control.negotiation import (
    NegotiationManager,
    TransitionState,
)


def run(coro: Awaitable[Any]) -> Any:
    """Run one async test without requiring pytest-asyncio."""
    return asyncio.run(coro)


async def start_server(server: ControlServer) -> tuple[str, int]:
    await server.start()
    assert server.address is not None
    return server.address


async def stop_server(server: ControlServer) -> None:
    await server.close()


def test_constructor_defaults_and_initial_state() -> None:
    server = ControlServer(host="127.0.0.1", port=0)
    assert server.host == "127.0.0.1"
    assert server.port == 0
    assert isinstance(server.negotiation_manager, NegotiationManager)
    assert server.is_running is False
    assert server.address is None


@pytest.mark.parametrize(
    ("host", "port"),
    [("", 5000), ("127.0.0.1", -1), ("127.0.0.1", 65536), ("127.0.0.1", True)],
)
def test_constructor_rejects_invalid_arguments(host: str, port: int) -> None:
    with pytest.raises(ValueError):
        ControlServer(host, port)


def test_start_binds_ephemeral_port_and_close_stops_listener() -> None:
    async def scenario() -> None:
        server = ControlServer("127.0.0.1", 0)
        address = await start_server(server)
        assert server.is_running
        assert address[0] == "127.0.0.1"
        assert address[1] > 0
        await stop_server(server)
        assert not server.is_running
        assert server.address is None
        await server.close()

    run(scenario())


def test_starting_twice_raises_server_error() -> None:
    async def scenario() -> None:
        server = ControlServer("127.0.0.1", 0)
        await server.start()
        try:
            with pytest.raises(ControlServerError, match="already been started"):
                await server.start()
        finally:
            await server.close()

    run(scenario())


def test_bind_failure_is_wrapped_in_server_error() -> None:
    async def scenario() -> None:
        blocker = await asyncio.start_server(
            lambda reader, writer: None, "127.0.0.1", 0
        )
        port = blocker.sockets[0].getsockname()[1]
        server = ControlServer("127.0.0.1", port)
        try:
            with pytest.raises(ControlServerError, match="Could not bind"):
                await server.start()
        finally:
            blocker.close()
            await blocker.wait_closed()
            await server.close()

    run(scenario())


def test_ping_returns_pong_with_echoed_payload() -> None:
    async def scenario() -> None:
        server = ControlServer("127.0.0.1", 0)
        address = await start_server(server)
        try:
            async with ControlClient(*address) as client:
                response = await client.ping({"hello": "world", "n": 42})
            assert response.type is MessageType.PONG
            assert response.payload == {"echo": {"hello": "world", "n": 42}}
        finally:
            await stop_server(server)

    run(scenario())


def test_configure_video_updates_active_configuration_and_calls_sync_callback() -> None:
    async def scenario() -> None:
        calls: list[tuple[StreamType, VideoConfig | AudioConfig]] = []

        def on_configure(stream: StreamType, config: VideoConfig | AudioConfig) -> None:
            calls.append((stream, config))

        manager = NegotiationManager()
        server = ControlServer(
            "127.0.0.1", 0, negotiation_manager=manager, on_configure=on_configure
        )
        address = await start_server(server)
        try:
            async with ControlClient(*address) as client:
                response = await client.configure(
                    "video",
                    {
                        "codec": "h264",
                        "bitrate_kbps": 2000,
                        "width": 640,
                        "height": 480,
                        "fps": 15,
                    },
                    request_id="config-video",
                )

            assert response.type is MessageType.CONFIGURE_ACK
            assert response.request_id == "config-video"
            assert response.payload["stream"] == "video"
            assert response.payload["config"]["bitrate_kbps"] == 2000
            active = manager.get_current_config(StreamType.VIDEO)
            assert active == VideoConfig(
                bitrate_kbps=2000, width=640, height=480, fps=15
            )
            assert calls == [(StreamType.VIDEO, active)]
        finally:
            await stop_server(server)

    run(scenario())


def test_configure_audio_accepts_async_callback() -> None:
    async def scenario() -> None:
        callback_calls: list[tuple[StreamType, AudioConfig]] = []

        async def on_configure(stream: StreamType, config: AudioConfig) -> None:
            await asyncio.sleep(0)
            callback_calls.append((stream, config))

        manager = NegotiationManager()
        server = ControlServer(
            "127.0.0.1", 0, negotiation_manager=manager, on_configure=on_configure
        )
        address = await start_server(server)
        try:
            async with ControlClient(*address) as client:
                response = await client.configure(
                    "audio", {"codec": "opus", "bitrate_kbps": 128, "channels": 2}
                )
            assert response.type is MessageType.CONFIGURE_ACK
            assert manager.get_current_config("audio") == AudioConfig(
                bitrate_kbps=128, channels=2
            )
            assert callback_calls == [
                (StreamType.AUDIO, manager.get_current_config("audio"))
            ]
        finally:
            await stop_server(server)

    run(scenario())


@pytest.mark.parametrize(
    ("stream", "config"),
    [
        ("video", {"bitrate_kbps": 123}),
        ("video", {"codec": "opus"}),
        ("audio", {"codec": "pcmu", "channels": 2}),
    ],
)
def test_invalid_configuration_returns_nack_without_changing_state(
    stream: str, config: dict[str, object]
) -> None:
    async def scenario() -> None:
        manager = NegotiationManager()
        previous = manager.get_current_config(
            stream if stream in ("audio", "video") else "video"
        )
        server = ControlServer("127.0.0.1", 0, negotiation_manager=manager)
        address = await start_server(server)
        try:
            async with ControlClient(*address) as client:
                response = await client.configure(stream, config)
            assert response.type is MessageType.CONFIGURE_NACK
            assert response.payload.get("reason")
            assert manager.get_current_config(stream) == previous
        finally:
            await stop_server(server)

    run(scenario())


def test_configure_callback_failure_returns_nack_and_preserves_config() -> None:
    async def scenario() -> None:
        manager = NegotiationManager()
        original = manager.get_current_config("video")

        def reject(_stream: StreamType, _config: VideoConfig) -> None:
            raise RuntimeError("decoder cannot be reconfigured")

        server = ControlServer(
            "127.0.0.1", 0, negotiation_manager=manager, on_configure=reject
        )
        address = await start_server(server)
        try:
            async with ControlClient(*address) as client:
                response = await client.configure("video", {"bitrate_kbps": 2000})
            assert response.type is MessageType.CONFIGURE_NACK
            assert "decoder cannot be reconfigured" in response.payload["reason"]
            assert manager.get_current_config("video") == original
        finally:
            await stop_server(server)

    run(scenario())


def test_codec_switch_commits_transition_and_invokes_callback() -> None:
    async def scenario() -> None:
        transitions = []

        def on_switch(transition) -> None:
            transitions.append(transition)

        manager = NegotiationManager()
        server = ControlServer(
            "127.0.0.1", 0, negotiation_manager=manager, on_codec_switch=on_switch
        )
        address = await start_server(server)
        try:
            async with ControlClient(*address) as client:
                response = await client.switch_codec(
                    "video", "vp8", payload_type=97, request_id="switch-video"
                )
            assert response.type is MessageType.CODEC_SWITCH_ACK
            assert response.payload == {
                "stream": "video",
                "old_codec": "h264",
                "codec": "vp8",
                "payload_type": 97,
                "state": "committed",
            }
            assert len(transitions) == 1
            assert transitions[0].state is TransitionState.PREPARING
            assert manager.get_current_config("video").codec is Codec.VP8
            assert manager.get_pending_transition("switch-video") is None
        finally:
            await stop_server(server)

    run(scenario())


def test_codec_switch_accepts_async_callback() -> None:
    async def scenario() -> None:
        seen = []

        async def on_switch(transition) -> None:
            await asyncio.sleep(0)
            seen.append(transition.request_id)

        server = ControlServer("127.0.0.1", 0, on_codec_switch=on_switch)
        address = await start_server(server)
        try:
            async with ControlClient(*address) as client:
                response = await client.switch_codec("audio", "pcmu", payload_type=0)
            assert response.type is MessageType.CODEC_SWITCH_ACK
            assert response.payload["codec"] == "pcmu"
            assert seen == [response.request_id]
        finally:
            await stop_server(server)

    run(scenario())


def test_codec_switch_callback_failure_nacks_and_aborts_transition() -> None:
    async def scenario() -> None:
        manager = NegotiationManager()

        def reject(_transition) -> None:
            raise RuntimeError("decoder initialization failed")

        server = ControlServer(
            "127.0.0.1", 0, negotiation_manager=manager, on_codec_switch=reject
        )
        address = await start_server(server)
        try:
            async with ControlClient(*address) as client:
                response = await client.switch_codec(
                    "video", "vp8", payload_type=97, request_id="failed-switch"
                )
            assert response.type is MessageType.CODEC_SWITCH_NACK
            assert "decoder initialization failed" in response.payload["reason"]
            assert manager.get_current_config("video").codec is Codec.H264
            assert manager.get_pending_transition("failed-switch") is None
        finally:
            await stop_server(server)

    run(scenario())


def test_invalid_codec_switch_returns_nack() -> None:
    async def scenario() -> None:
        server = ControlServer("127.0.0.1", 0)
        address = await start_server(server)
        try:
            async with ControlClient(*address) as client:
                response = await client.switch_codec("video", "av1")
            assert response.type is MessageType.CODEC_SWITCH_NACK
            assert response.payload.get("reason")
        finally:
            await stop_server(server)

    run(scenario())


def test_server_handles_multiple_requests_on_same_connection() -> None:
    async def scenario() -> None:
        server = ControlServer("127.0.0.1", 0)
        address = await start_server(server)
        try:
            async with ControlClient(*address) as client:
                first = await client.ping({"index": 1})
                second = await client.ping({"index": 2})
            assert first.payload["echo"] == {"index": 1}
            assert second.payload["echo"] == {"index": 2}
        finally:
            await stop_server(server)

    run(scenario())


def test_server_accepts_raw_message_and_rejects_response_type_as_request() -> None:
    async def scenario() -> None:
        server = ControlServer("127.0.0.1", 0)
        address = await start_server(server)
        try:
            reader, writer = await asyncio.open_connection(*address)
            request = ControlMessage.create(
                MessageType.PONG, {}, request_id="not-a-request"
            )
            writer.write(request.to_json().encode() + b"\n")
            await writer.drain()
            response = ControlMessage.from_json(await reader.readline())
            writer.close()
            await writer.wait_closed()

            assert response.type is MessageType.ERROR
            assert response.request_id == "not-a-request"
            assert "not a valid client request" in response.payload["reason"]
        finally:
            await stop_server(server)

    run(scenario())


def test_malformed_line_gets_error_and_connection_remains_usable() -> None:
    async def scenario() -> None:
        server = ControlServer("127.0.0.1", 0)
        address = await start_server(server)
        try:
            reader, writer = await asyncio.open_connection(*address)
            writer.write(b"not-json\n\n")
            ping = ControlMessage.create("ping", {"after": "bad-json"})
            writer.write(ping.to_json().encode() + b"\n")
            await writer.drain()

            error = ControlMessage.from_json(await reader.readline())
            pong = ControlMessage.from_json(await reader.readline())
            writer.close()
            await writer.wait_closed()

            assert error.type is MessageType.ERROR
            assert "Invalid control-message JSON" in error.payload["reason"]
            assert pong.type is MessageType.PONG
            assert pong.request_id == ping.request_id
        finally:
            await stop_server(server)

    run(scenario())


def test_context_manager_starts_and_closes_server() -> None:
    async def scenario() -> None:
        server = ControlServer("127.0.0.1", 0)
        async with server:
            assert server.is_running
            assert server.address is not None
            async with ControlClient(*server.address) as client:
                assert (await client.ping()).type is MessageType.PONG
        assert not server.is_running
        assert server.address is None

    run(scenario())


def test_serve_forever_starts_server_and_can_be_cancelled() -> None:
    async def scenario() -> None:
        server = ControlServer("127.0.0.1", 0)
        task = asyncio.create_task(server.serve_forever())
        try:
            for _ in range(50):
                if server.is_running:
                    break
                await asyncio.sleep(0.001)
            assert server.is_running
            assert server.address is not None
        finally:
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
            await server.close()

    run(scenario())
