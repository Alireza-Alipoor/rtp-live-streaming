"""Tests for the asynchronous TCP control client."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from contextlib import asynccontextmanager
from typing import Any

import pytest

from rtp_live_streaming.common.config import VideoConfig
from rtp_live_streaming.control.control_client import (
    ControlClient,
    ControlConnectionError,
    ControlProtocolError,
    ControlRequestTimeout,
)
from rtp_live_streaming.control.messages import (
    MAX_MESSAGE_SIZE,
    ControlMessage,
    MessageType,
    StreamType,
)


@asynccontextmanager
async def tcp_server(
    handler: Callable[[asyncio.StreamReader, asyncio.StreamWriter], Awaitable[None]],
):
    server = await asyncio.start_server(handler, "127.0.0.1", 0)
    address = server.sockets[0].getsockname()
    try:
        yield str(address[0]), int(address[1])
    finally:
        server.close()
        await server.wait_closed()


def run(coro: Awaitable[Any]) -> Any:
    """Run one async test without requiring pytest-asyncio."""
    return asyncio.run(coro)


def test_constructor_defaults_and_initial_state() -> None:
    client = ControlClient("localhost")

    assert client.host == "localhost"
    assert client.port > 0
    assert client.connect_timeout == 5.0
    assert client.request_timeout == 10.0
    assert client.is_connected is False
    assert client.peer_address is None


@pytest.mark.parametrize(
    ("host", "port", "connect_timeout", "request_timeout"),
    [
        ("", 5000, 1.0, 1.0),
        ("   ", 5000, 1.0, 1.0),
        ("localhost", -1, 1.0, 1.0),
        ("localhost", 65536, 1.0, 1.0),
        ("localhost", True, 1.0, 1.0),
        ("localhost", 5000, 0, 1.0),
        ("localhost", 5000, 1.0, 0),
    ],
)
def test_constructor_rejects_invalid_arguments(
    host: str, port: int, connect_timeout: float, request_timeout: float
) -> None:
    with pytest.raises(ValueError):
        ControlClient(
            host,
            port,
            connect_timeout=connect_timeout,
            request_timeout=request_timeout,
        )


def test_connect_is_idempotent_and_close_resets_state() -> None:
    async def scenario() -> None:
        async def handler(
            reader: asyncio.StreamReader, writer: asyncio.StreamWriter
        ) -> None:
            await reader.read()
            writer.close()
            await writer.wait_closed()

        async with tcp_server(handler) as address:
            client = ControlClient(*address)
            await client.connect()
            first_writer = client._writer
            await client.connect()
            assert client._writer is first_writer
            assert client.is_connected
            assert client.peer_address is not None
            assert client.peer_address[0] == "127.0.0.1"

            await client.close()
            assert not client.is_connected
            assert client.peer_address is None
            await client.close()  # Closing an already closed client is safe.

    run(scenario())


def test_ping_round_trip_and_echo_payload() -> None:
    async def scenario() -> None:
        async def handler(
            reader: asyncio.StreamReader, writer: asyncio.StreamWriter
        ) -> None:
            line = await reader.readline()
            request = ControlMessage.from_json(line.rstrip(b"\r\n"))
            response = ControlMessage.create(
                MessageType.PONG,
                {"echo": dict(request.payload)},
                request_id=request.request_id,
            )
            writer.write(response.to_json().encode() + b"\n")
            await writer.drain()
            writer.close()
            await writer.wait_closed()

        async with tcp_server(handler) as address:
            async with ControlClient(*address) as client:
                response = await client.ping({"probe": "test", "sequence": 7})
                assert response.type is MessageType.PONG
                assert response.payload == {"echo": {"probe": "test", "sequence": 7}}

    run(scenario())


def test_configure_serializes_config_and_correlates_response() -> None:
    async def scenario() -> None:
        seen: list[ControlMessage] = []

        async def handler(
            reader: asyncio.StreamReader, writer: asyncio.StreamWriter
        ) -> None:
            request = ControlMessage.from_json(await reader.readline())
            seen.append(request)
            response = ControlMessage.create(
                MessageType.CONFIGURE_ACK,
                {"stream": "video", "config": dict(request.payload["config"])},
                request_id=request.request_id,
            )
            writer.write(response.to_json().encode() + b"\n")
            await writer.drain()
            writer.close()
            await writer.wait_closed()

        async with tcp_server(handler) as address:
            client = ControlClient(*address)
            response = await client.configure(
                StreamType.VIDEO,
                VideoConfig(bitrate_kbps=2000),
                request_id="configure-1",
            )
            await client.close()

        assert seen[0].type is MessageType.CONFIGURE
        assert seen[0].request_id == "configure-1"
        assert seen[0].payload["stream"] == "video"
        assert seen[0].payload["config"]["bitrate_kbps"] == 2000
        assert response.type is MessageType.CONFIGURE_ACK

    run(scenario())


def test_switch_codec_builds_request_with_payload_type() -> None:
    async def scenario() -> None:
        captured: list[ControlMessage] = []

        async def handler(
            reader: asyncio.StreamReader, writer: asyncio.StreamWriter
        ) -> None:
            request = ControlMessage.from_json(await reader.readline())
            captured.append(request)
            response = ControlMessage.create(
                MessageType.CODEC_SWITCH_ACK,
                {"codec": "vp8"},
                request_id=request.request_id,
            )
            writer.write(response.to_json().encode() + b"\n")
            await writer.drain()
            writer.close()
            await writer.wait_closed()

        async with tcp_server(handler) as address:
            client = ControlClient(*address)
            response = await client.switch_codec(
                "video", "VP8", payload_type=97, request_id="switch-1"
            )
            await client.close()

        assert captured[0].type is MessageType.CODEC_SWITCH
        assert captured[0].payload == {
            "stream": "video",
            "codec": "vp8",
            "payload_type": 97,
        }
        assert response.type is MessageType.CODEC_SWITCH_ACK

    run(scenario())


def test_nack_is_returned_as_a_normal_response() -> None:
    async def scenario() -> None:
        async def handler(
            reader: asyncio.StreamReader, writer: asyncio.StreamWriter
        ) -> None:
            request = ControlMessage.from_json(await reader.readline())
            response = ControlMessage.create(
                MessageType.CONFIGURE_NACK,
                {"reason": "unsupported configuration"},
                request_id=request.request_id,
            )
            writer.write(response.to_json().encode() + b"\n")
            await writer.drain()
            writer.close()
            await writer.wait_closed()

        async with tcp_server(handler) as address:
            client = ControlClient(*address)
            response = await client.configure("video", {"bitrate_kbps": 123})
            await client.close()

        assert response.type is MessageType.CONFIGURE_NACK
        assert response.payload["reason"] == "unsupported configuration"

    run(scenario())


def test_requests_are_serialized_on_one_connection() -> None:
    async def scenario() -> None:
        received_ids: list[str] = []

        async def handler(
            reader: asyncio.StreamReader, writer: asyncio.StreamWriter
        ) -> None:
            for _ in range(2):
                request = ControlMessage.from_json(await reader.readline())
                received_ids.append(request.request_id)
                await asyncio.sleep(0.01)
                response = ControlMessage.create(
                    MessageType.PONG,
                    {"echo": dict(request.payload)},
                    request_id=request.request_id,
                )
                writer.write(response.to_json().encode() + b"\n")
                await writer.drain()
            writer.close()
            await writer.wait_closed()

        async with tcp_server(handler) as address:
            client = ControlClient(*address)
            first, second = await asyncio.gather(
                client.request(
                    ControlMessage.create("ping", {"n": 1}, request_id="one")
                ),
                client.request(
                    ControlMessage.create("ping", {"n": 2}, request_id="two")
                ),
            )
            await client.close()

        assert set(received_ids) == {"one", "two"}
        assert {first.request_id, second.request_id} == {"one", "two"}

    run(scenario())


def test_connection_refusal_is_wrapped() -> None:
    async def scenario() -> None:
        probe = await asyncio.start_server(lambda reader, writer: None, "127.0.0.1", 0)
        port = probe.sockets[0].getsockname()[1]
        probe.close()
        await probe.wait_closed()

        client = ControlClient("127.0.0.1", port, connect_timeout=0.2)
        with pytest.raises(ControlConnectionError, match="Could not connect"):
            await client.connect()

    run(scenario())


def test_request_timeout_discards_connection() -> None:
    async def scenario() -> None:
        async def handler(
            reader: asyncio.StreamReader, writer: asyncio.StreamWriter
        ) -> None:
            await reader.readline()
            await asyncio.sleep(0.1)
            writer.close()
            await writer.wait_closed()

        async with tcp_server(handler) as address:
            client = ControlClient(*address)
            with pytest.raises(ControlRequestTimeout):
                await client.ping(timeout=0.01)
            assert not client.is_connected
            await client.close()

    run(scenario())


def test_server_closing_without_response_raises_connection_error() -> None:
    async def scenario() -> None:
        async def handler(
            reader: asyncio.StreamReader, writer: asyncio.StreamWriter
        ) -> None:
            await reader.readline()
            writer.close()
            await writer.wait_closed()

        async with tcp_server(handler) as address:
            client = ControlClient(*address)
            with pytest.raises(ControlConnectionError, match="closed the connection"):
                await client.ping()
            assert not client.is_connected

    run(scenario())


@pytest.mark.parametrize("wire_data", [b"not-json\n", b"[]\n", b"\xff\n"])
def test_invalid_response_is_protocol_error(wire_data: bytes) -> None:
    async def scenario() -> None:
        async def handler(
            reader: asyncio.StreamReader, writer: asyncio.StreamWriter
        ) -> None:
            await reader.readline()
            writer.write(wire_data)
            await writer.drain()
            writer.close()
            await writer.wait_closed()

        async with tcp_server(handler) as address:
            client = ControlClient(*address)
            with pytest.raises(ControlProtocolError, match="invalid response"):
                await client.ping()
            assert not client.is_connected

    run(scenario())


def test_mismatched_request_id_is_protocol_error() -> None:
    async def scenario() -> None:
        async def handler(
            reader: asyncio.StreamReader, writer: asyncio.StreamWriter
        ) -> None:
            await reader.readline()
            response = ControlMessage.create(
                MessageType.PONG, {}, request_id="different-id"
            )
            writer.write(response.to_json().encode() + b"\n")
            await writer.drain()
            writer.close()
            await writer.wait_closed()

        async with tcp_server(handler) as address:
            client = ControlClient(*address)
            with pytest.raises(ControlProtocolError, match="does not match"):
                await client.ping()
            assert not client.is_connected

    run(scenario())


def test_oversized_response_is_rejected() -> None:
    async def scenario() -> None:
        async def handler(
            reader: asyncio.StreamReader, writer: asyncio.StreamWriter
        ) -> None:
            await reader.readline()
            writer.write(b"{" + b" " * (MAX_MESSAGE_SIZE + 2) + b"}\n")
            await writer.drain()
            writer.close()
            await writer.wait_closed()

        async with tcp_server(handler) as address:
            client = ControlClient(*address)
            with pytest.raises(ControlConnectionError):
                await client.ping()
            assert not client.is_connected

    run(scenario())


def test_ping_rejects_non_pong_response() -> None:
    async def scenario() -> None:
        async def handler(
            reader: asyncio.StreamReader, writer: asyncio.StreamWriter
        ) -> None:
            request = ControlMessage.from_json(await reader.readline())
            response = ControlMessage.create(
                MessageType.ERROR,
                {"reason": "not a pong"},
                request_id=request.request_id,
            )
            writer.write(response.to_json().encode() + b"\n")
            await writer.drain()
            writer.close()
            await writer.wait_closed()

        async with tcp_server(handler) as address:
            client = ControlClient(*address)
            with pytest.raises(ControlProtocolError, match="Expected PONG"):
                await client.ping()
            await client.close()

    run(scenario())


def test_request_validates_message_and_timeout_before_connecting() -> None:
    async def scenario() -> None:
        client = ControlClient("127.0.0.1", 9)
        with pytest.raises(TypeError, match="ControlMessage"):
            await client.request(object())  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="timeout"):
            await client.request(ControlMessage.create("ping"), timeout=0)
        assert not client.is_connected

    run(scenario())
