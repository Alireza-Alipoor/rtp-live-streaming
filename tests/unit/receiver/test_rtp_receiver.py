"""Unit tests for RTP receiver parsing, routing, callbacks, and lifecycle."""

from __future__ import annotations

from collections import deque
from collections.abc import Generator
from unittest.mock import Mock

import pytest

from rtp_live_streaming.common.payload_types import Codec
from rtp_live_streaming.common.rtp_packet import RTPPacket
from rtp_live_streaming.receiver.rtp_receiver import (
    RTPReceiver,
    RTPReceiverError,
)


class FakeDatagramSocket:
    """Small deterministic socket double for receive_once tests."""

    def __init__(self, datagrams: list[bytes | Exception] | None = None) -> None:
        self.datagrams = deque(datagrams or [])
        self.timeout = None
        self.closed = False
        self.options: list[tuple[int, int, int]] = []

    def setsockopt(self, level: int, option: int, value: int) -> None:
        self.options.append((level, option, value))

    def settimeout(self, timeout: float) -> None:
        self.timeout = timeout

    def getsockname(self) -> tuple[str, int]:
        return ("127.0.0.1", 5004)

    def recvfrom(self, size: int) -> tuple[bytes, tuple[str, int]]:
        if not self.datagrams:
            raise TimeoutError()
        item = self.datagrams.popleft()
        if isinstance(item, Exception):
            raise item
        return item, ("127.0.0.1", 40000)

    def close(self) -> None:
        self.closed = True


def make_packet(
    *,
    payload_type: int = 111,
    sequence: int = 1,
    timestamp: int = 960,
    ssrc: int = 123,
    payload: bytes = b"payload",
) -> bytes:
    return RTPPacket(
        payload_type=payload_type,
        sequence_number=sequence,
        timestamp=timestamp,
        ssrc=ssrc,
        payload=payload,
    ).to_bytes()


@pytest.fixture
def fake_socket() -> FakeDatagramSocket:
    return FakeDatagramSocket()


@pytest.fixture
def receiver(
    fake_socket: FakeDatagramSocket,
) -> Generator[RTPReceiver, None, None]:
    instance = RTPReceiver(
        bind_host="127.0.0.1",
        bind_port=5004,
        jitter_buffer_ms=0,
        receive_timeout=0.01,
        sock=fake_socket,  # type: ignore[arg-type]
    )
    yield instance
    instance.close()


def test_receiver_initializes_socket_and_address(
    receiver: RTPReceiver, fake_socket: FakeDatagramSocket
) -> None:
    assert receiver.address == ("127.0.0.1", 5004)
    assert fake_socket.timeout == 0.01
    assert fake_socket.options


def test_receive_valid_packet_and_update_stats(
    fake_socket: FakeDatagramSocket, receiver: RTPReceiver
) -> None:
    fake_socket.datagrams.append(make_packet())

    packets = receiver.receive_once()

    assert len(packets) == 1
    assert packets[0].payload == b"payload"
    assert packets[0].sequence_number == 1
    assert receiver.codec_for_payload_type(111) is Codec.OPUS
    assert receiver.stats.datagrams_received == 1
    assert receiver.stats.packets_delivered == 1
    assert receiver.stats.active_sources == 1
    assert receiver.stats.malformed_datagrams == 0


def test_receive_malformed_datagram_increments_counter_and_calls_error(
    fake_socket: FakeDatagramSocket,
) -> None:
    errors: list[Exception] = []
    receiver = RTPReceiver(
        bind_port=5004,
        jitter_buffer_ms=0,
        sock=fake_socket,
        on_error=errors.append,  # type: ignore[arg-type]
    )
    try:
        fake_socket.datagrams.append(b"not-an-rtp-packet")
        assert receiver.receive_once() == []
        assert receiver.stats.datagrams_received == 1
        assert receiver.stats.malformed_datagrams == 1
        assert len(errors) == 1
    finally:
        receiver.close()


def test_unsupported_payload_type_is_counted_and_reported(
    fake_socket: FakeDatagramSocket,
) -> None:
    errors: list[Exception] = []
    receiver = RTPReceiver(
        bind_port=5004,
        jitter_buffer_ms=0,
        sock=fake_socket,
        on_error=errors.append,  # type: ignore[arg-type]
    )
    try:
        fake_socket.datagrams.append(make_packet(payload_type=120))
        assert receiver.receive_once() == []
        assert receiver.stats.unsupported_payload_types == 1
        assert receiver.stats.active_sources == 0
        assert len(errors) == 1
    finally:
        receiver.close()


def test_payload_type_override_is_used(fake_socket: FakeDatagramSocket) -> None:
    receiver = RTPReceiver(
        bind_port=5004,
        jitter_buffer_ms=0,
        sock=fake_socket,  # type: ignore[arg-type]
        payload_type_map={98: Codec.VP8},
    )
    try:
        fake_socket.datagrams.append(make_packet(payload_type=98))
        packets = receiver.receive_once()
        assert len(packets) == 1
        assert receiver.codec_for_payload_type(98) is Codec.VP8
    finally:
        receiver.close()


def test_codec_lookup_rejects_unregistered_payload_type(
    receiver: RTPReceiver,
) -> None:
    with pytest.raises(ValueError, match="No codec registered"):
        receiver.codec_for_payload_type(120)
    with pytest.raises(ValueError):
        receiver.codec_for_payload_type(128)


def test_timeout_returns_empty_list(receiver: RTPReceiver) -> None:
    assert receiver.receive_once(timeout=0.01) == []
    assert receiver.stats.datagrams_received == 0


def test_nonpositive_receive_timeout_is_rejected(receiver: RTPReceiver) -> None:
    with pytest.raises(ValueError, match="timeout must be positive"):
        receiver.receive_once(timeout=0)


def test_packet_callback_receives_released_packets(
    fake_socket: FakeDatagramSocket,
) -> None:
    received: list[RTPPacket] = []
    receiver = RTPReceiver(
        bind_port=5004,
        jitter_buffer_ms=0,
        sock=fake_socket,
        on_packet=received.append,  # type: ignore[arg-type]
    )
    try:
        fake_socket.datagrams.append(make_packet())
        returned = receiver.receive_once()
        assert received == returned
    finally:
        receiver.close()


def test_callback_exception_is_reported_without_breaking_receiver(
    fake_socket: FakeDatagramSocket,
) -> None:
    errors: list[Exception] = []

    def broken_callback(_packet: RTPPacket) -> None:
        raise RuntimeError("consumer failed")

    receiver = RTPReceiver(
        bind_port=5004,
        jitter_buffer_ms=0,
        sock=fake_socket,
        on_packet=broken_callback,
        on_error=errors.append,
    )
    try:
        fake_socket.datagrams.append(make_packet())
        assert len(receiver.receive_once()) == 1
        assert len(errors) == 1
        assert str(errors[0]) == "consumer failed"
        assert receiver.stats.packets_delivered == 1
    finally:
        receiver.close()


def test_error_callback_exception_is_swallowed(
    fake_socket: FakeDatagramSocket,
) -> None:
    def broken_error_callback(_error: Exception) -> None:
        raise RuntimeError("logging failed")

    receiver = RTPReceiver(
        bind_port=5004,
        jitter_buffer_ms=0,
        sock=fake_socket,
        on_error=broken_error_callback,  # type: ignore[arg-type]
    )
    try:
        fake_socket.datagrams.append(b"bad")
        assert receiver.receive_once() == []
        assert receiver.stats.malformed_datagrams == 1
    finally:
        receiver.close()


def test_multiple_ssrcs_have_separate_buffers(
    fake_socket: FakeDatagramSocket, receiver: RTPReceiver
) -> None:
    fake_socket.datagrams.extend(
        [make_packet(ssrc=10, sequence=1), make_packet(ssrc=20, sequence=1)]
    )

    receiver.receive_once()
    receiver.receive_once()

    assert set(receiver.buffer_stats) == {10, 20}
    assert receiver.stats.active_sources == 2


def test_receive_socket_error_is_wrapped(fake_socket: FakeDatagramSocket) -> None:
    receiver = RTPReceiver(
        bind_port=5004,
        sock=fake_socket,  # type: ignore[arg-type]
    )
    try:
        fake_socket.datagrams.append(OSError("socket failed"))
        with pytest.raises(RTPReceiverError, match="UDP receive failed"):
            receiver.receive_once()
    finally:
        receiver.close()


def test_closed_receiver_rejects_receive_and_start(
    receiver: RTPReceiver,
) -> None:
    receiver.close()
    with pytest.raises(RTPReceiverError, match="closed RTP receiver"):
        receiver.receive_once()
    with pytest.raises(RTPReceiverError, match="closed RTP receiver"):
        receiver.start()


def test_injected_socket_is_not_closed(
    receiver: RTPReceiver, fake_socket: FakeDatagramSocket
) -> None:
    receiver.close()
    assert fake_socket.closed is False


@pytest.mark.parametrize(
    ("kwargs", "exception"),
    [
        ({"bind_port": -1}, ValueError),
        ({"bind_port": 65536}, ValueError),
        ({"bind_port": True}, TypeError),
        ({"max_datagram_size": 11}, ValueError),
        ({"receive_timeout": 0}, ValueError),
        ({"socket_buffer_size": 0}, ValueError),
        ({"payload_type_map": {128: Codec.OPUS}}, ValueError),
    ],
)
def test_receiver_validates_constructor_arguments(
    kwargs: dict[str, object], exception: type[Exception]
) -> None:
    with pytest.raises(exception):
        RTPReceiver(sock=Mock(), **kwargs)  # type: ignore[arg-type]
