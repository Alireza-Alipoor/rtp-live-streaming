"""Unit tests for RTP sender state and UDP transmission."""

from __future__ import annotations

from collections.abc import Generator
from unittest.mock import Mock

import pytest

from rtp_live_streaming.common.payload_types import Codec
from rtp_live_streaming.common.rtp_packet import RTPPacket
from rtp_live_streaming.sender.rtp_sender import RTPSender, RTPSenderError


@pytest.fixture
def udp_socket() -> Mock:
    sock = Mock()
    sock.sendto.side_effect = lambda data, address: len(data)
    return sock


@pytest.fixture
def sender(udp_socket: Mock) -> Generator[RTPSender, None, None]:
    instance = RTPSender(
        "127.0.0.1",
        5004,
        Codec.OPUS,
        ssrc=0x12345678,
        initial_sequence_number=100,
        sock=udp_socket,
    )
    yield instance
    instance.close()


def test_initial_state(sender: RTPSender) -> None:
    assert sender.destination == ("127.0.0.1", 5004)
    assert sender.codec is Codec.OPUS
    assert sender.payload_type == 111
    assert sender.ssrc == 0x12345678
    assert sender.next_sequence_number == 100
    assert sender.closed is False


def test_send_payload_serializes_and_sends_rtp_packet(
    sender: RTPSender, udp_socket: Mock
) -> None:
    packet = sender.send_payload(b"encoded-audio", 48_000, marker=True)

    assert packet == RTPPacket.from_bytes(udp_socket.sendto.call_args.args[0])
    assert packet.payload == b"encoded-audio"
    assert packet.payload_type == 111
    assert packet.sequence_number == 100
    assert packet.timestamp == 48_000
    assert packet.ssrc == 0x12345678
    assert packet.marker is True
    assert udp_socket.sendto.call_args.args[1] == ("127.0.0.1", 5004)
    assert sender.next_sequence_number == 101


@pytest.mark.parametrize(
    ("initial", "expected_next"),
    [(0, 1), (65534, 65535), (65535, 0)],
)
def test_sequence_number_increments_and_wraps(
    udp_socket: Mock, initial: int, expected_next: int
) -> None:
    sender = RTPSender(
        "127.0.0.1",
        5004,
        Codec.OPUS,
        initial_sequence_number=initial,
        sock=udp_socket,
    )
    try:
        packet = sender.send_payload(b"x", 0)
        assert packet.sequence_number == initial
        assert sender.next_sequence_number == expected_next
    finally:
        sender.close()


def test_codec_switch_updates_payload_type_and_preserves_session(
    sender: RTPSender,
) -> None:
    original_ssrc = sender.ssrc
    original_sequence = sender.next_sequence_number

    sender.set_codec("pcmu")
    packet = sender.send_payload(b"audio", 8_000)

    assert sender.codec is Codec.PCMU
    assert sender.payload_type == 0
    assert packet.payload_type == 0
    assert sender.ssrc == original_ssrc
    assert packet.sequence_number == original_sequence


def test_codec_switch_accepts_explicit_payload_type(
    sender: RTPSender,
) -> None:
    sender.set_codec(Codec.VP8, payload_type=98)
    packet = sender.send_payload(b"frame", 90_000)

    assert sender.codec is Codec.VP8
    assert packet.payload_type == 98


@pytest.mark.parametrize(
    ("payload", "timestamp", "marker", "exception"),
    [
        ("not-bytes", 0, False, TypeError),
        (b"x", -1, False, ValueError),
        (b"x", 2**32, False, ValueError),
        (b"x", 0, 1, TypeError),
        (b"x", True, False, TypeError),
    ],
)
def test_send_payload_rejects_invalid_arguments(
    sender: RTPSender,
    payload: object,
    timestamp: object,
    marker: object,
    exception: type[Exception],
) -> None:
    with pytest.raises(exception):
        sender.send_payload(payload, timestamp, marker=marker)  # type: ignore[arg-type]


def test_oversized_datagram_does_not_consume_sequence_number(
    udp_socket: Mock,
) -> None:
    sender = RTPSender(
        "127.0.0.1",
        5004,
        Codec.OPUS,
        initial_sequence_number=9,
        max_datagram_size=13,
        sock=udp_socket,
    )
    try:
        with pytest.raises(RTPSenderError, match="Packetize the media payload"):
            sender.send_payload(b"too-large", 0)
        assert sender.next_sequence_number == 9
        udp_socket.sendto.assert_not_called()
    finally:
        sender.close()


def test_socket_error_is_wrapped_and_sequence_is_preserved(
    sender: RTPSender, udp_socket: Mock
) -> None:
    udp_socket.sendto.side_effect = OSError("network down")

    with pytest.raises(RTPSenderError, match="UDP send failed"):
        sender.send_payload(b"x", 0)

    assert sender.next_sequence_number == 100


def test_short_udp_send_is_reported(sender: RTPSender, udp_socket: Mock) -> None:
    udp_socket.sendto.side_effect = None
    udp_socket.sendto.return_value = 1

    with pytest.raises(RTPSenderError, match="sent 1 of"):
        sender.send_payload(b"x", 0)

    assert sender.next_sequence_number == 100


def test_send_packets_uses_one_timestamp_and_increments_sequence(
    sender: RTPSender,
) -> None:
    packets = sender.send_packets(
        [(b"fragment-1", False), (b"fragment-2", True)],
        timestamp=90_000,
    )

    assert [packet.sequence_number for packet in packets] == [100, 101]
    assert [packet.timestamp for packet in packets] == [90_000, 90_000]
    assert [packet.marker for packet in packets] == [False, True]
    assert sender.next_sequence_number == 102


def test_invalid_constructor_values(udp_socket: Mock) -> None:
    with pytest.raises(ValueError):
        RTPSender("", 5004, Codec.OPUS, sock=udp_socket)
    with pytest.raises(ValueError):
        RTPSender("127.0.0.1", 0, Codec.OPUS, sock=udp_socket)
    with pytest.raises(TypeError):
        RTPSender("127.0.0.1", True, Codec.OPUS, sock=udp_socket)
    with pytest.raises(ValueError):
        RTPSender("127.0.0.1", 5004, Codec.OPUS, ssrc=2**32, sock=udp_socket)
    with pytest.raises(ValueError):
        RTPSender(
            "127.0.0.1",
            5004,
            Codec.OPUS,
            initial_sequence_number=2**16,
            sock=udp_socket,
        )
    with pytest.raises(ValueError):
        RTPSender(
            "127.0.0.1",
            5004,
            Codec.OPUS,
            max_datagram_size=12,
            sock=udp_socket,
        )


def test_injected_socket_is_not_closed(sender: RTPSender, udp_socket: Mock) -> None:
    sender.close()
    sender.close()
    udp_socket.close.assert_not_called()
    assert sender.closed


def test_closed_sender_rejects_send_and_codec_change(sender: RTPSender) -> None:
    sender.close()

    with pytest.raises(RTPSenderError, match="closed RTP sender"):
        sender.send_payload(b"x", 0)
    with pytest.raises(RTPSenderError, match="closed RTP sender"):
        sender.set_codec(Codec.PCMU)


def test_context_manager_closes_sender(udp_socket: Mock) -> None:
    with RTPSender("127.0.0.1", 5004, Codec.OPUS, sock=udp_socket) as sender:
        assert sender.closed is False

    assert sender.closed is True
