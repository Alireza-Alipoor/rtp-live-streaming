"""PCMU (G.711 μ-law) RTP packetization according to RFC 3551.

PCMU uses one octet per audio sample and has a static RTP payload type of 0
with an 8 kHz RTP clock. The encoded sample stream has no codec-specific RTP
payload header, so packetization consists of splitting the byte stream into
payload-sized chunks without changing the sample bytes.

The RTP marker bit is set on the first packet of a talkspurt when requested by
the caller. RTP timestamps and sequence numbers are assigned by the RTP sender.
"""

from __future__ import annotations

from dataclasses import dataclass

PCMU_CLOCK_RATE = 8_000
PCMU_PAYLOAD_TYPE = 0


class PCMUPacketizationError(ValueError):
    """Raised when PCMU audio cannot be packetized."""


@dataclass(frozen=True, slots=True)
class PCMURTPPayload:
    """One PCMU RTP payload and its associated RTP marker bit."""

    payload: bytes
    marker: bool = False


def _validate_audio_data(
    audio_data: bytes | bytearray | memoryview,
) -> bytes:
    """Validate and normalize a sequence of encoded μ-law samples."""
    if not isinstance(audio_data, (bytes, bytearray, memoryview)):
        raise PCMUPacketizationError("audio_data must be bytes-like")

    data = bytes(audio_data)
    if not data:
        raise PCMUPacketizationError("PCMU audio data cannot be empty")

    return data


def _validate_max_payload_size(max_payload_size: int) -> None:
    if (
        not isinstance(max_payload_size, int)
        or isinstance(max_payload_size, bool)
        or max_payload_size <= 0
    ):
        raise PCMUPacketizationError("max_payload_size must be a positive integer")


def packetize_audio(
    audio_data: bytes | bytearray | memoryview,
    max_payload_size: int,
    *,
    marker: bool = False,
) -> tuple[PCMURTPPayload, ...]:
    """Split encoded PCMU samples into RTP payloads.

    Args:
        audio_data: A contiguous sequence of G.711 μ-law encoded samples.
            Each byte represents exactly one 8 kHz audio sample. The input
            must already be μ-law encoded; linear PCM must be encoded first.
        max_payload_size: Maximum RTP payload size in bytes, excluding the
            RTP header and any RTP header extensions.
        marker: Set the RTP marker bit on the first output packet. Use this
            when this audio data begins a new talkspurt. It is not a frame-end
            marker and should not be set on every packet.

    Returns:
        A tuple of :class:`PCMURTPPayload` objects. Every payload contains
        between 1 and ``max_payload_size`` sample bytes. Concatenating the
        payloads reconstructs ``audio_data`` exactly.

    Notes:
        PCMU's RTP clock rate is always 8,000 Hz. For example, a 20 ms audio
        packet contains 160 sample bytes. The sender should advance the RTP
        timestamp by the number of samples represented in each packet.
    """
    data = _validate_audio_data(audio_data)
    _validate_max_payload_size(max_payload_size)

    if not isinstance(marker, bool):
        raise PCMUPacketizationError("marker must be a boolean")

    packets = tuple(
        PCMURTPPayload(
            payload=data[offset : offset + max_payload_size],
            marker=marker and offset == 0,
        )
        for offset in range(0, len(data), max_payload_size)
    )
    return packets


def packetize(
    audio_data: bytes | bytearray | memoryview,
    max_payload_size: int,
    *,
    marker: bool = False,
) -> tuple[PCMURTPPayload, ...]:
    """Codec-neutral alias for :func:`packetize_audio`."""
    return packetize_audio(audio_data, max_payload_size, marker=marker)


__all__ = [
    "PCMU_CLOCK_RATE",
    "PCMU_PAYLOAD_TYPE",
    "PCMUPacketizationError",
    "PCMURTPPayload",
    "packetize_audio",
    "packetize",
]
