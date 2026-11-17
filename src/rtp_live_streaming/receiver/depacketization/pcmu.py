"""PCMU (G.711 μ-law) RTP depacketization according to RFC 3551.

The PCMU RTP payload contains a sequence of μ-law encoded audio samples.
There is no codec-specific payload header: each octet is one sample, so
receiving a packet requires no parsing, concatenation, or fragmentation
reassembly. This module validates and returns the RTP payload unchanged.

PCMU uses an 8,000 Hz RTP clock and a static RTP payload type of 0. The RTP
marker bit indicates the beginning of a talkspurt and is exposed separately
from the audio bytes.

RTP sequence-number reordering and packet-loss handling belong in the jitter
buffer, which should deliver packets in order before calling this module.
"""

from __future__ import annotations

PCMU_CLOCK_RATE = 8_000
PCMU_PAYLOAD_TYPE = 0

BytesLike = bytes | bytearray | memoryview


class PCMUDepacketizationError(ValueError):
    """Raised when an RTP payload cannot be accepted as PCMU audio."""


def _validate_payload(payload: BytesLike) -> bytes:
    """Validate and normalize one RTP PCMU payload."""
    if not isinstance(payload, (bytes, bytearray, memoryview)):
        raise PCMUDepacketizationError("PCMU RTP payload must be bytes-like")

    audio = bytes(payload)
    if not audio:
        raise PCMUDepacketizationError("PCMU RTP payload cannot be empty")

    # PCMU is octet-oriented: every byte is one complete μ-law sample.
    # Do not decode or otherwise transform samples at the RTP layer.
    return audio


def depacketize_packet(payload: BytesLike) -> bytes:
    """Return the PCMU samples carried by one RTP payload unchanged.

    Args:
        payload: RTP payload bytes, excluding the RTP header.

    Returns:
        Immutable bytes containing one PCMU sample per octet.

    Raises:
        PCMUDepacketizationError: If the payload is not bytes-like or empty.
    """
    return _validate_payload(payload)


class PCMUDepacketizer:
    """Depacketize a single PCMU RTP stream.

    Call :meth:`push` once for each RTP packet released by the jitter buffer.
    Each RTP payload is already a complete block of PCMU samples and is
    returned immediately; payloads from separate RTP packets are not merged.

    ``last_marker`` records the RTP marker bit for the most recently accepted
    packet. ``last_payload_samples`` records the number of samples in that
    packet. Since PCMU has one sample per octet, this is simply the payload
    length and can be used to advance an RTP timestamp at 8 kHz.
    """

    __slots__ = ("_last_marker", "_last_payload_samples")

    def __init__(self) -> None:
        self._last_marker = False
        self._last_payload_samples = 0

    @property
    def last_marker(self) -> bool:
        """Marker bit of the most recently accepted RTP packet."""
        return self._last_marker

    @property
    def last_payload_samples(self) -> int:
        """Number of PCMU samples in the most recently accepted packet."""
        return self._last_payload_samples

    def push(self, payload: BytesLike, marker: bool = False) -> bytes:
        """Accept one RTP payload and return its PCMU sample bytes.

        Args:
            payload: RTP payload containing PCMU samples (not the RTP header).
            marker: RTP M bit; true indicates the start of a talkspurt.

        Returns:
            The complete PCMU payload as immutable bytes.

        Raises:
            PCMUDepacketizationError: If the payload or marker is invalid.
        """
        if not isinstance(marker, bool):
            self.reset()
            raise PCMUDepacketizationError("marker must be a boolean")

        try:
            audio = _validate_payload(payload)
        except PCMUDepacketizationError:
            self.reset()
            raise

        self._last_marker = marker
        self._last_payload_samples = len(audio)
        return audio

    def reset(self) -> None:
        """Clear packet metadata after a stream reset or codec change."""
        self._last_marker = False
        self._last_payload_samples = 0


# Explicit RTP-named alias for callers using codec-specific class names.
PCMU_RTPDepacketizer = PCMUDepacketizer


__all__ = [
    "PCMU_CLOCK_RATE",
    "PCMU_PAYLOAD_TYPE",
    "PCMUDepacketizationError",
    "PCMUDepacketizer",
    "PCMU_RTPDepacketizer",
    "depacketize_packet",
]
