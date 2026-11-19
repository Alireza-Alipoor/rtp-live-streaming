"""Decode Opus and PCMU audio packets received over RTP.

The depacketizers in :mod:`receiver.depacketization` return one complete
codec packet per RTP packet. This module feeds those bytes to FFmpeg through
PyAV and returns decoded ``av.AudioFrame`` objects. It deliberately does not
perform RTP reordering, jitter buffering, or playback; those responsibilities
belong to the receiver and player layers.

Opus uses a 48 kHz RTP clock and PCMU uses an 8 kHz RTP clock. The optional
``timestamp`` argument is an RTP timestamp in the corresponding clock.
PyAV is imported lazily so importing this module does not require PyAV.
"""

from __future__ import annotations

from fractions import Fraction
from typing import Any

from rtp_live_streaming.common.payload_types import Codec

OPUS_CLOCK_RATE = 48_000
PCMU_CLOCK_RATE = 8_000


class AudioDecoderError(RuntimeError):
    """Raised when an audio decoder cannot be created or used."""


class AudioDecoder:
    """Decode complete Opus or G.711 mu-law (PCMU) packets with PyAV.

    Args:
        codec: ``Codec.OPUS``, ``Codec.PCMU``, or the corresponding string.
        options: Optional FFmpeg decoder options.

    ``decode_packet`` returns zero or more PyAV ``AudioFrame`` objects. A
    decoder may buffer output, so an empty tuple is a valid result. Call
    ``flush`` at end-of-stream. Use ``reconfigure`` when negotiated RTP
    payload type changes to a different audio codec.
    """

    _DECODERS: dict[Codec, str] = {
        Codec.OPUS: "opus",
        Codec.PCMU: "pcm_mulaw",
    }
    _CLOCK_RATES: dict[Codec, int] = {
        Codec.OPUS: OPUS_CLOCK_RATE,
        Codec.PCMU: PCMU_CLOCK_RATE,
    }

    def __init__(
        self,
        codec: Codec | str = Codec.OPUS,
        *,
        options: dict[str, str] | None = None,
    ) -> None:
        self._options = self._validate_options(options)
        self._av = self._import_av()
        self._closed = False
        self._flushed = False
        self._set_codec(codec)
        self._context = self._create_context()

    @staticmethod
    def _import_av() -> Any:
        try:
            import av
        except ImportError as exc:
            raise AudioDecoderError(
                "PyAV is required for audio decoding. Install it with `uv add av`."
            ) from exc
        return av

    @staticmethod
    def _normalize_codec(codec: Codec | str) -> Codec:
        try:
            normalized = codec if isinstance(codec, Codec) else Codec(codec.lower())
        except (ValueError, AttributeError):
            raise ValueError(f"Unsupported audio codec: {codec!r}") from None
        if normalized not in (Codec.OPUS, Codec.PCMU):
            raise ValueError(f"{normalized.value!r} is not an audio codec")
        return normalized

    @staticmethod
    def _validate_options(options: dict[str, str] | None) -> dict[str, str]:
        if options is None:
            return {}
        if not isinstance(options, dict):
            raise TypeError("options must be a dictionary or None")
        if any(
            not isinstance(k, str) or not isinstance(v, str) for k, v in options.items()
        ):
            raise TypeError("decoder option keys and values must be strings")
        return dict(options)

    def _set_codec(self, codec: Codec | str) -> None:
        self._codec = self._normalize_codec(codec)

    def _create_context(self) -> Any:
        try:
            context = self._av.CodecContext.create(self._DECODERS[self._codec], "r")
            if self._options:
                context.options = dict(self._options)
            context.open()
        except Exception as exc:
            raise AudioDecoderError(
                f"Could not initialize {self._codec.value} decoder: {exc}"
            ) from exc
        return context

    @property
    def codec(self) -> Codec:
        """Currently selected audio codec."""
        return self._codec

    @property
    def sample_rate(self) -> int:
        """RTP clock rate for the selected codec."""
        return self._CLOCK_RATES[self._codec]

    @property
    def is_closed(self) -> bool:
        return self._closed

    @property
    def is_flushed(self) -> bool:
        return self._flushed

    def _validate_timestamp(self, timestamp: int | None) -> int | None:
        if timestamp is None:
            return None
        if isinstance(timestamp, bool) or not isinstance(timestamp, int):
            raise TypeError("timestamp must be an integer or None")
        if not 0 <= timestamp <= 0xFFFFFFFF:
            raise ValueError("timestamp must be an unsigned 32-bit integer")
        return timestamp

    def decode_packet(
        self,
        packet_data: bytes | bytearray | memoryview,
        timestamp: int | None = None,
    ) -> tuple[Any, ...]:
        """Decode one complete encoded audio packet.

        ``packet_data`` is the codec packet returned by the matching RTP
        depacketizer, not an RTP header or UDP datagram.
        """
        if self._closed:
            raise AudioDecoderError("decoder is closed")
        if self._flushed:
            raise AudioDecoderError(
                "decoder has been flushed; call reset() before decoding"
            )
        if not isinstance(packet_data, (bytes, bytearray, memoryview)):
            raise TypeError("packet_data must be bytes-like")
        encoded = bytes(packet_data)
        if not encoded:
            raise ValueError("encoded audio packet cannot be empty")
        timestamp = self._validate_timestamp(timestamp)

        try:
            packet = self._av.Packet(encoded)
            if timestamp is not None:
                packet.pts = timestamp
                packet.dts = timestamp
                packet.time_base = Fraction(1, self.sample_rate)
            return tuple(self._context.decode(packet))
        except Exception as exc:
            raise AudioDecoderError(
                f"Failed to decode {self._codec.value} packet: {exc}"
            ) from exc

    def decode(
        self,
        packet_data: bytes | bytearray | memoryview,
        timestamp: int | None = None,
    ) -> tuple[Any, ...]:
        """Alias for :meth:`decode_packet`."""
        return self.decode_packet(packet_data, timestamp)

    def flush(self) -> tuple[Any, ...]:
        """Drain delayed decoded frames; safe to call repeatedly."""
        if self._closed or self._flushed:
            return ()
        try:
            frames = self._context.decode(None)
        except Exception as exc:
            raise AudioDecoderError(
                f"Failed to flush {self._codec.value} decoder: {exc}"
            ) from exc
        finally:
            self._flushed = True
        return tuple(frames)

    def reset(self) -> None:
        """Discard codec state and create a fresh decoder of the same codec."""
        if self._closed:
            raise AudioDecoderError("cannot reset a closed decoder")
        self._context = self._create_context()
        self._flushed = False

    def reconfigure(self, codec: Codec | str) -> tuple[Any, ...]:
        """Flush the current codec and switch to a new audio decoder.

        The caller must coordinate the associated RTP payload-type change
        with the sender. Frames delayed by the old decoder are returned so
        the caller can play or discard them before accepting the new stream.
        """
        if self._closed:
            raise AudioDecoderError("cannot reconfigure a closed decoder")
        new_codec = self._normalize_codec(codec)
        delayed = self.flush()
        if new_codec == self._codec:
            self.reset()
            return delayed
        old_codec = self._codec
        self._codec = new_codec
        try:
            self._context = self._create_context()
        except AudioDecoderError:
            self._codec = old_codec
            self._flushed = True
            raise
        self._flushed = False
        return delayed

    def close(self) -> tuple[Any, ...]:
        """Flush delayed frames and close the decoder; safe to call repeatedly."""
        if self._closed:
            return ()
        frames = self.flush()
        self._closed = True
        return frames

    def __enter__(self) -> AudioDecoder:
        if self._closed:
            raise AudioDecoderError("decoder is closed")
        return self

    def __exit__(self, exc_type: Any, exc: Any, traceback: Any) -> None:
        self.close()


__all__ = [
    "AudioDecoder",
    "AudioDecoderError",
    "OPUS_CLOCK_RATE",
    "PCMU_CLOCK_RATE",
]
