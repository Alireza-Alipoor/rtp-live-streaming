"""Decode H.264 and VP8 video frames received over RTP.

The matching depacketizer must run before this decoder:

* ``H264Depacketizer.push()`` returns a tuple of complete NAL units (without
  Annex-B start codes). Pass it to :meth:`decode_access_unit`.
* ``VP8Depacketizer.push()`` returns one complete raw VP8 frame. Pass it to
  :meth:`decode_frame`.

This class handles codec decoding only. RTP reordering, loss handling,
depacketization, jitter buffering, and playback belong to other receiver
components.

PyAV is imported lazily so importing this module does not require PyAV.
"""

from __future__ import annotations

from collections.abc import Iterable
from fractions import Fraction
from typing import Any

from rtp_live_streaming.common.payload_types import Codec

VIDEO_CLOCK_RATE = 90_000
ANNEX_B_START_CODE = b"\\x00\\x00\\x00\\x01"


class VideoDecoderError(RuntimeError):
    """Raised when a video decoder cannot be created or used."""


class VideoDecoder:
    """Decode complete H.264 access units or VP8 frames using PyAV.

    Args:
        codec: ``Codec.H264``, ``Codec.VP8``, or the corresponding string.
        options: Optional FFmpeg decoder options.

    ``timestamp`` values are RTP timestamps in the 90 kHz video clock.
    Decoded frames are returned as a tuple of PyAV ``VideoFrame`` objects.
    Use :meth:`reconfigure` after the negotiated RTP payload type changes.
    """

    _DECODERS: dict[Codec, str] = {
        Codec.H264: "h264",
        Codec.VP8: "vp8",
    }

    def __init__(
        self,
        codec: Codec | str = Codec.H264,
        *,
        options: dict[str, str] | None = None,
    ) -> None:
        self._options = self._validate_options(options)
        self._av = self._import_av()
        self._closed = False
        self._flushed = False
        self._codec = self._normalize_codec(codec)
        self._context = self._create_context()

    @staticmethod
    def _import_av() -> Any:
        try:
            import av
        except ImportError as exc:
            raise VideoDecoderError(
                "PyAV is required for video decoding. Install it with `uv add av`."
            ) from exc
        return av

    @staticmethod
    def _normalize_codec(codec: Codec | str) -> Codec:
        try:
            normalized = codec if isinstance(codec, Codec) else Codec(codec.lower())
        except (ValueError, AttributeError):
            raise ValueError(f"Unsupported video codec: {codec!r}") from None
        if normalized not in (Codec.H264, Codec.VP8):
            raise ValueError(f"{normalized.value!r} is not a video codec")
        return normalized

    @staticmethod
    def _validate_options(options: dict[str, str] | None) -> dict[str, str]:
        if options is None:
            return {}
        if not isinstance(options, dict):
            raise TypeError("options must be a dictionary or None")
        if any(
            not isinstance(key, str) or not isinstance(value, str)
            for key, value in options.items()
        ):
            raise TypeError("decoder option keys and values must be strings")
        return dict(options)

    @property
    def codec(self) -> Codec:
        """Currently selected video codec."""
        return self._codec

    @property
    def clock_rate(self) -> int:
        """RTP clock rate used by both supported video codecs."""
        return VIDEO_CLOCK_RATE

    @property
    def is_closed(self) -> bool:
        return self._closed

    @property
    def is_flushed(self) -> bool:
        return self._flushed

    def _create_context(self) -> Any:
        try:
            context = self._av.CodecContext.create(self._DECODERS[self._codec], "r")
            if self._options:
                context.options = dict(self._options)
            context.open()
        except Exception as exc:
            raise VideoDecoderError(
                f"Could not initialize {self._codec.value} decoder: {exc}"
            ) from exc
        return context

    @staticmethod
    def _validate_timestamp(timestamp: int | None) -> int | None:
        if timestamp is None:
            return None
        if isinstance(timestamp, bool) or not isinstance(timestamp, int):
            raise TypeError("timestamp must be an integer or None")
        if not 0 <= timestamp <= 0xFFFFFFFF:
            raise ValueError("timestamp must be an unsigned 32-bit integer")
        return timestamp

    @staticmethod
    def _annexb_access_unit(nal_units: Iterable[bytes]) -> bytes:
        """Join H.264 NAL units into an Annex-B access unit."""
        if isinstance(nal_units, (bytes, bytearray, memoryview)):
            raise TypeError(
                "H.264 access unit must be an iterable of NAL-unit bytes, not bytes"
            )
        try:
            units = tuple(nal_units)
        except TypeError as exc:
            raise TypeError("nal_units must be an iterable of bytes") from exc
        if not units:
            raise ValueError("H.264 access unit must contain at least one NAL unit")

        output: list[bytes] = []
        for index, nal in enumerate(units):
            if not isinstance(nal, bytes):
                raise TypeError(f"NAL unit at index {index} must be bytes")
            if not nal:
                raise ValueError(f"NAL unit at index {index} cannot be empty")
            if nal.startswith((b"\\x00\\x00\\x01", ANNEX_B_START_CODE)):
                raise ValueError(
                    f"NAL unit at index {index} already contains an Annex-B start code"
                )
            if nal[0] & 0x80:
                raise ValueError(
                    f"NAL unit at index {index} has forbidden_zero_bit set"
                )
            output.append(ANNEX_B_START_CODE + nal)
        return b"".join(output)

    def _decode_bytes(
        self,
        encoded: bytes,
        timestamp: int | None,
    ) -> tuple[Any, ...]:
        if self._closed:
            raise VideoDecoderError("decoder is closed")
        if self._flushed:
            raise VideoDecoderError(
                "decoder has been flushed; call reset() before decoding"
            )
        timestamp = self._validate_timestamp(timestamp)
        if not encoded:
            raise ValueError("encoded video data cannot be empty")

        try:
            packet = self._av.Packet(encoded)
            if timestamp is not None:
                packet.pts = timestamp
                packet.dts = timestamp
                packet.time_base = Fraction(1, VIDEO_CLOCK_RATE)
            return tuple(self._context.decode(packet))
        except Exception as exc:
            raise VideoDecoderError(
                f"Failed to decode {self._codec.value} video data: {exc}"
            ) from exc

    def decode_access_unit(
        self,
        nal_units: Iterable[bytes],
        timestamp: int | None = None,
    ) -> tuple[Any, ...]:
        """Decode one complete H.264 access unit from ``H264Depacketizer``."""
        if self._codec != Codec.H264:
            raise VideoDecoderError(
                "decode_access_unit() requires the H.264 decoder; "
                f"current codec is {self._codec.value}"
            )
        encoded = self._annexb_access_unit(nal_units)
        return self._decode_bytes(encoded, timestamp)

    def decode_frame(
        self,
        frame_data: bytes | bytearray | memoryview,
        timestamp: int | None = None,
    ) -> tuple[Any, ...]:
        """Decode one complete raw VP8 frame from ``VP8Depacketizer``."""
        if self._codec != Codec.VP8:
            raise VideoDecoderError(
                "decode_frame() requires the VP8 decoder; "
                f"current codec is {self._codec.value}"
            )
        if not isinstance(frame_data, (bytes, bytearray, memoryview)):
            raise TypeError("VP8 frame_data must be bytes-like")
        return self._decode_bytes(bytes(frame_data), timestamp)

    def decode(
        self,
        encoded_data: Iterable[bytes] | bytes | bytearray | memoryview,
        timestamp: int | None = None,
    ) -> tuple[Any, ...]:
        """Decode one depacketized access unit/frame for the active codec.

        For H.264, ``encoded_data`` is an iterable of NAL units. For VP8, it
        is the raw encoded frame bytes returned by ``VP8Depacketizer``.
        """
        if self._codec == Codec.H264:
            return self.decode_access_unit(encoded_data, timestamp)  # type: ignore[arg-type]
        return self.decode_frame(encoded_data, timestamp)  # type: ignore[arg-type]

    def flush(self) -> tuple[Any, ...]:
        """Drain delayed decoded frames; safe to call repeatedly."""
        if self._closed or self._flushed:
            return ()
        try:
            frames = self._context.decode(None)
        except Exception as exc:
            raise VideoDecoderError(
                f"Failed to flush {self._codec.value} decoder: {exc}"
            ) from exc
        finally:
            self._flushed = True
        return tuple(frames)

    def reset(self) -> None:
        """Discard decoder state and create a fresh context for the same codec."""
        if self._closed:
            raise VideoDecoderError("cannot reset a closed decoder")
        self._context = self._create_context()
        self._flushed = False

    def reconfigure(self, codec: Codec | str) -> tuple[Any, ...]:
        """Flush the old decoder and switch to another video codec.

        Returns delayed frames from the previous decoder. The caller must
        coordinate the associated RTP payload-type change and switch to the
        matching depacketizer. This does not change RTP sequence numbers,
        SSRC, or jitter-buffer state.
        """
        if self._closed:
            raise VideoDecoderError("cannot reconfigure a closed decoder")
        new_codec = self._normalize_codec(codec)
        delayed = self.flush()
        if new_codec == self._codec:
            self.reset()
            return delayed

        old_codec = self._codec
        self._codec = new_codec
        try:
            self._context = self._create_context()
        except VideoDecoderError:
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

    def __enter__(self) -> VideoDecoder:
        if self._closed:
            raise VideoDecoderError("decoder is closed")
        return self

    def __exit__(self, exc_type: Any, exc: Any, traceback: Any) -> None:
        self.close()


__all__ = [
    "VIDEO_CLOCK_RATE",
    "VideoDecoder",
    "VideoDecoderError",
]
