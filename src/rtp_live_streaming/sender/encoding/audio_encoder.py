"""Low-latency Opus and PCMU audio encoding with PyAV/FFmpeg.

This module only converts raw :class:`av.AudioFrame` objects into encoded
codec packets. RTP packetization, timestamps in RTP headers, and UDP transport
are handled by the sender's packetization and transport layers.

Opus uses a 48 kHz RTP clock. PCMU uses an 8 kHz RTP clock and is encoded as
mono G.711 mu-law. Input frames may use a different sample rate, sample format,
or channel layout; PyAV's audio resampler converts them to the selected
codec's required input format.
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from typing import Any

from rtp_live_streaming.common.config import AudioConfig
from rtp_live_streaming.common.payload_types import Codec

OPUS_CLOCK_RATE = 48_000
PCMU_CLOCK_RATE = 8_000


class AudioEncoderError(RuntimeError):
    """Raised when the audio encoder cannot be created or used."""


@dataclass(frozen=True, slots=True)
class EncodedAudioPacket:
    """One encoded audio packet ready for codec-specific RTP packetization.

    ``timestamp`` is expressed in the codec's RTP clock (48 kHz for Opus,
    8 kHz for PCMU). ``samples`` is the number of decoded audio samples
    represented by this packet, per channel.
    """

    data: bytes
    timestamp: int
    samples: int
    pts: int | None = None
    dts: int | None = None
    duration: int | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.data, bytes):
            raise TypeError("data must be bytes")
        if not self.data:
            raise ValueError("encoded packet data cannot be empty")
        if isinstance(self.timestamp, bool) or not isinstance(self.timestamp, int):
            raise ValueError("timestamp must be an unsigned 32-bit integer")
        if not 0 <= self.timestamp <= 0xFFFFFFFF:
            raise ValueError("timestamp must be an unsigned 32-bit integer")
        if isinstance(self.samples, bool) or not isinstance(self.samples, int):
            raise ValueError("samples must be a positive integer")
        if self.samples <= 0:
            raise ValueError("samples must be a positive integer")


class AudioEncoder:
    """Encode raw PyAV audio frames as Opus or PCMU.

    Args:
        config: Validated audio settings. Defaults to ``AudioConfig()``.
        options: Optional FFmpeg codec options. These override low-latency
            defaults for the selected codec.

    Call :meth:`encode` for each captured audio frame. Encoders can buffer
    input, so an empty tuple is a valid return value. Call :meth:`flush` at
    end-of-stream to retrieve delayed packets. :meth:`reconfigure` flushes
    the old codec before creating a new encoder; the caller must coordinate
    the corresponding RTP payload-type change with the receiver.
    """

    _ENCODERS: dict[Codec, str] = {
        Codec.OPUS: "libopus",
        Codec.PCMU: "pcm_mulaw",
    }

    def __init__(
        self,
        config: AudioConfig | None = None,
        *,
        options: dict[str, str] | None = None,
    ) -> None:
        self.config = config or AudioConfig()
        if not isinstance(self.config, AudioConfig):
            raise TypeError("config must be an AudioConfig instance")

        self._av = self._import_av()
        self._options = dict(options or {})
        self._closed = False
        self._flushed = False
        self._next_timestamp = 0
        self._input_samples = 0
        self._context: Any = None
        self._resampler: Any = None
        self._create_pipeline()

    @staticmethod
    def _import_av() -> Any:
        try:
            import av
        except ImportError as exc:
            raise AudioEncoderError(
                "PyAV is required for audio encoding. Install it with `uv add av`."
            ) from exc
        return av

    @property
    def codec(self) -> Codec:
        """Currently configured audio codec."""
        return self.config.codec

    @property
    def sample_rate(self) -> int:
        """Codec input sample rate and RTP clock rate."""
        return self.config.sample_rate_hz

    @property
    def channels(self) -> int:
        return self.config.channels

    @property
    def is_closed(self) -> bool:
        return self._closed

    def _codec_options(self) -> dict[str, str]:
        defaults: dict[str, str] = {}
        if self.config.codec == Codec.OPUS:
            defaults = {
                "application": "audio",
                "frame_duration": "20",
                "packet_loss": "0",
                "vbr": "on",
            }
        defaults.update(self._options)
        return defaults

    def _create_pipeline(self) -> None:
        rate = self.config.sample_rate_hz
        layout = "mono" if self.config.channels == 1 else "stereo"
        sample_format = "flt" if self.config.codec == Codec.OPUS else "s16"

        try:
            context = self._av.CodecContext.create(
                self._ENCODERS[self.config.codec], "w"
            )
            context.sample_rate = rate
            context.layout = layout
            context.format = sample_format
            context.bit_rate = self.config.bitrate_kbps * 1000
            context.time_base = Fraction(1, rate)
            context.options = self._codec_options()
            context.open()

            resampler = self._av.AudioResampler(
                format=sample_format,
                layout=layout,
                rate=rate,
            )
        except Exception as exc:
            raise AudioEncoderError(
                f"Could not initialize {self.config.codec.value} encoder: {exc}"
            ) from exc

        self._context = context
        self._resampler = resampler

    def _prepare_input(self, frame: Any) -> Any:
        if self._closed or self._flushed:
            raise AudioEncoderError("encoder is already flushed or closed")
        if not isinstance(frame, self._av.AudioFrame):
            raise TypeError("frame must be an av.AudioFrame")
        if frame.sample_rate <= 0:
            raise AudioEncoderError("input audio frame has an invalid sample rate")

        # PyAV's resampler uses frame PTS/time_base to preserve sample timing.
        if frame.pts is None:
            frame.pts = self._input_samples
            frame.time_base = Fraction(1, frame.sample_rate)
        self._input_samples += frame.samples
        return frame

    def _packet_sample_count(self, packet: Any, data: bytes) -> int:
        duration = getattr(packet, "duration", None)
        packet_time_base = getattr(packet, "time_base", None) or self._context.time_base
        if duration not in (None, 0) and packet_time_base is not None:
            count = int(
                Fraction(duration) * Fraction(packet_time_base) * self.sample_rate
            )
            if count > 0:
                return count

        # PCMU is one encoded octet per sample. Opus's normal packet duration
        # is 20 ms (960 samples); duration metadata is preferred when present.
        if self.codec == Codec.PCMU:
            return len(data)
        frame_size = getattr(self._context, "frame_size", 0) or 960
        return int(frame_size)

    def _convert_packets(self, packets: Any) -> tuple[EncodedAudioPacket, ...]:
        converted: list[EncodedAudioPacket] = []
        for packet in packets:
            data = bytes(packet)
            if not data:
                continue

            pts = getattr(packet, "pts", None)
            dts = getattr(packet, "dts", None)
            packet_time_base = (
                getattr(packet, "time_base", None) or self._context.time_base
            )
            if pts is None:
                timestamp = self._next_timestamp
            else:
                timestamp = (
                    int(Fraction(pts) * Fraction(packet_time_base) * self.sample_rate)
                    & 0xFFFFFFFF
                )

            samples = self._packet_sample_count(packet, data)
            converted.append(
                EncodedAudioPacket(
                    data=data,
                    timestamp=timestamp,
                    samples=samples,
                    pts=pts,
                    dts=dts,
                    duration=getattr(packet, "duration", None),
                )
            )
            self._next_timestamp = (timestamp + samples) & 0xFFFFFFFF

        return tuple(converted)

    def _encode_frames(self, frames: Any) -> tuple[EncodedAudioPacket, ...]:
        output: list[EncodedAudioPacket] = []
        for frame in frames:
            try:
                output.extend(self._convert_packets(self._context.encode(frame)))
            except Exception as exc:
                raise AudioEncoderError(f"Failed to encode audio frame: {exc}") from exc
        return tuple(output)

    def encode(self, frame: Any) -> tuple[EncodedAudioPacket, ...]:
        """Resample and encode one captured audio frame."""
        prepared = self._prepare_input(frame)
        try:
            converted_frames = self._resampler.resample(prepared)
        except Exception as exc:
            raise AudioEncoderError(f"Failed to resample input audio: {exc}") from exc
        return self._encode_frames(converted_frames)

    def flush(self) -> tuple[EncodedAudioPacket, ...]:
        """Drain the resampler and encoder; subsequent encode calls are invalid."""
        if self._closed or self._flushed:
            return ()

        output: list[EncodedAudioPacket] = []
        try:
            delayed_frames = self._resampler.resample(None)
            output.extend(self._encode_frames(delayed_frames))
            output.extend(self._convert_packets(self._context.encode(None)))
        except AudioEncoderError:
            raise
        except Exception as exc:
            raise AudioEncoderError(f"Failed to flush audio encoder: {exc}") from exc
        finally:
            self._flushed = True
        return tuple(output)

    def reconfigure(
        self,
        config: AudioConfig,
        *,
        options: dict[str, str] | None = None,
    ) -> tuple[EncodedAudioPacket, ...]:
        """Flush the old codec and switch to a new audio configuration.

        RTP sequence-number and SSRC state are not changed here. The caller
        must negotiate the new codec/payload type with the receiver first.
        """
        if self._closed:
            raise AudioEncoderError("cannot reconfigure a closed encoder")
        if not isinstance(config, AudioConfig):
            raise TypeError("config must be an AudioConfig instance")

        old_packets = self.flush()
        self.config = config
        if options is not None:
            self._options = dict(options)
        self._flushed = False
        self._input_samples = 0
        self._create_pipeline()
        return old_packets

    def close(self) -> tuple[EncodedAudioPacket, ...]:
        """Flush and close the encoder. Safe to call more than once."""
        if self._closed:
            return ()
        packets = self.flush()
        self._closed = True
        return packets

    def __enter__(self) -> AudioEncoder:
        if self._closed:
            raise AudioEncoderError("encoder is closed")
        return self

    def __exit__(self, exc_type: Any, exc: Any, traceback: Any) -> None:
        self.close()


__all__ = [
    "AudioEncoder",
    "AudioEncoderError",
    "EncodedAudioPacket",
    "OPUS_CLOCK_RATE",
    "PCMU_CLOCK_RATE",
]
