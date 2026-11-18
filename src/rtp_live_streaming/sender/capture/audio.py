"""Capture live audio from a microphone for the RTP streaming sender.

This module intentionally supports microphone input only. It uses PortAudio
through ``sounddevice`` to capture PCM samples and wraps each block in a PyAV
``AudioFrame``. The resulting frames can be passed directly to
``sender.encoding.audio_encoder.AudioEncoder``.

Capture is performed at 48 kHz by default, regardless of the selected RTP
codec. The audio encoder is responsible for resampling to the codec's input
format (48 kHz for Opus, 8 kHz for PCMU).

Dependencies are imported lazily. Install them with::

    uv add sounddevice numpy av

On Linux, PortAudio and a working ALSA/PulseAudio/PipeWire microphone source
must also be available.
"""

from __future__ import annotations

import queue
import threading
from collections.abc import Iterator
from fractions import Fraction
from typing import Any

DEFAULT_SAMPLE_RATE = 48_000
DEFAULT_BLOCK_DURATION_MS = 20
DEFAULT_QUEUE_BLOCKS = 10


class AudioCaptureError(RuntimeError):
    """Raised when microphone capture cannot be initialized or used."""


class MicrophoneCapture:
    """Capture PCM audio from the system's microphone.

    Args:
        sample_rate: Hardware capture sample rate. Defaults to 48 kHz.
        channels: Number of input channels (1 for mono, 2 for stereo).
        block_duration_ms: Duration of each captured block in milliseconds.
            The default 20 ms block is suitable for low-latency voice streaming.
        device: Optional ``sounddevice`` input device ID or name. ``None``
            selects the system default input device.
        queue_blocks: Maximum number of captured blocks waiting for the
            consumer. When full, the oldest block is discarded to keep latency
            bounded; ``dropped_blocks`` exposes the number of such drops.
        start: Start capture immediately after initialization.

    ``read()`` returns one ``av.AudioFrame`` or ``None`` when a finite timeout
    expires or capture has stopped and all queued frames have been consumed.
    ``frames()`` yields frames until capture stops. The object can also be used
    as a context manager; entering starts capture and exiting stops it.

    The returned frames use packed signed 16-bit PCM (``s16``), with a
    ``time_base`` of ``1 / sample_rate`` and monotonically increasing sample
    PTS values.
    """

    def __init__(
        self,
        *,
        sample_rate: int = DEFAULT_SAMPLE_RATE,
        channels: int = 1,
        block_duration_ms: int = DEFAULT_BLOCK_DURATION_MS,
        device: int | str | None = None,
        queue_blocks: int = DEFAULT_QUEUE_BLOCKS,
        start: bool = True,
    ) -> None:
        self._validate_positive_int(sample_rate, "sample_rate")
        if channels not in (1, 2) or isinstance(channels, bool):
            raise ValueError("channels must be 1 (mono) or 2 (stereo)")
        self._validate_positive_int(block_duration_ms, "block_duration_ms")
        self._validate_positive_int(queue_blocks, "queue_blocks")
        if not isinstance(start, bool):
            raise TypeError("start must be a bool")

        block_numerator = sample_rate * block_duration_ms
        if block_numerator % 1000:
            raise ValueError(
                "sample_rate * block_duration_ms must produce a whole number "
                "of samples per block"
            )

        self.sample_rate = sample_rate
        self.channels = channels
        self.block_duration_ms = block_duration_ms
        self.blocksize = block_numerator // 1000
        self.device = device

        self._av = self._import_av()
        self._np = self._import_numpy()
        self._sd = self._import_sounddevice()

        self._queue: queue.Queue[tuple[bytes, int] | object] = queue.Queue(
            maxsize=queue_blocks
        )
        self._sentinel = object()
        self._stream: Any | None = None
        self._closed = False
        self._started = False
        self._ever_started = False
        self._state_lock = threading.Lock()
        self._captured_samples = 0
        self._dropped_blocks = 0
        self._callback_error: str | None = None

        if start:
            self.start()

    @staticmethod
    def _validate_positive_int(value: int, name: str) -> None:
        if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
            raise ValueError(f"{name} must be a positive integer")

    @staticmethod
    def _import_av() -> Any:
        try:
            import av
        except ImportError as exc:
            raise AudioCaptureError(
                "PyAV is required for microphone capture. Install it with `uv add av`."
            ) from exc
        return av

    @staticmethod
    def _import_numpy() -> Any:
        try:
            import numpy
        except ImportError as exc:
            raise AudioCaptureError(
                "NumPy is required for capture. Install it with `uv add numpy`."
            ) from exc
        return numpy

    @staticmethod
    def _import_sounddevice() -> Any:
        try:
            import sounddevice
        except ImportError as exc:
            raise AudioCaptureError(
                "sounddevice is required for microphone capture. "
                "Install it with `uv add sounddevice`. On Linux, also install "
                "the PortAudio system library."
            ) from exc
        return sounddevice

    @staticmethod
    def list_devices(*, only_input: bool = True) -> list[dict[str, Any]]:
        """Return available audio devices, optionally filtering to inputs.

        This is a convenience wrapper around ``sounddevice.query_devices``.
        Each returned dictionary includes the device's PortAudio index.
        """
        try:
            import sounddevice as sd
        except ImportError as exc:
            raise AudioCaptureError(
                "sounddevice is required to enumerate microphone devices. "
                "Install it with `uv add sounddevice`."
            ) from exc

        devices = sd.query_devices()
        result: list[dict[str, Any]] = []
        for index, device in enumerate(devices):
            if only_input and int(device.get("max_input_channels", 0)) <= 0:
                continue
            item = dict(device)
            item["index"] = index
            result.append(item)
        return result

    @property
    def is_running(self) -> bool:
        """Whether the microphone stream is currently active."""
        return self._started and not self._closed

    @property
    def is_closed(self) -> bool:
        """Whether this capture instance has been permanently closed."""
        return self._closed

    @property
    def dropped_blocks(self) -> int:
        """Number of blocks discarded because the consumer fell behind."""
        return self._dropped_blocks

    @property
    def captured_samples(self) -> int:
        """Total number of samples captured per channel since start."""
        return self._captured_samples

    @property
    def callback_error(self) -> str | None:
        """Most recent PortAudio callback status, if any."""
        return self._callback_error

    def _enqueue(self, item: tuple[bytes, int] | object) -> None:
        """Insert an item, dropping the oldest audio block if necessary."""
        try:
            self._queue.put_nowait(item)
        except queue.Full:
            try:
                self._queue.get_nowait()
            except queue.Empty:
                pass
            else:
                self._dropped_blocks += 1
            try:
                self._queue.put_nowait(item)
            except queue.Full:
                # A concurrent consumer/producer race should not escape into
                # PortAudio's real-time callback thread.
                self._dropped_blocks += 1

    def _audio_callback(
        self,
        indata: Any,
        frames: int,
        time_info: Any,
        status: Any,
    ) -> None:
        """PortAudio callback: copy samples quickly and enqueue the block."""
        del time_info  # PortAudio timing is not used as the media clock.
        if status:
            self._callback_error = str(status)

        start_pts = self._captured_samples
        self._captured_samples += int(frames)
        # sounddevice provides int16 samples in (frames, channels) order.
        # Copy to detach from PortAudio's reusable callback buffer.
        audio_bytes = self._np.asarray(indata, dtype=self._np.int16).tobytes()
        self._enqueue((audio_bytes, start_pts))

    def start(self) -> None:
        """Start microphone capture. Calling this twice is harmless."""
        with self._state_lock:
            if self._closed:
                raise AudioCaptureError("microphone capture is closed")
            if self._started:
                return
            if self._ever_started:
                raise AudioCaptureError(
                    "microphone capture cannot be restarted after stop; "
                    "create a new instance"
                )

            try:
                stream = self._sd.InputStream(
                    device=self.device,
                    samplerate=self.sample_rate,
                    channels=self.channels,
                    dtype="int16",
                    blocksize=self.blocksize,
                    callback=self._audio_callback,
                )
                stream.start()
            except Exception as exc:
                raise AudioCaptureError(
                    f"Could not start microphone capture: {exc}"
                ) from exc

            self._stream = stream
            self._started = True
            self._ever_started = True

    def read(self, timeout: float | None = None) -> Any | None:
        """Read one microphone block as an ``av.AudioFrame``.

        Args:
            timeout: Maximum seconds to wait. ``None`` waits indefinitely.
                A timeout of zero performs a non-blocking read.

        Returns:
            A PyAV ``AudioFrame``, or ``None`` if the timeout expires or the
            stopped capture has no more queued blocks.
        """
        if timeout is not None and timeout < 0:
            raise ValueError("timeout cannot be negative")

        if (self._closed or not self._ever_started) and self._queue.empty():
            return None

        try:
            item = self._queue.get(timeout=timeout)
        except queue.Empty:
            return None

        if item is self._sentinel:
            # Keep the stopped state visible to any other waiting reader.
            self._enqueue(self._sentinel)
            return None

        audio_bytes, pts = item  # type: ignore[misc]
        samples = self._np.frombuffer(audio_bytes, dtype=self._np.int16)
        samples = samples.reshape(1, -1)

        try:
            frame = self._av.AudioFrame.from_ndarray(
                samples,
                format="s16",
                layout=("mono" if self.channels == 1 else "stereo"),
            )
            frame.sample_rate = self.sample_rate
            frame.pts = pts
            frame.time_base = Fraction(1, self.sample_rate)
        except Exception as exc:
            raise AudioCaptureError(
                f"Could not create PyAV audio frame: {exc}"
            ) from exc

        return frame

    def frames(self, *, timeout: float | None = None) -> Iterator[Any]:
        """Yield captured audio frames until capture stops.

        With ``timeout=None`` this iterator blocks until a frame arrives or
        capture is stopped. A finite timeout is applied independently to each
        read; an expired timeout ends the iterator.
        """
        while True:
            frame = self.read(timeout=timeout)
            if frame is None:
                break
            yield frame

    def stop(self) -> None:
        """Stop microphone capture but leave the object available to drain."""
        with self._state_lock:
            if not self._started:
                return
            stream = self._stream
            self._stream = None
            self._started = False

        try:
            if stream is not None:
                stream.stop()
                stream.close()
        except Exception as exc:
            raise AudioCaptureError(
                f"Could not stop microphone capture: {exc}"
            ) from exc
        finally:
            self._enqueue(self._sentinel)

    def close(self) -> None:
        """Stop capture and discard any queued audio. Safe to call repeatedly."""
        if self._closed:
            return
        try:
            self.stop()
        finally:
            self._closed = True
            while True:
                try:
                    self._queue.get_nowait()
                except queue.Empty:
                    break

    def __iter__(self) -> Iterator[Any]:
        return self.frames()

    def __enter__(self) -> MicrophoneCapture:
        if self._closed:
            raise AudioCaptureError("microphone capture is closed")
        self.start()
        return self

    def __exit__(self, exc_type: Any, exc_value: Any, traceback: Any) -> None:
        self.close()


__all__ = [
    "AudioCaptureError",
    "MicrophoneCapture",
    "DEFAULT_SAMPLE_RATE",
    "DEFAULT_BLOCK_DURATION_MS",
    "DEFAULT_QUEUE_BLOCKS",
]
