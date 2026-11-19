"""Capture live video from a webcam using PyAV/FFmpeg.

This module handles webcam input only. It does not read media files, resize,
encode, packetize, or transmit frames. Returned ``av.VideoFrame`` objects can
be passed directly to the project's ``VideoEncoder``.

PyAV is imported lazily. The default input backend is selected for the host
platform: V4L2 on Linux, DirectShow on Windows, and AVFoundation on macOS.
"""

from __future__ import annotations

import sys
from collections.abc import Iterator
from fractions import Fraction
from typing import Any


class VideoCaptureError(RuntimeError):
    """Raised when a webcam cannot be opened or a frame cannot be captured."""


class WebcamCapture:
    """Capture frames from a live webcam.

    Args:
        device: Camera device. Defaults to ``/dev/video0`` on Linux and
            ``"0"`` on macOS. On Windows, provide a DirectShow device name,
            for example ``"video=Integrated Camera"``.
        width: Requested capture width. Defaults to 1280.
        height: Requested capture height. Defaults to 720.
        fps: Requested capture frame rate. Defaults to 30.
        input_format: FFmpeg input format. Defaults to ``v4l2`` on Linux,
            ``dshow`` on Windows, and ``avfoundation`` on macOS.
        options: Additional FFmpeg input options. These override the default
            ``video_size`` and ``framerate`` options.

    ``read()`` returns the next ``av.VideoFrame`` or ``None`` when the
    capture has been stopped. ``frames()`` exposes the same operation as an
    iterator. The capture owns its PyAV container and should be closed
    explicitly or used as a context manager.

    The instance is one-shot: after ``stop()``/``close()``, create a new
    instance to start capturing again.
    """

    _DEFAULT_FORMATS = {
        "linux": "v4l2",
        "win32": "dshow",
        "darwin": "avfoundation",
    }

    def __init__(
        self,
        device: str | int | None = None,
        *,
        width: int = 1280,
        height: int = 720,
        fps: int = 30,
        input_format: str | None = None,
        options: dict[str, str] | None = None,
    ) -> None:
        self._validate_positive_int(width, "width")
        self._validate_positive_int(height, "height")
        self._validate_positive_int(fps, "fps")
        if options is not None and not isinstance(options, dict):
            raise TypeError("options must be a dictionary")

        platform = sys.platform
        if input_format is None:
            try:
                input_format = self._DEFAULT_FORMATS[platform]
            except KeyError:
                raise VideoCaptureError(
                    f"No default webcam backend for platform {platform!r}; "
                    "specify input_format explicitly"
                ) from None

        if not isinstance(input_format, str) or not input_format:
            raise ValueError("input_format must be a non-empty string")

        if device is None:
            if input_format == "v4l2":
                device = "/dev/video0"
            elif input_format == "avfoundation":
                device = "0"
            else:
                raise ValueError(
                    "device must be specified for this webcam input backend"
                )

        if not isinstance(device, (str, int)) or isinstance(device, bool):
            raise TypeError("device must be a string or integer")

        self._device = str(device)
        self._width = width
        self._height = height
        self._fps = fps
        self._input_format = input_format
        self._options = {
            "video_size": f"{width}x{height}",
            "framerate": str(fps),
        }
        self._options.update(options or {})

        self._av = self._import_av()
        self._container: Any | None = None
        self._stream: Any | None = None
        self._decoded_frames: Iterator[Any] | None = None
        self._closed = False
        self._frame_index = 0
        self._open()

    @staticmethod
    def _validate_positive_int(value: int, name: str) -> None:
        if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
            raise ValueError(f"{name} must be a positive integer")

    @staticmethod
    def _import_av() -> Any:
        try:
            import av
        except ImportError as exc:
            raise VideoCaptureError(
                "PyAV is required for webcam capture. Install it with `uv add av`."
            ) from exc
        return av

    def _open(self) -> None:
        """Open the webcam input and select its first video stream."""
        container = None
        try:
            container = self._av.open(
                self._device,
                mode="r",
                format=self._input_format,
                options=self._options,
            )
            video_streams = container.streams.video
            if not video_streams:
                raise VideoCaptureError(
                    f"No video stream found on webcam {self._device!r}"
                )

            stream = video_streams[0]
            stream.thread_type = "AUTO"
            self._container = container
            self._stream = stream
            self._decoded_frames = iter(container.decode(stream))
        except VideoCaptureError:
            if container is not None:
                container.close()
            raise
        except Exception as exc:
            if container is not None:
                container.close()
            raise VideoCaptureError(
                f"Could not open webcam {self._device!r} using "
                f"{self._input_format!r}: {exc}"
            ) from exc

    @property
    def device(self) -> str:
        """Configured webcam device identifier."""
        return self._device

    @property
    def width(self) -> int:
        """Actual coded width reported by the webcam stream."""
        self._ensure_open()
        return int(self._stream.codec_context.width)

    @property
    def height(self) -> int:
        """Actual coded height reported by the webcam stream."""
        self._ensure_open()
        return int(self._stream.codec_context.height)

    @property
    def fps(self) -> int:
        """Requested webcam frame rate."""
        return self._fps

    @property
    def is_closed(self) -> bool:
        """Whether the capture has been closed."""
        return self._closed

    def _ensure_open(self) -> None:
        if self._closed or self._container is None:
            raise VideoCaptureError("webcam capture is closed")

    def read(self) -> Any | None:
        """Return the next webcam frame, or ``None`` after the stream ends."""
        self._ensure_open()
        assert self._decoded_frames is not None

        try:
            frame = next(self._decoded_frames)
        except StopIteration:
            return None
        except Exception as exc:
            raise VideoCaptureError(f"Failed to capture webcam frame: {exc}") from exc

        # Some camera backends do not provide timestamps. Assign a stable
        # frame-rate-based timestamp so the VideoEncoder can preserve cadence.
        if frame.pts is None:
            frame.pts = self._frame_index
            frame.time_base = Fraction(1, self._fps)
        self._frame_index += 1
        return frame

    def frames(self) -> Iterator[Any]:
        """Yield webcam frames until the stream ends or capture is closed."""
        while not self._closed:
            frame = self.read()
            if frame is None:
                break
            yield frame

    def close(self) -> None:
        """Release the webcam and its FFmpeg input container."""
        if self._closed:
            return

        container = self._container
        self._container = None
        self._stream = None
        self._decoded_frames = None
        self._closed = True
        if container is not None:
            try:
                container.close()
            except Exception as exc:
                raise VideoCaptureError(f"Could not close webcam: {exc}") from exc

    def stop(self) -> None:
        """Alias for :meth:`close`."""
        self.close()

    def __iter__(self) -> Iterator[Any]:
        return self.frames()

    def __enter__(self) -> WebcamCapture:
        self._ensure_open()
        return self

    def __exit__(self, exc_type: Any, exc_value: Any, traceback: Any) -> None:
        self.close()
