"""Command-line RTP receiver for independent audio and video streams.

Run with ``python -m rtp_live_streaming.cli.receiver --help``. The defaults
match ``cli.sender``: video RTP/RTCP 5004/5005 and audio RTP/RTCP 5006/5007.
H.264 video is decoded by the project's ``VideoPlayer``. Audio is depacketized
and decoded with PyAV; playback uses the optional ``sounddevice`` package.
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import signal
import sys
import threading
import time
from collections.abc import Sequence
from typing import Any

from rtp_live_streaming.common.config import (
    DEFAULT_AUDIO_RTP_PORT,
    DEFAULT_CONTROL_PORT,
    DEFAULT_JITTER_BUFFER_MS,
    DEFAULT_VIDEO_RTP_PORT,
    SUPPORTED_JITTER_BUFFER_MS,
    VideoConfig,
)
from rtp_live_streaming.common.payload_types import Codec, get_payload_type
from rtp_live_streaming.control.control_server import ControlServer
from rtp_live_streaming.control.messages import StreamType
from rtp_live_streaming.control.negotiation import NegotiationManager
from rtp_live_streaming.receiver.depacketization.opus import OpusDepacketizer
from rtp_live_streaming.receiver.depacketization.pcmu import PCMUDepacketizer
from rtp_live_streaming.receiver.player import VideoPlayer
from rtp_live_streaming.receiver.rtcp_receiver import RTCPReceiver
from rtp_live_streaming.receiver.rtp_receiver import RTPReceiver
from rtp_live_streaming.receiver.stats import ReceiverStatistics

LOG = logging.getLogger("rtp_live_streaming.cli.receiver")


class _AudioOutput:
    """Small optional PyAV + sounddevice audio decode/playback adapter."""

    def __init__(self, codec: Codec, *, channels: int, playback: bool) -> None:
        try:
            import av
        except ImportError as exc:
            raise RuntimeError(
                "Audio decoding requires PyAV; install it with `uv add av`."
            ) from exc

        codec_name = "opus" if codec == Codec.OPUS else "pcm_mulaw"
        try:
            self._decoder = av.CodecContext.create(codec_name, "r")
            self._decoder.open()
        except Exception as exc:
            raise RuntimeError(
                f"Could not initialize {codec.value} decoder: {exc}"
            ) from exc

        self._av = av
        self.codec = codec
        self.channels = channels if codec == Codec.OPUS else 1
        self.sample_rate = 48_000 if codec == Codec.OPUS else 8_000
        self._resampler = self._av.AudioResampler(
            format="s16",
            layout="mono" if self.channels == 1 else "stereo",
            rate=self.sample_rate,
        )
        self._output = None
        if playback:
            try:
                import sounddevice as sd
            except ImportError as exc:
                raise RuntimeError(
                    "Audio playback requires sounddevice; install it with "
                    "`uv add sounddevice`. "
                    "Use --no-audio-playback to receive/decode without playback."
                ) from exc
            self._output = sd.OutputStream(
                samplerate=self.sample_rate,
                channels=self.channels,
                dtype="int16",
                blocksize=0,
            )
            self._output.start()

        self.frames_decoded = 0
        self.samples_played = 0

    def process(self, encoded: bytes) -> None:
        import numpy as np

        try:
            frames = self._decoder.decode(self._av.Packet(encoded))
        except Exception as exc:
            raise RuntimeError(f"Audio decode failed: {exc}") from exc

        for frame in frames:
            resampled_frames = self._resampler.resample(frame)

            for normalized in resampled_frames:
                samples = normalized.to_ndarray()

                if normalized.format.is_planar:
                    samples = samples.T
                else:
                    samples = samples.reshape(-1, self.channels)

                samples = np.ascontiguousarray(samples, dtype=np.int16)

                self.frames_decoded += 1
                self.samples_played += int(samples.shape[0])

                if self._output is not None:
                    self._output.write(samples)

    def close(self) -> None:
        if self._output is not None:
            try:
                self._output.stop()
            finally:
                self._output.close()
                self._output = None
        try:
            self._decoder.decode(None)
        except Exception:
            pass


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="rtp-receiver",
        description="Receive independent RTP audio/video streams over UDP.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--bind-host",
        "--host",
        dest="bind_host",
        default="0.0.0.0",
        help="Local interface to bind",
    )
    parser.add_argument("--media", choices=("video", "audio", "both"), default="both")
    parser.add_argument("--video-port", type=int, default=DEFAULT_VIDEO_RTP_PORT)
    parser.add_argument("--audio-port", type=int, default=DEFAULT_AUDIO_RTP_PORT)
    parser.add_argument("--control-port", type=int, default=DEFAULT_CONTROL_PORT)
    parser.add_argument("--video-codec", choices=("h264", "vp8"), default="h264")
    parser.add_argument("--audio-codec", choices=("opus", "pcmu"), default="opus")
    parser.add_argument("--channels", type=int, choices=(1, 2), default=1)
    parser.add_argument(
        "--jitter-buffer",
        type=int,
        choices=SUPPORTED_JITTER_BUFFER_MS,
        default=DEFAULT_JITTER_BUFFER_MS,
        metavar="MS",
    )
    parser.add_argument("--max-datagram-size", type=int, default=65507)
    parser.add_argument("--socket-buffer-size", type=int, default=1_048_576)
    parser.add_argument(
        "--no-video-display",
        action="store_true",
        help="Decode video without opening a window",
    )
    parser.add_argument(
        "--no-audio-playback",
        action="store_true",
        help="Decode audio without sending it to speakers",
    )
    parser.add_argument("--window-name", default="RTP Video")
    parser.add_argument("--stats-interval", type=float, default=2.0, metavar="SECONDS")
    parser.add_argument(
        "--log-level", choices=("DEBUG", "INFO", "WARNING", "ERROR"), default="INFO"
    )
    return parser


def _validate_args(parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    if not 1 <= args.video_port <= 65534 or not 1 <= args.audio_port <= 65534:
        parser.error("RTP ports must be between 1 and 65534 (RTCP uses RTP + 1)")
    if (
        args.video_port in (args.audio_port, args.audio_port + 1)
        or args.video_port + 1 == args.audio_port
    ):
        parser.error("Video and audio RTP/RTCP ports must not overlap")
    if not 1 <= args.control_port <= 65535:
        parser.error("--control-port must be between 1 and 65535")
    if not 12 <= args.max_datagram_size <= 65507:
        parser.error("--max-datagram-size must be between 12 and 65507")
    if args.socket_buffer_size <= 0:
        parser.error("--socket-buffer-size must be positive")
    if args.stats_interval <= 0:
        parser.error("--stats-interval must be positive")
    if args.audio_codec == "pcmu" and args.channels != 1:
        parser.error("PCMU uses mono audio; set --channels 1")


def _log_video_frame(frame: Any, stats: ReceiverStatistics) -> None:
    del frame
    stats.record_frame()


def _run_audio(
    args: argparse.Namespace,
    stop_event: threading.Event,
    errors: list[BaseException],
) -> None:
    codec = Codec(args.audio_codec)
    decoder = _AudioOutput(
        codec, channels=args.channels, playback=not args.no_audio_playback
    )
    depacketizer = OpusDepacketizer() if codec == Codec.OPUS else PCMUDepacketizer()
    clock_rate = 48_000 if codec == Codec.OPUS else 8_000
    stats = ReceiverStatistics(clock_rate=clock_rate)

    def on_packet(packet: Any) -> None:
        try:
            stats.record_packet(packet, clock_rate=clock_rate)
            encoded = depacketizer.push(packet.payload, marker=packet.marker)
            decoder.process(encoded)
            stats.record_frame()
        except Exception as exc:
            LOG.warning("Audio packet processing failed: %s", exc)

    def on_error(exc: Exception) -> None:
        LOG.warning("Audio RTP receiver: %s", exc)

    rtp = rtcp = None
    try:
        rtp = RTPReceiver(
            args.bind_host,
            args.audio_port,
            jitter_buffer_ms=args.jitter_buffer,
            max_datagram_size=args.max_datagram_size,
            socket_buffer_size=args.socket_buffer_size,
            on_packet=on_packet,
            on_error=on_error,
            payload_type_map={get_payload_type(codec): codec},
        )
        rtcp = RTCPReceiver(
            args.bind_host,
            args.audio_port + 1,
            max_datagram_size=args.max_datagram_size,
            socket_buffer_size=args.socket_buffer_size,
            on_error=on_error,
        )
        rtp.start()
        rtcp.start()
        LOG.info(
            "Audio receiver listening on %s:%d (RTCP %d, %s, PT=%d, jitter=%d ms)",
            args.bind_host,
            args.audio_port,
            args.audio_port + 1,
            codec.value,
            get_payload_type(codec),
            args.jitter_buffer,
        )
        last_report = time.monotonic()
        while not stop_event.wait(0.2):
            now = time.monotonic()
            if now - last_report >= args.stats_interval:
                snapshot = stats.snapshot()
                LOG.info(
                    "Audio: rx=%d lost=%d loss=%.2f%% "
                    "jitter=%.2f ms rate=%.1f pkt/s throughput=%.1f kbps",
                    snapshot.packets_received,
                    snapshot.packets_lost,
                    snapshot.packet_loss_rate * 100,
                    snapshot.interarrival_jitter_ms,
                    snapshot.packet_rate_pps,
                    snapshot.throughput_bps / 1000,
                )
                last_report = now
    except BaseException as exc:
        errors.append(exc)
        stop_event.set()
        LOG.exception("Audio receiver failed")
    finally:
        if rtp is not None:
            rtp.close()
        if rtcp is not None:
            rtcp.close()
        decoder.close()
        LOG.info(
            "Audio stopped: %d decoded frames, %d samples",
            decoder.frames_decoded,
            decoder.samples_played,
        )


def _run_video(
    args: argparse.Namespace, stop_event: threading.Event, errors: list[BaseException]
) -> None:
    stats = ReceiverStatistics(clock_rate=90_000)

    def on_frame(frame: Any) -> None:
        _log_video_frame(frame, stats)

    def on_error(exc: Exception) -> None:
        LOG.warning("Video RTP receiver: %s", exc)

    player = None
    rtcp = None
    control_thread = None
    control_stop = threading.Event()
    try:
        codec = Codec(args.video_codec)
        player = VideoPlayer(
            args.bind_host,
            args.video_port,
            jitter_buffer_ms=args.jitter_buffer,
            on_frame=on_frame,
            on_error=on_error,
            display=not args.no_video_display,
            window_name=args.window_name,
            max_datagram_size=args.max_datagram_size,
            socket_buffer_size=args.socket_buffer_size,
            payload_type_map={
                get_payload_type(Codec.H264): Codec.H264,
                get_payload_type(Codec.VP8): Codec.VP8,
            },
        )
        rtcp = RTCPReceiver(
            args.bind_host,
            args.video_port + 1,
            max_datagram_size=args.max_datagram_size,
            socket_buffer_size=args.socket_buffer_size,
            on_error=on_error,
        )
        player.start()
        rtcp.start()

        async def serve_control() -> None:
            async def apply_config(stream: StreamType, config: Any) -> None:
                if stream is StreamType.VIDEO:
                    player.allow_codec(config.codec)

            manager = NegotiationManager(
                video_config=VideoConfig(codec=codec),
            )
            server = ControlServer(
                host=args.bind_host,
                port=args.control_port,
                negotiation_manager=manager,
                on_configure=apply_config,
            )
            await server.start()
            LOG.info(
                "Control server listening on %s:%d",
                args.bind_host,
                args.control_port,
            )
            try:
                await asyncio.to_thread(control_stop.wait)
            finally:
                await server.close()

        def control_worker() -> None:
            try:
                asyncio.run(serve_control())
            except Exception as exc:
                errors.append(exc)
                LOG.exception("Control server failed")
                stop_event.set()

        control_thread = threading.Thread(
            target=control_worker, name="rtp-control-server", daemon=True
        )
        control_thread.start()
        LOG.info(
            "Video receiver listening on %s:%d (RTCP %d, %s, PT=%d, jitter=%d ms)",
            args.bind_host,
            args.video_port,
            args.video_port + 1,
            codec.value,
            get_payload_type(codec),
            args.jitter_buffer,
        )
        last_report = time.monotonic()
        while not stop_event.wait(0.2):
            now = time.monotonic()
            if now - last_report >= args.stats_interval:
                player_stats = player.stats
                LOG.info(
                    "Video: rx=%d access-units=%d decoded-frames=%d decode-errors=%d",
                    player_stats.packets_received,
                    player_stats.access_units_completed,
                    player_stats.frames_decoded,
                    player_stats.decode_errors,
                )
                last_report = now
    except BaseException as exc:
        errors.append(exc)
        stop_event.set()
        LOG.exception("Video receiver failed")
    finally:
        control_stop.set()
        if control_thread is not None:
            control_thread.join(timeout=3.0)
        if player is not None:
            player.close()
        if rtcp is not None:
            rtcp.close()


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    _validate_args(parser, args)
    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    stop_event = threading.Event()
    errors: list[BaseException] = []

    def request_stop(signum: int, _frame: Any) -> None:
        LOG.info("Received signal %s; stopping receiver...", signum)
        stop_event.set()

    old_int = signal.signal(signal.SIGINT, request_stop)
    old_term = signal.signal(signal.SIGTERM, request_stop)
    workers: list[threading.Thread] = []
    try:
        if args.media in ("video", "both"):
            workers.append(
                threading.Thread(
                    target=_run_video,
                    args=(args, stop_event, errors),
                    name="rtp-video-receiver",
                    daemon=True,
                )
            )
        if args.media in ("audio", "both"):
            workers.append(
                threading.Thread(
                    target=_run_audio,
                    args=(args, stop_event, errors),
                    name="rtp-audio-receiver",
                    daemon=True,
                )
            )
        for worker in workers:
            worker.start()
        while any(worker.is_alive() for worker in workers):
            for worker in workers:
                worker.join(timeout=0.2)
    except KeyboardInterrupt:
        stop_event.set()
    finally:
        stop_event.set()
        for worker in workers:
            worker.join(timeout=3.0)
        signal.signal(signal.SIGINT, old_int)
        signal.signal(signal.SIGTERM, old_term)

    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())


__all__ = ["build_parser", "main"]
