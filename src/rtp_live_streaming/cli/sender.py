"""Command-line RTP sender for webcam and microphone streaming.

Run with ``python -m rtp_live_streaming.cli.sender --help``. Video and audio
use independent RTP/RTCP port pairs and independent SSRCs, as required for
separate RTP media streams.
"""

from __future__ import annotations

import argparse
import logging
import signal
import sys
import threading
from collections.abc import Sequence
from typing import Any

from rtp_live_streaming.common.config import (
    DEFAULT_AUDIO_RTP_PORT,
    DEFAULT_VIDEO_RTP_PORT,
    AudioConfig,
    VideoConfig,
)
from rtp_live_streaming.common.payload_types import Codec
from rtp_live_streaming.sender.capture.audio import MicrophoneCapture
from rtp_live_streaming.sender.capture.video import WebcamCapture
from rtp_live_streaming.sender.encoding.audio_encoder import AudioEncoder
from rtp_live_streaming.sender.encoding.video_encoder import VideoEncoder
from rtp_live_streaming.sender.packetization.h264 import packetize_access_unit
from rtp_live_streaming.sender.packetization.opus import packetize_packet
from rtp_live_streaming.sender.packetization.pcmu import packetize_audio
from rtp_live_streaming.sender.packetization.vp8 import packetize_frame
from rtp_live_streaming.sender.rtcp_sender import RTCPSender
from rtp_live_streaming.sender.rtp_sender import RTPSender

LOG = logging.getLogger("rtp_live_streaming.cli.sender")


def build_parser() -> argparse.ArgumentParser:
    """Create the sender command-line parser."""
    parser = argparse.ArgumentParser(
        prog="rtp-sender",
        description="Capture webcam/microphone media and send RTP over UDP.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--host", default="127.0.0.1", help="Receiver IP address")
    parser.add_argument(
        "--media",
        choices=("video", "audio", "both"),
        default="both",
        help="Media streams to transmit",
    )
    parser.add_argument("--video-port", type=int, default=DEFAULT_VIDEO_RTP_PORT)
    parser.add_argument("--audio-port", type=int, default=DEFAULT_AUDIO_RTP_PORT)
    parser.add_argument(
        "--video-device", default=None, help="Webcam device (Linux: /dev/video0)"
    )
    parser.add_argument(
        "--audio-device",
        type=int,
        default=None,
        help="PortAudio microphone device index",
    )
    parser.add_argument("--width", type=int, choices=(640, 1280), default=1280)
    parser.add_argument("--height", type=int, choices=(480, 720), default=720)
    parser.add_argument("--fps", type=int, choices=(15, 30), default=30)
    parser.add_argument("--video-codec", choices=("h264", "vp8"), default="h264")
    parser.add_argument(
        "--video-bitrate",
        type=int,
        choices=(500, 1000, 2000, 4000),
        default=1000,
        metavar="KBPS",
    )
    parser.add_argument("--audio-codec", choices=("opus", "pcmu"), default="opus")
    parser.add_argument(
        "--audio-bitrate", type=int, choices=(32, 64, 128), default=64, metavar="KBPS"
    )
    parser.add_argument("--channels", type=int, choices=(1, 2), default=1)
    parser.add_argument("--max-datagram-size", type=int, default=1200)
    parser.add_argument("--rtcp-interval", type=float, default=5.0, metavar="SECONDS")
    parser.add_argument(
        "--log-level", choices=("DEBUG", "INFO", "WARNING", "ERROR"), default="INFO"
    )
    parser.add_argument(
        "--list-audio-devices",
        action="store_true",
        help="List microphone devices and exit",
    )
    return parser


def _send_video(args: argparse.Namespace, stop_event: threading.Event) -> None:
    config = VideoConfig(
        codec=Codec(args.video_codec),
        bitrate_kbps=args.video_bitrate,
        width=args.width,
        height=args.height,
        fps=args.fps,
    )
    capture: WebcamCapture | None = None
    encoder: VideoEncoder | None = None
    rtp: RTPSender | None = None
    rtcp: RTCPSender | None = None
    sent_packets = 0
    sent_frames = 0
    try:
        capture = WebcamCapture(
            args.video_device,
            width=config.width,
            height=config.height,
            fps=config.fps,
        )
        encoder = VideoEncoder(config)
        rtp = RTPSender(
            args.host,
            args.video_port,
            config.codec,
            max_datagram_size=args.max_datagram_size,
        )
        rtcp = RTCPSender(
            args.host,
            args.video_port + 1,
            rtp.ssrc,
            clock_rate=90_000,
            interval=args.rtcp_interval,
        )
        rtcp.start()
        LOG.info(
            "Video stream started: %s %dx%d@%dfps -> %s:%d (PT=%d, SSRC=%08x)",
            config.codec.value,
            config.width,
            config.height,
            config.fps,
            args.host,
            args.video_port,
            rtp.payload_type,
            rtp.ssrc,
        )

        for frame in capture.frames():
            if stop_event.is_set():
                break
            for encoded in encoder.encode(frame):
                if config.codec == Codec.H264:
                    payloads = packetize_access_unit(
                        encoded.data,
                        args.max_datagram_size - 12,
                    )
                else:
                    payloads = packetize_frame(
                        encoded.data,
                        args.max_datagram_size - 12,
                    )
                packets = rtp.send_packets(
                    ((item.payload, item.marker) for item in payloads),
                    encoded.timestamp,
                )
                for packet in packets:
                    rtcp.record_packet(packet)
                sent_packets += len(packets)
                sent_frames += 1

        # Drain delayed encoder output on normal stop/end-of-stream.
        for encoded in encoder.flush():
            if config.codec == Codec.H264:
                payloads = packetize_access_unit(
                    encoded.data, args.max_datagram_size - 12
                )
            else:
                payloads = packetize_frame(encoded.data, args.max_datagram_size - 12)
            packets = rtp.send_packets(
                ((item.payload, item.marker) for item in payloads),
                encoded.timestamp,
            )
            for packet in packets:
                rtcp.record_packet(packet)
            sent_packets += len(packets)
        LOG.info(
            "Video stopped: %d encoded frames, %d RTP packets",
            sent_frames,
            sent_packets,
        )
    finally:
        if rtcp is not None:
            rtcp.close()
        if rtp is not None:
            rtp.close()
        if encoder is not None:
            encoder.close()
        if capture is not None:
            capture.close()


def _send_audio(args: argparse.Namespace, stop_event: threading.Event) -> None:
    config = AudioConfig(
        codec=Codec(args.audio_codec),
        bitrate_kbps=64 if args.audio_codec == "pcmu" else args.audio_bitrate,
        channels=1 if args.audio_codec == "pcmu" else args.channels,
    )
    capture: MicrophoneCapture | None = None
    encoder: AudioEncoder | None = None
    rtp: RTPSender | None = None
    rtcp: RTCPSender | None = None
    sent_packets = 0
    try:
        capture = MicrophoneCapture(
            sample_rate=48_000,
            channels=args.channels if config.codec == Codec.OPUS else 1,
            block_duration_ms=20,
            device=args.audio_device,
        )
        encoder = AudioEncoder(config)
        rtp = RTPSender(
            args.host,
            args.audio_port,
            config.codec,
            max_datagram_size=args.max_datagram_size,
        )
        rtcp = RTCPSender(
            args.host,
            args.audio_port + 1,
            rtp.ssrc,
            clock_rate=config.sample_rate_hz,
            interval=args.rtcp_interval,
        )
        rtcp.start()
        LOG.info(
            "Audio stream started: %s %d channel(s) -> %s:%d (PT=%d, SSRC=%08x)",
            config.codec.value,
            config.channels,
            args.host,
            args.audio_port,
            rtp.payload_type,
            rtp.ssrc,
        )

        while not stop_event.is_set():
            frame = capture.read(timeout=0.25)
            if frame is None:
                if capture.callback_error:
                    LOG.warning("Microphone callback: %s", capture.callback_error)
                continue
            for encoded in encoder.encode(frame):
                if config.codec == Codec.OPUS:
                    payloads = packetize_packet(
                        encoded.data,
                        args.max_datagram_size - 12,
                    )
                else:
                    payloads = packetize_audio(
                        encoded.data,
                        args.max_datagram_size - 12,
                    )
                packets = rtp.send_packets(
                    ((item.payload, item.marker) for item in payloads),
                    encoded.timestamp,
                )
                for packet in packets:
                    rtcp.record_packet(packet)
                sent_packets += len(packets)

        for encoded in encoder.flush():
            if config.codec == Codec.OPUS:
                payloads = packetize_packet(encoded.data, args.max_datagram_size - 12)
            else:
                payloads = packetize_audio(encoded.data, args.max_datagram_size - 12)
            packets = rtp.send_packets(
                ((item.payload, item.marker) for item in payloads),
                encoded.timestamp,
            )
            for packet in packets:
                rtcp.record_packet(packet)
            sent_packets += len(packets)
        LOG.info(
            "Audio stopped: %d RTP packets; microphone dropped %d blocks",
            sent_packets,
            capture.dropped_blocks,
        )
    finally:
        if rtcp is not None:
            rtcp.close()
        if rtp is not None:
            rtp.close()
        if encoder is not None:
            encoder.close()
        if capture is not None:
            capture.close()


def _run_worker(
    name: str,
    target: Any,
    args: argparse.Namespace,
    stop_event: threading.Event,
    errors: list[BaseException],
    errors_lock: threading.Lock,
) -> None:
    try:
        target(args, stop_event)
    except BaseException as exc:
        with errors_lock:
            errors.append(exc)
        LOG.exception("%s sender failed", name)
        stop_event.set()


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point. Returns a process exit status."""
    parser = build_parser()
    args = parser.parse_args(argv)
    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    if args.list_audio_devices:
        try:
            for device in MicrophoneCapture.list_devices():
                print(
                    f"{device['index']:>3}: {device['name']} "
                    f"({device['max_input_channels']} input channels)"
                )
            return 0
        except Exception as exc:
            parser.error(str(exc))

    if args.video_port >= 65535 or args.audio_port >= 65535:
        parser.error("RTP ports must leave room for the RTCP port (RTP + 1)")
    if (
        args.video_port == args.audio_port
        or args.video_port + 1 == args.audio_port
        or args.audio_port + 1 == args.video_port
    ):
        parser.error("Video and audio RTP/RTCP ports must not overlap")
    if args.max_datagram_size <= 13 or args.max_datagram_size > 65_507:
        parser.error("--max-datagram-size must be between 14 and 65507")
    if args.rtcp_interval <= 0:
        parser.error("--rtcp-interval must be positive")

    stop_event = threading.Event()

    def request_stop(signum: int, frame: Any) -> None:
        del frame
        LOG.info("Received signal %s; stopping sender...", signum)
        stop_event.set()

    previous_sigint = signal.signal(signal.SIGINT, request_stop)
    previous_sigterm = signal.signal(signal.SIGTERM, request_stop)
    errors: list[BaseException] = []
    errors_lock = threading.Lock()
    workers: list[threading.Thread] = []
    try:
        if args.media in ("video", "both"):
            workers.append(
                threading.Thread(
                    target=_run_worker,
                    args=("Video", _send_video, args, stop_event, errors, errors_lock),
                    name="rtp-video-sender",
                    daemon=True,
                )
            )
        if args.media in ("audio", "both"):
            workers.append(
                threading.Thread(
                    target=_run_worker,
                    args=("Audio", _send_audio, args, stop_event, errors, errors_lock),
                    name="rtp-audio-sender",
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
        signal.signal(signal.SIGINT, previous_sigint)
        signal.signal(signal.SIGTERM, previous_sigterm)

    if errors:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())


__all__ = ["build_parser", "main"]
