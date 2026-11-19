"""Thread-safe RTP receiver performance statistics.

Call :meth:`record_packet` for each accepted RTP packet and the optional frame
and buffer methods from the playback path. Interarrival jitter uses the RFC
3550 estimator. Throughput counts serialized RTP bytes (not UDP/IP overhead).
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from rtp_live_streaming.common.rtp_packet import RTPPacket


@dataclass(frozen=True, slots=True)
class StreamStats:
    """Performance snapshot for one RTP synchronization source."""

    ssrc: int
    packets_received: int
    payload_bytes_received: int
    wire_bytes_received: int
    packets_lost: int
    packets_reordered: int
    packets_duplicate: int
    packet_loss_rate: float
    interarrival_jitter: float
    interarrival_jitter_ms: float
    throughput_bps: float
    packet_rate_pps: float
    average_packet_size: float
    first_packet_time: float | None
    last_packet_time: float | None


@dataclass(frozen=True, slots=True)
class ReceiverStats:
    """Immutable aggregate snapshot of receiver-side measurements."""

    packets_received: int
    payload_bytes_received: int
    wire_bytes_received: int
    packets_lost: int
    packets_reordered: int
    packets_duplicate: int
    packet_loss_rate: float
    interarrival_jitter: float
    interarrival_jitter_ms: float
    throughput_bps: float
    packet_rate_pps: float
    average_packet_size: float
    frames_decoded: int
    buffer_underflows: int
    buffer_occupancy: int
    peak_buffer_occupancy: int
    active_sources: int
    streams: dict[int, StreamStats] = field(default_factory=dict)


@dataclass(slots=True)
class _StreamState:
    clock_rate: int
    packets_received: int = 0
    payload_bytes: int = 0
    wire_bytes: int = 0
    packets_lost: int = 0
    reordered: int = 0
    duplicate: int = 0
    highest_extended_sequence: int | None = None
    seen_sequences: set[int] = field(default_factory=set)
    missing_sequences: set[int] = field(default_factory=set)
    transit: int | None = None
    jitter: float = 0.0
    first_arrival: float | None = None
    last_arrival: float | None = None


class ReceiverStatistics:
    """Collect RTP, decoding and jitter-buffer metrics.

    Args:
        clock_rate: Default RTP clock rate (90 kHz for video, commonly
            48 kHz for Opus). Override it per packet when needed.
        history_size: Number of extended sequence numbers retained for
            duplicate detection and correction of late-arriving packets.

    Packet loss rate is a fraction: ``0.01`` means one percent. Jitter is
    available in RTP timestamp units and milliseconds.
    """

    def __init__(self, clock_rate: int = 90_000, *, history_size: int = 8192) -> None:
        self._validate_positive(clock_rate, "clock_rate")
        self._validate_positive(history_size, "history_size")
        self.clock_rate = clock_rate
        self.history_size = history_size
        self._streams: dict[int, _StreamState] = {}
        self._frames_decoded = 0
        self._buffer_underflows = 0
        self._buffer_occupancy = 0
        self._peak_buffer_occupancy = 0
        self._lock = threading.RLock()

    def record_packet(
        self,
        packet: RTPPacket,
        arrival_time: float | None = None,
        *,
        wire_size: int | None = None,
        clock_rate: int | None = None,
    ) -> None:
        """Record an RTP packet; arrival times must use a monotonic clock."""
        arrived = time.monotonic() if arrival_time is None else float(arrival_time)
        size = len(packet.to_bytes()) if wire_size is None else wire_size
        rate = self.clock_rate if clock_rate is None else clock_rate
        if isinstance(size, bool) or not isinstance(size, int) or size < 0:
            raise ValueError("wire_size must be a non-negative integer")
        self._validate_positive(rate, "clock_rate")

        with self._lock:
            state = self._streams.get(packet.ssrc)
            if state is None:
                state = self._streams[packet.ssrc] = _StreamState(clock_rate=rate)
            elif state.clock_rate != rate:
                # A codec clock-rate change invalidates the transit baseline.
                state.clock_rate, state.transit, state.jitter = rate, None, 0.0

            sequence = packet.sequence_number
            highest = state.highest_extended_sequence
            if highest is None:
                extended = sequence
                state.highest_extended_sequence = extended
            else:
                extended = (highest & ~0xFFFF) | sequence
                if extended - highest > 0x8000:
                    extended -= 0x10000
                elif highest - extended > 0x8000:
                    extended += 0x10000
                if extended in state.seen_sequences:
                    state.duplicate += 1
                    return
                if extended < highest:
                    state.reordered += 1
                    if extended in state.missing_sequences:
                        state.missing_sequences.remove(extended)
                        state.packets_lost = max(0, state.packets_lost - 1)
                elif extended > highest:
                    newly_missing = range(highest + 1, extended)
                    state.missing_sequences.update(newly_missing)
                    state.packets_lost += extended - highest - 1
                    state.highest_extended_sequence = extended

            state.seen_sequences.add(extended)
            if len(state.seen_sequences) > self.history_size:
                cutoff = (state.highest_extended_sequence or 0) - self.history_size
                state.seen_sequences = {
                    value for value in state.seen_sequences if value >= cutoff
                }
                state.missing_sequences = {
                    value for value in state.missing_sequences if value >= cutoff
                }

            state.packets_received += 1
            state.payload_bytes += len(packet.payload)
            state.wire_bytes += size
            if state.first_arrival is None:
                state.first_arrival = arrived
            state.last_arrival = arrived

            # RFC 3550: transit = arrival - RTP timestamp; J += (|D|-J)/16.
            transit = int(arrived * rate) - packet.timestamp
            if state.transit is not None:
                difference = abs(transit - state.transit)
                state.jitter += (difference - state.jitter) / 16.0
            state.transit = transit

    def record_frame(self, count: int = 1) -> None:
        """Increment successfully decoded frames."""
        self._validate_non_negative(count, "count")
        with self._lock:
            self._frames_decoded += count

    def record_buffer_underflow(self, count: int = 1) -> None:
        """Increment jitter/playout buffer underflow events."""
        self._validate_non_negative(count, "count")
        with self._lock:
            self._buffer_underflows += count

    def set_buffer_occupancy(self, packets: int) -> None:
        """Set current jitter-buffer occupancy, measured in packets."""
        self._validate_non_negative(packets, "packets")
        with self._lock:
            self._buffer_occupancy = packets
            self._peak_buffer_occupancy = max(self._peak_buffer_occupancy, packets)

    @property
    def stats(self) -> ReceiverStats:
        """Return an immutable, thread-safe aggregate snapshot."""
        with self._lock:
            streams = {
                ssrc: self._snapshot_stream(ssrc, state)
                for ssrc, state in self._streams.items()
            }
            received = sum(s.packets_received for s in streams.values())
            payload_bytes = sum(s.payload_bytes_received for s in streams.values())
            wire_bytes = sum(s.wire_bytes_received for s in streams.values())
            lost = sum(s.packets_lost for s in streams.values())
            reordered = sum(s.packets_reordered for s in streams.values())
            duplicate = sum(s.packets_duplicate for s in streams.values())
            duration = max(
                (
                    s.last_packet_time - s.first_packet_time
                    for s in streams.values()
                    if s.first_packet_time is not None
                    and s.last_packet_time is not None
                ),
                default=0.0,
            )
            jitter = [s.interarrival_jitter for s in streams.values()]
            jitter_ms = [s.interarrival_jitter_ms for s in streams.values()]
            return ReceiverStats(
                packets_received=received,
                payload_bytes_received=payload_bytes,
                wire_bytes_received=wire_bytes,
                packets_lost=lost,
                packets_reordered=reordered,
                packets_duplicate=duplicate,
                packet_loss_rate=lost / (received + lost) if received + lost else 0.0,
                interarrival_jitter=sum(jitter) / len(jitter) if jitter else 0.0,
                interarrival_jitter_ms=sum(jitter_ms) / len(jitter_ms)
                if jitter_ms
                else 0.0,
                throughput_bps=wire_bytes * 8 / duration if duration > 0 else 0.0,
                packet_rate_pps=received / duration if duration > 0 else 0.0,
                average_packet_size=wire_bytes / received if received else 0.0,
                frames_decoded=self._frames_decoded,
                buffer_underflows=self._buffer_underflows,
                buffer_occupancy=self._buffer_occupancy,
                peak_buffer_occupancy=self._peak_buffer_occupancy,
                active_sources=len(streams),
                streams=streams,
            )

    def snapshot(self) -> ReceiverStats:
        """Alias for :attr:`stats`."""
        return self.stats

    def stream_stats(self, ssrc: int) -> StreamStats | None:
        """Return a per-SSRC snapshot, or ``None`` for an unknown source."""
        with self._lock:
            state = self._streams.get(ssrc)
            return None if state is None else self._snapshot_stream(ssrc, state)

    def reset(self) -> None:
        """Clear all measurements."""
        with self._lock:
            self._streams.clear()
            self._frames_decoded = self._buffer_underflows = 0
            self._buffer_occupancy = self._peak_buffer_occupancy = 0

    @staticmethod
    def _snapshot_stream(ssrc: int, state: _StreamState) -> StreamStats:
        duration = (
            state.last_arrival - state.first_arrival
            if state.first_arrival is not None and state.last_arrival is not None
            else 0.0
        )
        received, lost = state.packets_received, state.packets_lost
        return StreamStats(
            ssrc=ssrc,
            packets_received=received,
            payload_bytes_received=state.payload_bytes,
            wire_bytes_received=state.wire_bytes,
            packets_lost=lost,
            packets_reordered=state.reordered,
            packets_duplicate=state.duplicate,
            packet_loss_rate=lost / (received + lost) if received + lost else 0.0,
            interarrival_jitter=state.jitter,
            interarrival_jitter_ms=state.jitter * 1000.0 / state.clock_rate,
            throughput_bps=state.wire_bytes * 8 / duration if duration > 0 else 0.0,
            packet_rate_pps=received / duration if duration > 0 else 0.0,
            average_packet_size=state.wire_bytes / received if received else 0.0,
            first_packet_time=state.first_arrival,
            last_packet_time=state.last_arrival,
        )

    @staticmethod
    def _validate_positive(value: int, name: str) -> None:
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise ValueError(f"{name} must be a positive integer")

    @staticmethod
    def _validate_non_negative(value: int, name: str) -> None:
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ValueError(f"{name} must be a non-negative integer")


ReceiverStatsCollector = ReceiverStatistics

__all__ = [
    "ReceiverStatistics",
    "ReceiverStatsCollector",
    "ReceiverStats",
    "StreamStats",
]
