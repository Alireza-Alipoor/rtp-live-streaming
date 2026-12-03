# RTP Live Streaming

A Python-based real-time audio/video streaming project built around **RTP over UDP**. The project is intended for an Advanced Computer Networks course and focuses on the transport and control mechanisms that make low-latency media streaming work: RTP packet construction, sequence numbers, timestamps, payload types, RTCP reports, packet ordering, jitter buffering, and network-condition experiments.

The implementation uses PyAV/FFmpeg for media encoding and decoding while keeping RTP packetization, UDP transport, RTCP handling, and receiver-side buffering in the Python codebase.

> **Project status:** The sender and receiver CLIs support H.264/VP8 video, including runtime video encoding changes through the TCP control channel. The sender's `--interactive-encoding` option exposes bitrate, resolution, frame-rate, and codec changes while RTP continues over the same UDP session.

## Features

### Implemented in the current source

- Webcam video capture and microphone audio capture.
- Video encoding with H.264 and VP8 encoder selection in the sender.
- Audio encoding with Opus and PCMU.
- Separate RTP streams for audio and video, each with its own SSRC.
- RTP transmission over UDP.
- RTP packetization/depacketization modules for H.264, VP8, Opus, and PCMU.
- RTCP sender and receiver components using separate RTCP ports.
- Receiver-side packet ordering and configurable jitter buffering.
- Receiver statistics, including packet loss, interarrival jitter, packet rate, and throughput.
- CLI options for media selection, codec selection, video settings, audio settings, and receiver buffer configuration.
- Linux `tc/netem` scripts for introducing delay, jitter, packet loss, and bandwidth limits.

### Current integration limitations

- Runtime video changes require the receiver control server to be reachable over TCP (default port `6000`).
- The webcam is opened at 1280×720 and 30 fps; the encoder scales and drops frames to meet the active output configuration. The camera must support the requested capture mode.
- Runtime audio reconfiguration is not yet exposed by the CLI.
- Capture currently targets live webcam and microphone devices; file-based capture is not exposed by the current CLI.
- Audio playback requires the optional `sounddevice` dependency. The receiver can still receive and decode audio without playing it by using `--no-audio-playback`.

## Architecture

Audio and video are transmitted as **independent RTP streams**. Each stream has its own RTP port, RTCP port, payload type, timestamp clock, and SSRC.

```text
                         SENDER
       ┌─────────────────────────────────────────┐
       │                                         │
       │  Webcam ──> Video Encoder ──> Packetizer│
       │                                │        │
       │                                v        │
       │                         RTP over UDP    │
       │                                         │
       │  Microphone -> Audio Encoder -> Packetizer
       │                                │        │
       │                                v        │
       │                         RTP over UDP    │
       │                                         │
       │       RTCP Sender (per media stream)    │
       └─────────────────────────────────────────┘
                          │
                     UDP network
                          │
       ┌─────────────────────────────────────────┐
       │                RECEIVER                  │
       │                                         │
       │  RTP/UDP -> Jitter Buffer -> Depacketizer│
       │                              -> Decoder │
       │                              -> Player  │
       │                                         │
       │  RTP/UDP -> Jitter Buffer -> Depacketizer│
       │                              -> Decoder │
       │                              -> Audio   │
       │                                         │
       │       RTCP Receiver (per media stream)  │
       └─────────────────────────────────────────┘

             Separate control/negotiation modules
```

### Default port mapping

| Stream | RTP | RTCP |
|---|---:|---:|
| Video | `5004/UDP` | `5005/UDP` |
| Audio | `5006/UDP` | `5007/UDP` |

The sender and receiver defaults are designed to match. If you change a media port on one side, use the same RTP port on the other side. The RTCP port is the corresponding RTP port plus one.

## Project layout

```text
.
├── pyproject.toml
├── uv.lock
├── scripts/
│   ├── netem_bandwidth.sh
│   ├── netem_delay.sh
│   ├── netem_jitter.sh
│   └── netem_loss.sh
├── src/
│   └── rtp_live_streaming/
│       ├── cli/
│       │   ├── receiver.py
│       │   └── sender.py
│       ├── common/
│       │   ├── clock.py
│       │   ├── config.py
│       │   ├── payload_types.py
│       │   ├── rtcp.py
│       │   └── rtp_packet.py
│       ├── control/
│       │   ├── control_client.py
│       │   ├── control_server.py
│       │   ├── messages.py
│       │   └── negotiation.py
│       ├── receiver/
│       │   ├── decoding/
│       │   ├── depacketization/
│       │   ├── jitter_buffer.py
│       │   ├── player.py
│       │   ├── rtcp_receiver.py
│       │   ├── rtp_receiver.py
│       │   └── stats.py
│       └── sender/
│           ├── capture/
│           ├── encoding/
│           ├── packetization/
│           ├── rtcp_sender.py
│           └── rtp_sender.py
└── tests/
    ├── integration/
    └── unit/
```

## Runtime video encoding changes

Start the receiver first, then start the sender with `--interactive-encoding`. Both sides must be able to reach the receiver's TCP control port (default `6000`). The video RTP/RTCP ports remain open throughout a change.

Receiver:

```bash
uv run python -m rtp_live_streaming.cli.receiver --media video --video-codec h264
```

Sender:

```bash
uv run python -m rtp_live_streaming.cli.sender --media video --video-codec h264 --interactive-encoding
```

At the `encoding>` prompt, enter one or more `key=value` settings:

```text
encoding> bitrate=2000
encoding> width=640 height=480 fps=15
encoding> codec=vp8 bitrate=1000
encoding> codec=h264 width=1280 height=720 fps=30 bitrate=4000
```

Supported values are video bitrates `500`, `1000`, `2000`, and `4000` kbps; resolutions `640x480` and `1280x720`; frame rates `15` and `30`; and codecs `h264` and `vp8`. Use `quit` to stop the sender. The receiver acknowledges each configuration before the sender flushes old encoder output and changes the outgoing payload type. The RTP sender retains its SSRC and sequence-number state.

The control port can be changed with `--control-port` on both commands. The receiver's control server listens on the receiver's `--bind-host` interface.

## Requirements

- Python version supported by `pyproject.toml`.
- [`uv`](https://docs.astral.sh/uv/) for environment and dependency management.
- A webcam for video capture.
- A microphone for audio capture.
- FFmpeg libraries supported by the installed PyAV build.
- On Linux, working webcam access through V4L2 and working audio input/output through ALSA, PulseAudio, or PipeWire.
- PortAudio for `sounddevice` audio capture/playback.
- `iproute2` (`tc`) for the network emulation scripts.
- Wireshark for packet inspection and RTP stream analysis.

The project imports PyAV, NumPy, and `sounddevice` where required. Check `pyproject.toml` for the authoritative dependency list.

## Installation

Clone the repository and enter its directory:

```bash
git clone https://github.com/Alireza-Alipoor/rtp-live-streaming
cd rtp-live-streaming
```

Create the virtual environment and install the project dependencies:

```bash
uv sync
```

If the optional audio dependencies are not already declared in the project configuration, add them with:

```bash
uv add av numpy sounddevice
```

On Ubuntu/Debian, the system packages commonly needed for audio device access and network emulation are:

```bash
sudo apt update
sudo apt install ffmpeg libportaudio2 portaudio19-dev alsa-utils iproute2 wireshark
```

Package requirements can vary by distribution and by how PyAV was installed. A system FFmpeg installation does not replace the Python `av` package.

## Running the application

Run the commands from the repository root. The examples use Python's module execution mode, so the `src` package layout is respected when the project is installed in the environment.

### 1. Start the receiver

On the receiving machine:

```bash
uv run python -m rtp_live_streaming.cli.receiver
```

The receiver binds to `0.0.0.0` and listens for both audio and video by default. It displays the video and plays audio when the required playback dependencies and devices are available.

To inspect all receiver options:

```bash
uv run python -m rtp_live_streaming.cli.receiver --help
```

Useful options:

| Option | Description | Default |
|---|---|---|
| `--bind-host` | Local address to bind (`--host` is an alias) | `0.0.0.0` |
| `--media` | `video`, `audio`, or `both` | `both` |
| `--video-port` | Video RTP port | `5004` |
| `--audio-port` | Audio RTP port | `5006` |
| `--video-codec` | `h264` or `vp8` | `h264` |
| `--audio-codec` | `opus` or `pcmu` | `opus` |
| `--channels` | Audio channel count: `1` or `2` | `1` |
| `--jitter-buffer` | Receiver jitter-buffer duration in milliseconds | `100` |
| `--no-video-display` | Decode video without opening a display window | Disabled |
| `--no-audio-playback` | Receive/decode audio without sending it to speakers | Disabled |
| `--stats-interval` | Statistics logging interval in seconds | `2` |

The receiver validates the configured jitter-buffer duration against the values supported by the project configuration. Use `--help` to see the accepted values.

### 2. Start the sender

On the sending machine:

```bash
uv run python -m rtp_live_streaming.cli.sender --host <RECEIVER_IP>
```

For example, when sender and receiver run on the same machine:

```bash
uv run python -m rtp_live_streaming.cli.sender --host 127.0.0.1
```

The sender captures webcam and microphone input and sends both streams by default.

To inspect all sender options:

```bash
uv run python -m rtp_live_streaming.cli.sender --help
```

Useful options:

| Option | Description | Default |
|---|---|---|
| `--host` | Receiver IP address | `127.0.0.1` |
| `--media` | `video`, `audio`, or `both` | `both` |
| `--video-port` | Destination video RTP port | `5004` |
| `--audio-port` | Destination audio RTP port | `5006` |
| `--video-device` | Webcam device (Linux example: `/dev/video0`) | System/default device |
| `--audio-device` | PortAudio microphone device index | System/default device |
| `--width`, `--height` | Requested video dimensions | `1280`, `720` |
| `--fps` | Requested frame rate: `15` or `30` | `30` |
| `--video-codec` | `h264` or `vp8` | `h264` |
| `--video-bitrate` | Video bitrate in kbit/s: `500`, `1000`, `2000`, `4000` | `1000` |
| `--audio-codec` | `opus` or `pcmu` | `opus` |
| `--audio-bitrate` | Audio bitrate in kbit/s: `32`, `64`, `128` | `64` |
| `--channels` | Audio channel count: `1` or `2` | `1` |
| `--max-datagram-size` | Maximum RTP UDP datagram size | `1200` |
| `--rtcp-interval` | RTCP reporting interval in seconds | `5` |
| `--list-audio-devices` | List available microphone devices and exit | — |

For the current end-to-end receiver, use H.264 video:

```bash
uv run python -m rtp_live_streaming.cli.sender \
  --host <RECEIVER_IP> \
  --video-codec h264 \
  --audio-codec opus
```

To send video only:

```bash
uv run python -m rtp_live_streaming.cli.sender \
  --host <RECEIVER_IP> \
  --media video
```

To send audio only:

```bash
uv run python -m rtp_live_streaming.cli.sender \
  --host <RECEIVER_IP> \
  --media audio
```

To list microphone devices:

```bash
uv run python -m rtp_live_streaming.cli.sender --list-audio-devices
```

Press `Ctrl+C` to stop the sender or receiver cleanly.

### Running on two machines

1. Start the receiver and ensure its UDP ports are allowed by the host firewall.
2. Start the sender with `--host` set to the receiver's reachable IP address.
3. Ensure both sides use matching RTP ports and codec settings.
4. Capture traffic on the relevant network interface if you plan to inspect RTP/RTCP in Wireshark.

For a local loopback test, use `127.0.0.1`. For two separate machines, do not use loopback; use the receiver's LAN or otherwise reachable IP address.

## Network emulation with `tc/netem`

The scripts in `scripts/` are intended to introduce network impairments for controlled experiments:

- `netem_delay.sh` — artificial network delay.
- `netem_jitter.sh` — variation in packet delay.
- `netem_loss.sh` — packet loss.
- `netem_bandwidth.sh` — bandwidth limitation.

Linux traffic control generally requires root privileges. Inspect each script's usage before running it:

```bash
bash scripts/netem_delay.sh --help
bash scripts/netem_jitter.sh --help
bash scripts/netem_loss.sh --help
bash scripts/netem_bandwidth.sh --help
```

If a script does not implement a `--help` option, open it and check its variables, interface selection, and expected arguments before execution. Apply network emulation to the correct interface; applying `tc` to the wrong interface can affect unrelated traffic. Remove the configured qdisc after each experiment using the cleanup method documented in the relevant script.

Suggested experiment values from the assignment:

| Experiment | Values |
|---|---|
| Added delay | `50 ms`, `100 ms`, `200 ms` |
| Jitter | `10 ms`, `30 ms`, `50 ms` |
| Packet loss | `1%`, `2%`, `5%` |
| Bandwidth limit | `1 Mbps`, `2 Mbps`, `5 Mbps` |
| Jitter-buffer duration | `20 ms`, `50 ms`, `100 ms`, `200 ms`, `500 ms` |

Run one impairment scenario at a time, record the exact settings, and compare the results against a baseline without artificial impairment.

## Wireshark analysis

Capture traffic on the sender, receiver, or a network point between them. The default UDP ports are:

- Video RTP: `5004`
- Video RTCP: `5005`
- Audio RTP: `5006`
- Audio RTCP: `5007`

Useful Wireshark display filters:

```text
udp.port == 5004 || udp.port == 5005 ||
udp.port == 5006 || udp.port == 5007
```

If Wireshark does not automatically identify a stream as RTP, use **Analyze → Decode As…** and configure the relevant UDP ports as RTP where appropriate.

Inspect at least:

- RTP sequence number and timestamp progression.
- SSRC and payload type for each stream.
- RTP packet sizes and packet rate.
- RTCP Sender Reports and Receiver Reports.
- Packet loss, out-of-order delivery, and interarrival jitter.
- Changes in traffic volume when encoding bitrate changes.
- Differences in RTP payload format between codecs.

Use Wireshark's **Telephony → RTP → RTP Streams** and **RTP Stream Analysis** features when available.

## Tests

Run the test suite with:

```bash
uv run pytest
```

Run unit and integration tests separately:

```bash
uv run pytest tests/unit
uv run pytest tests/integration
```

Some integration tests may require local UDP sockets or media-related system resources. Check the test module requirements if a test depends on a webcam, microphone, audio backend, or specific network setup.

## Performance measurements

The project and assignment focus on measuring the behavior of real-time media delivery. Record at least the following metrics during experiments:

| Metric | Meaning |
|---|---|
| End-to-end latency | Time from media capture at the sender to playback at the receiver |
| Packet loss rate | Percentage of RTP packets not received |
| Interarrival jitter | Variation in RTP packet arrival spacing |
| Throughput | Amount of data delivered per unit of time |
| RTP packet rate | Number of RTP packets received per second |
| Buffer occupancy | Amount of media currently held by the jitter buffer |
| Buffer underflow | Number of times the receiver cannot provide media in time |
| Video frame rate | Actual decoded/displayed frame rate |
| Encoding bitrate | Bitrate produced by the encoder |
| CPU utilization | Processing cost on sender and receiver |

For meaningful comparisons, record the codec, bitrate, resolution, frame rate, jitter-buffer size, network impairment, test duration, and machine specifications alongside each result.

## Development notes

- Keep audio and video as separate RTP streams. Do not assume they share a clock rate or sequence-number space.
- RTP sequence numbers identify packet order; RTP timestamps represent media sampling time.
- RTP does not guarantee delivery. UDP packet loss and reordering must be handled at the receiver.
- H.264 and VP8 use different RTP payload formats. Codec changes require the matching packetizer, payload-type mapping, depacketizer, and decoder.
- RTCP uses a separate UDP port in the current implementation.
- A larger jitter buffer can reduce playback disruption under jitter, but it also increases playout latency.
- The current CLI uses live capture devices. File input and a fully integrated dynamic codec-switching workflow remain future work.

## Project scope

The implementation is being developed against the Advanced Computer Networks assignment requirements:

1. Live video streaming using H.264 over RTP/UDP.
2. An independent live audio stream using Opus over RTP/UDP.
3. Dynamic encoding and codec changes coordinated between sender and receiver.
4. Receiver-side jitter-buffer configuration and evaluation.
5. RTP/RTCP inspection using Wireshark.
6. Network impairment experiments using Linux `tc/netem`.
7. Performance evaluation using latency, loss, jitter, throughput, packet rate, buffer behavior, frame rate, bitrate, and CPU utilization.

The README documents the current implementation separately from features that remain to be integrated, so that project capabilities are not confused with assignment targets.
