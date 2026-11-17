from fractions import Fraction
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from rtp_live_streaming.common.config import AudioConfig
from rtp_live_streaming.common.payload_types import Codec
from rtp_live_streaming.sender.encoding.audio_encoder import (
    OPUS_CLOCK_RATE,
    PCMU_CLOCK_RATE,
    AudioEncoder,
    AudioEncoderError,
    EncodedAudioPacket,
)


class FakeAudioFrame:
    def __init__(self, samples=960, sample_rate=48000, pts=None):
        self.samples = samples
        self.sample_rate = sample_rate
        self.pts = pts
        self.time_base = Fraction(1, sample_rate) if pts is not None else None


def make_packet(
    data=b"\x01", timestamp=0, samples=960, pts=None, dts=None, duration=None
):
    return SimpleNamespace(
        data=data,
        timestamp=timestamp,
        samples=samples,
        pts=pts,
        dts=dts,
        duration=duration,
        __bytes__=lambda self: data,
    )


class FakePacket:
    def __init__(self, data=b"\x01", pts=None, dts=None, duration=None, time_base=None):
        self._data = data
        self.pts = pts
        self.dts = dts
        self.duration = duration
        self.time_base = time_base

    def __bytes__(self):
        return self._data


def make_fake_av():
    fake_av = SimpleNamespace()
    fake_av.AudioFrame = FakeAudioFrame
    fake_av.CodecContext = SimpleNamespace(create=MagicMock())
    fake_av.AudioResampler = MagicMock()
    return fake_av


def install_fake_av(monkeypatch, fake_av=None):
    import rtp_live_streaming.sender.encoding.audio_encoder as module

    if fake_av is None:
        fake_av = make_fake_av()

    monkeypatch.setattr(
        module.AudioEncoder, "_import_av", staticmethod(lambda: fake_av)
    )
    return fake_av


def make_encoder(monkeypatch, config=None, options=None):
    fake_av = install_fake_av(monkeypatch)
    encoder = AudioEncoder(config=config, options=options)
    return encoder, fake_av


def test_encoded_packet_valid():
    packet = EncodedAudioPacket(data=b"\x01", timestamp=0, samples=960)
    assert packet.data == b"\x01"
    assert packet.timestamp == 0
    assert packet.samples == 960


@pytest.mark.parametrize("bad", [b"", None, "abc", 123])
def test_encoded_packet_invalid_data_raises(bad):
    with pytest.raises((TypeError, ValueError)):
        EncodedAudioPacket(data=bad, timestamp=0, samples=960)


@pytest.mark.parametrize("bad", [-1, 0x100000000, True])
def test_encoded_packet_invalid_timestamp_raises(bad):
    with pytest.raises(ValueError):
        EncodedAudioPacket(data=b"\x01", timestamp=bad, samples=960)


@pytest.mark.parametrize("bad", [0, -1, True])
def test_encoded_packet_invalid_samples_raises(bad):
    with pytest.raises(ValueError):
        EncodedAudioPacket(data=b"\x01", timestamp=0, samples=bad)


def test_encoded_packet_optional_fields():
    packet = EncodedAudioPacket(
        data=b"\x01", timestamp=0, samples=960, pts=1, dts=2, duration=3
    )
    assert packet.pts == 1
    assert packet.dts == 2
    assert packet.duration == 3


def test_constructor_default_config(monkeypatch):
    encoder, _ = make_encoder(monkeypatch)
    assert isinstance(encoder.config, AudioConfig)


def test_constructor_invalid_config_raises(monkeypatch):
    install_fake_av(monkeypatch)
    with pytest.raises(TypeError):
        AudioEncoder(config="not config")


def test_constructor_pyav_missing_raises(monkeypatch):
    import rtp_live_streaming.sender.encoding.audio_encoder as module

    def missing():
        raise AudioEncoderError("PyAV is required")

    monkeypatch.setattr(module.AudioEncoder, "_import_av", staticmethod(missing))
    with pytest.raises(AudioEncoderError):
        AudioEncoder()


def test_constructor_codec_context_creation_failure_raises(monkeypatch):
    fake_av = make_fake_av()
    fake_av.CodecContext.create = MagicMock(side_effect=RuntimeError("boom"))
    install_fake_av(monkeypatch, fake_av)
    with pytest.raises(AudioEncoderError):
        AudioEncoder()


def test_constructor_resampler_failure_raises(monkeypatch):
    fake_av = make_fake_av()
    fake_av.AudioResampler = MagicMock(side_effect=RuntimeError("boom"))
    install_fake_av(monkeypatch, fake_av)
    with pytest.raises(AudioEncoderError):
        AudioEncoder()


def test_properties(monkeypatch):
    config = AudioConfig(codec=Codec.OPUS)
    encoder, _ = make_encoder(monkeypatch, config=config)
    assert encoder.codec == Codec.OPUS
    assert encoder.sample_rate == config.sample_rate_hz
    assert encoder.channels == config.channels
    assert encoder.is_closed is False


def test_codec_options_opus_defaults(monkeypatch):
    encoder, _ = make_encoder(monkeypatch, config=AudioConfig(codec=Codec.OPUS))
    options = encoder._codec_options()
    assert options["application"] == "audio"
    assert options["frame_duration"] == "20"


def test_codec_options_pcmu_no_defaults(monkeypatch):
    encoder, _ = make_encoder(monkeypatch, config=AudioConfig(codec=Codec.PCMU))
    assert encoder._codec_options() == {}


def test_codec_options_user_overrides(monkeypatch):
    encoder, _ = make_encoder(
        monkeypatch,
        config=AudioConfig(codec=Codec.OPUS),
        options={"frame_duration": "10"},
    )
    assert encoder._codec_options()["frame_duration"] == "10"


def test_create_pipeline_opus(monkeypatch):
    fake_av = make_fake_av()
    install_fake_av(monkeypatch, fake_av)
    AudioEncoder(config=AudioConfig(codec=Codec.OPUS))
    context = fake_av.CodecContext.create.return_value
    assert context.sample_rate == 48000
    assert context.format == "flt"
    context.open.assert_called_once()


def test_create_pipeline_pcmu(monkeypatch):
    fake_av = make_fake_av()
    install_fake_av(monkeypatch, fake_av)
    AudioEncoder(config=AudioConfig(codec=Codec.PCMU))
    context = fake_av.CodecContext.create.return_value
    assert context.format == "s16"
    assert (
        context.bit_rate == 64000
        or context.bit_rate == AudioConfig(codec=Codec.PCMU).bitrate_kbps * 1000
    )


def test_prepare_input_sets_pts_when_missing(monkeypatch):
    encoder, _ = make_encoder(monkeypatch)
    frame = FakeAudioFrame(pts=None)
    encoder._prepare_input(frame)
    assert frame.pts == 0
    assert frame.time_base == Fraction(1, frame.sample_rate)


def test_prepare_input_preserves_existing_pts(monkeypatch):
    encoder, _ = make_encoder(monkeypatch)
    frame = FakeAudioFrame(pts=100)
    encoder._prepare_input(frame)
    assert frame.pts == 100


def test_prepare_input_invalid_type_raises(monkeypatch):
    encoder, _ = make_encoder(monkeypatch)
    with pytest.raises(TypeError):
        encoder._prepare_input("not a frame")


def test_prepare_input_invalid_sample_rate_raises(monkeypatch):
    encoder, _ = make_encoder(monkeypatch)
    frame = FakeAudioFrame(sample_rate=0)
    with pytest.raises(AudioEncoderError):
        encoder._prepare_input(frame)


def test_prepare_input_when_closed_raises(monkeypatch):
    encoder, _ = make_encoder(monkeypatch)
    encoder._closed = True
    with pytest.raises(AudioEncoderError):
        encoder._prepare_input(FakeAudioFrame())


def test_prepare_input_when_flushed_raises(monkeypatch):
    encoder, _ = make_encoder(monkeypatch)
    encoder._flushed = True
    with pytest.raises(AudioEncoderError):
        encoder._prepare_input(FakeAudioFrame())


def test_packet_sample_count_from_duration(monkeypatch):
    encoder, _ = make_encoder(monkeypatch)
    encoder._context.time_base = Fraction(1, 48000)
    packet = FakePacket(duration=960, time_base=Fraction(1, 48000))
    assert encoder._packet_sample_count(packet, b"\x00") == 960


def test_packet_sample_count_pcmu_fallback(monkeypatch):
    encoder, _ = make_encoder(monkeypatch, config=AudioConfig(codec=Codec.PCMU))
    packet = FakePacket(duration=None)
    assert encoder._packet_sample_count(packet, b"\x00" * 160) == 160


def test_packet_sample_count_opus_fallback(monkeypatch):
    encoder, _ = make_encoder(monkeypatch, config=AudioConfig(codec=Codec.OPUS))
    encoder._context.frame_size = 960
    packet = FakePacket(duration=None)
    assert encoder._packet_sample_count(packet, b"\x00") == 960


def test_packet_sample_count_opus_default_frame_size(monkeypatch):
    encoder, _ = make_encoder(monkeypatch, config=AudioConfig(codec=Codec.OPUS))
    encoder._context.frame_size = 0
    packet = FakePacket(duration=None)
    assert encoder._packet_sample_count(packet, b"\x00") == 960


def test_convert_packets_with_pts(monkeypatch):
    encoder, _ = make_encoder(monkeypatch)
    encoder._context.time_base = Fraction(1, 48000)
    packet = FakePacket(
        data=b"\x01\x02", pts=960, duration=960, time_base=Fraction(1, 48000)
    )
    result = encoder._convert_packets([packet])
    assert len(result) == 1
    assert result[0].timestamp == 960
    assert result[0].samples == 960
    assert result[0].data == b"\x01\x02"


def test_convert_packets_without_pts(monkeypatch):
    encoder, _ = make_encoder(monkeypatch)
    encoder._context.time_base = Fraction(1, 48000)
    packet = FakePacket(data=b"\x01", pts=None, duration=960)
    result = encoder._convert_packets([packet])
    assert result[0].timestamp == 0


def test_convert_packets_empty_data_skipped(monkeypatch):
    encoder, _ = make_encoder(monkeypatch)
    packet = FakePacket(data=b"", pts=0)
    assert encoder._convert_packets([packet]) == ()


def test_convert_packets_updates_next_timestamp(monkeypatch):
    encoder, _ = make_encoder(monkeypatch)
    encoder._context.time_base = Fraction(1, 48000)
    p1 = FakePacket(data=b"\x01", pts=0, duration=960)
    p2 = FakePacket(data=b"\x02", pts=None, duration=960)
    result = encoder._convert_packets([p1, p2])
    assert len(result) == 2
    assert result[1].timestamp == 960


def test_convert_packets_timestamp_wraps(monkeypatch):
    encoder, _ = make_encoder(monkeypatch)
    encoder._context.time_base = Fraction(1, 48000)
    encoder._next_timestamp = 0xFFFFFF00
    packet = FakePacket(data=b"\x01", pts=None, duration=960)
    encoder._next_timestamp = 0xFFFFFF00
    result = encoder._convert_packets([packet])
    assert result[0].timestamp == 0xFFFFFF00
    assert encoder._next_timestamp == (0xFFFFFF00 + 960) & 0xFFFFFFFF


def test_encode_returns_packets(monkeypatch):
    encoder, fake_av = make_encoder(monkeypatch)
    encoder._resampler.resample = MagicMock(return_value=[FakeAudioFrame()])
    encoder._context.encode = MagicMock(return_value=[FakePacket(data=b"\x01", pts=0)])
    encoder._context.time_base = Fraction(1, 48000)

    result = encoder.encode(FakeAudioFrame())

    assert len(result) == 1
    assert result[0].data == b"\x01"


def test_encode_empty_result_allowed(monkeypatch):
    encoder, _ = make_encoder(monkeypatch)
    encoder._resampler.resample = MagicMock(return_value=[])
    result = encoder.encode(FakeAudioFrame())
    assert result == ()


def test_encode_resampler_error_wrapped(monkeypatch):
    encoder, _ = make_encoder(monkeypatch)
    encoder._resampler.resample = MagicMock(side_effect=RuntimeError("boom"))
    with pytest.raises(AudioEncoderError):
        encoder.encode(FakeAudioFrame())


def test_encode_context_error_wrapped(monkeypatch):
    encoder, _ = make_encoder(monkeypatch)
    encoder._resampler.resample = MagicMock(return_value=[FakeAudioFrame()])
    encoder._context.encode = MagicMock(side_effect=RuntimeError("boom"))
    with pytest.raises(AudioEncoderError):
        encoder.encode(FakeAudioFrame())


def test_flush_returns_delayed_packets(monkeypatch):
    encoder, _ = make_encoder(monkeypatch)
    encoder._context.time_base = Fraction(1, 48000)
    encoder._resampler.resample = MagicMock(return_value=[FakeAudioFrame()])
    encoder._context.encode = MagicMock(
        side_effect=[
            [FakePacket(data=b"\x01", pts=0)],
            [FakePacket(data=b"\x02", pts=960)],
        ]
    )

    result = encoder.flush()

    assert len(result) == 2
    assert encoder._flushed is True


def test_flush_when_already_flushed_returns_empty(monkeypatch):
    encoder, _ = make_encoder(monkeypatch)
    encoder._flushed = True
    assert encoder.flush() == ()


def test_flush_when_closed_returns_empty(monkeypatch):
    encoder, _ = make_encoder(monkeypatch)
    encoder._closed = True
    assert encoder.flush() == ()


def test_flush_resampler_error_wrapped(monkeypatch):
    encoder, _ = make_encoder(monkeypatch)
    encoder._resampler.resample = MagicMock(side_effect=RuntimeError("boom"))
    with pytest.raises(AudioEncoderError):
        encoder.flush()


def test_flush_marks_flushed_even_on_error(monkeypatch):
    encoder, _ = make_encoder(monkeypatch)
    encoder._resampler.resample = MagicMock(side_effect=RuntimeError("boom"))
    with pytest.raises(AudioEncoderError):
        encoder.flush()
    assert encoder._flushed is True


def test_reconfigure_switches_config(monkeypatch):
    encoder, _ = make_encoder(monkeypatch, config=AudioConfig(codec=Codec.OPUS))
    encoder._resampler.resample = MagicMock(return_value=[])
    encoder._context.encode = MagicMock(return_value=[])

    new_config = AudioConfig(codec=Codec.PCMU)
    encoder.reconfigure(new_config)

    assert encoder.config == new_config
    assert encoder.codec == Codec.PCMU
    assert encoder._flushed is False


def test_reconfigure_returns_flushed_packets(monkeypatch):
    encoder, _ = make_encoder(monkeypatch)
    encoder._context.time_base = Fraction(1, 48000)
    encoder._resampler.resample = MagicMock(return_value=[FakeAudioFrame()])
    encoder._context.encode = MagicMock(
        side_effect=[
            [FakePacket(data=b"\x01", pts=0)],
            [FakePacket(data=b"\x02", pts=960)],
        ]
    )

    result = encoder.reconfigure(AudioConfig(codec=Codec.PCMU))
    assert len(result) == 2


def test_reconfigure_closed_raises(monkeypatch):
    encoder, _ = make_encoder(monkeypatch)
    encoder._closed = True
    with pytest.raises(AudioEncoderError):
        encoder.reconfigure(AudioConfig())


def test_reconfigure_invalid_config_raises(monkeypatch):
    encoder, _ = make_encoder(monkeypatch)
    with pytest.raises(TypeError):
        encoder.reconfigure("not config")


def test_reconfigure_updates_options(monkeypatch):
    encoder, _ = make_encoder(monkeypatch)
    encoder._resampler.resample = MagicMock(return_value=[])
    encoder._context.encode = MagicMock(return_value=[])
    encoder.reconfigure(AudioConfig(), options={"frame_duration": "10"})
    assert encoder._codec_options()["frame_duration"] == "10"


def test_reconfigure_resets_input_samples(monkeypatch):
    encoder, _ = make_encoder(monkeypatch)
    encoder._resampler.resample = MagicMock(return_value=[])
    encoder._context.encode = MagicMock(return_value=[])
    encoder._input_samples = 100
    encoder.reconfigure(AudioConfig())
    assert encoder._input_samples == 0


def test_close_flushes_and_closes(monkeypatch):
    encoder, _ = make_encoder(monkeypatch)
    encoder._resampler.resample = MagicMock(return_value=[])
    encoder._context.encode = MagicMock(return_value=[])
    encoder.close()
    assert encoder.is_closed is True


def test_close_returns_flushed_packets(monkeypatch):
    encoder, _ = make_encoder(monkeypatch)
    encoder._context.time_base = Fraction(1, 48000)
    encoder._resampler.resample = MagicMock(return_value=[FakeAudioFrame()])
    encoder._context.encode = MagicMock(
        side_effect=[
            [FakePacket(data=b"\x01", pts=0)],
            [FakePacket(data=b"\x02", pts=960)],
        ]
    )

    result = encoder.close()
    assert len(result) == 2


def test_close_is_idempotent(monkeypatch):
    encoder, _ = make_encoder(monkeypatch)
    encoder._resampler.resample = MagicMock(return_value=[])
    encoder._context.encode = MagicMock(return_value=[])
    encoder.close()
    assert encoder.close() == ()


def test_context_manager_closes(monkeypatch):
    encoder, _ = make_encoder(monkeypatch)
    encoder._resampler.resample = MagicMock(return_value=[])
    encoder._context.encode = MagicMock(return_value=[])
    with encoder as e:
        assert e is encoder
        assert e.is_closed is False
    assert encoder.is_closed is True


def test_context_manager_enter_when_closed_raises(monkeypatch):
    encoder, _ = make_encoder(monkeypatch)
    encoder._closed = True
    with pytest.raises(AudioEncoderError):
        encoder.__enter__()


def test_clock_rate_constants():
    assert OPUS_CLOCK_RATE == 48000
    assert PCMU_CLOCK_RATE == 8000
