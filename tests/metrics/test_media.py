"""Tests for image_size and audio_quality: headers and samples built here."""

import asyncio
import struct
import wave

import numpy as np
import pytest

from judgeleague import Attachment, AudioQuality, ImageSize, Sample, TestCase, create_metric


def _score(metric, attachments):
    sample = Sample(test_case_id="c", attachments=attachments)
    return asyncio.run(metric.score(TestCase(id="c", input="q"), sample))


def _png(width, height):
    return b"\x89PNG\r\n\x1a\n\0\0\0\x0dIHDR" + struct.pack(">II", width, height) + b"\x08\x02"


def _segment(marker, body):
    return bytes([0xFF, marker]) + struct.pack(">H", len(body) + 2) + body


def _jpeg(width, height, sof=0xC0):
    thumbnail = b"\xff\xd8" + _segment(0xC0, struct.pack(">BHHB", 8, 9, 9, 1))  # inside EXIF
    frame = struct.pack(">BHHB", 8, height, width, 3)
    head = b"\xff\xd8" + _segment(0xE1, b"Exif\0\0" + thumbnail) + _segment(0xC4, b"\0" * 20)
    return head + b"\xff" + _segment(sof, frame)  # with a fill byte


def _gif(width, height):
    return b"GIF89a" + struct.pack("<HH", width, height) + b"\0\0\0"


def _webp(chunk, data):
    body = b"WEBP" + chunk + struct.pack("<I", len(data)) + data
    return b"RIFF" + struct.pack("<I", len(body)) + body


def _vp8(width, height):
    # The two high bits of each number are a scaling hint, not part of the size.
    size = struct.pack("<HH", width | 0x4000, height | 0x8000)
    return _webp(b"VP8 ", b"\x10\0\0\x9d\x01\x2a" + size + b"\0\0")


def _vp8l(width, height):
    return _webp(b"VP8L", b"\x2f" + struct.pack("<I", width - 1 | (height - 1) << 14) + b"\0\0\0")


def _vp8x(width, height):
    size = (width - 1).to_bytes(3, "little") + (height - 1).to_bytes(3, "little")
    return _webp(b"VP8X", b"\0\0\0\0" + size)


def _file(tmp_path, data, name="picture.png", kind="image"):
    path = tmp_path / name
    path.write_bytes(data)
    return Attachment.from_path(path, kind)


@pytest.mark.parametrize("build", [_png, _jpeg, _gif, _vp8, _vp8l, _vp8x])
def test_every_format_gives_its_size(tmp_path, build):
    metric = ImageSize(min_width=1600, min_height=900, aspect_ratio="16:9", tolerance=0)
    assert _score(metric, [_file(tmp_path, build(1600, 900))]).value == 1
    result = _score(metric, [_file(tmp_path, build(900, 1600))])
    assert result.value == 0 and result.reason == "picture.png is 900x1600"


@pytest.mark.parametrize("sof", [0xC0, 0xC1, 0xC2, 0xC3, 0xC5, 0xC9, 0xCB, 0xCD, 0xCF])
def test_every_jpeg_frame_marker(tmp_path, sof):
    attachment = _file(tmp_path, _jpeg(640, 480, sof), "a.jpg")
    assert _score(ImageSize(min_width=640, min_height=480), [attachment]).value == 1
    assert _score(ImageSize(min_width=641), [attachment]).value == 0


def test_tolerance_is_relative_and_every_image_must_pass(tmp_path):
    good = _file(tmp_path, _png(1020, 1000), "good.png")
    off = _file(tmp_path, _png(1021, 1000), "off.png")
    metric = ImageSize(aspect_ratio="1:1")
    assert _score(metric, [good]).value == 1
    result = _score(metric, [good, off])
    assert result.value == 0 and result.reason == "off.png is 1021x1000"


@pytest.mark.parametrize(
    "data",
    [
        b"<svg/>",
        b"",
        _png(10, 10)[:20],
        _png(0, 10),
        _jpeg(10, 10)[:-4],
        b"\xff\xd8\xff\xd9",
        b"\xff\xd8\x00\x00",
        _gif(10, 10)[:8],
        _webp(b"VP8 ", b"\0" * 10),
        _webp(b"ABCD", b"\0" * 10),
    ],
)
def test_unknown_or_damaged_image_is_invalid(tmp_path, data):
    result = _score(ImageSize(min_width=1), [_file(tmp_path, data)])
    assert result.status == "invalid" and "cannot read the size of picture.png" in result.reason


@pytest.mark.parametrize(
    ("metric", "noun"),
    [(ImageSize(min_width=1), "image"), (AudioQuality(max_silence=1), "recording")],
)
def test_missing_other_remote_and_changed_files(tmp_path, metric, noun):
    kind = "image" if noun == "image" else "audio"
    result = _score(metric, [])
    assert (result.value, result.reason) == (0, f"the app returned no {noun}")
    other = _score(metric, [_file(tmp_path, b"x", "notes.txt", "document")])
    assert other.status == "invalid" and f"no {noun}" in other.reason
    remote = Attachment(kind=kind, uri="https://example.com/a", mime="x/y")
    assert "cannot be read here" in _score(metric, [remote]).reason
    changed = _file(tmp_path, _png(2, 2), "a.bin", kind)
    (tmp_path / "a.bin").write_bytes(_png(3, 3))
    result = _score(metric, [changed])
    assert result.status == "invalid" and "changed since" in result.reason
    missing = Attachment(kind=kind, uri=(tmp_path / "gone").as_posix(), mime="x/y")
    assert _score(metric, [missing]).status == "invalid"


@pytest.mark.parametrize(
    ("kind", "options", "problem"),
    [
        ("image_size", {}, "give min_width"),
        ("image_size", {"min_width": 0}, "min_width"),
        ("image_size", {"aspect_ratio": 969}, "quoted"),
        ("image_size", {"aspect_ratio": "16x9"}, "aspect_ratio"),
        ("image_size", {"aspect_ratio": "16:0"}, "aspect_ratio"),
        ("image_size", {"min_width": 1, "tolerance": -1}, "tolerance"),
        ("audio_quality", {}, "give max_silence"),
        ("audio_quality", {"silence_db": -40}, "give max_silence"),
        ("audio_quality", {"max_clipping": 2}, "max_clipping"),
        ("audio_quality", {"min_duration": 2, "max_duration": 1}, "above"),
        ("audio_quality", {"max_silence": 1, "silence_db": 3}, "silence_db"),
    ],
)
def test_bad_options(kind, options, problem):
    with pytest.raises(ValueError, match=problem):
        create_metric(kind, **options)


# --- audio

RATE = 8000


def _tone(seconds, level=0.5):
    """A square wave at this share of full scale, in the range -1 to 1."""
    return np.tile([level, -level], round(seconds * RATE) // 2)


def _wav(tmp_path, signal, width=2, name="speech.wav"):
    full = 1 << (8 * width - 1)
    ints = np.clip(np.round(np.atleast_2d(signal.T).T * full), -full, full - 1).astype(np.int64)
    if width == 1:
        data = (ints + 128).astype(np.uint8).tobytes()
    else:  # the low bytes of a little-endian 64-bit number
        data = ints.astype("<i8").reshape(-1, 1).view(np.uint8)[:, :width].tobytes()
    path = tmp_path / name
    with wave.open(str(path), "wb") as file:
        file.setparams((ints.shape[1], width, RATE, 0, "NONE", ""))
        file.writeframes(data)
    return Attachment.from_path(path, "audio")


@pytest.mark.parametrize("width", [1, 2, 3, 4])
def test_every_sample_width_mono_and_stereo(tmp_path, width):
    signal = np.concatenate([_tone(1), _tone(0.5, 0), _tone(0.5)])
    stereo = np.column_stack([signal, signal])
    for given in (signal, stereo):
        attachment = _wav(tmp_path, given, width)
        passed = _score(AudioQuality(max_silence=0.5, max_clipping=0), [attachment])
        assert passed.value == 1, passed.reason
        assert "2.00 s, longest silence 0.50 s, 0.00% clipped" in passed.reason
        assert _score(AudioQuality(max_silence=0.48), [attachment]).value == 0


def test_silence_counts_at_the_start_and_the_end_and_needs_every_channel(tmp_path):
    for parts in ([_tone(1, 0), _tone(0.5)], [_tone(0.5), _tone(1, 0)]):
        attachment = _wav(tmp_path, np.concatenate(parts))
        assert _score(AudioQuality(max_silence=1), [attachment]).value == 1
        result = _score(AudioQuality(max_silence=0.9), [attachment])
        assert result.value == 0 and "breaks max_silence" in result.reason
    one_side = np.column_stack([_tone(1), _tone(1, 0)])
    assert _score(AudioQuality(max_silence=0), [_wav(tmp_path, one_side)]).value == 1


def test_silence_db_and_a_stretch_across_reads(tmp_path):
    faint = _wav(tmp_path, _tone(1, 0.005))  # about -46 dBFS
    assert _score(AudioQuality(max_silence=0), [faint]).value == 1
    assert _score(AudioQuality(max_silence=0, silence_db=-40), [faint]).value == 0
    signal = np.concatenate([_tone(50), _tone(40, 0), _tone(50)])  # read in several pieces
    result = _score(AudioQuality(max_silence=40), [_wav(tmp_path, signal)])
    assert result.value == 1 and "140.00 s, longest silence 40.00 s" in result.reason


@pytest.mark.parametrize("width", [1, 2, 3, 4])
def test_clipping_at_its_edge(tmp_path, width):
    signal = _tone(1)
    signal[:40], signal[40:80] = 1, -1  # 80 of 8000 samples: 1 %
    attachment = _wav(tmp_path, signal, width)
    assert _score(AudioQuality(max_clipping=0.01), [attachment]).value == 1
    result = _score(AudioQuality(max_clipping=0.0099), [attachment])
    assert result.value == 0 and "1.00% clipped (breaks max_clipping)" in result.reason


def test_duration_at_its_edges(tmp_path):
    attachment = _wav(tmp_path, _tone(2))
    assert _score(AudioQuality(min_duration=2, max_duration=2), [attachment]).value == 1
    assert _score(AudioQuality(min_duration=2.01), [attachment]).value == 0
    assert _score(AudioQuality(max_duration=1.99), [attachment]).value == 0


def test_every_recording_must_pass(tmp_path):
    short, long = _wav(tmp_path, _tone(1), name="a.wav"), _wav(tmp_path, _tone(3), name="b.wav")
    result = _score(AudioQuality(max_duration=2), [short, long])
    assert result.value == 0
    assert "a.wav: 1.00 s" in result.reason and "b.wav: 3.00 s" in result.reason


def test_header_that_promises_more_than_the_file_holds(tmp_path):
    _wav(tmp_path, _tone(2))
    data = (tmp_path / "speech.wav").read_bytes()
    cut = _file(tmp_path, data[: 44 + RATE * 2 + 1], "cut.wav", "audio")  # 1 s and half a sample
    result = _score(AudioQuality(max_duration=1), [cut])
    assert result.value == 1 and "less than its header says" in result.reason
    # A writer that streams cannot know the length and gives the largest number.
    huge = data[:4] + b"\xff\xff\xff\xff" + data[8:40] + b"\xff\xff\xff\xff" + data[44:]
    result = _score(AudioQuality(min_duration=2), [_file(tmp_path, huge, "huge.wav", "audio")])
    assert result.value == 1, result.reason


def test_sound_behind_a_length_of_zero_is_invalid(tmp_path):
    data = _riff(1, 16)
    place = data.index(b"data") + 4
    data = data[:place] + b"\0\0\0\0" + data[place + 4 :]
    result = _score(AudioQuality(max_silence=1), [_file(tmp_path, data, "a.wav", "audio")])
    assert result.status == "invalid" and "no length" in result.reason


def test_a_recording_without_samples_scores_zero(tmp_path):
    result = _score(AudioQuality(max_duration=9), [_wav(tmp_path, _tone(0))])
    assert result.value == 0 and "no samples" in result.reason


def _extensible(code, bits=24):
    """The header that many programs write for 24 bit; Python 3.11 cannot open it."""
    guid = struct.pack("<H", code) + b"\0\0\0\0\x10\0\x80\0\0\xaa\0\x38\x9b\x71"
    fmt = struct.pack("<HHIIHHHHI", 0xFFFE, 1, 8000, 8000 * bits // 8, bits // 8, bits, 22, bits, 4)
    sound = b"\0\0\x40" * 800 if bits == 24 else b"\0" * 3200
    body = b"WAVEfmt " + struct.pack("<I", 40) + fmt + guid + b"LIST\x03\0\0\0abc\0data"
    body += struct.pack("<I", len(sound)) + sound
    return b"RIFF" + struct.pack("<I", len(body)) + body


def test_the_extensible_header_is_read(tmp_path):
    metric = AudioQuality(min_duration=0.1, max_duration=0.1, max_silence=0.0)
    result = _score(metric, [_file(tmp_path, _extensible(1), "a.wav", "audio")])
    assert result.value == 1, result.reason
    result = _score(metric, [_file(tmp_path, _extensible(3, 32), "b.wav", "audio")])
    assert result.status == "invalid" and "not PCM (format 3)" in result.reason


def _riff(audio_format, bits, rate=RATE):
    block = bits // 8
    fmt = struct.pack("<HHIIHH", audio_format, 1, rate, rate * block, block, bits)
    body = b"WAVEfmt " + struct.pack("<I", 16) + fmt + b"data" + struct.pack("<I", 80) + b"\0" * 80
    return b"RIFF" + struct.pack("<I", len(body)) + body


@pytest.mark.parametrize(
    "data",
    [b"", b"ID3 an mp3 file", _riff(1, 16)[:20], _riff(3, 32), _riff(1, 64), _riff(1, 16, 0)],
    ids=["empty", "mp3", "cut header", "float", "64 bit", "no rate"],
)
def test_other_formats_and_damaged_headers_are_invalid(tmp_path, data):
    result = _score(AudioQuality(max_silence=1), [_file(tmp_path, data, "a.wav", "audio")])
    assert result.status == "invalid" and "only PCM WAV" in result.reason
