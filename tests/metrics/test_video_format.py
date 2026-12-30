"""Tests for video_format on clips made here with PyAV."""

import asyncio
import struct
import sys
import wave
from fractions import Fraction

import numpy as np
import pytest

from judgeleague import Attachment, Sample, TestCase, VideoFormat, create_metric

av = pytest.importorskip("av")

_ONE = 0x10000  # of the 16.16 numbers in the display matrix of an MP4


def make_video(path, times=(0, 100, 200), size=(64, 48), ratio=None, audio=False, shades=()):
    """An mpeg4 clip with a frame at each time (ms); its top left quarter is white."""
    width, height = size
    picture = np.zeros((height, width, 3), np.uint8)
    picture[: height // 2, : width // 2] = 255
    with av.open(str(path), "w") as container:
        stream = container.add_stream("mpeg4", rate=10)
        codec = stream.codec_context
        codec.width, codec.height, codec.pix_fmt = width, height, "yuv420p"
        codec.time_base = Fraction(1, 1000)
        if ratio:
            codec.sample_aspect_ratio = ratio
        sound = container.add_stream("aac", rate=8000, layout="mono") if audio else None
        for number, moment in enumerate(times):
            if shades:
                picture[:] = shades[number]
            frame = av.VideoFrame.from_ndarray(picture, format="rgb24")
            frame.pts, frame.time_base = moment, Fraction(1, 1000)
            container.mux(stream.encode(frame))
        container.mux(stream.encode(None))
        if sound:
            quiet = av.AudioFrame.from_ndarray(
                np.zeros((1, 1024), np.float32), format="fltp", layout="mono"
            )
            quiet.sample_rate, quiet.pts = 8000, 0
            container.mux(sound.encode(quiet))
            container.mux(sound.encode(None))
    return path


def turn(path, a, b, c, d):
    """Set the display matrix of an MP4: x' = a x + c y, y' = b x + d y (ISO 14496-12)."""
    data = path.read_bytes()
    identity = struct.pack(">9i", _ONE, 0, 0, 0, _ONE, 0, 0, 0, 1 << 30)
    start = data.index(identity, data.index(b"tkhd"))
    matrix = struct.pack(">9i", a * _ONE, b * _ONE, 0, c * _ONE, d * _ONE, 0, 0, 0, 1 << 30)
    path.write_bytes(data[:start] + matrix + data[start + len(matrix) :])
    return path


def _sound(path):
    with wave.open(str(path), "wb") as file:
        file.setparams((1, 2, 8000, 0, "NONE", ""))
        file.writeframes(b"\0\0" * 800)
    return path


def _text(path):
    path.write_text("not a video\n" * 100, "utf-8")
    return path


def make_empty(path):
    """A video stream and not one frame in it."""
    with av.open(str(path), "w") as container:
        codec = container.add_stream("mpeg4", rate=10).codec_context
        codec.width, codec.height, codec.pix_fmt = 64, 48, "yuv420p"
        container.start_encoding()
    return path


def _score(metric, *files):
    sample = Sample(test_case_id="c", attachments=list(files))
    return asyncio.run(metric.score(TestCase(id="c", input="q"), sample))


def _clip(tmp_path, name="clip.mp4", **options):
    options.setdefault("times", range(0, 2000, 100))
    return Attachment.from_path(make_video(tmp_path / name, **options), "video")


def test_without_limits_it_only_checks_that_the_video_decodes(tmp_path):
    result = _score(VideoFormat(), _clip(tmp_path))

    assert result.value == 1
    assert result.reason == "clip.mp4: 2.00 s, 64x48, 10 fps, no sound"


@pytest.mark.parametrize(
    ("options", "broken"),
    [
        ({"min_duration": 2, "max_duration": 2}, None),
        ({"min_duration": 2.1}, "min_duration"),
        ({"max_duration": 1.9}, "max_duration"),
        ({"min_width": 64, "max_width": 64, "min_height": 48, "max_height": 48}, None),
        ({"min_width": 65}, "min_width"),
        ({"max_height": 47}, "max_height"),
        ({"min_frame_rate": 10, "max_frame_rate": 10}, None),
        ({"min_frame_rate": 11, "max_width": 63}, "max_width, min_frame_rate"),
        ({"sound": False}, None),
        ({"sound": True}, "sound"),
    ],
)
def test_limits(tmp_path, options, broken):
    result = _score(VideoFormat(**options), _clip(tmp_path))

    assert result.value == (broken is None), result.reason
    assert result.reason.endswith(f"(breaks {broken})") if broken else "breaks" not in result.reason


def test_sound_track(tmp_path):
    clip = _clip(tmp_path, audio=True)

    assert _score(VideoFormat(sound=True), clip).value == 1
    assert _score(VideoFormat(sound=False), clip).value == 0


def test_size_is_the_one_shown(tmp_path):
    path = turn(make_video(tmp_path / "a.mp4", ratio=2), 0, 1, -1, 0)

    result = _score(VideoFormat(), Attachment.from_path(path, "video"))

    assert "48x128" in result.reason


def test_frame_rate_and_length_come_from_the_timestamps(tmp_path):
    clip = _clip(tmp_path, "a.mkv", times=(5000, 5100, 5200, 6900))

    result = _score(VideoFormat(), clip)

    assert result.value == 1 and "a.mkv: 2.0" in result.reason, result.reason


def test_every_video_must_pass(tmp_path):
    short = _clip(tmp_path, "short.mp4", times=(0, 100))

    result = _score(VideoFormat(min_duration=1), _clip(tmp_path), short)

    assert result.value == 0 and "short.mp4: 0.20 s" in result.reason


@pytest.mark.parametrize("build, name", [(_text, "bad.mp4"), (_sound, "only.wav")])
def test_a_file_that_is_no_video_is_invalid(tmp_path, build, name):
    result = _score(VideoFormat(), Attachment.from_path(build(tmp_path / name), "video"))

    assert result.status == "invalid" and name in result.reason


def test_a_video_without_frames_scores_zero(tmp_path):
    result = _score(VideoFormat(), Attachment.from_path(make_empty(tmp_path / "a.avi"), "video"))

    assert result.value == 0 and result.reason == "a.avi holds no frames"


def test_no_file_and_no_video(tmp_path):
    other = Attachment.from_path(_sound(tmp_path / "a.wav"), "audio")

    assert _score(VideoFormat()).value == 0
    assert _score(VideoFormat(), other).status == "invalid"
    remote = Attachment(kind="video", uri="https://example.com/a.mp4", mime="video/mp4")
    assert _score(VideoFormat(), remote).status == "invalid"


@pytest.mark.parametrize(
    "options, problem",
    [
        ({"min_width": 0}, "min_width"),
        ({"max_duration": -1}, "max_duration"),
        ({"min_frame_rate": float("inf")}, "min_frame_rate"),
        ({"min_height": 5, "max_height": 4}, "min_height is above max_height"),
        ({"sound": "yes"}, "sound must be"),
    ],
)
def test_bad_options(options, problem):
    with pytest.raises(ValueError, match=problem):
        create_metric("video_format", **options)


def test_without_pyav_the_metric_is_not_built(monkeypatch):
    monkeypatch.setitem(sys.modules, "av", None)

    with pytest.raises(ValueError, match=r'PyAV: pip install "judgeleague\[video\]"'):
        create_metric("video_format")


def test_joined_recordings_are_invalid(tmp_path):
    clip = make_video(tmp_path / "a.ts", times=range(0, 2000, 100))
    clip.write_bytes(clip.read_bytes() * 2)
    files = [Attachment(kind="video", uri=str(clip), mime="video/mp2t")]
    sample = Sample(test_case_id="c", output="", attachments=files)

    result = asyncio.run(VideoFormat().score(TestCase(id="c", input="q"), sample))

    assert result.status == "invalid" and "goes back" in result.reason
