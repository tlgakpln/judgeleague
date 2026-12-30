"""video_frames: clips made here with PyAV; times, rotation, shape, cache and errors."""

import asyncio
import json
import struct
import subprocess
import sys
import threading
import wave
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction

import numpy as np
import pytest

import judgeleague.video
from judgeleague import ImageFaithfulness, Sample, TestCase, video_frames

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


def _pixels(attachment):
    with av.open(attachment.uri) as container:
        return next(container.decode(video=0)).to_ndarray(format="rgb24")


def _times(frames):
    return [frame.at for frame in frames]


def _frames(path, tmp_path, **options):
    return video_frames(path, cache_dir=tmp_path / "cache", **options)


def test_frames_are_png_attachments_of_the_clip(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    clip = make_video(tmp_path / "a.mp4", times=range(0, 3000, 500))

    frames = video_frames(clip)

    assert _times(frames) == [0, 1, 2]
    assert all(f.kind == "image" and f.mime == "image/png" and f.sha256 for f in frames)
    assert all(f.uri.startswith(".judgeleague/frames/") for f in frames)
    assert _pixels(frames[0]).shape == (48, 64, 3)
    assert (tmp_path / ".judgeleague" / ".gitignore").read_text("utf-8") == "*\n"


@pytest.mark.parametrize(
    ("every", "times", "shades"),
    [
        (1.0, [0, 1, 2], [0, 100, 150]),
        (0.5, [0, 0.5, 1, 1.5, 2, 2.5], [0, 100, 100, 150, 150, 200]),  # one frame, shown on
    ],
)
def test_each_moment_gets_the_frame_on_screen(tmp_path, every, times, shades):
    clip = make_video(
        tmp_path / "a.mp4", times=(0, 100, 1150, 2500), shades=(0, 100, 150, 200), size=(64, 48)
    )

    frames = _frames(clip, tmp_path, every=every)

    assert _times(frames) == times
    assert [_pixels(f)[40, 60].mean() for f in frames] == pytest.approx(shades, abs=8)


def test_joined_recordings_are_refused(tmp_path):
    clip = make_video(tmp_path / "a.ts", times=range(0, 2000, 100))
    clip.write_bytes(clip.read_bytes() * 2)

    with pytest.raises(ValueError, match="goes back"):
        _frames(clip, tmp_path)


def test_a_mirrored_video_is_refused(tmp_path):
    clip = turn(make_video(tmp_path / "a.mp4"), -1, 0, 0, 1)

    with pytest.raises(ValueError, match="mirrored"):
        _frames(clip, tmp_path)


@pytest.mark.parametrize("name", ["late.mp4", "late.mkv"])
def test_time_counts_from_the_first_frame(tmp_path, name):
    clip = make_video(tmp_path / name, times=(5000, 5100, 6100))

    assert _times(_frames(clip, tmp_path)) == [0, 1]


def test_a_moment_that_a_frame_hits_exactly_takes_it(tmp_path):
    clip = make_video(tmp_path / "a.mp4", times=range(0, 700, 100))

    assert _times(_frames(clip, tmp_path, every=0.3)) == [0, 0.3, 0.6]


@pytest.mark.parametrize(
    ("matrix", "shape", "white"),
    [
        ((0, 1, -1, 0), (64, 48), (0, 1)),  # a quarter clockwise, as phones record upright
        ((0, -1, 1, 0), (64, 48), (1, 0)),  # a quarter counterclockwise
        ((-1, 0, 0, -1), (48, 64), (1, 1)),  # upside down
    ],
)
def test_a_rotated_video_comes_out_upright(tmp_path, matrix, shape, white):
    clip = turn(make_video(tmp_path / "a.mp4"), *matrix)

    picture = _pixels(_frames(clip, tmp_path)[0])

    assert picture.shape[:2] == shape
    half = shape[0] // 2, shape[1] // 2
    bright = {
        (row, column)
        for row in (0, 1)
        for column in (0, 1)
        if picture[
            row * half[0] : (row + 1) * half[0], column * half[1] : (column + 1) * half[1]
        ].mean()
        > 200
    }
    assert bright == {white}


@pytest.mark.parametrize(
    ("size", "ratio", "max_size", "shape"),
    [
        ((64, 48), None, 768, (48, 64)),  # never enlarged
        ((64, 48), None, 32, (24, 32)),
        ((48, 64), None, 32, (32, 24)),
        ((64, 48), Fraction(2, 1), 768, (48, 128)),  # shown twice as wide as stored
        ((64, 48), Fraction(2, 1), 64, (24, 64)),
    ],
)
def test_size_and_shape_as_shown(tmp_path, size, ratio, max_size, shape):
    clip = make_video(tmp_path / "a.mp4", size=size, ratio=ratio)

    assert _pixels(_frames(clip, tmp_path, max_size=max_size)[0]).shape[:2] == shape


def test_the_pixel_shape_that_only_the_container_gives(tmp_path):
    clip = make_video(tmp_path / "a.mp4", ratio=Fraction(1, 1))
    data = clip.read_bytes()
    start = data.index(b"pasp") + 4
    clip.write_bytes(data[:start] + struct.pack(">II", 2, 1) + data[start + 8 :])

    assert _pixels(_frames(clip, tmp_path)[0]).shape[:2] == (48, 128)


def test_too_many_frames_stops_early_and_keeps_nothing(tmp_path, monkeypatch):
    clip = make_video(tmp_path / "a.mp4", times=range(0, 10_000, 1000))
    made, real = [], judgeleague.video._png
    monkeypatch.setattr(judgeleague.video, "_png", lambda *args: made.append(1) or real(*args))

    with pytest.raises(ValueError, match=r"max_frames=3 .*about 9\.1 s.*such as 3\.04"):
        _frames(clip, tmp_path, max_frames=3)

    assert len(made) == 3 and not (tmp_path / "cache").exists()
    assert len(_frames(clip, tmp_path, max_frames=3, every=3.04)) == 3  # as suggested
    _frames(clip, tmp_path)
    with pytest.raises(ValueError, match=r"such as 3\.34"):  # from the cache
        _frames(clip, tmp_path, max_frames=3)
    assert len(_frames(clip, tmp_path, max_frames=3, every=3.34)) == 3


def test_the_cache_is_used_and_still_holds_the_limit(tmp_path, monkeypatch):
    clip = make_video(tmp_path / "a.mp4", times=range(0, 3000, 500))
    first = _frames(clip, tmp_path)

    def decoded(*args):
        raise AssertionError("decoded again")

    monkeypatch.setattr(judgeleague.video, "_decode", decoded)

    assert _frames(clip, tmp_path, every=1) == first  # 1 and 1.0 are the same
    assert _frames(clip, tmp_path, max_frames=3) == first
    with pytest.raises(ValueError, match="max_frames=2"):
        _frames(clip, tmp_path, max_frames=2)
    for other in ({"every": 2.0}, {"max_size": 32}):
        with pytest.raises(AssertionError, match="decoded again"):
            _frames(clip, tmp_path, **other)


@pytest.mark.parametrize("damage", ["gone", "changed", "index", "empty"])
def test_a_damaged_cache_is_made_again(tmp_path, damage):
    clip = make_video(tmp_path / "a.mp4", times=range(0, 3000, 500))
    first = _frames(clip, tmp_path)
    [folder] = (tmp_path / "cache").iterdir()
    if damage == "gone":
        (folder / "000001.png").unlink()
    elif damage == "changed":
        (folder / "000001.png").write_bytes(b"other")
    elif damage == "index":
        (folder / "frames.json").write_text("[[", "utf-8")
    else:
        (folder / "frames.json").write_text(json.dumps([]), "utf-8")

    assert _frames(clip, tmp_path) == first
    assert list((tmp_path / "cache").iterdir()) == [folder]
    assert _pixels(first[1]).shape == (48, 64, 3)


def test_two_at_once_give_the_same_frames(tmp_path, monkeypatch):
    clip = make_video(tmp_path / "a.mp4", times=range(0, 3000, 500))
    both, real = threading.Barrier(2, timeout=30), judgeleague.video._decode

    def together(*args):
        found = real(*args)
        both.wait()  # both have missed the cache; now both write
        return found

    monkeypatch.setattr(judgeleague.video, "_decode", together)

    with ThreadPoolExecutor(2) as pool:
        one, two = pool.map(lambda _: _frames(clip, tmp_path), range(2))

    assert one == two and len(one) == 3
    assert len(list((tmp_path / "cache").iterdir())) == 1  # no temporary folder is left


def _sound(path):
    with wave.open(str(path), "wb") as file:
        file.setparams((1, 2, 8000, 0, "NONE", ""))
        file.writeframes(b"\0\0" * 800)
    return path


def _text(path):
    path.write_text("not a video\n" * 100, "utf-8")
    return path


def _still(path):
    encoder = av.CodecContext.create("png", "w")
    encoder.width, encoder.height, encoder.pix_fmt = 8, 8, "rgb24"
    encoder.time_base = Fraction(1, 1)
    frame = av.VideoFrame.from_ndarray(np.zeros((8, 8, 3), np.uint8), format="rgb24")
    path.write_bytes(b"".join(bytes(p) for p in [*encoder.encode(frame), *encoder.encode(None)]))
    return path


@pytest.mark.parametrize(
    ("build", "name", "problem"),
    [
        (_sound, "a.wav", "has no video stream"),
        (_text, "a.mp4", "cannot read a.mp4 as a video"),
        (_text, "a.txt", "a.txt"),
        (_still, "a.png", "is not a video file"),
        (lambda path: path, "gone.mp4", "no such video file"),
    ],
)
def test_what_is_not_a_video_is_refused(tmp_path, build, name, problem):
    with pytest.raises(ValueError, match=problem):
        _frames(build(tmp_path / name), tmp_path)


def make_empty(path):
    """A video stream and not one frame in it."""
    with av.open(str(path), "w") as container:
        codec = container.add_stream("mpeg4", rate=10).codec_context
        codec.width, codec.height, codec.pix_fmt = 64, 48, "yuv420p"
        container.start_encoding()
    return path


def test_a_video_stream_without_frames_is_refused(tmp_path):
    with pytest.raises(ValueError, match="a.avi has no frame"):
        _frames(make_empty(tmp_path / "a.avi"), tmp_path)


@pytest.mark.parametrize(
    "options",
    [{"every": value} for value in (0, 0.0001, -1, float("nan"), float("inf"), "1", True)]
    + [{"max_frames": value} for value in (0, 1.5, True)]
    + [{"max_size": value} for value in (0, -8, float("inf"))],
)
def test_bad_options(tmp_path, options):
    [name] = options
    with pytest.raises(ValueError, match=f"{name} must be"):
        video_frames(tmp_path / "a.mp4", **options)


def test_without_pyav(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "av", None)

    with pytest.raises(ImportError, match=r'video_frames needs PyAV: pip install "judgeleague\[vi'):
        video_frames(tmp_path / "a.mp4")


def test_the_library_imports_without_pyav():
    code = "import sys; sys.modules['av'] = None; import judgeleague; judgeleague.video_frames"
    subprocess.run([sys.executable, "-c", code], check=True, timeout=60)


class _Eyes:
    """Agrees with one statement and keeps the requests."""

    id, model = "fake:eyes", "eyes"

    def __init__(self):
        self.seen = []

    async def complete(self, messages, *, repeat=0, **params):
        from judgeleague.core.types import Completion

        self.seen.append(messages)
        reply = {"reasoning": "seen", "statements": [{"text": "A box.", "supported": True}]}
        return Completion(text=json.dumps(reply), model="eyes", stop_reason="stop", latency_ms=1)

    async def aclose(self):
        pass


def test_image_faithfulness_judges_the_frames(tmp_path):
    clip = make_video(tmp_path / "a.mp4", times=range(0, 1500, 500))
    case = TestCase(id="c", input="What is it?", attachments=_frames(clip, tmp_path, every=0.5))
    judge = _Eyes()

    result = asyncio.run(
        ImageFaithfulness(judge).score(case, Sample(test_case_id="c", output="A box."))
    )

    assert result.value == 1, result.reason
    [(system, user)] = judge.seen
    assert "moments of one video" in system.content
    pictures = [part.attachment for part in user.content if part.type == "image"]
    assert pictures == case.attachments
    assert "frame at 00:00.5" in str(user.content)
