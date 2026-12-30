"""video_frames(): still frames of a video as image attachments with their time, through PyAV."""

import hashlib
import json
import math
import shutil
import struct
import tempfile
import time
from collections.abc import Iterator
from contextlib import contextmanager
from fractions import Fraction
from pathlib import Path
from types import ModuleType
from typing import Any

from judgeleague.core.cache import ignore_in_git
from judgeleague.core.types import Attachment
from judgeleague.providers.files import digest_attachment

_FRAMES_DIR = ".judgeleague/frames"
_INDEX = "frames.json"
_SLACK = 0.0005  # seconds; files round their times, often to milliseconds
_ENCODING = "png-rgb24"  # part of the cache key: change it when the frames would come out different
# FFmpeg also reads text and single pictures as video, and playlists pull in other files.
_NOT_VIDEO = {"tty", "image2", "hls", "concat", "dash"}


def import_av(who: str) -> ModuleType:
    try:
        import av
    except ImportError as error:
        raise ImportError(f'{who} needs PyAV: pip install "judgeleague[video]"') from error
    return av


@contextmanager
def open_video(av: ModuleType, path: Path) -> Iterator[tuple[Any, Any]]:
    """(container, video stream); every way in which the file fails is a ValueError."""
    if not path.is_file():
        raise ValueError(f"no such video file: {path}")
    try:
        # Resolved, so that FFmpeg never takes a file name such as "concat:a" for a protocol.
        with av.open(str(path.resolve())) as container:
            kind = container.format.name
            if kind in _NOT_VIDEO or kind.endswith("_pipe"):
                raise ValueError(f"{path.name} is not a video file (FFmpeg reads it as {kind})")
            cover = av.stream.Disposition.attached_pic  # the picture of a music file
            streams = [s for s in container.streams.video if not s.disposition & cover]
            if not streams:
                raise ValueError(f"{path.name} has no video stream")
            yield container, streams[0]
    except av.error.FFmpegError as error:
        raise ValueError(f"cannot read {path.name} as a video: {error.strerror}") from error


def timed_frames(name: str, container: Any, stream: Any) -> Iterator[tuple[float, Any]]:
    """(seconds since the first frame, frame) in the order shown; none without a time."""
    first = last = None
    for frame in container.decode(stream):
        if frame.pts is None:
            continue
        first = frame.pts if first is None else first
        if last is not None and frame.pts < last:
            raise ValueError(
                f"the time in {name} goes back, as in joined recordings or some AVI files; "
                "convert it to one video first"
            )
        last = frame.pts
        yield float((frame.pts - first) * frame.time_base), frame


def quarter_turns(frame: Any) -> int:
    """Quarter turns, counterclockwise, that show the frame upright."""
    # By index: what iterating gives differs between versions of PyAV.
    for data in (frame.side_data[i] for i in range(len(frame.side_data))):
        if data.type.name == "DISPLAYMATRIX":
            a, b, _, c, d = struct.unpack("=5i", bytes(data)[:20])
            if a * d < b * c:
                raise ValueError("the video is stored mirrored, which is not supported")
    return round(frame.rotation / 90) % 4


def display_size(stream: Any, frame: Any) -> tuple[float, int]:
    """(width, height) with square pixels, before the rotation."""
    # What the container says wins over what the coded picture says, as in players.
    ratio = stream.sample_aspect_ratio or stream.codec_context.sample_aspect_ratio
    return float(frame.width * ratio) if ratio else frame.width, frame.height


def _png(av: ModuleType, stream: Any, frame: Any, max_size: int) -> bytes:
    """The frame as it is shown, upright and no side longer than max_size, as a PNG."""
    width, height = display_size(stream, frame)
    scale = min(1.0, max_size / max(width, height))
    turns = quarter_turns(frame)
    size = {"width": max(1, round(width * scale)), "height": max(1, round(height * scale))}
    picture = frame.reformat(format="rgb24", **size)
    if turns:
        import numpy as np

        turned = np.ascontiguousarray(np.rot90(picture.to_ndarray(), turns))
        picture = av.VideoFrame.from_ndarray(turned, format="rgb24")
    picture.pts = None
    encoder = av.CodecContext.create("png", "w")
    encoder.width, encoder.height = picture.width, picture.height
    encoder.pix_fmt, encoder.time_base = "rgb24", Fraction(1, 1)
    return b"".join(bytes(packet) for packet in [*encoder.encode(picture), *encoder.encode(None)])


def _too_many(path: Path, every: float, max_frames: int, seconds: float | None) -> ValueError:
    text = f"{path.name} gives more than max_frames={max_frames} frames at every={every:g}"
    # Above seconds / max_frames, not equal to it: a frame at the very end would be one too many.
    wider = (math.floor(seconds / max_frames * 100) + 1) / 100 if seconds else 0
    if wider > every:
        text += f"; it lasts about {seconds:.1f} s, so use a larger every, such as {wider:g}"
    else:
        text += "; use a larger every"
    return ValueError(f"{text}, or raise max_frames")


def _decode(
    av: ModuleType, path: Path, every: float, max_frames: int, max_size: int
) -> list[tuple[float, bytes]]:
    """(time, PNG) of the frame on screen at 0, every, 2 * every, ... until the video ends."""
    found: list[tuple[float, bytes]] = []
    with open_video(av, path) as (container, stream):
        length = container.duration / av.time_base if container.duration else None

        def show(frame: Any, until: float) -> None:
            """Take this frame for every moment before `until`."""
            data = None  # made once, and only if the frame is on screen at some moment
            while (at := len(found) * every) < until - _SLACK:
                if len(found) == max_frames:
                    raise _too_many(path, every, max_frames, length)
                data = data or _png(av, stream, frame, max_size)
                found.append((round(at, 3), data))

        start, shown = 0.0, None
        for seconds, frame in timed_frames(path.name, container, stream):
            if shown is not None:
                show(shown, seconds)
            start, shown = seconds, frame
        if shown is None:
            raise ValueError(f"{path.name} has no frame with a time that can be decoded")
        hold = float((shown.duration or 0) * shown.time_base)
        show(shown, start + max(hold, 2 * _SLACK))  # its own moment, even without a duration
    return found


def _cached(folder: Path) -> list[Attachment] | None:
    """The frames of a complete and unchanged folder, else None."""
    try:
        rows = json.loads((folder / _INDEX).read_text("utf-8"))
        frames = [
            Attachment(
                kind="image",
                mime="image/png",
                uri=(folder / name).as_posix(),
                sha256=digest,
                at=at,
            )
            for name, digest, at in rows
        ]
        for frame in frames:
            digest_attachment(frame)
    except (OSError, ValueError, TypeError):
        return None
    return frames or None


def _store(folder: Path, found: list[tuple[float, bytes]]) -> list[Attachment]:
    """Write the folder whole or not at all; if another one was quicker, use its frames."""
    folder.parent.mkdir(parents=True, exist_ok=True)
    ignore_in_git(folder.parent.parent)
    temp = Path(tempfile.mkdtemp(prefix=f".{folder.name[:8]}-", dir=folder.parent))
    try:
        rows = []
        for number, (at, data) in enumerate(found):
            name = f"{number:06d}.png"
            (temp / name).write_bytes(data)
            rows.append([name, hashlib.sha256(data).hexdigest(), at])
        (temp / _INDEX).write_text(json.dumps(rows), "utf-8")
        for attempt in range(5):
            try:
                temp.rename(folder)
            except OSError:
                if frames := _cached(folder):
                    return frames
                shutil.rmtree(folder, ignore_errors=True)  # incomplete or damaged
                time.sleep(0.05 * attempt)  # Windows: a scanner may hold a new file
            else:
                break
        if frames := _cached(folder):
            return frames
        raise OSError(f"cannot write the frames to {folder}")
    finally:
        shutil.rmtree(temp, ignore_errors=True)


def video_frames(
    path: str | Path,
    *,
    every: float = 1.0,
    max_frames: int = 60,
    max_size: int = 768,
    cache_dir: str | Path | None = None,
) -> list[Attachment]:
    """PNG frames of a video, one every so many seconds, as image attachments with their time.

    For each moment 0, every, 2 * every, ... until the end it takes the frame on screen then;
    `at` is that moment, counted from the first frame. Frames come out upright, with square
    pixels, no side longer than max_size. They are kept in cache_dir (.judgeleague/frames).
    A video that would give more than max_frames raises ValueError: nothing is cut off.
    Needs PyAV: pip install "judgeleague[video]".
    """
    if (
        isinstance(every, bool)
        or not isinstance(every, int | float)
        or not 0.001 <= every < math.inf
    ):
        raise ValueError(f"every must be a number of seconds, at least 0.001, got {every!r}")
    for name, value in (("max_frames", max_frames), ("max_size", max_size)):
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(f"{name} must be a whole number above 0, got {value!r}")
    av = import_av("video_frames")
    path = Path(path)
    if not path.is_file():
        raise ValueError(f"no such video file: {path}")
    with path.open("rb") as file:
        digest = hashlib.file_digest(file, "sha256").hexdigest()
    made_by = json.dumps([digest, float(every), max_size, _ENCODING, av.__version__])
    folder = Path(cache_dir or _FRAMES_DIR) / hashlib.sha256(made_by.encode()).hexdigest()[:32]
    if frames := _cached(folder):
        if len(frames) > max_frames:
            # The cache does not know the length; the video ends within `every` of its last frame.
            raise _too_many(path, every, max_frames, (frames[-1].at or 0) + every)
        return frames
    return _store(folder, _decode(av, path, every, max_frames, max_size))
