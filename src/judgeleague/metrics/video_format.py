"""video_format: length, size, frame rate and sound of an app's videos, without a model."""

import asyncio
from pathlib import Path

from judgeleague.core.types import MetricResult, Sample, TestCase
from judgeleague.metrics.base import BaseMetric, invalid, register
from judgeleague.metrics.judge import _REASON_LIMIT
from judgeleague.metrics.media import _files, _limit
from judgeleague.video import display_size, import_av, open_video, quarter_turns, timed_frames

_RANGES = ("duration", "width", "height", "frame_rate")


def _measure(path: str) -> dict:
    """Seconds, displayed size, average frame rate and sound; every frame is decoded."""
    av = import_av("video_format")
    with open_video(av, Path(path)) as (container, stream):
        frames, end, last, size = 0, 0.0, None, (0, 0)
        for seconds, frame in timed_frames(Path(path).name, container, stream):
            if not frames:
                width, height = display_size(stream, frame)
                size = (
                    (round(width), height)
                    if quarter_turns(frame) % 2 == 0
                    else (height, round(width))
                )
            frames, end, last = frames + 1, seconds, frame
        sound = bool(container.streams.audio)
    found: dict = {"frames": frames, "sound": sound, "width": size[0], "height": size[1]}
    if last is None:
        return found
    # The last frame stays for its own duration, or as long as the others on average.
    hold = float((last.duration or 0) * last.time_base) or end / max(1, frames - 1)
    found["duration"] = round(end + hold, 3)
    found["frame_rate"] = round(frames / (end + hold), 2) if end + hold > 0 else 0.0
    return found


@register("video_format")
class VideoFormat(BaseMetric):
    """1 if every video of the output is within the limits, else 0. Needs PyAV.

    Durations are seconds; width and height are those shown (after rotation, with square
    pixels); the frame rate is the average over the file's timestamps. sound=True wants an
    audio track, sound=False none, silent or not. Without any option it only checks that the
    video decodes. It says nothing about what the video shows.
    """

    def __init__(
        self,
        name: str | None = None,
        min_duration: float | None = None,
        max_duration: float | None = None,
        min_width: int | None = None,
        max_width: int | None = None,
        min_height: int | None = None,
        max_height: int | None = None,
        min_frame_rate: float | None = None,
        max_frame_rate: float | None = None,
        sound: bool | None = None,
    ) -> None:
        super().__init__(name)
        try:
            import_av("video_format")  # fail here, before any app is called
        except ImportError as error:
            raise ValueError(str(error)) from error
        given = {
            "duration": (min_duration, max_duration),
            "width": (min_width, max_width),
            "height": (min_height, max_height),
            "frame_rate": (min_frame_rate, max_frame_rate),
        }
        for what in _RANGES:
            low, high = given[what]
            least = 1 if what in ("width", "height") else 0
            _limit(f"min_{what}", low, least)
            _limit(f"max_{what}", high, least)
            if low is not None and high is not None and low > high:
                raise ValueError(f"min_{what} is above max_{what}")
        if sound is not None and not isinstance(sound, bool):
            raise ValueError(f"sound must be true or false, got {sound!r}")
        self._ranges, self.sound = given, sound

    def _broken(self, found: dict) -> list[str]:
        """Names of the limits a video does not meet."""
        names = []
        for what in _RANGES:
            low, high = self._ranges[what]
            if low is not None and found[what] < low - 1e-9:
                names.append(f"min_{what}")
            if high is not None and found[what] > high + 1e-9:
                names.append(f"max_{what}")
        if self.sound is not None and found["sound"] != self.sound:
            names.append("sound")
        return names

    async def _evaluate(self, case: TestCase, sample: Sample, repeat: int) -> MetricResult:
        files = _files(sample, "video", "video")
        if isinstance(files, MetricResult):
            return files
        notes, passed = [], True
        for attachment in files:
            name = Path(attachment.uri).name
            try:
                found = await asyncio.to_thread(_measure, attachment.uri)
            except (OSError, ValueError) as error:
                return invalid(f"cannot read the video {name}: {error}")
            if not found["frames"]:
                notes.append(f"{name} holds no frames")
                passed = False
                continue
            broken = self._broken(found)
            passed = passed and not broken
            notes.append(
                f"{name}: {found['duration']:.2f} s, {found['width']}x{found['height']}, "
                f"{found['frame_rate']:g} fps, {'sound' if found['sound'] else 'no sound'}"
                + (f" (breaks {', '.join(broken)})" if broken else "")
            )
        return MetricResult(value=int(passed), reason="; ".join(notes)[:_REASON_LIMIT])
