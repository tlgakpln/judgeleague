"""Checks on generated images and recordings without a model: pixel size, loudness and length."""

import asyncio
import math
from pathlib import Path
from typing import BinaryIO

from judgeleague.core.types import Attachment, MetricResult, Sample, TestCase
from judgeleague.metrics.base import BaseMetric, invalid, register
from judgeleague.metrics.judge import _REASON_LIMIT
from judgeleague.providers.files import digest_attachment

_WINDOW = 0.02  # seconds; silence is measured in windows of this length
_READ_BYTES = 1_000_000  # of a recording at a time
_MAX_RATE, _MAX_CHANNELS = 768_000, 64  # beyond these the header is damaged
# Start-of-frame markers: C0-CF without DHT (C4), JPG (C8) and DAC (CC).
_SOF = frozenset(range(0xC0, 0xD0)) - {0xC4, 0xC8, 0xCC}


def _files(sample: Sample, kind: str, noun: str) -> list[Attachment] | MetricResult:
    """The output's local, unchanged files of this kind, or the result that ends the check."""
    if not sample.attachments:
        return MetricResult(value=0, reason=f"the app returned no {noun}")
    files = [file for file in sample.attachments if file.kind == kind]
    if not files:
        return invalid(f"no {noun}: the output has no {kind} attachment")
    for file in files:
        if file.is_remote:
            return invalid(f"a remote file cannot be read here: {file.uri}")
        try:
            digest_attachment(file)
        except ValueError as error:
            return invalid(str(error))
    return files


def _limit(name: str, value: object, low: float, high: float = math.inf) -> None:
    """Fail on an option that is not a number from low to high; None switches it off."""
    if value is None:
        return
    if isinstance(value, int | float) and not isinstance(value, bool):
        if math.isfinite(value) and low <= value <= high:
            return
    upper = "" if high == math.inf else f" to {high:g}"
    raise ValueError(f"{name} must be a number from {low:g}{upper}, got {value!r}")


def _ratio(text: str) -> float:
    try:
        width, height = (float(part) for part in text.split(":"))
    except (AttributeError, ValueError):
        width = height = 0.0
    if not (0 < width < math.inf and 0 < height < math.inf):
        # YAML reads an unquoted 16:9 as the number 969.
        raise ValueError(f'aspect_ratio must be text such as "16:9" (quoted), got {text!r}')
    return width / height


def _take(file: BinaryIO, count: int) -> bytes:
    data = file.read(count)
    if len(data) < count:
        raise ValueError("the file ends before its size is given")
    return data


def _number(data: bytes, order: str = "big") -> int:
    return int.from_bytes(data, "little" if order == "little" else "big")


def _jpeg_size(file: BinaryIO) -> tuple[int, int]:
    """Walk the segments to the first start-of-frame; an EXIF thumbnail is skipped whole."""
    file.seek(2)
    while True:
        if _take(file, 1) != b"\xff":
            raise ValueError("damaged JPEG: a marker was expected")
        marker = _take(file, 1)[0]
        while marker == 0xFF:  # fill bytes
            marker = _take(file, 1)[0]
        if marker == 0x01 or 0xD0 <= marker <= 0xD8:  # markers without a segment
            continue
        if marker in (0x00, 0xD9, 0xDA):
            raise ValueError("damaged JPEG: no frame header before the image data")
        length = _number(_take(file, 2))
        if length < 2:
            raise ValueError("damaged JPEG: impossible segment length")
        if marker in _SOF:
            frame = _take(file, 5)  # precision, height, width
            return _number(frame[3:5]), _number(frame[1:3])
        file.seek(length - 2, 1)


def _webp_size(head: bytes) -> tuple[int, int]:
    chunk, data = head[12:16], head[20:30]
    if chunk == b"VP8 " and len(data) == 10 and data[3:6] == b"\x9d\x01\x2a" and not data[0] & 1:
        return _number(data[6:8], "little") & 0x3FFF, _number(data[8:10], "little") & 0x3FFF
    if chunk == b"VP8L" and len(data) >= 5 and data[0] == 0x2F:
        bits = _number(data[1:5], "little")
        return (bits & 0x3FFF) + 1, (bits >> 14 & 0x3FFF) + 1
    if chunk == b"VP8X" and len(data) == 10:
        return _number(data[4:7], "little") + 1, _number(data[7:10], "little") + 1
    raise ValueError("damaged or unknown kind of WebP")


def _image_size(path: str) -> tuple[int, int]:
    """(width, height) from the header of a PNG, JPEG, GIF or WebP file."""
    with open(path, "rb") as file:
        head = file.read(30)
        if head.startswith(b"\x89PNG\r\n\x1a\n"):
            if len(head) < 24 or head[8:16] != b"\0\0\0\x0dIHDR":
                raise ValueError("damaged PNG: no IHDR header")
            size = _number(head[16:20]), _number(head[20:24])
        elif head.startswith(b"\xff\xd8"):
            size = _jpeg_size(file)
        elif head.startswith((b"GIF87a", b"GIF89a")) and len(head) >= 10:
            size = _number(head[6:8], "little"), _number(head[8:10], "little")
        elif head.startswith(b"RIFF") and head[8:12] == b"WEBP":
            size = _webp_size(head)
        else:
            raise ValueError("not a PNG, JPEG, GIF or WebP file")
    if 0 in size:
        raise ValueError("the header gives no size")
    return size


@register("image_size")
class ImageSize(BaseMetric):
    """1 if every image of the output has the wanted size and shape, else 0.

    aspect_ratio is text such as "16:9"; tolerance is relative (0.02: 2 % off still passes).
    Width and height are those in the header of a PNG, JPEG, GIF or WebP file: an EXIF
    orientation is ignored, so a photo stored sideways is measured as stored. It says nothing
    about whether the picture is good.
    """

    def __init__(
        self,
        name: str | None = None,
        min_width: int | None = None,
        min_height: int | None = None,
        aspect_ratio: str | None = None,
        tolerance: float = 0.02,
    ) -> None:
        super().__init__(name)
        if min_width is None and min_height is None and aspect_ratio is None:
            raise ValueError("give min_width, min_height or aspect_ratio")
        _limit("min_width", min_width, 1)
        _limit("min_height", min_height, 1)
        _limit("tolerance", tolerance, 0)
        self.min_width, self.min_height, self.tolerance = min_width, min_height, tolerance
        self.aspect_ratio = aspect_ratio
        self._ratio = None if aspect_ratio is None else _ratio(aspect_ratio)

    def _meets(self, width: int, height: int) -> bool:
        off = 0.0 if self._ratio is None else abs(width / height / self._ratio - 1)
        return (
            width >= (self.min_width or 0)
            and height >= (self.min_height or 0)
            and off <= self.tolerance + 1e-9
        )

    async def _evaluate(self, case: TestCase, sample: Sample, repeat: int) -> MetricResult:
        files = _files(sample, "image", "image")
        if isinstance(files, MetricResult):
            return files
        wrong = []
        for attachment in files:
            name = Path(attachment.uri).name
            try:
                width, height = _image_size(attachment.uri)
            except (OSError, ValueError) as error:
                return invalid(f"cannot read the size of {name}: {error}")
            if not self._meets(width, height):
                wrong.append(f"{name} is {width}x{height}")
        if not wrong:
            return MetricResult(value=1)
        return MetricResult(value=0, reason="; ".join(wrong)[:_REASON_LIMIT])


def _wav_format(file: BinaryIO) -> tuple[int, int, int, int]:
    """(channels, bytes per sample, rate, bytes of sound); the file stands at the sound then.

    Not the wave module: which formats it takes depends on the Python version, and it hands out
    floating point samples as if they were whole numbers.
    """
    head = file.read(12)
    if not (head.startswith(b"RIFF") and head[8:] == b"WAVE"):
        raise ValueError("not a WAV file")
    found = None
    while True:
        name, size = _take(file, 4), _number(_take(file, 4), "little")
        if name == b"data":
            if found is None:
                raise ValueError("damaged WAV: the sound comes before its format")
            if not size and file.read(1):  # some streaming writers never fill it in
                raise ValueError("the header gives the sound no length")
            return *found, size
        if name != b"fmt ":
            file.seek(size + size % 2, 1)
            continue
        data = _take(file, size + size % 2) if 16 <= size <= 1000 else b""
        if not data:
            raise ValueError("damaged WAV: impossible format header")
        code, channels = _number(data[:2], "little"), _number(data[2:4], "little")
        if code == 0xFFFE and size >= 40:  # "extensible": the real code opens the GUID
            code = _number(data[24:26], "little")
        if code != 1:
            raise ValueError(f"the samples are not PCM (format {code})")
        bits = _number(data[14:16], "little")
        found = channels, (bits + 7) // 8, _number(data[4:8], "little")


def _measure(path: str, silence_db: float) -> dict[str, float]:
    """Frames, seconds, longest silence and clipped share of a PCM WAV file, read in chunks."""
    import numpy as np

    with open(path, "rb") as file:
        channels, width, rate, left = _wav_format(file)
        if not (1 <= width <= 4 and 1 <= channels <= _MAX_CHANNELS and 1 <= rate <= _MAX_RATE):
            raise ValueError(f"unusable header: {channels} channels, {8 * width} bit, {rate} Hz")
        full, frame = 1 << (8 * width - 1), channels * width
        promised = left // frame
        quiet = (full * 10 ** (silence_db / 20)) ** 2  # mean square of a window
        window = max(1, round(rate * _WINDOW))
        step = window * max(1, _READ_BYTES // (window * frame))
        frames = clipped = silent = longest = 0
        while data := file.read(min(step * frame, left)):
            left -= len(data)
            data = data[: len(data) - len(data) % frame]  # a cut-off file may end mid-frame
            if not data:
                break
            samples: np.ndarray
            if width == 1:  # unsigned, unlike the others
                samples = np.frombuffer(data, np.uint8).astype(np.int32) - 128
            elif width == 3:  # no 24-bit type: shift into 32 bits and back to keep the sign
                wide = np.zeros((len(data) // 3, 4), np.uint8)
                wide[:, 1:] = np.frombuffer(data, np.uint8).reshape(-1, 3)
                samples = wide.view("<i4").reshape(-1) >> 8
            else:
                samples = np.frombuffer(data, f"<i{width}")
            samples = samples.reshape(-1, channels)
            clipped += int(np.count_nonzero((samples >= full - 1) | (samples <= 1 - full)))
            for start in range(0, len(samples), window):
                part = samples[start : start + window].astype(np.float64)
                # A window is silent only if every channel is.
                silent = silent + len(part) if np.max(np.square(part).mean(axis=0)) < quiet else 0
                longest = max(longest, silent)
            frames += len(samples)
    return {
        "frames": frames,
        "cut": frames < promised,
        "duration": frames / rate,
        "silence": longest / rate,
        "clipping": clipped / max(1, frames * channels),
    }


@register("audio_quality")
class AudioQuality(BaseMetric):
    """1 if every recording of the output is within the limits, else 0. PCM WAV files only.

    max_silence is the longest silent stretch in seconds, start and end included; a window of
    20 ms is silent if its level is under silence_db (dBFS) on every channel. max_clipping is
    the share of samples at full scale; min_duration and max_duration are seconds. A limit
    that is None is off. It says nothing about how natural or pleasant the speech sounds, or
    whether the words are right.
    """

    def __init__(
        self,
        name: str | None = None,
        max_silence: float | None = None,
        max_clipping: float | None = None,
        min_duration: float | None = None,
        max_duration: float | None = None,
        silence_db: float = -50,
    ) -> None:
        super().__init__(name)
        if (max_silence, max_clipping, min_duration, max_duration) == (None,) * 4:
            raise ValueError("give max_silence, max_clipping, min_duration or max_duration")
        _limit("max_silence", max_silence, 0)
        _limit("max_clipping", max_clipping, 0, 1)
        _limit("min_duration", min_duration, 0)
        _limit("max_duration", max_duration, 0)
        _limit("silence_db", silence_db, -200, 0)
        if min_duration is not None and max_duration is not None and min_duration > max_duration:
            raise ValueError("min_duration is above max_duration")
        self.max_silence, self.max_clipping = max_silence, max_clipping
        self.min_duration, self.max_duration = min_duration, max_duration
        self.silence_db = silence_db

    def _broken(self, found: dict[str, float]) -> list[str]:
        """Names of the limits a recording does not meet."""
        checks = (  # (option, measured, limit, 1 for an upper limit or -1 for a lower one)
            ("max_silence", found["silence"], self.max_silence, 1),
            ("max_clipping", found["clipping"], self.max_clipping, 1),
            ("min_duration", found["duration"], self.min_duration, -1),
            ("max_duration", found["duration"], self.max_duration, 1),
        )
        return [
            name
            for name, value, limit, side in checks
            if limit is not None and side * (value - limit) > 1e-9
        ]

    async def _evaluate(self, case: TestCase, sample: Sample, repeat: int) -> MetricResult:
        files = _files(sample, "audio", "recording")
        if isinstance(files, MetricResult):
            return files
        notes, passed = [], True
        for attachment in files:
            name = Path(attachment.uri).name
            try:
                found = await asyncio.to_thread(_measure, attachment.uri, self.silence_db)
            except (OSError, ValueError) as error:
                return invalid(f"cannot read {name}, only PCM WAV files are measured: {error}")
            if not found["frames"]:
                notes.append(f"{name} holds no samples")
                passed = False
                continue
            broken = self._broken(found)
            passed = passed and not broken
            notes.append(
                f"{name}: {found['duration']:.2f} s, longest silence {found['silence']:.2f} s, "
                f"{found['clipping']:.2%} clipped"
                + (f" (breaks {', '.join(broken)})" if broken else "")
                + (" (the file holds less than its header says)" if found["cut"] else "")
            )
        return MetricResult(value=int(passed), reason="; ".join(notes)[:_REASON_LIMIT])
