"""Conservative filename clock check for ordered, adjacent camera clips."""
from dataclasses import dataclass
from datetime import datetime
import math
import os
from pathlib import PurePosixPath, PureWindowsPath
import re


_STAMP = re.compile(
    r"(?<![0-9])(?:(?P<date>[0-9]{8}|[0-9]{4}(?P<ds>[-._])[0-9]{2}(?P=ds)[0-9]{2})[ _t-]?)?"
    r"(?P<clock>[0-9]{6}|[0-9]{2}(?P<ts>[-._:])[0-9]{2}(?P=ts)[0-9]{2})(?![0-9])"
)
_SECONDS = re.compile(r"_([0-9]{3})(?=$|[ _.-])")
_CAMERA = re.compile(r"(?:^|[ _.-])(?:cam(?:era)?|ch(?:annel)?|机位|通道|摄像头)"
                     r"[ _-]?([0-9]{1,5}|[a-z])(?=$|[ _.-])")


@dataclass(frozen=True)
class _Start:
    time: datetime
    dated: bool
    pattern: tuple[str, str, str]
    suffix: int | None


def _start(stem):
    """Return None for a missing clock, raise for ambiguous or invalid clocks."""
    matches = list(_STAMP.finditer(stem))
    if not matches:
        if re.search(r"[0-9]{6,}|[0-9]{4}[-._][0-9]{2}[-._][0-9]{2}", stem):
            raise ValueError("Unsupported timestamp")
        return None
    match, = matches  # Two times could be the start and end, or different clocks.
    date = match["date"]
    stamp = re.sub("[^0-9]", "", (date or "20000101") + match["clock"])
    start = datetime.strptime(stamp, "%Y%m%d%H%M%S")
    before, after = stem[:match.start()], stem[match.end():]
    suffix = _SECONDS.match(after)
    if suffix:
        after = after[suffix.end():]
    # Keep the recorder name and timestamp layout, even across midnight.
    layout = re.sub("[0-9]", "#", match[0])
    return _Start(start, bool(date), (before, layout, after), int(suffix[1]) if suffix else None)


def _valid_duration(seconds):
    return (isinstance(seconds, (float, int)) and not isinstance(seconds, bool)
            and seconds > 0 and math.isfinite(seconds))


def contiguous(left, right, duration, mode="auto", *, next_duration=None) -> bool:
    """Check an ordered pair without opening files or using modification times.

    The caller must still check the camera scene. Explicit continuous mode can
    supply missing clocks, but cannot override conflicting times or channels.
    """
    if mode not in ("auto", "continuous") or not _valid_duration(duration):
        return False
    paths = os.fspath(left), os.fspath(right)
    windows = os.name == "nt" or any("\\" in p or PureWindowsPath(p).drive for p in paths)
    path_type = PureWindowsPath if windows else PurePosixPath
    a, b = map(path_type, paths)
    if a.parent != b.parent or a == b or not a.stem or not b.stem:
        return False
    names = a.stem.casefold(), b.stem.casefold()
    try:
        first, second = map(_start, names)
    except ValueError:
        return False
    if first is None or second is None:
        return mode == "continuous" and _CAMERA.findall(names[0]) == _CAMERA.findall(names[1])
    if first.pattern != second.pattern:
        return False
    if first.suffix != second.suffix:
        # A different channel number can look like a duration. Require both
        # actual lengths to confirm a variable _SSS field before ignoring it.
        if not (first.suffix and second.suffix and _valid_duration(next_duration)
                and abs(first.suffix - duration) < .5
                and abs(second.suffix - next_duration) < .5):
            return False
    delta = (second.time - first.time).total_seconds()
    if not first.dated and delta < -43200:
        delta += 86400
    # Subtraction of two whole-second timestamps can lose almost one second.
    return delta > 0 and abs(delta - duration) < 1
