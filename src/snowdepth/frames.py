"""Locate and parse the staff-gage image files.

File names follow ``CAM-YYYYMMDD_HHMMSS.ext`` (UTC), per the imagery readme.
"""
from __future__ import annotations

import os
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

DEFAULT_ROOT = Path(os.environ.get("SNOWDEPTH_IMAGE_ROOT", "/Users/rjackson/photography"))
CAMERAS = ("BrinnoN", "BrinnoE", "gamecameraN")

_NAME_RE = re.compile(r"^(?P<cam>[A-Za-z]+)-(?P<ts>\d{8}_\d{6})\.(?:png|jpg)$", re.IGNORECASE)


@dataclass(frozen=True)
class Frame:
    camera: str
    time: datetime  # timezone-aware UTC
    path: Path

    @property
    def stamp(self) -> str:
        return self.time.strftime("%Y-%m-%d %H:%M:%S")


def parse_name(path: Path) -> Frame | None:
    m = _NAME_RE.match(path.name)
    if not m:
        return None
    t = datetime.strptime(m["ts"], "%Y%m%d_%H%M%S").replace(tzinfo=timezone.utc)
    return Frame(m["cam"], t, path)


def list_frames(camera: str, root: Path = DEFAULT_ROOT) -> list[Frame]:
    """All frames for one camera, sorted by time."""
    if camera not in CAMERAS:
        raise ValueError(f"unknown camera {camera!r}; expected one of {CAMERAS}")
    frames = [f for p in (root / camera).iterdir() if (f := parse_name(p))]
    return sorted(frames, key=lambda f: f.time)


def between(frames: list[Frame], start: str, end: str) -> list[Frame]:
    """Frames with start <= time < end; bounds like '2026-11-28T14:00' (UTC)."""
    t0 = datetime.fromisoformat(start).replace(tzinfo=timezone.utc)
    t1 = datetime.fromisoformat(end).replace(tzinfo=timezone.utc)
    return [f for f in frames if t0 <= f.time < t1]


def stratified_sample(frames: list[Frame], n: int, event: tuple[str, str] | None = None,
                      event_fraction: float = 0.4) -> list[Frame]:
    """Deterministic sample of ``n`` frames, evenly spaced in time.

    If ``event`` is given, ``event_fraction`` of the sample is drawn evenly from
    that window (e.g. the snow event) and the rest from the remaining frames, so
    the annotation set covers the interesting transitions.
    """
    def even(items: list[Frame], k: int) -> list[Frame]:
        if k <= 0 or not items:
            return []
        if k >= len(items):
            return list(items)
        step = len(items) / k
        return [items[int(i * step + step / 2)] for i in range(k)]

    if event is None:
        return even(frames, n)
    in_event = between(frames, *event)
    ev_set = set(in_event)
    rest = [f for f in frames if f not in ev_set]
    k_ev = round(n * event_fraction)
    return sorted(even(in_event, k_ev) + even(rest, n - k_ev), key=lambda f: f.time)
