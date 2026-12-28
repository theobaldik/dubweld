"""Tiny grayscale frames: black runs, scene cuts and video offsets between two releases."""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from dubweld.errors import ToolError
from dubweld.ffmpeg import Tools, run_logged
from dubweld.probe import MediaInfo

log = logging.getLogger(__name__)

WIDTH = 32
HEIGHT = 18
BLACK_LUMA = 20.0
MIN_BLACK_FRAMES = 3
SCENE_CUT_CORRELATION = 0.5
MATCH_BLOCK = 12
# The pair of videos is compared on clips this long (s), and believed from this correlation on
PAIR_CLIP = 6.0
PAIR_MIN_CORRELATION = 0.6


@dataclass
class Clip:
    """Consecutive frames of one video; `times` are on the clock of the file's chosen audio stream (seconds)."""

    frames: np.ndarray
    times: np.ndarray

    def __len__(self) -> int:
        return len(self.times)


@dataclass
class Run:
    """A stretch of time [start, end) in seconds."""

    start: float
    end: float

    @property
    def middle(self) -> float:
        return (self.start + self.end) / 2

    @property
    def length(self) -> float:
        return self.end - self.start


class VideoReader:
    """
    Decodes short ranges of a file's video as tiny gray frames, on the audio clock scaled by `scale`
    (the speed ratio for the donor, 1 for the target).
    """

    def __init__(self, info: MediaInfo, audio_index: int, scale: float = 1.0, tools: Tools | None = None) -> None:
        if info.video is None:
            raise ValueError(f"{info.path.name} has no video stream")
        self.path: Path = info.path
        self.video = info.video
        self.audio_start: float = info.audio_stream(audio_index).first_sample_time
        self.file_start: float = info.start_time
        self.scale: float = scale
        self.tools: Tools = tools or Tools()
        self.duration: float = info.duration

    @property
    def frame_duration(self) -> float:
        return self.scale / float(self.video.fps)

    def clip(self, start: float, end: float) -> Clip:
        """Frames whose (scaled audio-clock) time lies in [start, end)."""
        half = 0.5 / float(self.video.fps)
        pts0 = max(0.0, start / self.scale + self.audio_start)
        pts1 = min(self.duration + max(0.0, self.file_start), end / self.scale + self.audio_start)
        if pts1 <= pts0:
            return Clip(np.zeros((0, WIDTH * HEIGHT), np.uint8), np.zeros(0))
        options: list[str] = []
        # ffmpeg's -ss counts from the file's start time, which AAC priming can make negative
        seek = pts0 - half - self.file_start
        if seek > 0:
            options += ["-ss", f"{seek:.6f}"]
        options += ["-t", f"{pts1 - self.file_start - max(0.0, seek) + half:.6f}"]
        frames, pts = self._decode(options)
        # A Matroska timestamp is off by up to half a millisecond
        inside = (pts >= pts0 - 0.001) & (pts < pts1 - half)
        return Clip(frames=frames[inside], times=(pts[inside] - self.audio_start) * self.scale)

    def keyframes(self) -> Clip:
        """Only the keyframes of the whole file: several times faster than decoding every frame."""
        frames, pts = self._decode(["-skip_frame", "nokey"])
        return Clip(frames=frames, times=(pts - self.audio_start) * self.scale)

    def _decode(self, options: list[str]) -> tuple[np.ndarray, np.ndarray]:
        """
        Frames and their timestamps in the file, with ffmpeg input `options`.

        The timestamps are read, not counted: with a frame missing or a variable frame rate, counted ones drift.
        """
        # Deblocking is invisible at 32x18 and costs ~10 % of the decode
        cmd = [self.tools.ffmpeg, "-nostdin", "-hide_banner", "-nostats", "-v", "info", "-skip_loop_filter", "all"]
        cmd += [*options, "-copyts", "-i", str(self.path), "-map", f"0:v:{self.video.video_index}"]
        cmd += ["-an", "-sn", "-dn"]
        # Raw video can't carry timestamps; showinfo logs them
        cmd += ["-vf", f"scale={WIDTH}:{HEIGHT}:flags=area,format=gray,showinfo=checksum=0"]
        cmd += ["-fps_mode", "passthrough", "-f", "rawvideo", "-"]
        raw, logged = run_logged(cmd)
        # Not pts_time: older ffmpeg rounds it to six digits, 10 ms past 1000 s
        base = re.search(rb"config in time_base: (\d+)/(\d+)", logged)
        unit = int(base[1]) / int(base[2]) if base else 0.0
        pts = np.array([int(x) for x in re.findall(rb" pts:\s*(-?\d+) ", logged)]) * unit
        size = WIDTH * HEIGHT
        if len(raw) != len(pts) * size:
            raise ToolError(f"{len(raw) // size} frames but {len(pts)} timestamps in {self.path.name}")
        return np.frombuffer(raw, dtype=np.uint8).reshape(-1, size), pts


def black_runs(clip: Clip, frame_duration: float) -> list[Run]:
    """Runs of at least `MIN_BLACK_FRAMES` frames with mean luma below `BLACK_LUMA`."""
    if len(clip) == 0:
        return []
    dark = clip.frames.mean(axis=1) < BLACK_LUMA
    edges = np.diff(np.concatenate([[0], dark.astype(int), [0]]))
    starts, ends = np.where(edges == 1)[0], np.where(edges == -1)[0]
    return [
        Run(float(clip.times[s]), float(clip.times[e - 1] + frame_duration))
        for s, e in zip(starts, ends)
        if e - s >= MIN_BLACK_FRAMES
    ]


def normalize_frames(frames: np.ndarray) -> np.ndarray:
    """Zero-mean, unit-length frames, so a dot product is their correlation; flat frames become zero."""
    f = frames.astype(np.float32)
    f -= f.mean(axis=1, keepdims=True)
    norm = np.linalg.norm(f, axis=1, keepdims=True)
    return f / np.where(norm > 1e-3, norm, np.inf)


def scene_cuts(clip: Clip) -> list[float]:
    """Times of hard cuts: consecutive frames whose correlation drops below `SCENE_CUT_CORRELATION`."""
    if len(clip) < 2:
        return []
    f = normalize_frames(clip.frames)
    corr = np.einsum("ij,ij->i", f[:-1], f[1:])
    bright = (clip.frames.mean(axis=1) >= BLACK_LUMA)[1:] & (clip.frames.mean(axis=1) >= BLACK_LUMA)[:-1]
    return [float(clip.times[i + 1]) for i in np.where((corr < SCENE_CUT_CORRELATION) & bright)[0]]


def match_offset(donor: Clip, target: Clip, center: float, radius: float, step: float) -> tuple[float, float] | None:
    """
    Video offset (target time - donor time) that best matches the clips, searched within center ± radius.

    :return: (offset seconds, mean correlation), or None when the clips are too dark or flat to tell
    """
    if len(donor) < MATCH_BLOCK or len(target) < MATCH_BLOCK:
        return None
    df = normalize_frames(donor.frames)
    tf = normalize_frames(target.frames)
    usable = np.isfinite(df).all(axis=1) & (np.abs(df).sum(axis=1) > 0)
    if usable.sum() < MATCH_BLOCK:
        return None
    best: tuple[float, float] | None = None
    for v in np.arange(center - radius, center + radius + step / 2, step):
        idx = np.searchsorted(target.times, donor.times + v)
        idx = np.clip(idx, 1, len(target) - 1)
        prev_closer = np.abs(target.times[idx - 1] - (donor.times + v)) < np.abs(target.times[idx] - (donor.times + v))
        idx = idx - prev_closer
        inside = (donor.times + v >= target.times[0]) & (donor.times + v <= target.times[-1]) & usable
        if inside.sum() < MATCH_BLOCK:
            continue
        corr = float(np.mean(np.einsum("ij,ij->i", df[inside], tf[idx[inside]])))
        if best is None or corr > best[1]:
            best = (float(v), corr)
    return best


class VideoPair:
    """Both videos, for measuring their offset around a given stretched donor time."""

    def __init__(self, target: VideoReader, donor: VideoReader) -> None:
        self.target = target
        self.donor = donor
        self._memo: dict[tuple[float, float], float | None] = {}

    def offset_of(self, times: list[float], audio_offset: float) -> float | None:
        """Median video offset around stretched donor `times`, each searched within `audio_offset` ± 1 s."""
        values = [v for v in (self._offset_at(t - PAIR_CLIP / 2, audio_offset) for t in times) if v is not None]
        return float(np.median(values)) if values else None

    def _offset_at(self, start: float, audio_offset: float) -> float | None:
        key = (round(start, 1), round(audio_offset, 2))
        if key not in self._memo:
            self._memo[key] = self._match(start, audio_offset)
        return self._memo[key]

    def _match(self, start: float, audio_offset: float) -> float | None:
        try:
            donor = self.donor.clip(start, start + PAIR_CLIP)
            target = self.target.clip(start + audio_offset - 1.5, start + audio_offset + PAIR_CLIP + 1.5)
        except ToolError as e:
            log.debug("video match at %.1f failed: %s", start, e)
            return None
        found = match_offset(donor, target, audio_offset, 1.0, self.target.frame_duration)
        return found[0] if found and found[1] >= PAIR_MIN_CORRELATION else None
