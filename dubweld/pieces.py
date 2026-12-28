"""Pieces: donor stretches at one offset, from the matches of the music and effects."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

import numpy as np

from dubweld.features import FRAME_RATE, T0, Features
from dubweld.levels import (
    COMPETE_DISTANCE,
    CRISP,
    MEMBER_SCORE,
    TOLERANCE,
    Level,
    find_levels,
    runs_of,
    viterbi,
    weighted_median,
)
from dubweld.plan import Cut
from dubweld.xcorr import DECIMATION, Matcher, OffsetTrack, scores_at_offset

log = logging.getLogger(__name__)

# The donor's unmatched head and tail get a second look with short windows: a closing jingle a few seconds long
# yields too few 8 s windows to form a level
EDGE_WINDOW = 4.0
EDGE_HOP = 1.0
EDGE_MIN = 6.0


@dataclass
class Piece:
    """
    A donor stretch at one offset, before its cuts are placed; all times are stretched donor seconds.

    `start` to `end` is what it claims, `first` to `last` what its matches confirm. `times` are good places to compare
    the videos; `cut` leads to the next piece when the pictures already place it.
    """

    offset: float
    windows: int
    start: float
    end: float
    first: float
    last: float
    times: list[float] = field(default_factory=list)
    video_offset: float | None = None
    cut: Cut | None = None


def level_times(track: OffsetTrack, offset: float, idx: np.ndarray | None = None, n: int = 3) -> list[float]:
    """Centers of the best windows at `offset` (±10 ms), spread over time."""
    sel = np.arange(len(track)) if idx is None else idx
    near = sel[np.abs(track.offsets[sel] - offset) <= 0.010]
    near = near[np.argsort(-track.scores[near])]
    picked: list[float] = []
    for i in near:
        if all(abs(track.times[i] - p) > 30 for p in picked):
            picked.append(float(track.times[i]))
        if len(picked) == n:
            break
    return picked


def _refine_offset(track: OffsetTrack, idx: np.ndarray, level: float) -> tuple[float, int]:
    """The offset the windows `idx` agree on near `level`, and how many do."""
    near = idx[(np.abs(track.offsets[idx] - level) <= TOLERANCE) & (track.scores[idx] >= MEMBER_SCORE)]
    if len(near) == 0:
        return level, 0
    return weighted_median(track.offsets[near], track.scores[near]), len(near)


def pieces_from_audio(matcher: Matcher, donor: Features, track: OffsetTrack, levels: list[Level]) -> list[Piece]:
    """Assign every window to one of `levels` and turn the runs into pieces."""
    scores = np.stack([scores_at_offset(matcher, donor, track, lv.offset) for lv in levels], axis=1)
    pieces: list[Piece] = []
    for r in runs_of(viterbi(scores), scores, track, levels):
        idx = np.arange(r.i0, r.i1 + 1)
        offset, n = _refine_offset(track, idx, levels[r.level].offset)
        first, last = (float(track.times[r.confident[k]]) for k in (0, -1)) if r.confident else (0.0, donor.duration)
        start, end = float(track.times[r.i0]), float(track.times[r.i1])
        pieces.append(Piece(offset, n, start, end, first, last, times=level_times(track, offset, idx, n=2)))
    return pieces


def add_edges(pieces: list[Piece], matcher: Matcher, donor: Features, max_offset: float | None) -> list[Level]:
    """Look for a short segment before the first and after the last piece, add them in place, return their levels."""
    found: list[Level] = []
    for at_end in (False, True):
        near = pieces[-1 if at_end else 0]
        t0, t1 = (near.last, donor.duration) if at_end else (0.0, near.first)
        edge = _edge_level(matcher, donor, t0, t1, near.offset, at_end, max_offset)
        if edge is None:
            continue
        log.info(
            "short segment at the %s: %+.3f s (%d windows of %.0f s)",
            "end" if at_end else "start",
            edge.offset,
            edge.members,
            EDGE_WINDOW,
        )
        found.append(edge)
        start, end = (edge.first, donor.duration) if at_end else (0.0, edge.last)
        piece = Piece(edge.offset, edge.members, start, end, edge.first, edge.last, times=[edge.first, edge.last])
        if at_end:
            near.end = near.last
            pieces.append(piece)
        else:
            near.start = near.first
            pieces.insert(0, piece)
    return found


def _edge_level(
    matcher: Matcher,
    donor: Features,
    t0: float,
    t1: float,
    neighbor: float,
    at_end: bool,
    max_offset: float | None,
) -> Level | None:
    """
    A crisp level in donor [t0, t1] (stretched seconds) that only short windows reveal, or None.

    It must differ from the neighboring segment's offset and keep the target time moving forward: a theme tune that
    recurs elsewhere in the target matches tightly too, but at an offset that runs backwards.
    """
    if t1 - t0 < EDGE_MIN:
        return None
    m = int(round(EDGE_WINDOW * FRAME_RATE))
    m -= m % DECIMATION
    hop = int(round(EDGE_HOP * FRAME_RATE))
    f0 = max(0, int((t0 - T0) * FRAME_RATE) - m // 2)
    f1 = min(donor.n_frames, int((t1 - T0) * FRAME_RATE) + m // 2)
    if f1 - f0 < m:
        return None
    starts = np.unique(np.append(np.arange(f0, f1 - m + 1, hop), f1 - m)).astype(int)
    positions, scores = matcher.search(donor.bands, starts, m, max_offset=max_offset)
    fine = OffsetTrack(
        times=T0 + (starts + m / 2) / FRAME_RATE,
        offsets=(positions - starts) / FRAME_RATE,
        scores=scores,
        starts=starts,
        window_frames=m,
    )
    ok = []
    for lv in find_levels(fine):
        # Close to the neighbor it is more likely the loose dialogue match than a jump
        if lv.crispness < CRISP or abs(lv.offset - neighbor) <= COMPETE_DISTANCE:
            continue
        forward = lv.first + lv.offset >= t0 + neighbor if at_end else lv.last + lv.offset <= t1 + neighbor
        if forward:
            ok.append(lv)
    return max(ok, key=lambda lv: lv.quality, default=None)
