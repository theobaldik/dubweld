"""Place the donor by its pictures: finds the segments whose music and effects are too sparse to form a level."""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np

from dubweld.levels import viterbi
from dubweld.video import BLACK_LUMA, Clip, normalize_frames

log = logging.getLogger(__name__)

# Keyframes of the same shot in two releases correlate around 0.99; another take from the same camera stays below
KEYFRAME_MATCH = 0.97
FRAME_MATCH = 0.95
MIN_KEYFRAMES = 3
# A held shot matches a frame or so off
JITTER_FRAMES = 1.5
MAX_MISSES = 3
# Shorter pieces of footage between two stretches are not worth a segment of their own
MIN_INSERT = 2.0
CHUNK = 256


@dataclass
class Stretch:
    """
    Donor footage found at one place of the target: [start, end] in stretched donor seconds on the donor's clock,
    `offset` (video) seconds to add to land on the target, and how many frames confirmed it.
    """

    start: float
    end: float
    offset: float
    frames: int


@dataclass
class Join:
    """
    What the pictures say about the cut between two stretches: the earlier one matches up to `last`, the later one from
    `first` (stretched donor seconds, video clock).
    """

    last: float
    first: float


def _sample(clip: Clip, times: np.ndarray, frame: float) -> np.ndarray:
    """Index of the clip's frame nearest to each time, or -1 where the clip has none."""
    right = np.searchsorted(clip.times, times)
    before, after = np.clip(right - 1, 0, len(clip) - 1), np.clip(right, 0, len(clip) - 1)
    closer = np.abs(clip.times[before] - times) <= np.abs(clip.times[after] - times)
    i = np.where(closer, before, after)
    return np.where(np.abs(clip.times[i] - times) <= frame, i, -1)


def _clusters(offsets: np.ndarray, tolerance: float) -> list[float]:
    """Offsets at least `MIN_KEYFRAMES` keyframes agree on, most frequent first."""
    left = np.sort(offsets)
    out: list[float] = []
    while len(left) >= MIN_KEYFRAMES:
        counts = np.searchsorted(left, left + tolerance, "right") - np.searchsorted(left, left - tolerance, "left")
        k = int(np.argmax(counts))
        if counts[k] < MIN_KEYFRAMES:
            break
        near = np.abs(left - left[k]) <= tolerance
        out.append(float(np.median(left[near])))
        left = left[~near]
    return out


def find_stretches(keys: Clip, donor: Clip, frame: float) -> list[Stretch]:
    """
    Where the donor's footage sits on the target, in order; both files play forward through the result.

    :param keys: the target's keyframes
    :param donor: every frame of the donor, on the stretched clock
    :param frame: frame duration, seconds
    """
    bright = keys.frames.mean(axis=1) >= BLACK_LUMA
    times = keys.times[bright]
    if len(times) < MIN_KEYFRAMES or len(donor) == 0:
        return []
    kf, df = normalize_frames(keys.frames[bright]), normalize_frames(donor.frames)
    best = np.zeros(len(times), dtype=int)
    score = np.zeros(len(times))
    for i in range(0, len(times), CHUNK):
        corr = kf[i : i + CHUNK] @ df.T
        best[i : i + CHUNK] = corr.argmax(axis=1)
        score[i : i + CHUNK] = corr.max(axis=1)
    tolerance = JITTER_FRAMES * frame
    offsets = times - donor.times[best]
    levels = _clusters(offsets[score >= KEYFRAME_MATCH], tolerance)
    if not levels:
        return []
    # A held shot has its best match anywhere within it, so ask at each level instead of trusting the best match
    hits = np.zeros((len(times), len(levels)))
    for j, level in enumerate(levels):
        at = _sample(donor, times - level, frame)
        hits[:, j] = (at >= 0) & (np.einsum("ij,ij->i", kf, df[at]) >= KEYFRAME_MATCH)
    path = viterbi(hits)
    found: list[Stretch] = []
    edges = np.flatnonzero(np.diff(path)) + 1
    for idx in np.split(np.arange(len(times)), edges):
        level = levels[int(path[idx[0]])]
        hit = idx[hits[idx, path[idx[0]]] > 0]
        if len(hit) < MIN_KEYFRAMES:
            continue
        near = hit[np.abs(offsets[hit] - level) <= tolerance]
        offset = float(np.median(offsets[near])) if len(near) else level
        if found and abs(found[-1].offset - offset) <= tolerance:
            found[-1].end = float(times[hit[-1]]) - found[-1].offset
            found[-1].frames += len(hit)
        else:
            found.append(Stretch(float(times[hit[0]]) - offset, float(times[hit[-1]]) - offset, offset, len(hit)))
    # Recycled footage (titles, a flashback) runs backwards in the donor
    while True:
        bad = next((i for i, (p, n) in enumerate(zip(found, found[1:])) if n.start < p.end), None)
        if bad is None:
            return found
        del found[bad if found[bad].frames < found[bad + 1].frames else bad + 1]


def drift(keys: Clip, donor: Clip, stretches: list[Stretch], frame: float) -> float:
    """
    How fast (seconds per second) the pictures run away from `stretches`: near 0 under the right speed ratio.

    Each keyframe is found again within a few frames of where its stretch puts it.
    """
    near = np.arange(-4, 5) * frame
    dt: list[float] = []
    do: list[float] = []
    for s in stretches:
        idx = np.flatnonzero((keys.times >= s.start + s.offset) & (keys.times <= s.end + s.offset))
        if len(idx) < MIN_KEYFRAMES:
            continue
        kf = normalize_frames(keys.frames[idx])
        at = np.stack([_sample(donor, keys.times[idx] - s.offset + d, frame) for d in near], axis=1)
        corr = np.einsum("ij,ikj->ik", kf, normalize_frames(donor.frames[at.ravel()]).reshape(*at.shape, -1))
        corr[at < 0] = -1.0
        best = at[np.arange(len(idx)), corr.argmax(axis=1)]
        ok = corr.max(axis=1) >= KEYFRAME_MATCH
        t, o = keys.times[idx][ok], (keys.times[idx] - donor.times[best])[ok]
        if len(t):
            dt += list(t - t.mean())
            do += list(o - o.mean())
    x, y = np.array(dt), np.array(do)
    return float(x @ y / (x @ x)) if len(x) and x @ x > 0 else 0.0


def _reach(match: np.ndarray) -> int:
    """How many leading entries belong to a run of matches with at most `MAX_MISSES` misses in a row."""
    good = np.flatnonzero(match)
    if len(good) == 0 or good[0] > MAX_MISSES:
        return 0
    holes = np.flatnonzero(np.diff(good) > MAX_MISSES + 1)
    return int(good[holes[0]] if len(holes) else good[-1]) + 1


def _longest_diagonal(donor: np.ndarray, target: np.ndarray, threshold: float) -> tuple[int, int, int]:
    """
    The longest run of consecutive matches between two series of normalized frames: (length, donor, target) indices.
    """
    length = np.zeros(len(target) + 1, dtype=int)
    best = (0, 0, 0)
    for i in range(len(donor)):
        # In chunks: all pairs of two 20-minute stretches would take gigabytes
        if i % CHUNK == 0:
            ok = donor[i : i + CHUNK] @ target.T >= threshold
        length[1:] = np.where(ok[i % CHUNK], length[:-1] + 1, 0)
        k = int(np.argmax(length))
        if length[k] > best[0]:
            n = int(length[k])
            best = (n, i - n + 1, k - n)
    return best


def settle(
    donor: Clip, target: Clip, before: Stretch, after: Stretch, frame: float
) -> tuple[list[Stretch], list[Join]]:
    """
    Follow both stretches frame by frame to where they stop matching, and find short pieces in what is left between.

    :param donor: donor frames (stretched clock) from `before.end` to `after.start` or more
    :param target: the target's frames over the same material
    :return: the short stretches found in between, and the joins (one more than the stretches)
    """
    sel = (donor.times >= before.end - frame / 2) & (donor.times <= after.start + frame / 2)
    t, frames = donor.times[sel], donor.frames[sel]
    if len(t) == 0 or len(target) == 0:
        return [], [Join(before.end, after.start)]
    df, tf = normalize_frames(frames), normalize_frames(target.frames)
    dark, target_dark = frames.mean(axis=1) < BLACK_LUMA, target.frames.mean(axis=1) < BLACK_LUMA

    def matches(offset: float) -> np.ndarray:
        at = _sample(target, t + offset, frame)
        same = np.einsum("ij,ij->i", df, tf[at]) >= FRAME_MATCH
        return (at >= 0) & (same | (dark & target_dark[at]))

    n_before, n_after = _reach(matches(before.offset)), _reach(matches(after.offset)[::-1])
    last = float(t[n_before - 1] + frame) if n_before else before.end
    first = float(t[len(t) - n_after]) if n_after else after.start

    rest = np.flatnonzero((t >= last - frame / 2) & (t < first - frame / 2) & ~dark)
    room = np.flatnonzero((target.times >= last + before.offset - frame / 2) & (target.times < first + after.offset))
    if min(len(rest), len(room)) * frame >= MIN_INSERT:
        rest = np.arange(rest[0], rest[-1] + 1)
        n, i, k = _longest_diagonal(df[rest], tf[room], KEYFRAME_MATCH)
        if n * frame >= MIN_INSERT:
            start = float(t[rest[i]])
            piece = Stretch(start, start + (n - 1) * frame, float(target.times[room[k]]) - start, n)
            left, left_joins = settle(donor, target, Stretch(before.start, last, before.offset, 0), piece, frame)
            right, right_joins = settle(donor, target, piece, Stretch(first, after.end, after.offset, 0), frame)
            return [*left, piece, *right], left_joins + right_joins
    return [], [Join(last, first)]
