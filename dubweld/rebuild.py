"""Rebuild the pieces from the videos when a segment has too little music and effects for the audio to find it."""

from __future__ import annotations

import logging
from collections.abc import Callable

import numpy as np

from dubweld.align import Join, Stretch, find_stretches, settle
from dubweld.cuts import localize
from dubweld.errors import ToolError
from dubweld.features import FRAME_RATE, Features
from dubweld.levels import COMPETE_DISTANCE, CRISP, Level, find_levels, weighted_median
from dubweld.pieces import Piece
from dubweld.plan import Cut, Evidence, mmss
from dubweld.video import Clip, VideoPair
from dubweld.xcorr import Matcher, OffsetTrack, parabolic

log = logging.getLogger(__name__)

# The donor's audio-video sync error stays well below this; a larger difference is another segment
SAME_SEGMENT = 1.0
# How far from the expected offset a video segment's own music and effects may put it: dialogue is 0.1 s or more away
SYNC_REACH = 0.1
# Two frames: the videos leave no doubt about a cut placed this well
CUT_SLACK = 0.09


def missed_segments(
    video: VideoPair, pieces: list[Piece], max_offset: float | None, progress: Callable[[float], None] | None
) -> tuple[list[Stretch], list[Join]]:
    """
    Every segment the videos show and the joins between them, when the audio missed one of them altogether; else
    nothing.

    A segment full of dialogue has no window that matches, so the audio alone can't tell it is missing.
    """
    try:
        keys = video.target.keyframes()
        if progress:
            progress(0.4)
        frames = video.donor.clip(0.0, video.donor.duration * video.donor.scale)
        if progress:
            progress(1.0)
    except ToolError as e:
        log.warning("cannot compare the videos: %s", e)
        return [], []
    stretches = find_stretches(keys, frames, video.target.frame_duration)
    if max_offset is not None:
        stretches = [s for s in stretches if abs(s.offset) <= max_offset]
    missing = [s for s in stretches if all(abs(s.offset - p.offset) > SAME_SEGMENT for p in pieces)]
    if not missing:
        return [], []
    for s in missing:
        log.info(
            "the videos show a segment the audio missed: %+.3f s at %s (%d keyframes)",
            s.offset,
            mmss(s.start + s.offset),
            s.frames,
        )
    found, joins = [stretches[0]], []
    for nxt in stretches[1:]:
        prev = found[-1]
        try:
            part = video.target.clip(prev.end + prev.offset - 0.5, nxt.start + nxt.offset + 0.5)
        except ToolError as e:
            log.warning("cannot read the target's video near %s: %s", mmss(prev.end + prev.offset), e)
            part = Clip(keys.frames[:0], keys.times[:0])
        between, more = settle(frames, part, prev, nxt, video.target.frame_duration)
        found += [*between, nxt]
        joins += more
    return found, joins


def pieces_from_video(
    stretches: list[Stretch],
    joins: list[Join],
    matcher: Matcher,
    donor: Features,
    track: OffsetTrack,
    levels: list[Level],
) -> list[Piece]:
    """
    Turn the videos' segments into pieces at audio offsets; empty when no crisp level tells how far the donor's audio
    is from its video.

    Every offset is the video's minus that sync error, unless the segment's own music and effects say it better.
    """
    own: list[Level | None] = []
    for s in stretches:
        inside = [
            lv
            for lv in levels
            if lv.crispness >= CRISP
            and abs(lv.offset - s.offset) <= COMPETE_DISTANCE
            and s.start <= (lv.first + lv.last) / 2 <= s.end
        ]
        own.append(max(inside, key=lambda lv: lv.quality, default=None))
    known = [(s.offset - lv.offset, lv.quality) for s, lv in zip(stretches, own) if lv]
    if not known:
        return []
    sync = weighted_median(np.array([shift for shift, _ in known]), np.array([quality for _, quality in known]))
    log.info("the donor's audio is %+.0f ms from its video", sync * 1000)

    pieces: list[Piece] = []
    for s, lv in zip(stretches, own):
        near = _level_near(matcher, donor, track, s.offset - sync, s.start + sync, s.end + sync)
        # Crisp dialogue must not win over music at the expected offset, but with none there the audio is right
        level = near or lv
        offset = level.offset if level else s.offset - sync
        shift = s.offset - offset
        start, end = s.start + shift, s.end + shift
        pieces.append(Piece(offset, level.members if level else 0, start, end, start, end, video_offset=s.offset))
    for p, q, join in zip(pieces, pieces[1:], joins):
        p.cut = _cut_from_video(p, q, join, matcher, donor)
    return pieces


def _level_near(
    matcher: Matcher, donor: Features, track: OffsetTrack, offset: float, t0: float, t1: float
) -> Level | None:
    """The crisp level within `SYNC_REACH` of `offset` among the windows inside donor [t0, t1], or None."""
    m = track.window_frames
    half = m / FRAME_RATE / 2
    idx = np.flatnonzero((track.times - half >= t0 - 0.5) & (track.times + half <= t1 + 0.5))
    reach = int(np.ceil(SYNC_REACH * FRAME_RATE))
    center = int(round(offset * FRAME_RATE))
    times, offsets, scores = [], [], []
    for i in idx:
        start = int(track.starts[i])
        lags = start + center + np.arange(-reach, reach + 1)
        if lags[0] < 0 or lags[-1] > matcher.n - m:
            continue
        v = matcher.ncc(donor.bands[:, start : start + m], lags)
        k = int(np.argmax(v))
        if not 0 < k < len(v) - 1:
            continue
        delta, peak = parabolic(v[k - 1], v[k], v[k + 1])
        times.append(track.times[i])
        offsets.append((lags[k] + delta - start) / FRAME_RATE)
        scores.append(peak)
    if not times:
        return None
    local = OffsetTrack(np.array(times), np.array(offsets), np.array(scores), np.zeros(len(times), dtype=int), m)
    return next((lv for lv in find_levels(local) if lv.crispness >= CRISP), None)


def _cut_from_video(p: Piece, q: Piece, join: Join, matcher: Matcher, donor: Features) -> Cut:
    """The cut between two pieces, followed frame by frame; the audio only decides what the pictures leave open."""
    drop = max(0.0, p.offset - q.offset)
    sync_p, sync_q = (x.video_offset - x.offset if x.video_offset is not None else 0.0 for x in (p, q))
    last = join.last + sync_p
    first = join.first + sync_q - drop
    if first - last <= CUT_SLACK:
        t, confidence = (first + last) / 2, "high"
        detail = "both videos match frame by frame up to here"
    else:
        cut = localize(matcher, donor, p.offset, q.offset, last, first + drop)
        t, confidence = float(np.clip(cut.donor_time, last, first)), "medium"
        detail = f"{first - last:.1f} s of donor footage around here is not in the target"
    at = t + p.offset
    return Cut(
        target_time=at,
        donor_time=t,
        offset_before=p.offset,
        offset_after=q.offset,
        confidence=confidence,
        evidence=[Evidence("frames", at, detail)],
        search=(min(last, first) + p.offset, max(last, first) + p.offset),
    )
