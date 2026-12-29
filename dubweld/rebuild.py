"""Build the pieces from the videos: the pictures find the segments, the sound sets their offsets and exact cuts."""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np

from dubweld.align import Join, Stretch, find_stretches, settle
from dubweld.errors import ToolError
from dubweld.features import FRAME_RATE, Features
from dubweld.levels import COMPETE_DISTANCE, CRISP, Level, find_levels
from dubweld.pieces import Piece, add_edges
from dubweld.plan import Cut, Evidence, mmss
from dubweld.ratio import MIN_COVERAGE
from dubweld.video import BLACK_LUMA, MIN_BLACK_FRAMES, Clip, VideoPair
from dubweld.waveform import Waves
from dubweld.xcorr import Matcher, OffsetTrack, parabolic

log = logging.getLogger(__name__)

# How far the donor's audio may be from its video
MAX_SYNC = 0.6
# How far from the expected offset a segment's own music and effects may put it: dialogue is 0.1 s or more away
SYNC_REACH = 0.1
# Neighbors whose audio is this close (s) are one segment, though the pictures moved: only frames were dropped there
SAME_OFFSET = 0.020
# The pictures alone don't tell offsets this close (frames) apart
SAME_FRAMES = 1.5
# The sync error is known to a frame or so
CUT_SLACK = 0.05
# A jump this small (s) happens within a scene, often within a sentence. Its cut may move this far to a pause: that much
# dialogue is off by the jump, which is hard to see, where a hole in a word is easy to hear
SMALL_JUMP = 1.0
PAUSE_REACH = 4.0
# A line of the dub may end this long after its scene
SPILL = 0.7
# A cut placed within this many seconds needs no checking
SURE_CUT = 4.0


@dataclass
class Footage:
    """The target's keyframes and all of the donor's frames, both on the target's speed."""

    keys: Clip
    donor: Clip


def segments_from_video(footage: Footage, frame: float, max_offset: float | None = None) -> list[Stretch]:
    """
    Every segment the pictures show, or nothing when they match too little of the target to be relied on.

    :param frame: the target's frame duration, seconds
    """
    stretches = find_stretches(footage.keys, footage.donor, frame)
    if max_offset is not None:
        stretches = [s for s in stretches if abs(s.offset) <= max_offset]
    bright = int(np.sum(footage.keys.frames.mean(axis=1) >= BLACK_LUMA)) if len(footage.keys) else 0
    if sum(s.frames for s in stretches) < MIN_COVERAGE * bright:
        return []
    return stretches


def pieces_from_video(
    stretches: list[Stretch],
    footage: Footage,
    video: VideoPair,
    waves: Waves,
    matcher: Matcher,
    donor: Features,
    track: OffsetTrack,
    levels: list[Level],
    max_offset: float | None = None,
) -> list[Piece]:
    """
    Turn the videos' segments into pieces at audio offsets, with their cuts; empty when nothing tells how far the
    donor's audio is from its video.

    Every offset is measured on the segment's own music and effects; one without any gets the video's, minus the sync
    error of the segments around it. Levels found at the edges are added to `levels`.
    """
    own = [_heard_offset(waves, s) for s in stretches]
    if all(offset is None for offset, _ in own):
        # A pitch-corrected donor shares no waveforms, only band energies
        own = [_level_offset(levels, s) for s in stretches]
    known = [(_middle(s), s.offset - o) for s, (o, _) in zip(stretches, own) if o is not None]
    if not known:
        return []

    def sync_at(s: Stretch) -> float:
        return float(np.interp(_middle(s), [t for t, _ in known], [x for _, x in known]))

    log.info("the donor's audio is %+.0f ms from its video", float(np.median([x for _, x in known])) * 1000)
    pieces: list[Piece] = []
    for s, (offset, windows) in zip(stretches, own):
        if offset is None:
            offset, windows = _expected_offset(matcher, donor, track, s, sync_at(s))
        piece = _piece(s, offset, windows)
        if not pieces or not _joined(pieces[-1], piece, video.target.frame_duration):
            pieces.append(piece)

    edges = add_edges(pieces, matcher, donor, max_offset)
    levels += edges
    for p, neighbor in ((pieces[0], pieces[min(1, len(pieces) - 1)]), (pieces[-1], pieces[max(-2, -len(pieces))])):
        if p.video_offset is None and neighbor.video_offset is not None:
            exact = waves.offset(p.first, p.last, p.offset, SYNC_REACH)
            p.offset = exact.offset if exact else p.offset
            p.video_offset = p.offset + neighbor.video_offset - neighbor.offset
            p.start, p.end = max(p.start, p.first), min(p.end, p.last)

    frame = video.target.frame_duration
    done = [pieces[0]]
    for q in pieces[1:]:
        p = done[-1]
        between, joins = _follow(footage, video, _stretch(p), _stretch(q))
        inner = []
        for s in between:
            exact = waves.offset(s.start, s.end, s.offset - sync_at(s), SYNC_REACH)
            offset, windows = (exact.offset, max(1, exact.windows)) if exact else (s.offset - sync_at(s), 0)
            inner.append(_piece(s, offset, windows))
        for piece, join in zip([*inner, q], joins):
            if not _joined(done[-1], piece, frame):
                before = done[-2].cut if len(done) > 1 else None
                if before:
                    done[-1].start = max(
                        done[-1].start, before.donor_time + max(0.0, -before.jump) + before.stretch / 2
                    )
                done[-1].cut = _place_cut(done[-1], piece, join, waves, footage.donor)
                done.append(piece)
    return done


def _middle(s: Stretch) -> float:
    return (s.start + s.end) / 2


def _heard_offset(waves: Waves, s: Stretch) -> tuple[float | None, int]:
    """The offset the stretch's waveforms agree on, or None, and in how many windows."""
    exact = waves.offset(s.start, s.end, s.offset, MAX_SYNC)
    return (exact.offset, max(1, exact.windows)) if exact else (None, 0)


def _level_offset(levels: list[Level], s: Stretch) -> tuple[float | None, int]:
    """The offset of the best crisp level inside the stretch, or None, and its windows."""
    inside = [
        lv
        for lv in levels
        if lv.crispness >= CRISP
        and abs(lv.offset - s.offset) <= COMPETE_DISTANCE
        and s.start <= (lv.first + lv.last) / 2 <= s.end
    ]
    level = max(inside, key=lambda lv: lv.quality, default=None)
    return (level.offset, level.members) if level else (None, 0)


def _expected_offset(
    matcher: Matcher, donor: Features, track: OffsetTrack, s: Stretch, sync: float
) -> tuple[float, int]:
    """The offset of a stretch whose sound alone says nothing: near the video's minus the sync error."""
    level = _level_near(matcher, donor, track, s.offset - sync, s.start + sync, s.end + sync)
    return (level.offset, level.members) if level else (s.offset - sync, 0)


def _piece(s: Stretch, offset: float, windows: int) -> Piece:
    shift = s.offset - offset
    start, end = s.start + shift, s.end + shift
    return Piece(offset, windows, start, end, start, end, video_offset=s.offset)


def _stretch(p: Piece) -> Stretch:
    shift = (p.video_offset or p.offset) - p.offset
    return Stretch(p.start - shift, p.end - shift, p.offset + shift, 0)


def _joined(last: Piece, piece: Piece, frame: float) -> bool:
    """Extend `last` by `piece` when its sound plays on at the same offset, whatever the pictures do."""
    tolerance = SAME_OFFSET if last.windows and piece.windows else SAME_FRAMES * frame
    if abs(last.offset - piece.offset) > tolerance:
        return False
    log.debug("the audio plays on at %s", mmss(piece.start + piece.offset))
    last.offset = max((last, piece), key=lambda p: p.windows).offset
    last.windows += piece.windows
    # The next cut is followed from this side
    last.video_offset = piece.video_offset
    last.end, last.last = piece.end, piece.last
    return True


def _follow(footage: Footage, video: VideoPair, prev: Stretch, nxt: Stretch) -> tuple[list[Stretch], list[Join]]:
    """Follow two stretches frame by frame to where they stop matching, with the short ones between them."""
    try:
        part = video.target.clip(prev.end + prev.offset - 0.5, nxt.start + nxt.offset + 0.5)
    except ToolError as e:
        log.warning("cannot read the target's video near %s: %s", mmss(prev.end + prev.offset), e)
        part = Clip(footage.keys.frames[:0], footage.keys.times[:0])
    return settle(footage.donor, part, prev, nxt, video.target.frame_duration)


def _place_cut(p: Piece, q: Piece, join: Join, waves: Waves, frames: Clip) -> Cut:
    """
    The cut between two pieces. The pictures bound it: up to a frame, or to the black both releases have there; within
    that the sound decides, so a fading tune ends before the cut and the next scene starts after it. A small jump within a
    scene moves to a pause nearby instead, which is stretched over the gap.
    """
    drop = max(0.0, p.offset - q.offset)
    sync_p, sync_q = (x.video_offset - x.offset if x.video_offset is not None else 0.0 for x in (p, q))
    lo, hi = sorted((join.last + sync_p, join.first + sync_q - drop))
    t = waves.split(p.offset, q.offset, lo - CUT_SLACK, hi + CUT_SLACK)
    stretch = 0.0
    moved = ""
    if abs(q.offset - p.offset) < SMALL_JUMP:
        earliest = max(p.start, t - PAUSE_REACH)
        found = waves.pause(t + drop / 2, abs(q.offset - p.offset), earliest, min(q.end, t + drop + PAUSE_REACH))
        if found:
            center, length = found
            moved = f", {abs(center - drop / 2 - t):.1f} s from the pictures' cut, in a pause"
            t = center - drop / 2
            stretch = 0.0 if drop else length
    elif hi - lo <= 2 * CUT_SLACK and not drop:
        t = waves.end_of_line(t, SPILL)
    at = t + p.offset
    inside = frames.frames[(frames.times >= lo - sync_p) & (frames.times <= hi - sync_p)]
    kind = "frames"
    if len(inside) >= MIN_BLACK_FRAMES and np.mean(inside.mean(axis=1) < BLACK_LUMA) > 0.5:
        kind = "black"
        detail = f"both videos are black {mmss(lo + p.offset)} - {mmss(hi + p.offset)}; the sound changes over here"
    elif hi - lo <= 2 * CUT_SLACK:
        detail = "both videos match frame by frame up to here"
    else:
        detail = f"the videos allow {mmss(lo + p.offset)} - {mmss(hi + p.offset)}; the sound changes over here"
    return Cut(
        target_time=at,
        donor_time=t,
        offset_before=p.offset,
        offset_after=q.offset,
        confidence="high" if hi - lo <= SURE_CUT else "medium",
        evidence=[Evidence(kind, at, detail + moved)],
        search=(lo + p.offset, hi + p.offset),
        stretch=stretch,
    )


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
