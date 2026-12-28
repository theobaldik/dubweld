"""Analysis: from two files to a sync plan (ratio, segments, cuts)."""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from dubweld import cache
from dubweld.align import Join, Stretch, find_stretches, settle
from dubweld.cuts import localize
from dubweld.errors import AnalysisError, ToolError
from dubweld.features import FRAME_RATE, SAMPLE_RATE, T0, Features, compute_features, stretch
from dubweld.ffmpeg import Tools, decode_pcm
from dubweld.levels import COMPETE_DISTANCE, CRISP, Level, find_levels, prune_levels, runs_of, viterbi
from dubweld.plan import Cut, Evidence, InputRef, Plan, Segment, mmss
from dubweld.probe import MediaInfo, probe
from dubweld.ratio import choose_ratio
from dubweld.video import Clip, VideoReader, match_offset
from dubweld.xcorr import DECIMATION, Matcher, OffsetTrack, offset_track, parabolic, scores_at_offset

log = logging.getLogger(__name__)

ProgressCallback = Callable[[str, float], None]
"""Called with a step name (`speed ratio`, `offsets`) and the fraction of that step done, 0 to 1."""
CHANGEPOINT_REACH = 120.0
VIDEO_CLIP = 6.0
VIDEO_MIN_CORRELATION = 0.6
# The donor's unmatched head and tail get a second look with short windows: a closing jingle a few seconds long
# yields too few 8 s windows to form a level
EDGE_WINDOW = 4.0
EDGE_HOP = 1.0
EDGE_MIN = 6.0
# The donor's audio-video sync error stays well below this; a larger difference is another segment
SAME_SEGMENT = 1.0
# How far from the expected offset a video segment's own music and effects may put it: dialogue is 0.1 s or more away
SYNC_REACH = 0.1
# Two frames: the videos leave no doubt about a cut placed this well
CUT_SLACK = 0.09


@dataclass
class AnalyzeOptions:
    """
    Analysis settings.

    :param target_track: audio stream of the target, counted among its audio streams
    :param donor_track: audio stream of the donor holding the dub, counted the same way
    :param ratio: donor-to-target speed ratio (target time = donor time × ratio + offset), or None to choose a
        standard one automatically
    :param use_video: use the videos to place cuts, settle ambiguous offsets and find segments without music or effects,
        whose offsets then come from the videos
    :param max_offset: only search offsets within ± this many seconds (faster on long files)
    :param cache_dir: where decoded features are cached, keyed by file size and modification time; None disables
        the cache
    :param window: length of the matched donor windows, seconds; shorter finds shorter segments but matches less
        reliably
    :param hop: spacing of the windows, seconds
    """

    target_track: int = 0
    donor_track: int = 0
    ratio: float | None = None
    use_video: bool = True
    max_offset: float | None = None
    cache_dir: Path | None = None
    window: float = 8.0
    hop: float = 2.0


def load_features(info: MediaInfo, audio_index: int, cache_dir: Path | None, tools: Tools) -> Features:
    """Decode one audio stream to 16 kHz mono and compute its features (cached)."""

    def compute() -> Features:
        log.info("decoding %s (audio a:%d)", info.path.name, audio_index)
        skip = info.audio_stream(audio_index).untrimmed_priming
        return compute_features(decode_pcm(info.path, audio_index, SAMPLE_RATE, tools=tools, skip=skip))

    return cache.features(info.path, audio_index, info.size, info.mtime, cache_dir, compute)


def _input_ref(info: MediaInfo, audio_index: int) -> InputRef:
    stream = info.audio_stream(audio_index)
    return InputRef(
        path=str(info.path),
        audio_index=audio_index,
        duration=info.duration,
        size=info.size,
        mtime=info.mtime,
        fps=str(info.video.fps) if info.video else "",
        sample_rate=stream.sample_rate,
        channels=stream.channels,
    )


class _Video:
    """Both videos, for matching frames at a given stretched donor time."""

    def __init__(self, a: VideoReader, b: VideoReader) -> None:
        self.a = a
        self.b = b
        self._memo: dict[tuple[float, float], float | None] = {}

    def offset_at(self, b_time: float, audio_offset: float) -> float | None:
        """Video offset near stretched donor time `b_time`, searched within audio_offset ± 1 s."""
        key = (round(b_time, 1), round(audio_offset, 2))
        if key not in self._memo:
            self._memo[key] = self._offset_at(b_time, audio_offset)
        return self._memo[key]

    def _offset_at(self, b_time: float, audio_offset: float) -> float | None:
        try:
            donor = self.b.clip(b_time, b_time + VIDEO_CLIP)
            target = self.a.clip(b_time + audio_offset - 1.5, b_time + audio_offset + VIDEO_CLIP + 1.5)
        except ToolError as e:
            log.debug("video match at %.1f failed: %s", b_time, e)
            return None
        found = match_offset(donor, target, audio_offset, 1.0, self.a.frame_duration)
        if found is None or found[1] < VIDEO_MIN_CORRELATION:
            return None
        return found[0]

    def offset_of(self, times: list[float], audio_offset: float) -> float | None:
        values = [v for v in (self.offset_at(t - VIDEO_CLIP / 2, audio_offset) for t in times) if v is not None]
        return float(np.median(values)) if values else None


@dataclass
class _Piece:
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


def _level_times(track: OffsetTrack, offset: float, idx: np.ndarray | None = None, n: int = 3) -> list[float]:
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
    near = idx[(np.abs(track.offsets[idx] - level) <= 0.010) & (track.scores[idx] >= 0.4)]
    if len(near) == 0:
        return level, 0
    o, w = track.offsets[near], track.scores[near]
    order = np.argsort(o)
    cum = np.cumsum(w[order])
    return float(o[order][np.searchsorted(cum, cum[-1] / 2)]), int(len(near))


def analyze(
    target: Path,
    donor: Path,
    options: AnalyzeOptions | None = None,
    tools: Tools | None = None,
    progress: ProgressCallback | None = None,
) -> Plan:
    """
    Work out how to lay the donor's audio onto the target: the speed ratio, every offset and every cut.

    Takes a minute or two for an episode. Nothing is written except the feature cache (`options.cache_dir`).

    :param target: the file whose video and timeline are kept
    :param donor: the file holding the dub, a different release of the same video
    :param options: analysis settings; the defaults when None
    :param tools: paths of the external executables; found on PATH when None
    :param progress: called as each step advances
    :return: the plan, to pass to `render` or save with `Plan.save`
    :raises ProbeError: when an input is missing, unreadable or lacks the requested audio stream
    :raises ToolError: when ffmpeg or ffprobe is missing or fails
    :raises AnalysisError: when the files cannot be matched
    """
    options = options or AnalyzeOptions()
    tools = tools or Tools()

    def step(name: str) -> Callable[[float], None] | None:
        return (lambda f: progress(name, f)) if progress else None

    a_info, b_info = probe(Path(target), tools), probe(Path(donor), tools)
    a_ref, b_ref = _input_ref(a_info, options.target_track), _input_ref(b_info, options.donor_track)
    if len(b_info.audio) > 1 and options.donor_track == 0:
        log.warning(
            "%s has %d audio streams; using a:0 (choose with --donor-track)", b_info.path.name, len(b_info.audio)
        )

    fa = load_features(a_info, options.target_track, options.cache_dir, tools)
    fb = load_features(b_info, options.donor_track, options.cache_dir, tools)
    matcher = Matcher(fa)

    fps_a = a_info.video.fps if a_info.video else None
    fps_b = b_info.video.fps if b_info.video else None
    choice = choose_ratio(
        matcher, fb, fps_a, fps_b, forced=options.ratio, progress=step("speed ratio"), hop=options.hop
    )
    log.info("speed ratio %.10f (%s, %s)", choice.ratio, choice.name, choice.method)
    donor = stretch(fb, choice.ratio)

    track = offset_track(matcher, donor, options.window, options.hop, options.max_offset, progress=step("offsets"))
    levels = find_levels(track)
    if not levels:
        raise AnalysisError("no offset is confirmed by several windows; the files may not share music and effects")

    video: _Video | None = None
    if options.use_video and a_info.video and b_info.video:
        video = _Video(
            VideoReader(a_info, options.target_track, 1.0, tools),
            VideoReader(b_info, options.donor_track, choice.ratio, tools),
        )

    av_consistency = _av_consistency(levels, track, video) if video else None
    kept = prune_levels(levels, av_consistency)
    for lv in levels:
        if lv.dropped:
            log.info("dropping level %+.3f s: %s", lv.offset, lv.dropped)

    level_scores = np.stack([scores_at_offset(matcher, donor, track, lv.offset) for lv in kept], axis=1)
    runs = runs_of(viterbi(level_scores), level_scores, track, kept)

    pieces: list[_Piece] = []
    for r in runs:
        idx = np.arange(r.i0, r.i1 + 1)
        off, n = _refine_offset(track, idx, kept[r.level].offset)
        first, last = (float(track.times[r.confident[k]]) for k in (0, -1)) if r.confident else (0.0, donor.duration)
        start, end = float(track.times[r.i0]), float(track.times[r.i1])
        pieces.append(_Piece(off, n, start, end, first, last, times=_level_times(track, off, idx, n=2)))
    levels += _add_edges(pieces, matcher, donor, options.max_offset)

    warnings = [
        f"offset {lv.offset:+.3f} s is a loose match (crispness {lv.crispness:.2f})"
        for lv in kept
        if lv.crispness < 0.5
    ]
    if video:
        stretches, joins = _video_stretches(video, pieces, options.max_offset, step("video"))
        if stretches:
            by_video = _pieces_from_video(stretches, joins, matcher, donor, track, levels)
            if by_video:
                pieces = by_video
                unheard = sum(not p.windows for p in pieces)
                warnings = []
                if unheard:
                    warnings.append(
                        f"{unheard} of {len(pieces)} segments have too little music to check their offset and were "
                        "placed by the videos; listen to a few"
                    )
                levels += _add_edges(pieces, matcher, donor, options.max_offset)
            else:
                warnings.append(
                    f"the videos show {len(stretches)} segments, but no music or effects confirm the donor's "
                    "audio-video sync; segments may be missing"
                )
        for p in pieces:
            if p.video_offset is None:
                p.video_offset = video.offset_of(p.times, p.offset)

    cuts: list[Cut] = []
    for p, q in zip(pieces, pieces[1:]):
        cut = p.cut
        if cut is None:
            boundary = (p.end + q.start) / 2
            lo = max(p.start, boundary - CHANGEPOINT_REACH)
            drop = max(0.0, p.offset - q.offset)
            hi = min(q.end + drop, boundary + CHANGEPOINT_REACH + drop)
            shifts = [x.video_offset - x.offset for x in (p, q) if x.video_offset is not None]
            av_shift = float(np.mean(shifts)) if shifts else 0.0
            cut = localize(matcher, donor, p.offset, q.offset, lo, hi, video.b if video else None, av_shift)
        cuts.append(cut)
        log.info(
            "cut at %s: %+.3f -> %+.3f s (%s, %s)",
            mmss(cut.target_time),
            cut.offset_before,
            cut.offset_after,
            cut.confidence,
            cut.evidence[0].kind,
        )

    segments = _segments(pieces, cuts, donor, a_ref.duration)
    plan = Plan(
        target=a_ref,
        donor=b_ref,
        ratio=choice.ratio,
        ratio_name=choice.name,
        ratio_method=choice.method,
        segments=segments,
        cuts=cuts,
        levels=[{**asdict(lv), "kept": not lv.dropped} for lv in levels],
        candidates=[asdict(c) for c in choice.candidates],
        windows={
            "times": track.times.tolist(),
            "offsets": track.offsets.tolist(),
            "scores": track.scores.tolist(),
        },
    )
    if choice.warning:
        plan.warnings.append(choice.warning)
    for c in cuts:
        if c.confidence == "low":
            plan.warnings.append(
                f"the cut at {mmss(c.target_time)} is a guess; listen there and edit the plan if needed"
            )
    plan.warnings += warnings
    plan.normalize()
    plan.validate()
    return plan


def _add_edges(pieces: list[_Piece], matcher: Matcher, donor: Features, max_offset: float | None) -> list[Level]:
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
        piece = _Piece(edge.offset, edge.members, start, end, edge.first, edge.last, times=[edge.first, edge.last])
        if at_end:
            near.end = near.last
            pieces.append(piece)
        else:
            near.start = near.first
            pieces.insert(0, piece)
    return found


def _video_stretches(
    video: _Video, pieces: list[_Piece], max_offset: float | None, progress: Callable[[float], None] | None
) -> tuple[list[Stretch], list[Join]]:
    """
    Every segment the videos show and the joins between them, when the audio missed one of them altogether; else
    nothing.

    A segment full of dialogue has no window that matches, so the audio alone can't tell it is missing.
    """
    try:
        keys = video.a.keyframes()
        if progress:
            progress(0.4)
        frames = video.b.clip(0.0, video.b.duration * video.b.scale)
        if progress:
            progress(1.0)
    except ToolError as e:
        log.warning("cannot compare the videos: %s", e)
        return [], []
    stretches = find_stretches(keys, frames, video.a.frame_duration)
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
            part = video.a.clip(prev.end + prev.offset - 0.5, nxt.start + nxt.offset + 0.5)
        except ToolError as e:
            log.warning("cannot read the target's video near %s: %s", mmss(prev.end + prev.offset), e)
            part = Clip(keys.frames[:0], keys.times[:0])
        between, more = settle(frames, part, prev, nxt, video.a.frame_duration)
        found += [*between, nxt]
        joins += more
    return found, joins


def _pieces_from_video(
    stretches: list[Stretch],
    joins: list[Join],
    matcher: Matcher,
    donor: Features,
    track: OffsetTrack,
    levels: list[Level],
) -> list[_Piece]:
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
    known = sorted((s.offset - lv.offset, lv.quality) for s, lv in zip(stretches, own) if lv)
    if not known:
        return []
    weights = np.cumsum([q for _, q in known])
    sync = known[int(np.searchsorted(weights, weights[-1] / 2))][0]
    log.info("the donor's audio is %+.0f ms from its video", sync * 1000)

    pieces: list[_Piece] = []
    for s, lv in zip(stretches, own):
        near = _level_near(matcher, donor, track, s.offset - sync, s.start + sync, s.end + sync)
        # Crisp dialogue must not win over music at the expected offset, but with none there the audio is right
        level = near or lv
        offset = level.offset if level else s.offset - sync
        shift = s.offset - offset
        start, end = s.start + shift, s.end + shift
        pieces.append(_Piece(offset, level.members if level else 0, start, end, start, end, video_offset=s.offset))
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


def _cut_from_video(p: _Piece, q: _Piece, join: Join, matcher: Matcher, donor: Features) -> Cut:
    """The cut between two pieces the videos follow frame by frame; the audio only decides what the pictures leave open."""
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


def _av_consistency(levels: list[Level], track: OffsetTrack, video: _Video) -> dict[int, float]:
    """
    Per level: how far its audio-minus-video difference is from the other levels' (seconds). Only computed when
    levels compete, for the competitors and a few crisp references, since every sample decodes video.
    """
    competing = {id(x) for x in levels for y in levels if x is not y and abs(x.offset - y.offset) <= COMPETE_DISTANCE}
    if not competing:
        return {}
    crisp = [lv for lv in levels if lv.crispness >= CRISP and id(lv) not in competing][:3]
    diffs: dict[int, float] = {}
    for lv in [lv for lv in levels if id(lv) in competing] + crisp:
        v = video.offset_of(_level_times(track, lv.offset, n=1), lv.offset)
        if v is not None:
            diffs[id(lv)] = lv.offset - v
    # Loose levels do not vote: their audio offsets are off by design
    voters = {id(lv) for lv in levels if lv.crispness >= CRISP and id(lv) in diffs}
    out: dict[int, float] = {}
    for lv in levels:
        if id(lv) not in diffs:
            continue
        others = [diffs[k] for k in voters if k != id(lv) and abs(diffs[k] - diffs[id(lv)]) < 1.0]
        if others:
            out[id(lv)] = abs(diffs[id(lv)] - float(np.median(others)))
    return out


def _segments(pieces: list[_Piece], cuts: list[Cut], donor: Features, a_duration: float) -> list[Segment]:
    segments: list[Segment] = []
    for j, p in enumerate(pieces):
        b0 = 0.0 if j == 0 else cuts[j - 1].donor_time + max(0.0, pieces[j - 1].offset - p.offset)
        b1 = donor.duration if j == len(pieces) - 1 else cuts[j].donor_time
        a0, a1 = max(0.0, b0 + p.offset), min(a_duration, b1 + p.offset)
        if a1 - a0 <= 0.0:
            continue
        segments.append(
            Segment(target_start=a0, target_end=a1, offset=p.offset, windows=p.windows, video_offset=p.video_offset)
        )
    return segments
