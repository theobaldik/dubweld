"""Analysis: from two files to a sync plan (ratio, segments, cuts)."""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from dubweld import cache
from dubweld.cuts import localize
from dubweld.errors import AnalysisError, ToolError
from dubweld.features import SAMPLE_RATE, Features, compute_features, stretch
from dubweld.ffmpeg import Tools, decode_pcm
from dubweld.levels import COMPETE_DISTANCE, CRISP, Level, find_levels, prune_levels
from dubweld.pieces import Piece, add_edges, level_times, pieces_from_audio
from dubweld.plan import Cut, InputRef, Plan, Segment, mmss
from dubweld.probe import MediaInfo, probe
from dubweld.ratio import choose_ratio, ratio_from_video
from dubweld.rebuild import Footage, pieces_from_video, segments_from_video
from dubweld.video import VideoPair, VideoReader
from dubweld.waveform import Waves
from dubweld.xcorr import Matcher, OffsetTrack, offset_track

log = logging.getLogger(__name__)

ProgressCallback = Callable[[str, float], None]
"""Called with a step name (`speed ratio`, `offsets`, `video`) and the fraction of that step done, 0 to 1."""
CHANGEPOINT_REACH = 120.0
# A level this close (s) to a segment's offset is that segment's
LEVEL_SLACK = 0.030


@dataclass
class AnalyzeOptions:
    """
    Analysis settings.

    :param target_track: audio stream of the target, counted among its audio streams
    :param donor_track: audio stream of the donor holding the dub, counted the same way
    :param ratio: donor-to-target speed ratio (target time = donor time × ratio + offset), or None to choose a
        standard one automatically
    :param use_video: compare the videos to choose the ratio, find every segment and bound its cuts; the audio then
        sets the offsets. Without, or when the videos differ too much, all of it comes from the audio
    :param max_offset: only search offsets within ± this many seconds (faster on long files)
    :param cache_dir: where decoded features are cached, keyed by file size and modification time, up to 1 GB; None
        disables the cache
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
    footage = _footage(a_info, b_info, options, tools, step("video")) if options.use_video else None
    choice = None
    if footage and a_info.video and options.ratio is None:
        choice = ratio_from_video(footage.keys, footage.donor, 1 / float(a_info.video.fps), fps_a, fps_b)
    if choice is None:
        choice = choose_ratio(
            matcher, fb, fps_a, fps_b, forced=options.ratio, progress=step("speed ratio"), hop=options.hop
        )
    log.info("speed ratio %.10f (%s, %s)", choice.ratio, choice.name, choice.method)
    stretched = stretch(fb, choice.ratio)

    track = offset_track(matcher, stretched, options.window, options.hop, options.max_offset, progress=step("offsets"))
    levels = find_levels(track)
    if not levels:
        raise AnalysisError("no offset is confirmed by several windows; the files may not share music and effects")

    video: VideoPair | None = None
    if options.use_video and a_info.video and b_info.video:
        video = VideoPair(
            VideoReader(a_info, options.target_track, 1.0, tools),
            VideoReader(b_info, options.donor_track, choice.ratio, tools),
        )
    pieces: list[Piece] = []
    warnings: list[str] = []
    if video and footage:
        footage.donor.times = footage.donor.times * choice.ratio
        stretches = segments_from_video(footage, video.target.frame_duration, options.max_offset)
        if stretches:
            waves = Waves.load(a_info, options.target_track, b_info, options.donor_track, choice.ratio, tools)
            pieces = pieces_from_video(
                stretches, footage, video, waves, matcher, stretched, track, levels, options.max_offset
            )
            if pieces:
                warnings = _unheard(pieces)
            else:
                warnings.append(
                    f"the videos show {len(stretches)} segments, but no music or effects confirm the donor's "
                    "audio-video sync; segments may be missing"
                )
    if pieces:
        for lv in levels:
            if all(abs(lv.offset - p.offset) > LEVEL_SLACK for p in pieces):
                lv.dropped = "no segment of the videos plays at it"
    else:
        if video:
            _compare_with_video(levels, track, video)
        kept = prune_levels(levels)
        pieces = pieces_from_audio(matcher, stretched, track, kept)
        levels += add_edges(pieces, matcher, stretched, options.max_offset)
        warnings += [
            f"offset {lv.offset:+.3f} s is a loose match (crispness {lv.crispness:.2f})"
            for lv in kept
            if lv.crispness < CRISP
        ]
    for lv in levels:
        if lv.dropped:
            log.info("dropping level %+.3f s: %s", lv.offset, lv.dropped)
    if video:
        for p in pieces:
            if p.video_offset is None:
                p.video_offset = video.offset_of(p.times, p.offset)

    cuts = _cuts(pieces, matcher, stretched, video)
    segments = _segments(pieces, cuts, stretched, a_ref.duration)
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


def _footage(
    target: MediaInfo, donor: MediaInfo, options: AnalyzeOptions, tools: Tools, progress: Callable[[float], None] | None
) -> Footage | None:
    """The target's keyframes and all of the donor's frames, each on its own clock; None when a video is unusable."""
    if not target.video or not donor.video:
        return None
    try:
        keys = VideoReader(target, options.target_track, 1.0, tools).keyframes()
        if progress:
            progress(0.5)
        reader = VideoReader(donor, options.donor_track, 1.0, tools)
        frames = reader.clip(0.0, reader.duration)
        if progress:
            progress(1.0)
    except ToolError as e:
        log.warning("cannot compare the videos: %s", e)
        return None
    return Footage(keys, frames)


def _compare_with_video(levels: list[Level], track: OffsetTrack, video: VideoPair) -> None:
    """
    Set each level's `av_error`. Only done when levels compete, for the competitors and a few crisp references, since
    every sample decodes video.
    """
    competing: list[Level] = []
    alone: list[Level] = []
    for lv in levels:
        rivals = [x for x in levels if x is not lv and abs(x.offset - lv.offset) <= COMPETE_DISTANCE]
        (competing if rivals else alone).append(lv)
    if not competing:
        return
    diffs: list[tuple[Level, float]] = []
    for lv in competing + [lv for lv in alone if lv.crispness >= CRISP][:3]:
        v = video.offset_of(level_times(track, lv.offset, n=1), lv.offset)
        if v is not None:
            diffs.append((lv, lv.offset - v))
    for lv, diff in diffs:
        # Loose levels do not vote: their audio offsets are off by design
        others = [d for x, d in diffs if x is not lv and x.crispness >= CRISP and abs(d - diff) < 1.0]
        if others:
            lv.av_error = abs(diff - float(np.median(others)))


def _unheard(pieces: list[Piece]) -> list[str]:
    """The warning about pieces only the videos place, if there are any."""
    n = sum(not p.windows for p in pieces)
    if not n:
        return []
    return [
        f"{n} of {len(pieces)} segments have too little music to check their offset and were placed by the videos; "
        "listen to a few"
    ]


def _cuts(pieces: list[Piece], matcher: Matcher, donor: Features, video: VideoPair | None) -> list[Cut]:
    """The cut between each two neighboring pieces, unless the videos already placed it."""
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
            cut = localize(matcher, donor, p.offset, q.offset, lo, hi, video.donor if video else None, av_shift)
        cuts.append(cut)
        log.info(
            "cut at %s: %+.3f -> %+.3f s (%s, %s)",
            mmss(cut.target_time),
            cut.offset_before,
            cut.offset_after,
            cut.confidence,
            cut.evidence[0].kind,
        )
    return cuts


def _segments(pieces: list[Piece], cuts: list[Cut], donor: Features, a_duration: float) -> list[Segment]:
    segments: list[Segment] = []
    for j, p in enumerate(pieces):
        b0 = 0.0 if j == 0 else cuts[j - 1].donor_time + max(0.0, pieces[j - 1].offset - p.offset)
        if j > 0:
            b0 -= cuts[j - 1].stretch / 2
        b1 = donor.duration if j == len(pieces) - 1 else cuts[j].donor_time + cuts[j].stretch / 2
        a0, a1 = max(0.0, b0 + p.offset), min(a_duration, b1 + p.offset)
        if segments and abs(a0 - segments[-1].target_end) < 1e-6:
            # Rounding must not make neighbors overlap
            a0 = segments[-1].target_end
        if a1 - a0 <= 0.0:
            continue
        segments.append(
            Segment(target_start=a0, target_end=a1, offset=p.offset, windows=p.windows, video_offset=p.video_offset)
        )
    return segments
