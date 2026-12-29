"""Choose the speed ratio between donor and target: snap to a standard ratio, fall back to an estimate."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from fractions import Fraction

import numpy as np

from dubweld.align import drift, find_stretches
from dubweld.errors import AnalysisError
from dubweld.features import Features, stretch
from dubweld.video import BLACK_LUMA, Clip
from dubweld.xcorr import Matcher, OffsetTrack, ProgressFn, offset_track

log = logging.getLogger(__name__)

FILM = Fraction(24000, 1001)
NAMED: dict[str, Fraction] = {
    "1": Fraction(1),
    "pal": Fraction(25) / FILM,  # 23.976 -> 25 (PAL speed-up of a film-rate master)
    "pal24": Fraction(25, 24),  # 24 -> 25
    "ntsc": Fraction(24) / FILM,  # 23.976 -> 24, also 29.97 -> 30
}
# Low enough for weak matches (a dialogue-heavy episode peaks around 0.4-0.6): flatness, not the score, rejects
# chance matches
CONFIDENT = 0.4
FLAT_TOLERANCE = 0.010
FLAT_HORIZON = 120.0
SPARSE_HOP = 6.0
# |relative drift| a snapped ratio may leave: 5e-5 is 3 ms per minute
MAX_SLOPE = 5e-5
MIN_FLAT = 4
# The pictures settle the ratio when this share of the target's keyframes is found under it, without drifting more
# than 1e-4 (PAL and 25/24 differ by 1e-3)
MIN_COVERAGE = 0.5
MAX_VIDEO_DRIFT = 1e-4
# A wrong ratio breaks the footage into many stretches, each a few frames from the next
STRETCH_COST = 5

_WRONG_INPUTS = (
    "are these two releases of the same video, and is the audio track right (--target-track / --donor-track)?"
)


@dataclass
class Candidate:
    """
    One ratio tried: how many confident windows had flat neighbors under it, or how many keyframes of the target the
    donor's pictures matched (`frames`).
    """

    name: str
    ratio: float
    flat: int = 0
    confident: int = 0
    slope: float = 0.0
    frames: int = 0


@dataclass
class RatioChoice:
    """The ratio used and how it was found (`method`: snapped, forced, estimated)."""

    ratio: float
    name: str
    method: str
    candidates: list[Candidate] = field(default_factory=list)
    warning: str = ""


def parse_ratio(text: str) -> float | None:
    """`auto` -> None, a name from `NAMED`, a float or a fraction like `25/23.976`."""
    text = text.strip().lower()
    if text == "auto":
        return None
    if text in NAMED:
        return float(NAMED[text])
    if text.endswith("-inv") and text[:-4] in NAMED:
        return float(1 / NAMED[text[:-4]])
    try:
        if "/" in text:
            num, den = text.split("/", 1)
            value = float(num) / float(den)
        else:
            value = float(text)
    except (ValueError, ZeroDivisionError) as e:
        raise ValueError(f"invalid ratio {text!r}") from e
    if not 0.5 < value < 2.0:
        raise ValueError(f"ratio {value} is out of range (0.5, 2)")
    return value


def candidates(fps_a: Fraction | None, fps_b: Fraction | None) -> list[Candidate]:
    """Ratios to try: the frame-rate quotient first (when both are known), then the standard ones and inverses."""
    out: list[Candidate] = []
    seen: list[float] = []

    def add(name: str, value: Fraction | float) -> None:
        v = float(value)
        if all(abs(v - s) > 1e-6 for s in seen):
            seen.append(v)
            out.append(Candidate(name=name, ratio=v))

    if fps_a and fps_b:
        q = Fraction(fps_b) / Fraction(fps_a)
        named = [n for n, f in NAMED.items() if abs(float(f) - float(q)) < 1e-6]
        named += [f"{n}-inv" for n, f in NAMED.items() if abs(float(1 / f) - float(q)) < 1e-6]
        add(named[0] if named else f"fps {float(fps_b):.3f}/{float(fps_a):.3f}", q)
    for name, value in NAMED.items():
        add(name, value)
        if value != 1:
            add(f"{name}-inv", 1 / value)
    return out


def flat_count(track: OffsetTrack) -> tuple[int, int]:
    """
    Confident windows with at least two other confident windows at the same offset (±10 ms) within ±120 s.

    :return: (flat windows, confident windows)
    """
    conf = track.scores >= CONFIDENT
    t, o = track.times[conf], track.offsets[conf]
    if len(t) == 0:
        return 0, 0
    near = (np.abs(t[:, None] - t[None, :]) <= FLAT_HORIZON) & (np.abs(o[:, None] - o[None, :]) <= FLAT_TOLERANCE)
    return int(np.sum(near.sum(axis=1) >= 3)), int(len(t))


def drift_slope(track: OffsetTrack) -> float:
    """Median offset drift per second between confident windows on (nearly) the same level, 20-300 s apart."""
    conf = track.scores >= CONFIDENT
    t, o = track.times[conf], track.offsets[conf]
    if len(t) < 2:
        return 0.0
    dt = t[None, :] - t[:, None]
    do = o[None, :] - o[:, None]
    pair = (dt >= 20) & (dt <= 300) & (np.abs(do) < 0.08)
    if not pair.any():
        return 0.0
    return float(np.median(do[pair] / dt[pair]))


def _evaluate(matcher: Matcher, donor: Features, cand: Candidate, hop: float) -> None:
    track = offset_track(matcher, stretch(donor, cand.ratio), hop_s=hop)
    cand.flat, cand.confident = flat_count(track)
    cand.slope = drift_slope(track)
    log.debug(
        "ratio %s %.10f at %.1f s spacing: %d flat of %d confident, drift %.2e",
        cand.name,
        cand.ratio,
        hop,
        cand.flat,
        cand.confident,
        cand.slope,
    )


def _fits(cand: Candidate) -> bool:
    return cand.flat >= MIN_FLAT and abs(cand.slope) <= MAX_SLOPE


def _rank(cand: Candidate) -> tuple[bool, bool, float, int]:
    # Neighboring ratios (PAL and 25/24 differ by 0.1%) can be about as flat; the drift tells them apart, even when
    # noise pushes the right one's over MAX_SLOPE
    enough = cand.flat >= MIN_FLAT
    return _fits(cand), enough, -abs(cand.slope) if enough else 0.0, cand.flat


def choose_ratio(
    matcher: Matcher,
    donor: Features,
    fps_a: Fraction | None,
    fps_b: Fraction | None,
    forced: float | None = None,
    progress: ProgressFn | None = None,
    hop: float = 2.0,
) -> RatioChoice:
    """
    Pick the speed ratio (donor seconds × ratio = target seconds) by how flat the confident offsets are.

    :param hop: window spacing (s) of the analysis; candidates are re-scored at it when the sparse pass is too thin

    :raises AnalysisError: when no ratio, standard or estimated, gives a usable match
    """
    if forced is not None:
        return RatioChoice(ratio=forced, name=f"{forced:.10g}", method="forced")
    cands = candidates(fps_a, fps_b)
    best, spacing = _best_standard(matcher, donor, cands, hop, progress)
    snapped = RatioChoice(ratio=best.ratio, name=best.name, method="snapped", candidates=cands)
    if _fits(best):
        return snapped

    usable = best.flat >= MIN_FLAT
    start = best if usable else _scan(matcher, donor)
    if start is None:
        raise AnalysisError(f"no speed ratio gives a usable match; {_WRONG_INPUTS}")
    estimate = _estimate(matcher, donor, start, spacing)
    cands.append(estimate)
    if usable and estimate.flat < best.flat + max(2, best.flat // 4):
        # Drift measured between a few windows is noisy (2 ms over 40 s is 5e-5): keep the standard ratio unless
        # the estimate is clearly flatter
        log.info("estimated ratio %.8f is not flatter than %s; keeping %s", estimate.ratio, best.name, best.name)
        return snapped
    if estimate.flat < MIN_FLAT:
        raise AnalysisError(
            f"no speed ratio gives a usable match (best estimate {estimate.ratio:.6f}); {_WRONG_INPUTS}"
        )
    warning = (
        f"no standard speed ratio is flat (best: {best.name}, drift {best.slope:.1e}); using the estimated ratio "
        f"{estimate.ratio:.8f}. Check the result, and pass --ratio if you know the real one."
    )
    log.warning(warning)
    return RatioChoice(ratio=estimate.ratio, name="estimated", method="estimated", candidates=cands, warning=warning)


def ratio_from_video(
    keys: Clip, donor: Clip, frame: float, fps_a: Fraction | None, fps_b: Fraction | None
) -> RatioChoice | None:
    """
    The standard ratio under which the pictures line up, or None when they settle nothing.

    Thousands of frames tell neighboring ratios apart where an episode full of dialogue has a few noisy windows.

    :param keys: the target's keyframes
    :param donor: every frame of the donor, on its own clock
    :param frame: the target's frame duration, seconds
    """
    cands = candidates(fps_a, fps_b)
    scores = []
    for cand in cands:
        clip = Clip(donor.frames, donor.times * cand.ratio)
        stretches = find_stretches(keys, clip, frame)
        cand.frames = sum(s.frames for s in stretches)
        cand.slope = drift(keys, clip, stretches, frame)
        scores.append(cand.frames - STRETCH_COST * len(stretches))
        log.debug(
            "ratio %s: %d keyframes in %d stretches, drift %.1e", cand.name, cand.frames, len(stretches), cand.slope
        )
    best = cands[int(np.argmax(scores))]
    bright = int(np.sum(keys.frames.mean(axis=1) >= BLACK_LUMA)) if len(keys) else 0
    if best.frames < max(MIN_FLAT, MIN_COVERAGE * bright) or abs(best.slope) > MAX_VIDEO_DRIFT:
        return None
    return RatioChoice(ratio=best.ratio, name=best.name, method="snapped", candidates=cands)


def _best_standard(
    matcher: Matcher, donor: Features, cands: list[Candidate], hop: float, progress: ProgressFn | None
) -> tuple[Candidate, float]:
    """The best of `cands`, scored in place, and the window spacing (s) that took."""
    for i, cand in enumerate(cands):
        _evaluate(matcher, donor, cand, SPARSE_HOP)
        if progress:
            progress((i + 1) / len(cands))
    best = max(cands, key=_rank)
    if _fits(best) or hop >= SPARSE_HOP:
        return best, SPARSE_HOP
    # Too few matches for the sparse pass (a dialogue-heavy episode): look again as densely as the analysis will
    for cand in cands:
        if cand.flat:
            _evaluate(matcher, donor, cand, hop)
    return max(cands, key=_rank), hop


def _estimate(matcher: Matcher, donor: Features, start: Candidate, spacing: float) -> Candidate:
    """A free-form ratio: `start` with its drift taken out, up to three times while that keeps helping."""
    cand = Candidate(name="estimated", ratio=start.ratio * (1 + start.slope))
    for _ in range(3):
        _evaluate(matcher, donor, cand, spacing)
        if abs(cand.slope) <= MAX_SLOPE / 4:
            break
        refined = Candidate(name="estimated", ratio=cand.ratio * (1 + cand.slope))
        _evaluate(matcher, donor, refined, spacing)
        if (refined.flat, -abs(refined.slope)) <= (cand.flat, -abs(cand.slope)):
            break
        cand = refined
    return cand


def _scan(matcher: Matcher, donor: Features) -> Candidate | None:
    """Coarse search over 0.9-1.1 in steps an 8 s window tolerates (about 1 frame of smear)."""
    log.warning("no standard ratio matches; scanning 0.90-1.10, this takes a while")
    best: Candidate | None = None
    for r in np.arange(0.90, 1.10, 0.0015):
        cand = Candidate(name="scan", ratio=float(r))
        _evaluate(matcher, donor, cand, SPARSE_HOP * 2)
        if best is None or (cand.flat, cand.confident) > (best.flat, best.confident):
            best = cand
    if best is None or best.confident < 3:
        return None
    _evaluate(matcher, donor, best, SPARSE_HOP)
    return best
