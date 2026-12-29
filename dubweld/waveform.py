"""Both sound tracks sample by sample: exact offsets where they share music or effects, and the sound around a cut."""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np

from dubweld.ffmpeg import Tools, decode_pcm
from dubweld.probe import MediaInfo
from dubweld.xcorr import fast_len

log = logging.getLogger(__name__)

RATE = 8000
BAND = (80.0, 3500.0)
WINDOW = 8.0
MAX_WINDOWS = 150
# Peak over RMS of a window's correlation: chance stays below 6 or so
STRONG_PEAK = 12.0
# The same for the correlations of all windows added up
POOLED_PEAK = 9.0
# Within a segment the offset drifts by a few milliseconds
AGREE = 0.012
STEP = 0.02
# Quieter than this (dBFS) is silence: noise floors differ between releases
FLOOR_DB = -70.0
# A cut is best hidden in a pause this quiet
PAUSE_DB = -45.0
ENVELOPE_RANGE = 30.0
MATCH_WINDOW = 0.2
# A pause in speech is this much (dB) quieter than the speech around it
PAUSE_DEPTH = 12.0
# Every second away from where the cut belongs must make the pause this much (dB) quieter to be worth it
PAUSE_PULL = 4.0
SHORT_PAUSE = 0.12
# Below this (dBFS) a track has no sound at all; for less than a second, that's a hole in it and not a pause
DEAD_DB = -78.0
DEAD_LENGTH = 1.0
# The noise between words, over the quietest there is around (dB)
NOISE_RANGE = 6.0
FINE_STEP = 0.01
MATCH_LAG = 0.012


@dataclass
class Shift:
    """An offset (seconds) the waveforms agree on, and in how many windows; 0 when only all of them together do."""

    offset: float
    windows: int


class Waves:
    """
    Both tracks as 8 kHz mono, the donor on the stretched clock.

    The shared music and effects are the same recording in both, so they correlate at one exact offset however quiet
    they are; two dubs of the dialogue never do. A donor whose pitch was corrected matches nowhere.
    """

    def __init__(self, target: np.ndarray, donor: np.ndarray) -> None:
        self.target = np.asarray(target, dtype=np.float32)
        self.donor = np.asarray(donor, dtype=np.float32)

    @classmethod
    def load(
        cls, target: MediaInfo, target_track: int, donor: MediaInfo, donor_track: int, ratio: float, tools: Tools
    ) -> Waves:
        """Decode the two streams and stretch the donor by `ratio`."""

        def pcm(info: MediaInfo, track: int, rate: int) -> np.ndarray:
            return decode_pcm(info.path, track, rate, tools=tools, skip=info.audio_stream(track).untrimmed_priming)

        a = pcm(target, target_track, RATE)
        # Interpolating at twice the rate keeps the band used here clean
        b = pcm(donor, donor_track, 2 * RATE)
        at = np.arange(int(len(b) / 2 * ratio)) * 2 / ratio
        return cls(a, np.interp(at, np.arange(len(b)), b))

    def offset(self, t0: float, t1: float, center: float, reach: float) -> Shift | None:
        """
        The offset of donor [t0, t1] (stretched seconds) within `center` ± `reach`, or None when nothing there is
        shared.
        """
        n, m = int(WINDOW * RATE), int(reach * RATE)
        if t1 - t0 < WINDOW:
            t0, t1 = (t0 + t1 - WINDOW) / 2, (t0 + t1 + WINDOW) / 2
        count = min(MAX_WINDOWS, max(1, int((t1 - t0) / (WINDOW / 2))))
        # Only the lags asked for must be free of wrap-around
        size = fast_len(n + 2 * m + 1)
        freqs = np.fft.rfftfreq(size, 1 / RATE)
        outside = (freqs < BAND[0]) | (freqs > BAND[1])
        taper = np.hanning(n).astype(np.float32)
        total = np.zeros(2 * m + 1)
        found: list[tuple[float, float]] = []
        for start in np.linspace(t0, t1 - WINDOW, count):
            i = int(round(start * RATE))
            j = i + int(round(center * RATE))
            if i < 0 or i + n > len(self.donor) or j - m < 0 or j + n + m > len(self.target):
                continue
            x = np.fft.rfft(self.donor[i : i + n] * taper, size)
            y = np.fft.rfft(self.target[j - m : j + n + m], size)
            cross = np.conj(x) * y
            cross /= np.abs(cross) + 1e-12
            cross[outside] = 0
            curve = np.fft.irfft(cross, size)[: 2 * m + 1]
            rms = float(np.sqrt(np.mean(curve**2)))
            if rms <= 0:
                continue
            curve = np.abs(curve) / rms
            total += np.minimum(curve, 2 * STRONG_PEAK) ** 2
            k = int(np.argmax(curve))
            if curve[k] >= STRONG_PEAK:
                found.append((center + (k - m) / RATE, float(curve[k])))
        if found:
            offsets, weights = np.array(found).T
            votes = [weights[np.abs(offsets - o) <= AGREE].sum() for o in offsets]
            near = np.abs(offsets - offsets[int(np.argmax(votes))]) <= AGREE
            if near.sum() >= 2 or weights[near].max() >= 1.5 * STRONG_PEAK:
                return Shift(float(np.median(offsets[near])), int(near.sum()))
        # Drift smears the sum over a few milliseconds
        smooth = np.convolve(total, np.ones(33) / 33, "same")
        k = int(np.argmax(smooth))
        spread = float(np.median(np.abs(smooth - np.median(smooth)))) * 1.4826
        if spread > 0 and (smooth[k] - np.median(smooth)) / spread >= POOLED_PEAK:
            return Shift(center + (k - m) / RATE, 0)
        return None

    def split(self, off_a: float, off_b: float, lo: float, hi: float) -> float:
        """
        Where in donor [lo, hi] the sound stops following the target at `off_a` and starts to at `off_b` (stretched
        seconds); among about equally good places, a pause.

        With `off_b` below `off_a` the donor has extra material: it is taken to start at the returned time.
        """
        times = np.arange(lo, hi + STEP / 2, STEP)
        if len(times) < 2:
            return (lo + hi) / 2
        drop = max(0.0, off_a - off_b)
        level = _loudness(self.donor, times)
        before = self._likeness(times, off_a, level)
        after_times = times + drop
        after = self._likeness(after_times, off_b, _loudness(self.donor, after_times))
        gain = np.concatenate([[0.0], np.cumsum(before)]) + after.sum() - np.concatenate([[0.0], np.cumsum(after)])
        good = np.flatnonzero(gain[:-1] >= gain.max() - 1.0)
        quiet = good[level[good] <= min(PAUSE_DB, level[good].min() + 1.0)]
        if len(quiet) == 0:
            return float(times[min(int(np.argmax(gain)), len(times) - 1)])
        # The middle of the longest pause
        runs = np.split(quiet, np.flatnonzero(np.diff(quiet) > 1) + 1)
        best = max(runs, key=len)
        return float(times[best[len(best) // 2]])

    def pause(self, near: float, length: float, lo: float, hi: float) -> tuple[float, float] | None:
        """
        The best pause in the donor's speech around `near` (stretched seconds), within [lo, hi]: its center and how much
        of it, at most `length`, is quiet. None when nobody pauses there.
        """
        level = self._fine_levels(lo, hi)
        if len(level) < 3:
            return None
        dead = level < DEAD_DB
        for i0, i1 in _runs(dead):
            dead[i0:i1] = i1 - i0 < DEAD_LENGTH / FINE_STEP
        if dead.all():
            return None
        limit = float(np.percentile(level[~dead], 75)) - PAUSE_DEPTH
        power = np.concatenate([[0.0], np.cumsum(10 ** (level / 10))])
        holes = np.concatenate([[0], np.cumsum(dead)])
        # A pause too short for all of it still hides a part
        for part in (length, length / 2, SHORT_PAUSE):
            n = max(3, int(np.ceil(part / FINE_STEP)))
            if part > length or n > len(level):
                continue
            loud = 10 * np.log10((power[n:] - power[:-n]) / n + 1e-12)
            center = lo + (np.arange(len(loud)) + n / 2) * FINE_STEP
            ok = (loud <= limit) & (holes[n:] == holes[:-n])
            if ok.any():
                cost = np.where(ok, loud + PAUSE_PULL * np.abs(center - near), np.inf)
                return float(center[int(np.argmin(cost))]), part
        return None

    def end_of_line(self, t: float, reach: float) -> float:
        """The first quiet moment from `t` on (stretched seconds), at most `reach` later; `t` when there is none."""
        around = self._fine_levels(t - 4.0, t + 4.0)
        level = self._fine_levels(t, t + reach)
        alive = around[around >= DEAD_DB]
        if len(alive) == 0 or len(level) == 0:
            return t
        quiet = level <= float(np.percentile(alive, 5)) + NOISE_RANGE
        for i0, i1 in _runs(quiet):
            if i1 - i0 >= SHORT_PAUSE / FINE_STEP:
                return t if i0 == 0 else t + (i0 + min(i1 - i0, 20) / 2) * FINE_STEP
        return t

    def _fine_levels(self, lo: float, hi: float) -> np.ndarray:
        """RMS level (dBFS) of every 10 ms of the donor in [lo, hi]."""
        n = int(FINE_STEP * RATE)
        i0, i1 = max(0, int(lo * RATE)), min(len(self.donor), int(hi * RATE))
        pcm = self.donor[i0 : i0 + max(0, i1 - i0) // n * n].reshape(-1, n).astype(np.float64)
        return 10 * np.log10(np.mean(pcm**2, axis=1) + 1e-12)

    def _likeness(self, times: np.ndarray, offset: float, level: np.ndarray) -> np.ndarray:
        """
        How much the donor sounds like the target at `offset`, per time: the correlation of the waveforms, which only
        music and effects have, less the difference in loudness, which tells silence from anything.
        """
        n, m = int(MATCH_WINDOW * RATE), int(MATCH_LAG * RATE)
        apart = np.minimum(np.abs(level - _loudness(self.target, times + offset)), ENVELOPE_RANGE) / ENVELOPE_RANGE
        same = np.zeros(len(times))
        for k, t in enumerate(times):
            i, j = int((t - MATCH_WINDOW / 2) * RATE), int((t + offset - MATCH_WINDOW / 2) * RATE)
            if i < 0 or i + n > len(self.donor) or j - m < 0 or j + n + m > len(self.target):
                continue
            x, y = self.donor[i : i + n].astype(np.float64), self.target[j - m : j + n + m].astype(np.float64)
            power = np.concatenate([[0.0], np.cumsum(y**2)])
            scale = np.sqrt((x @ x) * (power[n:] - power[:-n]))
            same[k] = float(np.max(np.abs(np.correlate(y, x, "valid")) / (scale + 1e-6)))
        return same - apart


def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    edges = np.flatnonzero(np.diff(np.concatenate([[0], mask.astype(int), [0]])))
    return list(zip(edges[::2], edges[1::2]))


def _loudness(pcm: np.ndarray, times: np.ndarray) -> np.ndarray:
    """RMS level (dBFS) of the 50 ms around each time, at least `FLOOR_DB`."""
    half = int(0.025 * RATE)
    at = np.clip((times * RATE).astype(int), 0, len(pcm))
    lo, hi = max(0, int(at.min()) - half), min(len(pcm), int(at.max()) + half)
    power = np.concatenate([[0.0], np.cumsum(pcm[lo:hi].astype(np.float64) ** 2)])
    i0, i1 = np.clip(at - half - lo, 0, len(power) - 1), np.clip(at + half - lo, 0, len(power) - 1)
    mean = (power[i1] - power[i0]) / (2 * half)
    return np.maximum(10 * np.log10(np.maximum(mean, 1e-12)), FLOOR_DB)
