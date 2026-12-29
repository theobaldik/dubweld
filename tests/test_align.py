"""Matching the two videos' frames, on generated ones."""

from fractions import Fraction

import numpy as np
import pytest

from dubweld.align import Stretch, find_stretches, settle
from dubweld.ratio import NAMED, ratio_from_video
from dubweld.video import HEIGHT, WIDTH, Clip

FRAME = 1 / 24


def footage(n: int, seed: int = 1, shot: int = 48) -> np.ndarray:
    """Shots of `shot` frames, each a random picture that slowly turns into another."""
    rng = np.random.default_rng(seed)
    out = np.empty((n, HEIGHT * WIDTH), np.uint8)
    for s in range(0, n, shot):
        a, b = rng.uniform(40, 220, (2, HEIGHT * WIDTH))
        mix = np.linspace(0, 1, shot)[:, None]
        out[s : s + shot] = (a * (1 - mix) + b * mix)[: n - s]
    return out


def clip(frames: np.ndarray, start: float = 0.0) -> Clip:
    return Clip(frames=frames, times=start + np.arange(len(frames)) * FRAME)


def keys(target: Clip, every: int = 20) -> Clip:
    return Clip(target.frames[::every], target.times[::every])


def cut_out(frames: np.ndarray, *ranges: tuple[int, int]) -> np.ndarray:
    keep = np.ones(len(frames), bool)
    for a, b in ranges:
        keep[a:b] = False
    return frames[keep]


class TestFindStretches:
    def test_every_missing_scene_starts_a_stretch(self) -> None:
        target = clip(footage(2400))
        donor = clip(cut_out(target.frames, (600, 700), (1500, 1740)))
        found = find_stretches(keys(target), donor, FRAME)
        assert [s.offset for s in found] == pytest.approx([0, 100 * FRAME, 340 * FRAME], abs=1e-6)

    def test_donor_material_the_target_lacks(self) -> None:
        shared = footage(2000)
        donor = clip(np.concatenate([shared[:900], footage(240, seed=5), shared[900:]]))
        found = find_stretches(keys(clip(shared)), donor, FRAME)
        assert [s.offset for s in found] == pytest.approx([0, -240 * FRAME], abs=1e-6)

    def test_recycled_footage_does_not_run_backwards(self) -> None:
        frames = footage(2400)
        frames[2000:2150] = frames[300:450]  # a flashback the donor doesn't have
        donor = clip(cut_out(frames, (2000, 2150)))
        found = find_stretches(keys(clip(frames)), donor, FRAME)
        assert [s.offset for s in found] == pytest.approx([0, 150 * FRAME], abs=1e-6)

    def test_different_videos_and_black_match_nowhere(self) -> None:
        assert find_stretches(keys(clip(footage(1200))), clip(footage(1200, seed=3)), FRAME) == []
        black = clip(np.full((600, HEIGHT * WIDTH), 4, np.uint8))
        assert find_stretches(keys(black), black, FRAME) == []


class TestSettle:
    def test_follows_both_sides_to_the_frame(self) -> None:
        target = clip(footage(1200))
        donor = clip(cut_out(target.frames, (610, 730)))
        jump = 120 * FRAME
        before, after = Stretch(0, 500 * FRAME, 0.0, 9), Stretch(650 * FRAME, 1000 * FRAME, jump, 9)
        extra, joins = settle(donor, target, before, after, FRAME)
        assert extra == []
        assert (joins[0].last, joins[0].first) == pytest.approx((610 * FRAME, 610 * FRAME), abs=1e-6)

    def test_finds_a_short_piece_in_between(self) -> None:
        target = clip(footage(1500))
        donor = clip(cut_out(target.frames, (500, 560), (640, 740)))
        before, after = Stretch(0, 400 * FRAME, 0.0, 9), Stretch(700 * FRAME, 1000 * FRAME, 160 * FRAME, 9)
        extra, joins = settle(donor, target, before, after, FRAME)
        assert [s.offset for s in extra] == pytest.approx([60 * FRAME], abs=1e-6)
        assert [j.last for j in joins] == pytest.approx([500 * FRAME, 580 * FRAME], abs=FRAME)

    def test_a_long_piece_in_between(self) -> None:
        target = clip(footage(1800))
        donor = clip(cut_out(target.frames, (300, 400), (1000, 1100)))
        before, after = Stretch(0, 200 * FRAME, 0.0, 9), Stretch(1000 * FRAME, 1500 * FRAME, 200 * FRAME, 9)
        extra, _ = settle(donor, target, before, after, FRAME)
        assert [(s.offset, s.frames) for s in extra] == [(pytest.approx(100 * FRAME), pytest.approx(600, abs=2))]

    def test_reports_donor_footage_missing_from_the_target(self) -> None:
        shared = footage(1200)
        donor = clip(np.concatenate([shared[:600], footage(72, seed=8), shared[700:]]))
        before, after = Stretch(0, 500 * FRAME, 0.0, 9), Stretch(800 * FRAME, 1100 * FRAME, 28 * FRAME, 9)
        extra, joins = settle(donor, clip(shared), before, after, FRAME)
        assert extra == []
        assert (joins[0].last, joins[0].first) == pytest.approx((600 * FRAME, 672 * FRAME), abs=1e-6)


class TestRatioFromVideo:
    @staticmethod
    def pair(ratio: float) -> tuple[Clip, Clip]:
        """The target's keyframes, and a donor playing `ratio` times faster at 25 fps."""
        target = clip(footage(12000))
        times = np.arange(int(len(target) * FRAME / ratio * 25)) / 25
        at = np.clip(np.round(times * ratio / FRAME).astype(int), 0, len(target) - 1)
        return keys(target, 40), Clip(target.frames[at], times)

    @pytest.mark.parametrize("name", ["pal", "pal24", "1"])
    def test_tells_neighbors_apart(self, name: str) -> None:
        target, donor = self.pair(float(NAMED[name]))
        # The frame rates say PAL whatever the truth is
        choice = ratio_from_video(target, donor, FRAME, Fraction(24000, 1001), Fraction(25))
        assert choice is not None and choice.name == name

    def test_leaves_other_ratios_and_other_videos_to_the_audio(self) -> None:
        target, donor = self.pair(1.03)
        assert ratio_from_video(target, donor, FRAME, None, None) is None
        other = clip(footage(3000, seed=9))
        assert ratio_from_video(target, other, FRAME, None, None) is None
