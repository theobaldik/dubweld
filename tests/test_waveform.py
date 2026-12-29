"""Exact offsets and cut points from the waveforms."""

import numpy as np
import pytest
from conftest import dialogue, music_and_effects

from dubweld.waveform import RATE, Waves

GAP = 2.0


@pytest.fixture(scope="module")
def bed() -> np.ndarray:
    return music_and_effects(60.0, RATE, seed=3)


def dub(length: int, seed: int) -> np.ndarray:
    return dialogue(length / RATE + 1, RATE, seed)[:length]


class TestOffset:
    def test_shared_music_under_two_dubs(self, bed: np.ndarray) -> None:
        shift = int(0.137 * RATE)
        target = np.concatenate([np.zeros(shift, np.float32), bed])
        waves = Waves(target + dub(len(target), 1), 0.6 * bed + dub(len(bed), 2))
        found = waves.offset(5, 55, 0.0, 0.5)
        assert found is not None and found.windows > 0
        assert found.offset == pytest.approx(0.137, abs=0.001)

    def test_dialogue_alone_matches_nowhere(self, bed: np.ndarray) -> None:
        waves = Waves(dub(len(bed), 1), dub(len(bed), 2))
        assert waves.offset(5, 55, 0.0, 0.5) is None

    def test_silence_matches_nowhere(self) -> None:
        quiet = np.zeros(30 * RATE, np.float32)
        assert Waves(quiet, quiet).offset(5, 25, 0.0, 0.5) is None


class TestPause:
    """Speech with a pause of 0.6 s at 12 s over a faint noise."""

    @staticmethod
    def waves(pauses: list[tuple[float, float]], holes: list[tuple[float, float]] | None = None) -> Waves:
        rng = np.random.default_rng(5)
        donor = 0.1 * rng.standard_normal(20 * RATE).astype(np.float32)
        for a, b in pauses:
            donor[int(a * RATE) : int(b * RATE)] *= 0.02
        for a, b in holes or []:
            donor[int(a * RATE) : int(b * RATE)] = 0
        return Waves(donor, donor)

    def test_the_cut_moves_into_the_pause(self) -> None:
        found = self.waves([(11.7, 12.3)]).pause(10.0, 0.4, 6.0, 14.0)
        assert found is not None
        assert 11.88 <= found[0] <= 12.12 and found[1] == 0.4

    def test_a_short_pause_hides_a_part(self) -> None:
        found = self.waves([(11.9, 12.15)]).pause(10.0, 0.4, 6.0, 14.0)
        assert found == (pytest.approx(12.025, abs=0.05), 0.2)

    def test_a_dropout_is_no_pause(self) -> None:
        """The donor's sound is gone for a moment: a cut there would make the hole longer."""
        waves = self.waves([(12.7, 13.3)], holes=[(9.8, 10.3)])
        found = waves.pause(10.0, 0.4, 6.0, 14.0)
        assert found is not None and found[0] == pytest.approx(13.0, abs=0.12)

    def test_nobody_pauses(self) -> None:
        assert self.waves([]).pause(10.0, 0.4, 6.0, 14.0) is None

    def test_a_line_ends_before_the_cut(self) -> None:
        waves = self.waves([(10.3, 11.0)])
        assert 10.3 < waves.end_of_line(10.0, 0.7) <= 10.45
        assert waves.end_of_line(10.5, 0.7) == 10.5
        assert waves.end_of_line(5.0, 0.7) == 5.0


class TestSplit:
    """The target has 2 s of silence between two scenes; the donor cut most of it."""

    @staticmethod
    def waves(bed: np.ndarray, pause: float) -> Waves:
        first, second = bed[: 20 * RATE], bed[20 * RATE : 40 * RATE]
        silence = np.zeros(int(GAP * RATE), np.float32)
        return Waves(
            np.concatenate([first, silence, second]), np.concatenate([first, silence[: int(pause * RATE)], second])
        )

    @pytest.mark.parametrize("lo, hi", [(19.2, 20.6), (19.9, 21.3)])
    def test_no_scene_loses_its_edge(self, bed: np.ndarray, lo: float, hi: float) -> None:
        at = self.waves(bed, 0.4).split(0.0, GAP - 0.4, lo, hi)
        assert 19.97 <= at <= 20.43

    def test_without_a_pause(self, bed: np.ndarray) -> None:
        assert self.waves(bed, 0.0).split(0.0, GAP, 19.3, 20.8) == pytest.approx(20.0, abs=0.08)

    def test_extra_donor_material(self, bed: np.ndarray) -> None:
        extra = music_and_effects(3.0, RATE, seed=8)
        donor = np.concatenate([bed[: 20 * RATE], extra, bed[20 * RATE :]])
        assert Waves(bed, donor).split(0.0, -3.0, 19.2, 20.8) == pytest.approx(20.0, abs=0.1)
