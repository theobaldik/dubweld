"""Joining the pieces whose sound plays on while the pictures jump."""

import pytest

from dubweld.pieces import Piece
from dubweld.rebuild import _joined

FRAME = 1001 / 24000


def piece(offset: float, windows: int, start: float, end: float, video: float) -> Piece:
    return Piece(offset, windows, start, end, start, end, video_offset=video)


class TestJoined:
    def test_dropped_frames_are_no_cut(self) -> None:
        """The donor's pictures jump by three frames, its audio plays on."""
        last = piece(0.822, 5, 0, 190, 1.044)
        assert _joined(last, piece(0.813, 2, 195, 340, 1.169), FRAME)
        assert (last.offset, last.end, last.windows) == (0.822, 340, 7)
        assert last.video_offset == 1.169

    def test_a_small_step_in_the_sound_is_a_cut(self) -> None:
        last = piece(5.082, 1, 0, 100, 5.340)
        assert not _joined(last, piece(5.207, 14, 101, 300, 5.465), FRAME)
        assert last.end == 100

    @pytest.mark.parametrize("step, joined", [(FRAME, True), (3 * FRAME, False)])
    def test_without_music_a_frame_is_jitter(self, step: float, joined: bool) -> None:
        last = piece(2.0, 4, 0, 100, 2.2)
        assert _joined(last, piece(2.0 + step, 0, 100, 150, 2.2 + step), FRAME) is joined
