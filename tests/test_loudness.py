"""Loudness normalization: the level reached, no shift in time, and the replaced target track."""

import subprocess
from pathlib import Path

import numpy as np
import pytest
from conftest import music_and_effects, needs_ffmpeg, needs_mkvmerge
from test_render import SR, decode, target_with_video, write

from dubweld import loudness
from dubweld.errors import RenderError
from dubweld.ffmpeg import Tools
from dubweld.plan import InputRef, Plan, Segment
from dubweld.probe import probe
from dubweld.render import RenderOptions, render

pytestmark = needs_ffmpeg


def lag(a: np.ndarray, b: np.ndarray, reach: int = 3000) -> int:
    """Samples `b` is late against `a`."""
    n = min(len(a), len(b))
    core = a[reach : n - reach]
    return max(range(-reach, reach + 1), key=lambda k: float(core @ b[reach + k : n - reach + k]))


@pytest.mark.parametrize("scale", [0.03, 1.0, 3.0])
def test_filters_reach_the_level_without_moving_the_sound(tmp_path: Path, scale: float) -> None:
    source = write(tmp_path / "in.wav", music_and_effects(8.0) * scale, SR, ["-c:a", "pcm_f32le"])
    measured = loudness.measure(source, 0)
    chain = loudness.filters(measured, -23.0)
    out = tmp_path / "out.wav"
    cmd = ["ffmpeg", "-v", "error", "-y", "-i", str(source), "-af", chain, "-c:a", "pcm_f32le", str(out)]
    subprocess.run(cmd, check=True)
    before, after = decode(source, 0, SR), decode(out, 0, SR)
    assert len(after) == len(before)
    assert lag(before, after) == 0
    result = loudness.measure(out, 0)
    assert result.integrated == pytest.approx(-23.0, abs=1.5)
    assert result.peak <= max(loudness.CEILING_DB, measured.peak + (-23.0 - measured.integrated)) + 0.1


def test_noise_is_suppressed_when_boosting(tmp_path: Path) -> None:
    noise = np.random.default_rng(3).standard_normal(8 * SR) * 0.0003
    tone = 0.02 * np.sin(2 * np.pi * 440 * np.arange(8 * SR) / SR)
    tone[: 4 * SR] = 0.0
    source = write(tmp_path / "in.wav", noise + tone, SR, ["-c:a", "pcm_f32le"])
    measured = loudness.measure(source, 0)
    out = tmp_path / "out.wav"
    chain = loudness.filters(measured, -23.0)
    cmd = ["ffmpeg", "-v", "error", "-y", "-i", str(source), "-af", chain, "-c:a", "pcm_f32le", str(out)]
    subprocess.run(cmd, check=True)
    quiet = decode(out, 0, SR)[SR : 3 * SR]
    gain = 10 ** ((-23.0 - measured.integrated) / 20)
    assert np.sqrt(np.mean(quiet**2)) < 0.6 * gain * np.sqrt(np.mean(noise[SR : 3 * SR] ** 2))


def test_silence_is_left_alone(tmp_path: Path) -> None:
    source = write(tmp_path / "in.wav", np.zeros(SR), SR, ["-c:a", "pcm_f32le"])
    assert loudness.filters(loudness.measure(source, 0)) == ""


def test_unknown_options() -> None:
    with pytest.raises(RenderError):
        RenderOptions(normalize="all").validate()
    with pytest.raises(RenderError):
        RenderOptions(loudness=0.0).validate()


@pytest.mark.parametrize("muxer", [pytest.param("mkvmerge", marks=needs_mkvmerge), "no-such-mkvmerge"])
def test_render_normalizes_both(tmp_path: Path, muxer: str) -> None:
    # The helper's sine would line up with itself at every period
    bed = write(tmp_path / "bed.wav", music_and_effects(12.0, seed=2) * 0.3, SR, ["-c:a", "pcm_f32le"])
    target = tmp_path / "music.mkv"
    cmd = [
        "ffmpeg",
        "-v",
        "error",
        "-i",
        str(target_with_video(tmp_path)),
        "-i",
        str(bed),
        "-map",
        "0:v",
        "-map",
        "1:a",
    ]
    cmd += ["-map", "0:s", "-c", "copy", "-c:a", "flac", "-ac", "6", "-metadata:s:a:0", "language=eng", str(target)]
    subprocess.run(cmd, check=True)
    donor = write(tmp_path / "donor.wav", music_and_effects(12.0) * 0.1, SR, ["-c:a", "pcm_f32le"])
    plan = Plan(
        target=InputRef(str(target), 0, 12.0),
        donor=InputRef(str(donor), 0, 12.0),
        ratio=1.0,
        segments=[Segment(1.0, 11.0, 0.0)],
    )
    options = RenderOptions(normalize="both", language="cze", codec="flac", fill="original")
    out = render(plan, target, donor, tmp_path / "out.mkv", options, Tools(mkvmerge=muxer))
    info = probe(out)
    assert [a.language for a in info.audio] == ["eng", "cze"]
    assert info.audio[0].channels == 6
    assert info.subtitle_codecs
    for index in range(2):
        assert loudness.measure(out, index).integrated == pytest.approx(-23.0, abs=1.5)
    original = decode(target, 0, SR)
    assert lag(original, decode(out, 0, SR)) == 0
