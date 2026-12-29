"""Loudness normalization of a whole audio track: one gain, with denoising and peak limiting when it needs them."""

from __future__ import annotations

import logging
import math
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from dubweld.errors import ToolError
from dubweld.ffmpeg import Tools, run_logged

log = logging.getLogger(__name__)

# EBU R 128, the broadcast level of TV shows and movies (ATSC A/85 asks for -24)
DEFAULT_LEVEL = -23.0
LEVEL_RANGE = (-70.0, -5.0)
SAMPLE_RATE = 48000
# ebur128 reports -70 for a track with nothing above its gate
SILENT = -69.0
# A smaller boost leaves the noise about where it was
DENOISE_GAIN = 6.0
MAX_REDUCTION = 24.0
# The range of afftdn's noise floor, dB
NOISE_FLOOR = (-80.0, -20.0)
CEILING_DB = -2.0


@dataclass
class Loudness:
    """
    What one audio track measures.

    :param integrated: integrated loudness (EBU R 128), LUFS
    :param peak: highest sample, dBFS
    :param noise_floor: level of the quietest stretches, dBFS; -inf for digital silence
    """

    integrated: float
    peak: float
    noise_floor: float


def measure(path: Path, audio_index: int, tools: Tools | None = None, skip: int = 0) -> Loudness:
    """
    Decode a whole audio track and measure it.

    :param audio_index: the stream, counted among the file's audio streams
    :param skip: samples of untrimmed priming to drop, see `AudioStream.untrimmed_priming`
    :raises ToolError: when ffmpeg fails or reports no loudness
    """
    tools = tools or Tools()
    stats = "astats=measure_perchannel=none:measure_overall=Peak_level+Noise_floor,ebur128=framelog=quiet"
    if skip > 0:
        stats = f"atrim=start_sample={skip},{stats}"
    cmd = [tools.ffmpeg, "-nostdin", "-hide_banner", "-nostats", "-i", str(path), "-map", f"0:a:{audio_index}"]
    _, err = run_logged(cmd + ["-af", stats, "-f", "null", "-"])
    text = err.decode(errors="replace")

    def value(label: str) -> float | None:
        found = re.findall(rf"{label}:\s*(-?inf|-?nan|-?[\d.]+)", text)
        return float(found[-1]) if found else None

    integrated = value(r"\bI")
    if integrated is None:
        raise ToolError(f"ffmpeg reported no loudness for {Path(path).name}")
    peak, floor = value("Peak level dB"), value("Noise floor dB")
    return Loudness(
        integrated=integrated,
        peak=0.0 if peak is None else peak,
        noise_floor=-math.inf if floor is None or math.isnan(floor) else floor,
    )


def filters(loudness: Loudness, level: float = DEFAULT_LEVEL, tools: Tools | None = None) -> str:
    """
    ffmpeg filters bringing a track to `level` LUFS without moving it in time; empty for a silent track.

    A boost over 6 dB raises the noise audibly, so the noise is reduced by as much first. Peaks the gain would push
    past -2 dBFS are limited, which leaves the track a bit below `level`.
    """
    if loudness.integrated <= SILENT:
        log.warning("the track is silent; not normalizing it")
        return ""
    gain = level - loudness.integrated
    chain = [f"aresample={SAMPLE_RATE}"]
    if gain > DENOISE_GAIN:
        floor = min(max(loudness.noise_floor, NOISE_FLOOR[0]), NOISE_FLOOR[1])
        denoise = f"afftdn=nr={min(gain, MAX_REDUCTION):.2f}:nf={floor:.2f}"
        delay = _delay(denoise, tools or Tools())
        # afftdn holds the sound back: pad the end by as much as is cut from the start
        chain += [f"apad=pad_len={delay}", denoise, f"atrim=start_sample={delay}"]
    chain.append(f"volume={gain:.2f}dB")
    if loudness.peak + gain > CEILING_DB:
        chain.append(f"alimiter=limit={10 ** (CEILING_DB / 20):.4f}:level=false:latency=1")
    return ",".join(chain)


def _delay(audio_filter: str, tools: Tools) -> int:
    """
    Samples `audio_filter` delays 48 kHz audio by, measured with a click: it differs between ffmpeg versions.

    :raises ToolError: when ffmpeg fails
    """
    click = np.zeros(SAMPLE_RATE, dtype="<f4")
    at = SAMPLE_RATE // 2
    click[at] = 0.9
    raw = ["-f", "f32le", "-ar", str(SAMPLE_RATE), "-ac", "1"]
    cmd = [tools.ffmpeg, "-v", "error", *raw, "-i", "pipe:0", "-af", audio_filter, *raw, "pipe:1"]
    try:
        proc = subprocess.run(cmd, input=click.tobytes(), capture_output=True, check=True)
    except (OSError, subprocess.CalledProcessError) as e:
        raise ToolError(f"ffmpeg cannot run {audio_filter}: {e}") from e
    out = np.frombuffer(proc.stdout, dtype="<f4")
    return max(0, int(np.argmax(np.abs(out))) - at)
