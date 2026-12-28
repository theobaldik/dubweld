"""Render the synced dub from a plan (streaming, bounded memory) and mux it into a copy of the target."""

from __future__ import annotations

import json
import logging
import shutil
import subprocess
import tempfile
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from dubweld.errors import RenderError, ToolError
from dubweld.ffmpeg import Tools, finish, open_decoder, open_encoder, run, stderr_tail, stop
from dubweld.plan import Plan
from dubweld.probe import probe

log = logging.getLogger(__name__)

SAMPLE_RATE = 48000
BLOCK_SECONDS = 10.0
CODECS: dict[str, tuple[str, str]] = {
    # name: (ffmpeg encoder, default bitrate)
    "aac": ("aac", "192k"),
    "opus": ("libopus", "128k"),
    "flac": ("flac", ""),
}
FILLS = ("silence", "original")
DEFAULTS = ("original", "dub")
PITCHES = ("shift", "keep")
# Containers (ffprobe's names) whose clock starts anywhere; mkvmerge moves their first timestamp to 0
REBASED = ("mpegts", "mpeg")


@dataclass
class RenderOptions:
    """
    Render and mux settings.

    :param language: language tag of the dub track, ISO 639-2 (`cze`) or BCP 47 (`cs`); `und` when unknown
    :param name: track name of the dub; `Dub` when empty
    :param fill: what plays where the donor has nothing: `silence` or `original` (the target's own audio)
    :param codec: codec of the dub track: `aac`, `opus` or `flac`
    :param bitrate: ffmpeg bitrate such as `192k`; the codec's default when empty (ignored for FLAC)
    :param default: which audio track is flagged default in the output: `original` or `dub`
    :param pitch: `shift` resamples (undoes a PAL speed-up's pitch rise), `keep` time-stretches (pitch-corrected donor)
    :param crossfade: length of the raised-cosine crossfade at every join, seconds
    :param force: overwrite an existing output
    """

    language: str = "und"
    name: str = ""
    fill: str = "silence"
    codec: str = "aac"
    bitrate: str = ""
    default: str = "original"
    pitch: str = "shift"
    crossfade: float = 0.030
    force: bool = False

    def validate(self) -> None:
        """
        Check the options that name a choice.

        :raises RenderError: on an unknown `codec`, `fill`, `default` or `pitch`
        """
        for name, choices in (("codec", tuple(CODECS)), ("fill", FILLS), ("default", DEFAULTS), ("pitch", PITCHES)):
            value = getattr(self, name)
            if value not in choices:
                raise RenderError(f"unknown {name} {value!r} (choose from {', '.join(choices)})")


def speed_filter(ratio: float, pitch: str = "shift", sample_rate: int = SAMPLE_RATE, tools: Tools | None = None) -> str:
    """
    ffmpeg filter making donor audio `ratio` times longer at `sample_rate`.

    Resamples to a known rate *first*: `asetrate` alone assumes the input already runs at `sample_rate`.
    """
    if pitch == "keep":
        tempo = 1.0 / ratio
        if tools is None or _has_filter(tools, "rubberband"):
            return f"aresample={sample_rate},rubberband=tempo={tempo:.10f}"
        return f"aresample={sample_rate},atempo={tempo:.10f}"
    return f"aresample={sample_rate},asetrate={sample_rate / ratio:.6f},aresample={sample_rate}"


def _has_filter(tools: Tools, name: str) -> bool:
    try:
        out = run([tools.ffmpeg, "-hide_banner", "-filters"])
    except ToolError:
        return False
    return any(line.split()[1:2] == [name] for line in out.splitlines() if line.strip())


class _Tape:
    """
    One decoder read from the start, addressed by sample index, with a rolling buffer behind the read head.

    Never seeks: ffmpeg's input seeking is not sample-accurate for every codec (AAC in MP4 lands ~21 ms off).
    Going back past the buffer, as a scene moved earlier needs, restarts the decoder from the start.
    """

    KEEP = 5 * SAMPLE_RATE

    def __init__(self, opener: Callable[[], subprocess.Popen], channels: int, what: str) -> None:
        self._opener = opener
        self.channels = channels
        self.what = what
        self.proc: subprocess.Popen | None = None
        self._start()

    def _start(self) -> None:
        self.close()
        self.proc = self._opener()
        self.buf = np.zeros((0, self.channels), dtype=np.float32)
        self.buf_start = 0
        self.ended = False

    @property
    def buf_end(self) -> int:
        return self.buf_start + len(self.buf)

    def read(self, m0: int, m1: int) -> np.ndarray:
        """Samples [m0, m1) of the stream; zeros before its start and after its end."""
        out = np.zeros((m1 - m0, self.channels), dtype=np.float32)
        if m1 <= 0:
            return out
        if max(m0, 0) < self.buf_start:
            log.debug("%s: rewinding to sample %d", self.what, m0)
            self._start()
        self._fill(m1)
        lo, hi = max(m0, self.buf_start), min(m1, self.buf_end)
        if hi > lo:
            out[lo - m0 : hi - m0] = self.buf[lo - self.buf_start : hi - self.buf_start]
        keep_from = max(self.buf_start, m1 - self.KEEP)
        if keep_from > self.buf_start:
            self.buf = self.buf[keep_from - self.buf_start :]
            self.buf_start = keep_from
        return out

    def _fill(self, upto: int) -> None:
        frame = 4 * self.channels
        chunks = [self.buf]
        end = self.buf_end
        while end < upto and not self.ended and self.proc is not None and self.proc.stdout is not None:
            # Bounded reads, so a long skip passes through the trimming below instead of landing in memory
            want = min(max(upto - end, SAMPLE_RATE), self.KEEP)
            raw = self.proc.stdout.read(want * frame)
            got = len(raw) // frame
            if got < want:
                self.ended = True
                self._check()
            if got:
                chunks.append(np.frombuffer(raw[: got * frame], dtype="<f4").reshape(-1, self.channels))
                end += got
            # Drop what nobody can ask for any more, so a long skip does not pile up
            if end - self.KEEP > self.buf_start and end < upto - self.KEEP:
                merged = np.concatenate(chunks)
                drop = len(merged) - self.KEEP
                self.buf_start += drop
                chunks = [merged[drop:]]
        self.buf = np.concatenate(chunks) if len(chunks) > 1 else chunks[0]

    def _check(self) -> None:
        if self.proc is None:
            return
        self.proc.wait()
        tail = stderr_tail(self.proc)
        if self.proc.returncode != 0:
            raise ToolError(f"decoding {self.what} failed:\n{tail}")

    def close(self) -> None:
        if self.proc is not None:
            stop(self.proc)
            self.proc = None


@dataclass
class _Piece:
    """Output samples [n0, n1) taken from `tape` at sample n - shift."""

    n0: int
    n1: int
    tape: _Tape
    shift: int


def _ramp(n: int) -> np.ndarray:
    return (0.5 - 0.5 * np.cos(np.pi * (np.arange(n) + 0.5) / n)).astype(np.float32)


def render_dub(
    plan: Plan,
    a_path: Path,
    b_path: Path,
    out_audio: Path,
    options: RenderOptions | None = None,
    tools: Tools | None = None,
    progress: Callable[[float], None] | None = None,
) -> None:
    """
    Encode the synced dub track, as long as the target, into `out_audio`.

    :raises RenderError: when decoding or encoding fails
    """
    options = options or RenderOptions()
    tools = tools or Tools()
    options.validate()
    b_info = probe(Path(b_path), tools)
    b_stream = b_info.audio_stream(plan.donor.audio_index)
    channels = b_stream.channels or 2
    sr = SAMPLE_RATE
    total = int(round(plan.target.duration * sr))
    pad = max(1, int(round(options.crossfade * sr / 2)))
    filt = speed_filter(plan.ratio, options.pitch, sr, tools)

    codec, default_rate = CODECS[options.codec]
    args = ["-c:a", codec]
    if codec == "aac":
        # The default coder of ffmpeg 9.1 (nmr) never returns on clicks in digital silence
        args += ["-aac_coder", "twoloop"]
    if options.bitrate or default_rate:
        args += ["-b:a", options.bitrate or default_rate]
    tapes: list[_Tape] = []
    encoder: subprocess.Popen | None = None
    try:
        # Donor tape sample m is stretched donor time m / sr; target sample n = m + offset * sr
        donor = _Tape(
            lambda: open_decoder(
                b_path, plan.donor.audio_index, sr, channels, filt, tools=tools, skip=b_stream.untrimmed_priming
            ),
            channels,
            "the donor",
        )
        tapes.append(donor)
        target: _Tape | None = None
        if options.fill == "original":
            a_skip = probe(Path(a_path), tools).audio_stream(plan.target.audio_index).untrimmed_priming
            target = _Tape(
                lambda: open_decoder(
                    a_path, plan.target.audio_index, sr, channels, f"aresample={sr}", tools=tools, skip=a_skip
                ),
                channels,
                "the target",
            )
            tapes.append(target)
        pieces = _pieces(plan, total, sr, donor, target)
        encoder = open_encoder(out_audio, sr, channels, args, tools)
        _mix(pieces, encoder, total, pad, channels, progress)
    except BrokenPipeError as e:
        tail = stderr_tail(encoder) if encoder is not None else ""
        raise RenderError(f"the encoder stopped:\n{tail}") from e
    except ToolError as e:
        raise RenderError(str(e)) from e
    finally:
        for tape in tapes:
            tape.close()
        if encoder is not None:
            stop(encoder)


def _pieces(plan: Plan, total: int, sr: int, donor: _Tape, target: _Tape | None) -> list[_Piece]:
    pieces: list[_Piece] = []
    cursor = 0
    for seg in sorted(plan.segments, key=lambda s: s.target_start):
        n0, n1 = int(round(seg.target_start * sr)), min(total, int(round(seg.target_end * sr)))
        if target is not None and n0 > cursor:
            pieces.append(_Piece(cursor, n0, target, 0))
        pieces.append(_Piece(n0, n1, donor, int(round(seg.offset * sr))))
        cursor = max(cursor, n1)
    if target is not None and cursor < total:
        pieces.append(_Piece(cursor, total, target, 0))
    return pieces


def _mix(
    pieces: list[_Piece],
    encoder: subprocess.Popen,
    total: int,
    pad: int,
    channels: int,
    progress: Callable[[float], None] | None,
) -> None:
    """Sum the pieces block by block, crossfading at their edges, into the encoder's stdin."""
    block = int(BLOCK_SECONDS * SAMPLE_RATE)
    up, down = _ramp(2 * pad), _ramp(2 * pad)[::-1]
    if encoder.stdin is None:
        raise RenderError("encoder has no input")
    for b0 in range(0, total, block):
        b1 = min(total, b0 + block)
        out = np.zeros((b1 - b0, channels), dtype=np.float32)
        for p in pieces:
            lo, hi = max(b0, p.n0 - pad), min(b1, p.n1 + pad)
            if lo >= hi:
                continue
            data = p.tape.read(lo - p.shift, hi - p.shift)
            idx = np.arange(lo, hi)
            gain = np.ones(hi - lo, dtype=np.float32)
            fade_in = idx < p.n0 + pad
            if p.n0 > 0:
                gain[fade_in] = up[idx[fade_in] - (p.n0 - pad)]
            fade_out = idx >= p.n1 - pad
            if p.n1 < total:
                gain[fade_out] *= down[idx[fade_out] - (p.n1 - pad)]
            out[lo - b0 : hi - b0] += data * gain[:, None]
        encoder.stdin.write(np.clip(out, -1.0, 1.0).astype("<f4").tobytes())
        if progress:
            progress(b1 / total)
    encoder.stdin.close()
    finish(encoder, "encoding the dub")


def _mkv_tracks(path: Path, tools: Tools) -> list[dict]:
    out = run([tools.mkvmerge, "-J", str(path)])
    return json.loads(out).get("tracks", [])


def mux(
    a_path: Path, dub: Path, output: Path, options: RenderOptions, delay: float = 0.0, tools: Tools | None = None
) -> None:
    """
    Copy every track of the target untouched and add the dub (mkvmerge, or ffmpeg when it is missing).

    :param delay: seconds to delay the dub by (the target audio's start time)
    """
    tools = tools or Tools()
    a_info = probe(Path(a_path), tools)
    name = options.name or "Dub"
    dub_default = options.default == "dub"
    if tools.has("mkvmerge"):
        cmd = [tools.mkvmerge, "-q", "-o", str(output)]
        if dub_default:
            for t in _mkv_tracks(a_path, tools):
                if t.get("type") == "audio":
                    cmd += ["--default-track-flag", f"{t['id']}:no"]
        cmd += [
            str(a_path),
            "--language",
            f"0:{options.language}",
            "--track-name",
            f"0:{name}",
            "--default-track-flag",
            f"0:{'yes' if dub_default else 'no'}",
        ]
        if a_info.container in REBASED:
            delay -= a_info.start_time
        if abs(delay) > 1e-4:
            cmd += ["--sync", f"0:{round(delay * 1000)}"]
        cmd.append(str(dub))
        try:
            run(cmd)
        except ToolError as e:
            # mkvmerge exits 1 on warnings with a usable file
            if not output.is_file() or e.returncode != 1:
                raise
            log.warning("mkvmerge: %s", e)
        return
    log.warning("mkvmerge not found; muxing with ffmpeg")
    n_audio = len(a_info.audio)
    # -copyts: by default ffmpeg shifts the dub's first packet (AAC priming, at -21 ms) to 0, making it 21 ms late
    cmd = [tools.ffmpeg, "-nostdin", "-v", "error", "-y", "-copyts", "-i", str(a_path)]
    if abs(delay) > 1e-4:
        cmd += ["-itsoffset", f"{delay:.6f}"]
    cmd += [
        "-i",
        str(dub),
        "-map",
        "0",
        # Matroska has no data tracks (an MP4's timecode)
        "-map",
        "-0:d?",
        "-map",
        "1:a:0",
        "-c",
        "copy",
        f"-metadata:s:a:{n_audio}",
        f"language={options.language}",
        f"-metadata:s:a:{n_audio}",
        f"title={name}",
    ]
    for i, subtitle in enumerate(a_info.subtitle_codecs):
        if subtitle == "mov_text":  # MP4's own text format
            cmd += [f"-c:s:{i}", "srt"]
    for i in range(n_audio):
        cmd += [f"-disposition:a:{i}", "0" if dub_default else ("default" if i == 0 else "0")]
    cmd += [f"-disposition:a:{n_audio}", "default" if dub_default else "0", str(output)]
    run(cmd)


def check_output(output: Path) -> None:
    """
    The output is always Matroska.

    :raises RenderError: for any other file name suffix
    """
    if Path(output).suffix.lower() not in (".mkv", ".mka"):
        raise RenderError(f"{Path(output).name}: the output is Matroska, so name it .mkv (or .mka)")


def render(
    plan: Plan,
    target: Path,
    donor: Path,
    output: Path,
    options: RenderOptions | None = None,
    tools: Tools | None = None,
    progress: Callable[[float], None] | None = None,
    keep_audio: Path | None = None,
) -> Path:
    """
    Render the dub and write `output`: the target with every track copied plus the dub. Video is never re-encoded.

    Nothing is written but `output` (and `keep_audio`): the work happens in a temporary directory next to `output`,
    and on failure no partial output is left behind.

    :param plan: the plan from `analyze` or `Plan.load`
    :param target: the file whose video and timeline are kept (the plan's target)
    :param donor: the file the dub comes from (the plan's donor)
    :param output: the file to write, Matroska (`.mkv` or `.mka`)
    :param options: render and mux settings; the defaults when None
    :param tools: paths of the external executables; found on PATH when None
    :param progress: called with the fraction of the dub rendered, 0 to 1
    :param keep_audio: also keep the encoded dub track at this path
    :return: `output`
    :raises RenderError: when the output exists (unless `options.force`), is one of the inputs or is not Matroska,
        when an option is unknown, or when rendering or muxing fails
    :raises PlanError: when the plan can't be rendered
    :raises ProbeError: when an input can't be read
    :raises ToolError: when ffmpeg or ffprobe is missing or fails
    """
    options = options or RenderOptions()
    tools = tools or Tools()
    options.validate()
    output = Path(output)
    check_output(output)
    if output.exists() and not options.force:
        raise RenderError(f"{output} exists (use --force to overwrite)")
    if output.resolve() in (Path(target).resolve(), Path(donor).resolve()):
        raise RenderError("the output must not be one of the inputs")
    plan.validate()
    output.parent.mkdir(parents=True, exist_ok=True)
    first_sample = probe(Path(target), tools).audio_stream(plan.target.audio_index).first_sample_time
    with tempfile.TemporaryDirectory(prefix=".dubweld-", dir=output.parent) as tmp:
        # Matroska audio for every codec: mkvmerge ignores the MP4 edit list that hides AAC priming, adding 21 ms
        dub = Path(tmp) / "dub.mka"
        partial = Path(tmp) / f"out{output.suffix.lower()}"
        render_dub(plan, target, donor, dub, options, tools, progress)
        mux(Path(target), dub, partial, options, delay=first_sample, tools=tools)
        if keep_audio is not None:
            shutil.copyfile(dub, keep_audio)
        partial.replace(output)
    return output
