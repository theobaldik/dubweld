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

from dubweld import loudness
from dubweld.errors import RenderError, ToolError
from dubweld.ffmpeg import Tools, finish, open_decoder, open_encoder, run, stderr_tail, stop
from dubweld.plan import Plan
from dubweld.probe import AudioStream, probe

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
NORMALIZE = ("none", "target", "donor", "both")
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
    :param normalize: which audio is brought to `loudness`: `donor` (the dub), `target` (the plan's target audio
        stream is re-encoded in place in the output, not copied), `both` or `none`
    :param loudness: integrated loudness to normalize to, LUFS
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
    normalize: str = "none"
    loudness: float = loudness.DEFAULT_LEVEL

    def validate(self) -> None:
        """
        Check the options that name a choice.

        :raises RenderError: on an unknown `codec`, `fill`, `default`, `pitch` or `normalize`, or a `loudness` outside
            -70 to -5 LUFS
        """
        for name, choices in (
            ("codec", tuple(CODECS)),
            ("fill", FILLS),
            ("default", DEFAULTS),
            ("pitch", PITCHES),
            ("normalize", NORMALIZE),
        ):
            value = getattr(self, name)
            if value not in choices:
                raise RenderError(f"unknown {name} {value!r} (choose from {', '.join(choices)})")
        low, high = loudness.LEVEL_RANGE
        if not low <= self.loudness <= high:
            raise RenderError(f"loudness {self.loudness} is outside {low:.0f} to {high:.0f} LUFS")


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


def _normalize_filters(path: Path, index: int, stream: AudioStream, level: float, tools: Tools) -> str:
    measured = loudness.measure(path, index, tools, skip=stream.untrimmed_priming)
    chain = loudness.filters(measured, level, tools)
    log.info(
        "%s: %.1f LUFS -> %.1f LUFS", Path(path).name, measured.integrated, level if chain else measured.integrated
    )
    return chain


def _codec_args(options: RenderOptions, bitrate: str, coder: str = "twoloop") -> list[str]:
    codec, default_rate = CODECS[options.codec]
    args = ["-c:a", codec]
    if codec == "aac":
        # The default coder of ffmpeg 9.1 (nmr) never returns on clicks in digital silence
        args += ["-aac_coder", coder]
    if bitrate or default_rate:
        args += ["-b:a", bitrate or default_rate]
    return args


def _render_target(plan: Plan, a_path: Path, out_audio: Path, options: RenderOptions, tools: Tools) -> None:
    """Encode the target's own audio, normalized, into `out_audio`."""
    index = plan.target.audio_index
    stream = probe(Path(a_path), tools).audio_stream(index)
    channels = stream.channels or 2
    chain = _normalize_filters(a_path, index, stream, options.loudness, tools)
    filt = f"{chain},aresample={SAMPLE_RATE}" if chain else f"aresample={SAMPLE_RATE}"
    default_rate = CODECS[options.codec][1]
    # The default bitrates are meant for stereo
    bitrate = f"{int(default_rate[:-1]) * max(2, channels) // 2}k" if default_rate else ""
    decoder: subprocess.Popen | None = None
    encoder: subprocess.Popen | None = None
    try:
        decoder = open_decoder(a_path, index, SAMPLE_RATE, channels, filt, tools=tools, skip=stream.untrimmed_priming)
        # twoloop takes six times as long, minutes for a 5.1 episode, and at this bitrate fast does
        args = _codec_args(options, bitrate, coder="fast")
        encoder = open_encoder(out_audio, SAMPLE_RATE, channels, args, tools)
        if decoder.stdout is None or encoder.stdin is None:
            raise RenderError("no pipe to ffmpeg")
        shutil.copyfileobj(decoder.stdout, encoder.stdin, 1 << 20)
        finish(decoder, "decoding the target")
        encoder.stdin.close()
        finish(encoder, "encoding the target audio")
    except BrokenPipeError as e:
        tail = stderr_tail(encoder) if encoder is not None else ""
        raise RenderError(f"the encoder stopped:\n{tail}") from e
    except ToolError as e:
        raise RenderError(str(e)) from e
    finally:
        for proc in (decoder, encoder):
            if proc is not None:
                stop(proc)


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

    args = _codec_args(options, options.bitrate or CODECS[options.codec][1])
    tapes: list[_Tape] = []
    encoder: subprocess.Popen | None = None
    try:
        normalize_dub = options.normalize in ("donor", "both")
        if normalize_dub:
            chain = _normalize_filters(b_path, plan.donor.audio_index, b_stream, options.loudness, tools)
            filt = f"{chain},{filt}" if chain else filt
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
            a_stream = probe(Path(a_path), tools).audio_stream(plan.target.audio_index)
            a_filt = f"aresample={sr}"
            # The fill is part of the dub track, so it follows the dub's level
            if normalize_dub:
                chain = _normalize_filters(a_path, plan.target.audio_index, a_stream, options.loudness, tools)
                a_filt = f"{chain},{a_filt}" if chain else a_filt
            a_skip = a_stream.untrimmed_priming
            target = _Tape(
                lambda: open_decoder(a_path, plan.target.audio_index, sr, channels, a_filt, tools=tools, skip=a_skip),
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
    a_path: Path,
    dub: Path,
    output: Path,
    options: RenderOptions,
    delay: float = 0.0,
    tools: Tools | None = None,
    replacement: tuple[int, Path] | None = None,
) -> None:
    """
    Copy every track of the target untouched and add the dub (mkvmerge, or ffmpeg when it is missing).

    :param delay: seconds to delay the dub by (the target audio's start time)
    :param replacement: `(audio_index, file)`: put `file` in place of that audio stream of the target, delayed like
        the dub
    """
    tools = tools or Tools()
    a_info = probe(Path(a_path), tools)
    name = options.name or "Dub"
    dub_default = options.default == "dub"
    if tools.has("mkvmerge"):
        cmd = [tools.mkvmerge, "-q", "-o", str(output)]
        tracks = _mkv_tracks(a_path, tools) if dub_default or replacement else []
        audio = [t for t in tracks if t.get("type") == "audio"]
        replaced = audio[replacement[0]] if replacement else None
        if dub_default:
            for t in audio:
                if t is not replaced:
                    cmd += ["--default-track-flag", f"{t['id']}:no"]
        if a_info.container in REBASED:
            delay -= a_info.start_time
        sync = ["--sync", f"0:{round(delay * 1000)}"] if abs(delay) > 1e-4 else []
        if replacement and replaced:
            # Inputs are numbered from 0: the target, the replacement, the dub
            order = [("1:0" if t is replaced else f"0:{t['id']}") for t in tracks]
            cmd += ["--track-order", ",".join(order + ["2:0"]), "--audio-tracks", f"!{replaced['id']}"]
        cmd.append(str(a_path))
        if replacement and replaced:
            cmd += _kept_properties(replaced.get("properties", {}), dub_default) + sync + [str(replacement[1])]
        cmd += [
            "--language",
            f"0:{options.language}",
            "--track-name",
            f"0:{name}",
            "--default-track-flag",
            f"0:{'yes' if dub_default else 'no'}",
        ]
        cmd += sync + [str(dub)]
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
    offset = ["-itsoffset", f"{delay:.6f}"] if abs(delay) > 1e-4 else []
    for extra in [replacement[1], dub] if replacement else [dub]:
        cmd += [*offset, "-i", str(extra)]
    if replacement:
        # One by one, to keep the order of the audio tracks
        cmd += ["-map", "0:v?"]
        for i in range(n_audio):
            cmd += ["-map", "1:a:0" if i == replacement[0] else f"0:a:{i}"]
        cmd += ["-map", "2:a:0", "-map", "0:s?", "-map", "0:t?"]
        cmd += [f"-map_metadata:s:a:{replacement[0]}", f"0:s:a:{replacement[0]}"]
    else:
        # Matroska has no data tracks (an MP4's timecode)
        cmd += ["-map", "0", "-map", "-0:d?", "-map", "1:a:0"]
    cmd += [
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


def _kept_properties(properties: dict, dub_default: bool) -> list[str]:
    """mkvmerge options giving a replacement track the language, name and flags of the track it replaces."""
    language = properties.get("language_ietf") or properties.get("language") or "und"
    default = "no" if dub_default or not properties.get("default_track", True) else "yes"
    args = ["--language", f"0:{language}", "--default-track-flag", f"0:{default}"]
    if properties.get("track_name"):
        args += ["--track-name", f"0:{properties['track_name']}"]
    for key, option in (
        ("forced_track", "--forced-display-flag"),
        ("flag_hearing_impaired", "--hearing-impaired-flag"),
        ("flag_visual_impaired", "--visual-impaired-flag"),
        ("flag_commentary", "--commentary-flag"),
        ("flag_original", "--original-flag"),
    ):
        if properties.get(key):
            args += [option, "0:yes"]
    return args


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
    With `options.normalize` `target` or `both`, the plan's target audio stream is re-encoded at the new level.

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
        replacement = None
        if options.normalize in ("target", "both"):
            replacement = (plan.target.audio_index, Path(tmp) / "target.mka")
            _render_target(plan, Path(target), replacement[1], options, tools)
        mux(Path(target), dub, partial, options, delay=first_sample, tools=tools, replacement=replacement)
        if keep_audio is not None:
            shutil.copyfile(dub, keep_audio)
        partial.replace(output)
    return output
