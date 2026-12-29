# AGENTS.md

## Commands

- **Install deps:** `uv sync`
- **Run tests:** `uv run pytest` (about 2 minutes; `-m "not slow and not real"` for the fast unit tests only)
- **Run the CLI:** `uv run dubweld run TARGET DONOR -o tries/synced.mkv` (or `uv run python -m dubweld`)
- **Build:** `uv build`
- **Format:** `uv run black .` (line length 120)
- **Type check:** `uv run mypy` (the package only); CI runs both, and the release workflow runs all of CI first

## Requirements

- Python 3.11+, numpy (the only runtime dependency)
- `ffmpeg` and `ffprobe` on PATH; `mkvmerge` recommended (muxing falls back to ffmpeg without it)

## Test data and tests

- `tests/conftest.py` generates releases: `music_and_effects()` (the shared bed), `dialogue()` (different per
  release, with random syllable lengths: a periodic envelope correlates between the two dubs and biases matches by
  several ms), and `make_release()`, which cuts, speeds up (44.1 kHz AAC donor), adds donor-only material, silences
  ranges in both mixes, leaves only dialogue in others (`talk`) and optionally adds tiny FFV1 videos with black frames
  at the cuts. `Release.truth` holds the true `(a_start, a_end, offset)` per segment.
- `tests/test_real.py` is marked `real` and runs one case per set of real files in `$DUBWELD_DATA` or the repo root:
  `target<id>.<ext>` and `donor<id>.<ext>`, plus optionally `synced<id>.<ext>`, a hand-made checked result with the
  dub as its last audio stream. `<id>` is anything shared by a set (`target.mkv`, `target1.mkv`, `target-2.mp4`, ...)
  and `<ext>` any container in `conftest.MEDIA_EXTENSIONS` (`conftest.find_releases`). The render must verify
  against the target and, when present, match the `synced` dub (the ground truth). These files are never committed.
- `tests/test_render.py::TestRender::test_clicks_land_to_the_millisecond` guards sample-accurate placement through
  every codec and muxer, and `test_44k_donor_is_slowed_not_sped_up` the resample-before-asetrate fix. Keep both.
- Write outputs of manual runs to `tries/` (git-ignored). Never modify the input files.

## Architecture

`dubweld/` is a library with a thin CLI on top. The library has no global state, reads no environment variables
(except `cache.default_cache_dir()`, which only the CLI calls), and never configures logging.

| Module | Role |
|---|---|
| `probe.py` | ffprobe JSON → `MediaInfo`; skips attached cover pictures (they show up as video streams) |
| `ffmpeg.py` | `Tools` (executable paths), `run()`, PCM decoding, streaming decoder/encoder processes |
| `cache.py` | on-disk cache of decoded features, keyed by path, stream, size and mtime, the least recently used dropped past 1 GB; bump `FEATURE_VERSION` when features change |
| `features.py` | 16 kHz mono → 50 fps, 32 log-spaced bands, `log1p(1e4·E)` on raw power, 5 s moving average removed, z-scored per band; RMS envelope. `stretch()` resamples features by the speed ratio |
| `xcorr.py` | `Matcher`: normalized cross-correlation of windows against the whole target. Coarse: decimated ×4 and projected on the target's top 12 principal components, top 5 peaks. Fine: exact NCC within ±12 frames (per-band `np.correlate`), parabolic sub-frame step |
| `ratio.py` | standard ratio candidates (frame-rate quotient first); `ratio_from_video` picks the one the pictures line up under, else flatness and drift scoring, free-form fallback (used only when clearly flatter than the best standard ratio) |
| `levels.py` | tight clusters (`find_levels`), crisp-vs-loose pruning (`prune_levels`), `viterbi`, `runs_of`, `changepoint` (with a dropped-material model for down-jumps) |
| `video.py` | `VideoReader` decodes short ranges, or all keyframes, as 32×18 gray frames; black runs, scene cuts, time-based frame matching; `VideoPair` measures the videos' offset at a given time |
| `align.py` | places the donor by its pictures: target keyframes against every donor frame → `Stretch`es (`find_stretches`, `drift`), then frame by frame to the cuts and short pieces between (`settle`) |
| `cuts.py` | `localize()`: changepoint range, then video black → scene cut → silence → audio, with evidence and confidence |
| `pieces.py` | `Piece`: a donor stretch at one offset, before its cuts are placed. `pieces_from_audio` makes them from the levels; `add_edges` looks at the donor's unmatched head and tail again with 4 s windows for short end segments (a closing jingle) |
| `waveform.py` | `Waves`: both tracks as 8 kHz PCM. `offset()`: phase-transform correlation per 8 s window, then of all windows together; `split()`: where between two offsets the sound changes over |
| `rebuild.py` | the main path when both files have video: `segments_from_video`, then `pieces_from_video` measures each segment's audio offset, joins what the sound plays through, and places the cuts |
| `analyze.py` | `analyze()` orchestrates everything into a `Plan` |
| `plan.py` | `Plan` / `Segment` / `Cut` / `Evidence` / `Gap` / `InputRef`, JSON save/load, `to_target` / `to_donor` time mapping, the text summary |
| `loudness.py` | `measure()` (ebur128, peak, noise floor) and the ffmpeg filters bringing a whole track to a level, for `--normalize` |
| `render.py` | streaming render (`_Tape` readers, raised-cosine crossfades), encode, mux |
| `verify.py` | local ±1 s residuals of the rendered track, crisp non-zero clusters (= out of sync; sparser agreement counts outside the dialogue band, only a warning near matches at 0 inside it), coverage |
| `report.py` | self-contained HTML with inline SVG |
| `errors.py` | `DubweldError` and its subclasses, the only exceptions the library raises on purpose |
| `cli.py` | argparse front end; progress on stderr, summaries on stdout |

Time convention everywhere: **target time = donor time × ratio + offset**. "Stretched" donor time means donor time ×
ratio. Feature frame *i* is centered at `T0 + i / 50` s. A plan's segments are authoritative by `target_start`,
`target_end`, `offset`; `donor_start` / `donor_end` are recomputed on load.

The public API (`dubweld.__all__`, the CLI flags, the plan JSON) says *target* and *donor*; private helpers and local
math may keep short `a` / `b` names (`a_info`, `fb`, `off_a`).

## Invariants (each one fixed a real bug)

- **Snap the ratio.** Score standard ratios by flatness; never average a free-form estimate when one fits.
- **Crispness over count.** A level is chosen by how tightly its windows agree, never by window count or a mean over
  all windows: the dubbed dialogue forms a loose cluster 0.2–0.3 s from the M&E level, sometimes a bigger one.
- **Video never overrules crispness** (audio path). The audio-video check only settles contests between two crisp (or two loose)
  levels, and only crisp levels vote on what the A/V difference should be: on a real release the video sided with loose
  clusters in three segments.
- **The pictures find the segments, the sound sets the offsets.** With usable videos (half of the target's keyframes
  found in the donor, `MIN_COVERAGE`) every run follows them (`--no-video` turns that off): the audio alone picked 25/24
  and an invented 1.0766 for two PAL episodes, and missed donor cuts of 0.1-0.6 s in six of 24, leaving minutes of dub
  0.25-0.5 s off. The donor's A/V sync error holds to ~20 ms within a file, so a segment without music gets the video's
  offset minus its neighbors' error. The audio path below (levels, `localize`) is the fallback.
- **A jump in the pictures needs a jump in the sound.** One donor dropped 3 frames and its audio played on: pieces whose
  measured audio offsets are within 20 ms are joined (`rebuild._joined`).
- **Waveforms beat band energies for offsets.** Shared music correlates sample by sample at one exact offset, two dubs
  never do; the feature levels were up to 0.3 s off in dialogue-heavy segments (loose clusters).
- **A cut goes where the sound changes over**, within what the pictures allow, not to the middle of the black: a fading
  tune belongs before it, a doorbell in the black after it. The target is digitally silent between scenes, which tells
  them apart (`Waves.split`). The dub's own lines may run on a little after the pictures' cut (`Waves.end_of_line`).
- **A jump of a fraction of a second goes to a pause** within `PAUSE_REACH`, and the pause is stretched over the gap
  (`Cut.stretch`: both segments play it): at the pictures' cut it fell into a word and muted it. Never into a dropout of
  the donor (dead silence under a second), which would only get longer.
- **Snapping beats a noisy drift.** Drift measured between a few sparse windows is noisy (2 ms over 40 s is 5×10⁻⁵);
  keep the standard ratio unless the free-form estimate has clearly more flat windows.
- **Flatness, not the score, rejects chance matches.** The ratio counts windows from score 0.4 (`ratio.CONFIDENT`):
  in a dialogue-heavy episode only 14 windows reached 0.5 and no ratio looked flat, though PAL was plainly right.
  When no ratio passes, the candidates are scored again at the analysis's window spacing.
- **Drift breaks ties between neighboring ratios.** PAL and 25/24 differ by 0.1% and can be equally flat, and noise
  can push even the right ratio's drift over `MAX_SLOPE`: among ratios with enough flat windows, the least drift wins
  (`choose_ratio`'s `rank`).
- **A weaker center never replaces a stronger one.** `find_levels` merges seed centers strongest first: merging by
  offset order swallowed a crisp level into a dialogue cluster 13 ms below it.
- **Close real levels must not make each other loose.** A one-frame donor edit puts two real levels 34-49 ms apart:
  crispness ignores windows a stronger level explains, two crisp levels apart in time never prune each other, and a
  loose level loses only to a crisper rival (in a dialogue-heavy episode both real levels were loose). A level must
  survive every rival within `COMPETE_DISTANCE`, not only the first: dialogue is sometimes only 60-90 ms away.
- **The dub can't be off where it matches.** A segment plays at one offset, so a dialogue-band cluster in verification
  with matches at offset 0 between its windows or elsewhere in its segment (`pieces`, the plan's segments) only
  warns: dialogue in one scene agrees with itself for a few windows and failed correct renders in five episodes.
- **No limits on jump size or segment length**, and cuts are placed by evidence, never guessed in matchless gaps.
- **Resample before `asetrate`.** `asetrate` alone assumes the input already runs at the target rate.
- **Compensate filter delay.** `afftdn` holds the sound back 25 ms: `loudness` measures the delay with a click and
  trims it (`alimiter` needs `latency=1`).
- **No input seeking for audio placement.** ffmpeg `-ss` before `-i` is not sample-accurate for AAC in MP4 (21 ms
  off); `render._Tape` decodes sequentially and restarts only to go backwards.
- **AAC goes into Matroska audio (`.mka`), never `.m4a`, before mkvmerge**: mkvmerge ignores the MP4 edit list
  hiding the encoder priming and adds 21 ms of delay.
- **Skip AAC priming that ffmpeg leaves in.** ffmpeg 8 decodes the 1024 priming samples of AAC in Matroska (and
  reports a start time of -21 ms) where ffmpeg 9 drops them: every decode passes
  `AudioStream.untrimmed_priming` as `skip`, start times come from `AudioStream.first_sample_time`, video seeks
  subtract `MediaInfo.start_time`, and the ffmpeg fallback mux uses `-copyts`. CI runs ffmpeg 8 and catches a miss.
- **AAC is encoded with `-aac_coder twoloop`.** ffmpeg 9.1 made `nmr` the default, which never returns on a mono track
  with clicks in digital silence.
- **Read frame times, never count them.** `VideoReader` takes timestamps from ffmpeg's `showinfo`: counted ones drift
  after a missing frame, which showed the videos segments that don't exist and broke a correct plan.
- **Decoding drops start times.** `verify` adds the difference back (`_start_delay`), or it passes a dub at any delay.
  mkvmerge moves a transport stream's clock to 0 (`render.REBASED`), so the dub's delay counts from the file's start.
- **Final offsets come from audio** wherever it shares anything: the donor's own A/V sync can be off by 0.2–0.36 s and
  change mid-file.
- Never re-encode video; never touch the inputs; `render()` leaves no partial output behind.

## Conventions

- Dataclasses for structured data; `pathlib.Path`; type hints on every signature
- `logging.getLogger(__name__)`; the CLI prints summaries to stdout, everything else is logging
- US English everywhere: code, identifiers, comments, docs, CLI messages, the changelog and commit messages
  (*analyze*, *color*, *behavior*, *license*, *normalize*, *canceled*)
- Comments only for a non-obvious why
- The public library API is the exception: every module, and everything in `dubweld.__all__` with its public methods,
  gets a brief docstring saying what it is or does, with units (seconds, target or donor time) and gotchas — no
  restating of names or signatures
- Docstrings follow PEP 257: `"""One line."""`, or the quotes on their own lines around a multiline one. A
  docstring of a callable taking arguments or returning a value lists them as reST fields — `:param name:`,
  `:return:`, `:raises Error:` — and a class (dataclass) documents its constructor's parameters
- `README.md` is also the PyPI page: links and images use absolute URLs, and no GitHub-only markdown (alerts,
  Mermaid)

## Commits and changelog

- Commits follow [Conventional Commits](https://www.conventionalcommits.org/en/v1.0.0/): `<type>[(scope)]: <description>`,
  types `feat`, `fix`, `docs`, `refactor`, `test`, `perf`, `build`, `ci`, `chore`, `style`; the scope is the module
  (`render`, `levels`, `cli`, ...)
- `CHANGELOG.md` follows [Common Changelog](https://common-changelog.org/), with unreleased work under
  `## [Unreleased]`; groups `Changed`, `Added`, `Removed`, `Fixed`, in that order
- Releases are tagged `vX.Y.Z`; `project.version` in `pyproject.toml` is the single source of truth
- Pushing a `vX.Y.Z` tag runs `.github/workflows/release.yml`: it checks the tag against `project.version` and
  creates the GitHub release with that version's `CHANGELOG.md` section as notes, then publishes the package to PyPI
  (Trusted Publishing from the `pypi` environment, no token); `/release` prepares all of it
