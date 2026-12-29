# Changelog

## [Unreleased]

### Changed

- Compare the videos on every run, unless `--no-video` is given: they choose the speed ratio, find every segment and
  bound its cuts, and the audio sets the offsets
- Measure offsets on the waveforms of the shared music and effects, exact to a millisecond

### Added

- Add `--normalize` and `--loudness` (`RenderOptions.normalize`, `RenderOptions.loudness`) to bring the dub, the
  target's audio or both to a common loudness, reducing the noise of a boosted track
- Record how many keyframes match under each speed ratio (`frames`) in the plan and the report

### Fixed

- Choose the right speed ratio for dialogue-heavy episodes, which drifted or were off throughout
- Find donor cuts of a few frames, which left the dub up to half a second off until the next cut
- Place cuts where the sound changes over instead of the middle of the black, so music ends before the cut and the
  next scene's sounds start after it, and a line running over the scene's end stays whole
- Move cuts of a fraction of a second to a pause nearby and stretch it over the gap (`Cut.stretch`), instead of muting
  a word

## [0.2.0] - 2026-12-28

### Changed

- **Breaking:** `dubweld analyze` no longer overwrites an existing plan, which may be edited by hand; pass `--force`
- Raise `ProbeError` instead of `ToolError` for a file ffprobe can't read, as documented
- Limit the feature cache to 1 GB, dropping the least recently used entries

### Added

- Add `ToolError.returncode`, the exit code of the failed tool
- Add `RenderOptions.validate`, which `render` calls
- Record cuts found by comparing the videos (`frames` evidence) and each level's audio-video error (`av_error`) in the
  plan

### Fixed

- Find segments without music or effects by comparing the videos: an extended cut with many short inserts played out of
  sync from the start
- Fail the verification of a dub whose track starts late or early; it passed at any delay
- Place the dub right with a transport stream as the target: mkvmerge moves its clock to 0, which left the dub over a
  second late
- Don't hang on clicks in digital silence with ffmpeg 9.1, whose new default AAC coder never returns
- Read the video's real frame times, so missing frames or a variable frame rate don't shift the video checks
- Mux MP4 targets with subtitles or a timecode track when mkvmerge is missing
- Rebuild a damaged feature cache entry instead of failing on it
- Reject plans with times that are not finite numbers, and report files that are no plan as `PlanError`
- Create missing folders for the plan and report, and report file errors without a traceback
- Show mkvmerge's error messages
- Raise `RenderError` for an unknown `pitch` or `default` in `RenderOptions` instead of ignoring it

## [0.1.0] - 2026-11-23

_Initial release._

### Added

- Add `dubweld analyze`, `render`, `verify` and `run`
- Snap the speed ratio to a standard one (PAL, 25/24, NTSC and inverses) by how flat the matches are
- Find offsets as crisp levels of the shared music and effects, ignoring the loose dubbed-dialogue match
- Place cuts by fades to black, scene cuts or silence, and record the evidence and confidence of each
- Support offsets going up or down, recurring levels, any jump size and any segment length
- Find short segments at the donor's start and end, such as a closing jingle after a final jump
- Render sample-accurately with crossfades, filling gaps with silence, or the target's own audio
- Mux the dub into a copy of the target without re-encoding anything else
- Verify the rendered dub automatically and list the stretches it could not check
- Write an editable JSON plan, and a self-contained HTML report
- Use dubweld as a Python library: `analyze`, `render`, `verify` and an editable `Plan`
- Map times between the two releases with `Plan.to_target` and `Plan.to_donor`, for example to retime subtitles

[0.2.0]: https://github.com/theobaldik/dubweld/releases/tag/v0.2.0
[0.1.0]: https://github.com/theobaldik/dubweld/releases/tag/v0.1.0
