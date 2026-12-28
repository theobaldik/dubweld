"""Errors raised by the dubweld library; the input files are never modified."""


class DubweldError(Exception):
    """Base class of every error dubweld raises on purpose."""


class ProbeError(DubweldError):
    """A file could not be probed, or it lacks the requested stream."""


class ToolError(DubweldError):
    """
    An external tool (ffmpeg, ffprobe, mkvmerge) is missing or failed.

    :param message: what happened, with the tool's last lines of output
    :param returncode: the tool's exit code, or None when it did not run
    """

    def __init__(self, message: str, returncode: int | None = None) -> None:
        super().__init__(message)
        self.returncode = returncode


class AnalysisError(DubweldError):
    """The donor could not be matched to the target."""


class PlanError(DubweldError):
    """A plan file is malformed or does not fit the given inputs."""


class RenderError(DubweldError):
    """The dub track could not be rendered or muxed."""
