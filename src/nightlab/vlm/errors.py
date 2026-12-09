"""Exceptions of the VLM runtime."""


class VlmError(Exception):
    """A problem with the VLM runtime."""


class VlmStartError(VlmError):
    """The VLM server cannot be started or reached; this is a problem of the whole run."""


class VlmTransportError(VlmError):
    """A request to the server failed (connection, HTTP error, unreadable reply)."""


class VlmTimeoutError(VlmTransportError):
    """The server did not answer in time."""
