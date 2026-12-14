"""Request-local lifecycle events for the stream and evaluation recorder."""

from contextvars import ContextVar

streaming = ContextVar("pilot_stream", default=False)
sink = ContextVar("pilot_events", default=None)


def emit(name, **data):
    callback = sink.get()
    if callback is not None:
        callback(name, data)
