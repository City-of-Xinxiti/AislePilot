"""Request-local lifecycle events for the stream and evaluation recorder."""

from contextvars import ContextVar

streaming = ContextVar("pilot_stream", default=False)
cited = ContextVar("citations", default=None)
observer = ContextVar("pilot_observer", default=None)
sink = ContextVar("pilot_events", default=None)


def emit(name, **data):
    if name == "citation" and cited.get() is not None:
        cited.get().add(data.get("product_id"))
    if observer.get():
        observer.get()(name, data)
    callback = sink.get()
    if callback is not None:
        callback(name, data)
