"""Request-scoped spans across both JSON and streamed replies."""

from time import perf_counter

from fastapi import Response

from aislepilot.events import observer


def instrument(app, settings):
    from opentelemetry.propagate import extract
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.trace import SpanKind
    from prometheus_client import (
        CONTENT_TYPE_LATEST,
        CollectorRegistry,
        Counter,
        Histogram,
        generate_latest,
    )
    from starlette.datastructures import Headers

    registry = CollectorRegistry()
    duration = Histogram(
        "pilot_stage_seconds", "Elapsed seconds", ["stage", "model"], registry=registry
    )
    counts = Counter("pilot_events", "Events", ["kind", "model"], registry=registry)
    provider = TracerProvider()
    if settings.otlp_endpoint:
        from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
        from opentelemetry.sdk.trace.export import BatchSpanProcessor

        provider.add_span_processor(
            BatchSpanProcessor(OTLPSpanExporter(endpoint=settings.otlp_endpoint))
        )
    tracer = provider.get_tracer("aislepilot")
    model = settings.model_name

    @app.get("/metrics", include_in_schema=False)
    def metrics():
        return Response(generate_latest(registry), media_type=CONTENT_TYPE_LATEST)

    class Monitor:
        def __init__(self, app):
            self.app = app

        async def __call__(self, scope, receive, send):
            if scope["type"] != "http" or not scope["path"].startswith("/v1/"):
                return await self.app(scope, receive, send)
            start = perf_counter()
            headers = Headers(scope=scope)
            with tracer.start_as_current_span(
                "pilot", context=extract(headers), kind=SpanKind.SERVER
            ) as span:
                span.set_attribute("gateway.request", headers.get("x-gateway-request-id", ""))

                def collect(name, data):
                    if name == "phase" or name == "audit":
                        stage = data.get("stage", "tool")
                        duration.labels(stage, model).observe(data["duration"] / 1000)
                        span.add_event(stage, {"duration_ms": data["duration"]})
                    if name == "usage":
                        for key in ("prompt", "completion"):
                            counts.labels(key, model).inc(data.get(key) or 0)
                    if name in (
                        "filtered",
                        "timeout",
                        "missing_citation",
                        "repeated_question",
                        "verification_error",
                        "usage",
                    ):
                        counts.labels(name, model).inc()

                token = observer.set(collect)
                try:
                    await self.app(scope, receive, send)
                finally:
                    observer.reset(token)
                    duration.labels("total", model).observe(perf_counter() - start)

    app.add_middleware(Monitor)
