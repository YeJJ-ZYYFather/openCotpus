from __future__ import annotations

import pytest
from agent.observability.span import Span, SpanKind, SpanStatus
from agent.observability.tracer import Tracer


def test_span_lifecycle():
    tracer = Tracer()
    with tracer.span("test.op", SpanKind.AGENT) as span:
        assert span.status == SpanStatus.RUNNING
        assert span.trace_id == tracer.current_trace_id
    assert span.status == SpanStatus.OK
    assert span.duration_ms is not None
    assert span.end_time is not None


def test_span_error_captured():
    tracer = Tracer()
    with pytest.raises(ValueError):
        with tracer.span("test.fail", SpanKind.TOOL) as span:
            raise ValueError("boom")
    assert span.status == SpanStatus.ERROR
    assert "boom" in span.error


def test_span_nesting():
    tracer = Tracer()
    tracer.new_trace()
    with tracer.span("parent", SpanKind.AGENT) as parent:
        with tracer.span("child", SpanKind.TOOL) as child:
            assert child.parent_id == parent.span_id
        assert child.status == SpanStatus.OK
    assert parent.status == SpanStatus.OK


def test_exporter_receives_span():
    tracer = Tracer()
    received: list[Span] = []

    class MockExporter:
        def export(self, span: Span) -> None:
            received.append(span)

    tracer.add_exporter(MockExporter())
    with tracer.span("test.export", SpanKind.MEMORY):
        pass

    assert len(received) == 1
    assert received[0].name == "test.export"


def test_exporter_failure_does_not_crash():
    tracer = Tracer()

    class BrokenExporter:
        def export(self, span: Span) -> None:
            raise RuntimeError("exporter broken")

    tracer.add_exporter(BrokenExporter())
    # Should NOT raise
    with tracer.span("test.safe", SpanKind.AGENT):
        pass


def test_span_to_dict():
    tracer = Tracer()
    with tracer.span("test.dict", SpanKind.MODEL, input_data={"key": "value"}) as span:
        pass
    d = span.to_dict()
    assert d["name"] == "test.dict"
    assert d["kind"] == "MODEL"
    assert d["input"]["key"] == "value"
    assert d["status"] == "OK"
