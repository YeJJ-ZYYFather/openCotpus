"""Shared pytest fixtures."""
from __future__ import annotations
import pytest


@pytest.fixture(autouse=True)
def isolate_observability():
    """Give each test a fresh tracer to avoid cross-test pollution."""
    from agent.observability import tracer
    original_exporters = tracer._exporters.copy()
    original_trace_id = tracer._current_trace_id
    tracer._exporters = []
    tracer._current_trace_id = None
    tracer._span_stack = []
    yield
    tracer._exporters = original_exporters
    tracer._current_trace_id = original_trace_id
    tracer._span_stack = []
