from __future__ import annotations

import functools
from typing import Any, Callable, TypeVar

from agent.observability.span import SpanKind
from agent.observability.tracer import tracer

F = TypeVar("F", bound=Callable[..., Any])


def _make_decorator(kind: SpanKind, name_prefix: str) -> Callable[[str], Callable[[F], F]]:
    def decorator_factory(name: str | None = None) -> Callable[[F], F]:
        def decorator(func: F) -> F:
            span_name = name or f"{name_prefix}.{func.__name__}"

            @functools.wraps(func)
            async def async_wrapper(*args: Any, **kwargs: Any) -> Any:
                # Extract simple input for tracing (first non-self args)
                input_data = _extract_input(args, kwargs)
                with tracer.span(span_name, kind, input_data=input_data) as span:
                    result = await func(*args, **kwargs)
                    span.output = _safe_repr(result)
                    return result

            @functools.wraps(func)
            def sync_wrapper(*args: Any, **kwargs: Any) -> Any:
                input_data = _extract_input(args, kwargs)
                with tracer.span(span_name, kind, input_data=input_data) as span:
                    result = func(*args, **kwargs)
                    span.output = _safe_repr(result)
                    return result

            import asyncio
            if asyncio.iscoroutinefunction(func):
                return async_wrapper  # type: ignore[return-value]
            return sync_wrapper  # type: ignore[return-value]

        return decorator
    return decorator_factory


def _extract_input(args: tuple, kwargs: dict) -> dict[str, Any]:
    """Best-effort extraction of call arguments for logging."""
    result: dict[str, Any] = {}
    # skip 'self' (first arg of methods)
    positional = list(args[1:]) if args else []
    if positional:
        result["args"] = [_safe_repr(a) for a in positional]
    if kwargs:
        result["kwargs"] = {k: _safe_repr(v) for k, v in kwargs.items()}
    return result


def _safe_repr(value: Any, max_len: int = 500) -> Any:
    """Convert value to a JSON-safe representation, truncating long strings."""
    if isinstance(value, (str, int, float, bool, type(None))):
        if isinstance(value, str) and len(value) > max_len:
            return value[:max_len] + "...[truncated]"
        return value
    if isinstance(value, dict):
        return {k: _safe_repr(v, max_len) for k, v in list(value.items())[:20]}
    if isinstance(value, (list, tuple)):
        return [_safe_repr(i, max_len) for i in list(value)[:20]]
    return str(value)[:max_len]


# Public decorators
trace_model = _make_decorator(SpanKind.MODEL, "model")
trace_tool = _make_decorator(SpanKind.TOOL, "tool")
trace_memory = _make_decorator(SpanKind.MEMORY, "memory")
trace_skill = _make_decorator(SpanKind.SKILL, "skill")
trace_agent = _make_decorator(SpanKind.AGENT, "agent")
