"""ATIF v1.8 (Harbor's Agent Trajectory Interchange Format, Apache-2.0) as the adapter vocabulary.

The OpenCode, Pi and Gemini CLI readers translate their native records into ATIF steps with the same
mapping Harbor's converters use (``harbor/agents/installed/{opencode,pi,gemini_cli}.py``), and
``step_rows`` turns each ATIF step into ``trace.step`` drafts. The same steps assemble into a complete
trajectory (``trajectory``) that ``validate`` checks against the ATIF v1.8 rules Harbor's pydantic models
enforce, so ``traces atif`` output loads in Harbor tooling.

A step is a plain dict: ``{step_id, timestamp, source: system|user|agent, message, reasoning_content,
model_name, tool_calls: [{tool_call_id, function_name, arguments}], observation: {results:
[{source_call_id, content, subagent_trajectory_ref, extra}]}, metrics: {prompt_tokens,
completion_tokens, cached_tokens, cost_usd, extra}, is_copied_context, extra}``.
"""

from typing import Any

from claudetracing.awow.model import Draft
from claudetracing.awow.readers.jsonl import as_dict, dumps, files_from_args, text_of

ATIF_VERSION = "ATIF-v1.8"
_AGENT_ONLY = (
    "model_name",
    "reasoning_effort",
    "reasoning_content",
    "tool_calls",
    "metrics",
)


def _text(message: Any) -> str:
    return text_of(message) if not isinstance(message, str) else message


def step_rows(step: dict[str, Any]) -> list[Draft]:
    """``trace.step`` drafts for one ATIF step, in conversation order."""
    ts = step.get("timestamp")
    extra = dict(step.get("extra") or {})
    attrs: dict[str, Any] = {"atif_step": True}
    if step.get("is_copied_context"):
        attrs["is_copied_context"] = True
    for key in ("native_type", "native_id", "status"):
        if extra.get(key) is not None:
            attrs[key] = extra[key]
    source = step.get("source")
    message = _text(step.get("message"))
    if source == "user":
        return [
            Draft("user_prompt", text=message or None, occurred_at=ts, attributes=attrs)
        ]
    if source == "system":
        kind = "error" if extra.get("is_error") else "system"
        return [
            Draft(
                kind,
                text=message or None,
                occurred_at=ts,
                is_error=kind == "error",
                attributes=attrs,
            )
        ]

    model = step.get("model_name")
    rows: list[Draft] = []
    if step.get("reasoning_content"):
        rows.append(
            Draft(
                "thinking",
                text=step["reasoning_content"],
                occurred_at=ts,
                model=model,
                attributes=dict(attrs),
            )
        )
    if message or not step.get("tool_calls"):
        rows.append(
            Draft(
                "assistant_message",
                text=message or None,
                occurred_at=ts,
                model=model,
                is_error=bool(extra.get("is_error")),
                attributes=dict(attrs),
            )
        )
    files = list(extra.get("files") or [])
    for call in step.get("tool_calls") or []:
        args = call.get("arguments")
        call_extra = call.get("extra") or {}
        rows.append(
            Draft(
                "tool_call",
                text=dumps(args if args is not None else {}),
                occurred_at=call_extra.get("timestamp") or ts,
                model=model,
                tool_name=call.get("function_name"),
                tool_use_id=call.get("tool_call_id"),
                mcp_server=call_extra.get("mcp_server"),
                files_touched=files_from_args(args) + files,
                attributes=dict(attrs),
                refs=(str(call["tool_call_id"]),) if call.get("tool_call_id") else (),
            )
        )
        files = []
    for result in (step.get("observation") or {}).get("results") or []:
        rows.append(observation_row(result, ts, attrs))
    metrics = step.get("metrics") or {}
    if metrics and rows:
        mx = metrics.get("extra") or {}
        prompt = metrics.get("prompt_tokens")
        cached = metrics.get("cached_tokens") or 0
        first = rows[0]
        first.input_tokens = (
            None if prompt is None else max(int(prompt) - int(cached), 0)
        )
        first.cache_read_tokens = cached if prompt is not None else None
        first.output_tokens = metrics.get("completion_tokens")
        first.cache_write_tokens = mx.get("cache_write_tokens")
        if metrics.get("cost_usd") is not None:
            first.attributes["cost_usd"] = metrics["cost_usd"]
    return rows


def observation_row(
    result: dict[str, Any], ts: str | None, attrs: dict[str, Any] | None = None
) -> Draft:
    """A ``tool_result`` draft for one ATIF observation result."""
    extra = result.get("extra") or {}
    row_attrs = dict(attrs or {})
    for key in ("spill", "status", "title"):
        if extra.get(key) is not None:
            row_attrs[key] = extra[key]
    refs = result.get("subagent_trajectory_ref") or []
    if refs:
        row_attrs["subagent_sessions"] = [
            r.get("session_id") or r.get("trajectory_id") for r in refs
        ]
    return Draft(
        "tool_result",
        text=_text(result.get("content")) or None,
        occurred_at=extra.get("timestamp") or ts,
        tool_name=extra.get("tool_name"),
        tool_use_id=result.get("source_call_id"),
        is_error=bool(extra.get("is_error")),
        exit_code=extra.get("exit_code"),
        duration_ms=extra.get("duration_ms"),
        truncation_reason=extra.get("truncation_reason"),
        attributes=row_attrs,
    )


def trajectory(
    steps: list[dict[str, Any]],
    *,
    session_id: str,
    agent_name: str,
    agent_version: str = "unknown",
    model_name: str | None = None,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """A complete ATIF document: steps renumbered from 1, final metrics summed."""
    numbered = [{**s, "step_id": i} for i, s in enumerate(steps, start=1)]
    totals = {
        "total_prompt_tokens": 0,
        "total_completion_tokens": 0,
        "total_cached_tokens": 0,
    }
    cost = 0.0
    for s in numbered:
        m = as_dict(s.get("metrics"))
        totals["total_prompt_tokens"] += int(m.get("prompt_tokens") or 0)
        totals["total_completion_tokens"] += int(m.get("completion_tokens") or 0)
        totals["total_cached_tokens"] += int(m.get("cached_tokens") or 0)
        cost += float(m.get("cost_usd") or 0)
    doc: dict[str, Any] = {
        "schema_version": ATIF_VERSION,
        "session_id": session_id,
        "agent": {
            "name": agent_name,
            "version": agent_version,
            "model_name": model_name,
        },
        "steps": [_clean(s) for s in numbered],
        "final_metrics": {
            **totals,
            "total_cost_usd": cost or None,
            "total_steps": len(numbered),
        },
    }
    if extra:
        doc["extra"] = extra
    return _clean(doc)


def _clean(value: Any) -> Any:
    """Drop ``None`` the way Harbor's ``to_json_dict(exclude_none=True)`` does."""
    if isinstance(value, dict):
        return {k: _clean(v) for k, v in value.items() if v is not None}
    if isinstance(value, list):
        return [_clean(v) for v in value]
    return value


def validate(doc: dict[str, Any]) -> list[str]:
    """The ATIF v1.8 structural rules Harbor's models enforce; an empty list means valid."""
    errors: list[str] = []
    if doc.get("schema_version") != ATIF_VERSION:
        errors.append(f"schema_version is {doc.get('schema_version')!r}")
    agent = doc.get("agent") or {}
    if not agent.get("name") or not agent.get("version"):
        errors.append("agent.name and agent.version are required")
    steps = doc.get("steps") or []
    if not steps:
        errors.append("steps must not be empty")
    allowed = {
        "step_id",
        "timestamp",
        "source",
        "model_name",
        "reasoning_effort",
        "message",
        "reasoning_content",
        "tool_calls",
        "observation",
        "metrics",
        "is_copied_context",
        "llm_call_count",
        "extra",
    }
    for i, step in enumerate(steps):
        where = f"steps[{i}]"
        if step.get("step_id") != i + 1:
            errors.append(f"{where}.step_id is {step.get('step_id')}, expected {i + 1}")
        if step.get("source") not in ("system", "user", "agent"):
            errors.append(f"{where}.source is {step.get('source')!r}")
        if "message" not in step:
            errors.append(f"{where}.message is required")
        unknown = set(step) - allowed
        if unknown:
            errors.append(f"{where} has fields ATIF forbids: {sorted(unknown)}")
        if step.get("source") != "agent":
            for field in _AGENT_ONLY:
                if step.get(field) is not None:
                    errors.append(f"{where}.{field} is only allowed on agent steps")
        call_ids = {c.get("tool_call_id") for c in step.get("tool_calls") or []}
        for c in step.get("tool_calls") or []:
            if (
                not c.get("tool_call_id")
                or not c.get("function_name")
                or not isinstance(c.get("arguments"), dict)
            ):
                errors.append(
                    f"{where}.tool_calls needs tool_call_id, function_name and dict arguments"
                )
        for r in (step.get("observation") or {}).get("results") or []:
            if (
                r.get("source_call_id") is not None
                and r["source_call_id"] not in call_ids
            ):
                errors.append(
                    f"{where}.observation references unknown call {r['source_call_id']!r}"
                )
    return errors
