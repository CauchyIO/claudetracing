"""Google Antigravity (agy) hook setup and transcript conversion for MLflow tracing."""

import json
from pathlib import Path
import re
import sys
import tempfile

from pydantic import AliasChoices, BaseModel, ConfigDict, Field, ValidationError

AGY_HOOK_NAME = "mlflow-tracing"
AGY_HOOK_CMD_STOP = (
    '[ "${PWD##*/}" = ".agents" ] && cd ..; traces agy-hook || uv run traces agy-hook'
)
_USER_REQUEST_RE = re.compile(r"<USER_REQUEST>\s*(.*?)\s*</USER_REQUEST>", re.DOTALL)


class AgyTracingConfig(BaseModel):
    """Configuration stored in .agents/mlflow-tracing.json."""

    model_config = ConfigDict(populate_by_name=True)

    tracking_uri: str = Field(
        validation_alias=AliasChoices("trackingUri", "tracking_uri"),
        serialization_alias="trackingUri",
    )
    experiment_id: str | None = Field(
        default=None,
        validation_alias=AliasChoices("experimentId", "experiment_id"),
        serialization_alias="experimentId",
    )
    experiment_name: str | None = Field(
        default=None,
        validation_alias=AliasChoices("experimentName", "experiment_name"),
        serialization_alias="experimentName",
    )
    tracking_token: str | None = Field(
        default=None,
        validation_alias=AliasChoices("trackingToken", "tracking_token"),
        serialization_alias="trackingToken",
    )
    trace_location: str | None = Field(
        default=None,
        validation_alias=AliasChoices("traceLocation", "trace_location"),
        serialization_alias="traceLocation",
    )
    sql_warehouse_id: str | None = Field(
        default=None,
        validation_alias=AliasChoices("sqlWarehouseId", "sql_warehouse_id"),
        serialization_alias="sqlWarehouseId",
    )


class AgyTracingStatus(BaseModel):
    """Status of Antigravity (agy) MLflow tracing in a project."""

    enabled: bool
    hooks_path: str
    tracing_config_path: str
    tracking_uri: str | None = None
    experiment_id: str | None = None
    experiment_name: str | None = None
    trace_location: str | None = None
    sql_warehouse_id: str | None = None


def agy_dir(project_root: Path | None = None) -> Path:
    root = (project_root or Path.cwd()).resolve()
    return root / ".agents"


def agy_hooks_path(project_root: Path | None = None) -> Path:
    return agy_dir(project_root) / "hooks.json"


def agy_tracing_config_path(project_root: Path | None = None) -> Path:
    return agy_dir(project_root) / "mlflow-tracing.json"


def configure_agy(
    project_root: Path | None = None,
    *,
    tracking_uri: str,
    experiment_id: str | None = None,
    experiment_name: str | None = None,
    tracking_token: str | None = None,
    trace_location: str | None = None,
    sql_warehouse_id: str | None = None,
) -> tuple[Path, Path]:
    """Configure Antigravity (.agents/hooks.json and .agents/mlflow-tracing.json)."""
    root = (project_root or Path.cwd()).resolve()
    hooks_file = agy_hooks_path(root)
    tracing_file = agy_tracing_config_path(root)
    hooks_file.parent.mkdir(parents=True, exist_ok=True)

    hooks_doc: dict = {}
    if hooks_file.exists():
        try:
            loaded = json.loads(hooks_file.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                hooks_doc = loaded
        except json.JSONDecodeError:
            hooks_doc = {}

    hooks_doc[AGY_HOOK_NAME] = {
        "enabled": True,
        "Stop": [
            {
                "type": "command",
                "command": AGY_HOOK_CMD_STOP,
                "timeout": 30,
            }
        ],
    }
    hooks_file.write_text(json.dumps(hooks_doc, indent=2) + "\n", encoding="utf-8")

    cfg = AgyTracingConfig(
        tracking_uri=tracking_uri,
        experiment_id=str(experiment_id) if experiment_id else None,
        experiment_name=experiment_name,
        tracking_token=tracking_token,
        trace_location=trace_location,
        sql_warehouse_id=sql_warehouse_id,
    )
    tracing_file.write_text(
        json.dumps(cfg.model_dump(by_alias=True, exclude_none=True), indent=2) + "\n",
        encoding="utf-8",
    )

    return hooks_file, tracing_file


def get_agy_status(project_root: Path | None = None) -> AgyTracingStatus:
    """Inspect .agents/hooks.json and .agents/mlflow-tracing.json for status reporting."""
    root = (project_root or Path.cwd()).resolve()
    hooks_file = agy_hooks_path(root)
    tracing_file = agy_tracing_config_path(root)

    hook_enabled = False
    if hooks_file.exists():
        try:
            doc = json.loads(hooks_file.read_text(encoding="utf-8"))
            entry = doc.get(AGY_HOOK_NAME, {}) if isinstance(doc, dict) else {}
            if isinstance(entry, dict) and entry.get("enabled", True) is not False:
                stop_list = entry.get("Stop", [])
                if any(
                    isinstance(h, dict) and "agy-hook" in h.get("command", "")
                    for h in stop_list
                ):
                    hook_enabled = True
        except Exception:
            hook_enabled = False

    cfg: AgyTracingConfig | None = None
    if tracing_file.exists():
        try:
            cfg = AgyTracingConfig.model_validate_json(
                tracing_file.read_text(encoding="utf-8")
            )
        except ValidationError as e:
            print(f"Warning: ignoring invalid {tracing_file}: {e}", file=sys.stderr)

    return AgyTracingStatus(
        enabled=bool(hook_enabled and cfg and cfg.tracking_uri),
        hooks_path=str(hooks_file),
        tracing_config_path=str(tracing_file),
        tracking_uri=cfg.tracking_uri if cfg else None,
        experiment_id=cfg.experiment_id if cfg else None,
        experiment_name=cfg.experiment_name if cfg else None,
        trace_location=cfg.trace_location if cfg else None,
        sql_warehouse_id=cfg.sql_warehouse_id if cfg else None,
    )


def disable_agy(project_root: Path | None = None) -> bool:
    """Remove mlflow-tracing from .agents/hooks.json and delete .agents/mlflow-tracing.json."""
    root = (project_root or Path.cwd()).resolve()
    hooks_file = agy_hooks_path(root)
    tracing_file = agy_tracing_config_path(root)
    changed = False

    if hooks_file.exists():
        try:
            doc = json.loads(hooks_file.read_text(encoding="utf-8"))
            if isinstance(doc, dict) and AGY_HOOK_NAME in doc:
                del doc[AGY_HOOK_NAME]
                changed = True
                if doc:
                    hooks_file.write_text(
                        json.dumps(doc, indent=2) + "\n", encoding="utf-8"
                    )
                else:
                    hooks_file.unlink()
        except Exception:
            pass

    if tracing_file.exists():
        tracing_file.unlink()
        changed = True

    return changed


def _extract_user_prompt(raw_content: str) -> str:
    """Extract clean user prompt text from Antigravity USER_INPUT step content."""
    if not raw_content:
        return ""
    match = _USER_REQUEST_RE.search(raw_content)
    if match:
        return match.group(1).strip()
    return raw_content.strip()


def convert_agy_transcript(
    transcript_path: str | Path, model_name: str | None = None
) -> str:
    """Convert an Antigravity (agy) transcript.jsonl to Claude Code JSONL format."""
    t_path = Path(transcript_path)
    full_path = t_path.with_name("transcript_full.jsonl")
    source_path = full_path if full_path.exists() else t_path

    steps: list[dict] = []
    with open(source_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                steps.append(json.loads(line))

    default_model = model_name or "antigravity"
    claude_entries: list[dict] = []

    i = 0
    n = len(steps)
    while i < n:
        step = steps[i]
        stype = step.get("type", "")
        timestamp = step.get("created_at")

        if stype == "USER_INPUT":
            prompt = _extract_user_prompt(str(step.get("content", "")))
            if prompt:
                claude_entries.append(
                    {
                        "type": "user",
                        "timestamp": timestamp,
                        "message": {
                            "role": "user",
                            "content": prompt,
                        },
                    }
                )
            i += 1
            continue

        if stype == "PLANNER_RESPONSE":
            step_model = str(step.get("model") or default_model)
            raw_usage = step.get("usage")
            nested_usage = raw_usage if isinstance(raw_usage, dict) else {}
            usage: dict[str, int] = {}
            in_tok = (
                nested_usage.get("input_tokens")
                if nested_usage.get("input_tokens") is not None
                else step.get("input_tokens")
            )
            out_tok = (
                nested_usage.get("output_tokens")
                if nested_usage.get("output_tokens") is not None
                else step.get("output_tokens")
            )
            cache_read = (
                nested_usage.get("cache_read_input_tokens")
                if nested_usage.get("cache_read_input_tokens") is not None
                else (
                    nested_usage.get("cache_read_tokens")
                    if nested_usage.get("cache_read_tokens") is not None
                    else step.get("cache_read_tokens")
                )
            )
            cache_create = (
                nested_usage.get("cache_creation_input_tokens")
                if nested_usage.get("cache_creation_input_tokens") is not None
                else step.get("cache_creation_input_tokens")
            )
            if in_tok is not None:
                usage["input_tokens"] = int(in_tok)
            if out_tok is not None:
                usage["output_tokens"] = int(out_tok)
            if cache_read is not None:
                usage["cache_read_input_tokens"] = int(cache_read)
            if cache_create is not None:
                usage["cache_creation_input_tokens"] = int(cache_create)

            tool_calls = step.get("tool_calls") or []
            thinking = str(step.get("thinking") or "")
            text = str(step.get("content") or "")

            # Collect subsequent GENERIC steps that hold tool call outputs
            generic_outputs: list[dict] = []
            j = i + 1
            while j < n and steps[j].get("type") == "GENERIC":
                generic_outputs.append(steps[j])
                j += 1

            # Emit thinking / text blocks first so chronological order before tool results is preserved
            text_parts: list[dict] = []
            if thinking.strip():
                text_parts.append({"type": "thinking", "thinking": thinking})
            if text.strip():
                text_parts.append({"type": "text", "text": text})
            if text_parts:
                text_msg: dict = {
                    "role": "assistant",
                    "model": step_model,
                    "content": text_parts,
                }
                if usage:
                    text_msg["usage"] = usage
                claude_entries.append(
                    {
                        "type": "assistant",
                        "timestamp": timestamp,
                        "message": text_msg,
                    }
                )

            if tool_calls:
                tool_parts: list[dict] = []
                call_ids: list[str] = []
                for idx, tc in enumerate(tool_calls):
                    call_id = str(
                        tc.get("id") or f"agy_tc_{step.get('step_index', i)}_{idx}"
                    )
                    call_ids.append(call_id)
                    raw_args = (
                        tc.get("arguments")
                        if tc.get("arguments") is not None
                        else tc.get("args", {})
                    )
                    if isinstance(raw_args, str):
                        try:
                            args = json.loads(raw_args)
                        except json.JSONDecodeError:
                            args = {"raw": raw_args}
                    elif isinstance(raw_args, dict):
                        args = raw_args
                    else:
                        args = {"raw": str(raw_args)}
                    tool_parts.append(
                        {
                            "type": "tool_use",
                            "id": call_id,
                            "name": tc.get("name", "unknown"),
                            "input": args,
                        }
                    )

                msg_obj: dict = {
                    "role": "assistant",
                    "model": step_model,
                    "content": tool_parts,
                }
                if usage and not text_parts:
                    msg_obj["usage"] = usage

                claude_entries.append(
                    {
                        "type": "assistant",
                        "timestamp": timestamp,
                        "message": msg_obj,
                    }
                )

                for idx, call_id in enumerate(call_ids):
                    gen = generic_outputs[idx] if idx < len(generic_outputs) else None
                    res_ts = gen.get("created_at") if gen else timestamp
                    res_content = str(gen.get("content", "")) if gen else "completed"
                    claude_entries.append(
                        {
                            "type": "user",
                            "timestamp": res_ts,
                            "message": {
                                "role": "user",
                                "content": [
                                    {
                                        "type": "tool_result",
                                        "tool_use_id": call_id,
                                        "content": res_content,
                                    }
                                ],
                            },
                        }
                    )

            i = j
            continue

        i += 1

    tmp_dir = Path(tempfile.gettempdir()) / "agy-traces"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        dir=tmp_dir,
        prefix="converted_agy_",
        suffix=".jsonl",
        delete=False,
    ) as f:
        for ce in claude_entries:
            f.write(json.dumps(ce) + "\n")
        return f.name


def run_agy_stop(project_root: Path | None = None) -> None:
    """Handle Antigravity Stop hook input on stdin and export trace to MLflow."""
    from claudetracing.setup import load_tracing_env
    from claudetracing.uc import activate_hook_experiment

    raw = sys.stdin.read().strip()
    hook_data: dict = {}
    if raw:
        try:
            hook_data = json.loads(raw)
        except json.JSONDecodeError:
            hook_data = {}

    if project_root is not None:
        root = project_root.resolve()
    else:
        workspaces = hook_data.get("workspacePaths") or []
        if workspaces and isinstance(workspaces, list):
            root = Path(workspaces[0]).resolve()
        elif Path.cwd().name == ".agents":
            root = Path.cwd().parent.resolve()
        else:
            root = Path.cwd().resolve()

    load_tracing_env(root, agent="agy")

    try:
        from mlflow.claude_code.tracing import (
            get_logger,
            is_tracing_enabled,
            process_transcript,
        )
    except ImportError:
        print(json.dumps({"decision": "stop"}))
        return

    if not is_tracing_enabled():
        print(json.dumps({"decision": "stop"}))
        return

    try:
        conversation_id = hook_data.get("conversationId") or hook_data.get("session_id")
        transcript_path = hook_data.get("transcriptPath") or hook_data.get(
            "transcript_path"
        )
        model_name = hook_data.get("modelName")

        if not transcript_path or not Path(transcript_path).exists():
            print(json.dumps({"decision": "stop"}))
            return

        converted_path = convert_agy_transcript(transcript_path, model_name=model_name)
        try:
            activate_hook_experiment()
            process_transcript(converted_path, conversation_id)
        finally:
            Path(converted_path).unlink(missing_ok=True)
    except Exception as exc:
        try:
            get_logger().error("agy stop hook error: %s", exc, exc_info=True)
        except Exception:
            pass

    print(json.dumps({"decision": "stop"}))


def main() -> None:
    run_agy_stop()


if __name__ == "__main__":
    main()
