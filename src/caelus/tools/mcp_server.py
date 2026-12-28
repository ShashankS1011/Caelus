"""Zero-dependency newline-delimited JSON-RPC 2.0 stdio MCP server for CAELUS."""

from __future__ import annotations

import json
import logging
import math
import sys
from typing import Any, Callable, Dict, List, Optional, TextIO, Tuple

from caelus import __version__
from caelus.ipc.client import PipeConnectionError
from caelus.protocols import CaelusError

logger = logging.getLogger(__name__)

MCP_PROTOCOL_VERSION = "2024-11-05"
MAX_LINE_BYTES = 1_048_576
DEFAULT_MEMORY_LIMIT = 5
MAX_MEMORY_LIMIT = 50
DEFAULT_UIA_MAX_ELEMENTS = 40
MAX_UIA_MAX_ELEMENTS = 200
MAX_ASK_PROMPT_CHARS = 8_000
MAX_ASK_CHUNKS = 2_000
MAX_ASK_RESPONSE_CHARS = 64_000
MAX_SWARM_TASKS = 6
DEFAULT_SWARM_CONCURRENCY = 3
MAX_SWARM_CONCURRENCY = 4
MAX_SWARM_TIMEOUT_S = 120.0
_ALLOWED_SWARM_TASK_KEYS = frozenset({"prompt", "companion_id", "role_id", "task_id", "timeout_s"})

ERR_PARSE = -32700
ERR_INVALID_REQUEST = -32600
ERR_METHOD_NOT_FOUND = -32601
ERR_INVALID_PARAMS = -32602
ERR_INTERNAL = -32603

_TOOL_DEFS: List[Dict[str, Any]] = [
    {
        "name": "caelus_health",
        "description": "Return CAELUS daemon health status and version diagnostics.",
        "inputSchema": {
            "type": "object",
            "properties": {},
            "additionalProperties": False,
        },
    },
    {
        "name": "caelus_memory_search",
        "description": "Search CAELUS's local persistent memory store.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Search query text."},
                "limit": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": MAX_MEMORY_LIMIT,
                    "default": DEFAULT_MEMORY_LIMIT,
                    "description": "Maximum memory records to return.",
                },
            },
            "required": ["query"],
            "additionalProperties": False,
        },
    },
    {
        "name": "caelus_uia_inspect",
        "description": "Inspect semantic Windows UIA controls and bounding rects (never password values).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "window_title": {
                    "type": "string",
                    "description": "Optional case-insensitive substring check against the foreground window title.",
                },
                "max_elements": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": MAX_UIA_MAX_ELEMENTS,
                    "default": DEFAULT_UIA_MAX_ELEMENTS,
                    "description": "Maximum UI elements to return.",
                },
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "caelus_list_tools",
        "description": "List the CAELUS daemon's active MCP tool catalog.",
        "inputSchema": {
            "type": "object",
            "properties": {},
            "additionalProperties": False,
        },
    },
    {
        "name": "caelus_ask",
        "description": "Send a single bounded prompt to the CAELUS daemon and return the response text.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "prompt": {"type": "string", "description": "Prompt text to send to CAELUS."},
                "companion": {"type": "string", "description": "Optional companion ID."},
                "role": {"type": "string", "description": "Optional specialist role ID."},
            },
            "required": ["prompt"],
            "additionalProperties": False,
        },
    },
    {
        "name": "caelus_swarm",
        "description": "Dispatch a bounded parallel companion swarm through the CAELUS daemon.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "tasks": {
                    "type": "array",
                    "minItems": 1,
                    "maxItems": MAX_SWARM_TASKS,
                    "items": {
                        "type": "object",
                        "properties": {
                            "prompt": {"type": "string", "description": "Task prompt for the worker."},
                            "companion_id": {"type": "string", "description": "Optional companion ID."},
                            "role_id": {"type": "string", "description": "Optional specialist role ID."},
                            "task_id": {"type": "string", "description": "Optional caller task identifier."},
                            "timeout_s": {"type": "number", "description": "Optional per-worker timeout in seconds."},
                        },
                        "required": ["prompt"],
                        "additionalProperties": False,
                    },
                    "description": "List of companion worker task specs (1..6).",
                },
                "max_concurrency": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": MAX_SWARM_CONCURRENCY,
                    "default": DEFAULT_SWARM_CONCURRENCY,
                    "description": "Maximum concurrent workers (1..4).",
                },
            },
            "required": ["tasks"],
            "additionalProperties": False,
        },
    },
]


class _InvalidParamsError(ValueError):
    """Raised when a JSON-RPC request or tool call supplies invalid parameters."""


def _default_client_factory() -> Any:
    from caelus.ipc.client import NamedPipeClient

    return NamedPipeClient(timeout=10.0)


def _default_uia_inspect(max_elements: int = DEFAULT_UIA_MAX_ELEMENTS) -> str:
    from caelus.tools.uia import uia_inspect_window

    return uia_inspect_window(max_elements=max_elements)


def _jsonrpc_result(req_id: Any, result: Dict[str, Any]) -> Dict[str, Any]:
    return {"jsonrpc": "2.0", "id": req_id, "result": result}


def _jsonrpc_error(req_id: Any, code: int, message: str) -> Dict[str, Any]:
    return {"jsonrpc": "2.0", "id": req_id, "error": {"code": code, "message": message}}


def _tool_text_result(payload: Any, *, is_error: bool = False) -> Dict[str, Any]:
    text = payload if isinstance(payload, str) else json.dumps(payload, ensure_ascii=False)
    return {"content": [{"type": "text", "text": text}], "isError": is_error}


def _require_str(args: Dict[str, Any], key: str, *, max_len: Optional[int] = None) -> str:
    val = args.get(key)
    if not isinstance(val, str) or not val.strip():
        raise _InvalidParamsError(f"Missing or invalid required string argument '{key}'.")
    cleaned = val.strip()
    if max_len is not None and len(cleaned) > max_len:
        raise _InvalidParamsError(f"Argument '{key}' exceeds maximum length of {max_len} characters.")
    return cleaned


def _optional_str(args: Dict[str, Any], key: str) -> Optional[str]:
    val = args.get(key)
    if val is None:
        return None
    if not isinstance(val, str):
        raise _InvalidParamsError(f"Argument '{key}' must be a string.")
    cleaned = val.strip()
    return cleaned or None


def _optional_int(args: Dict[str, Any], key: str, default: int, minimum: int, maximum: int) -> int:
    val = args.get(key)
    if val is None:
        return default
    if isinstance(val, bool) or not isinstance(val, int):
        raise _InvalidParamsError(f"Argument '{key}' must be an integer.")
    if val < minimum or val > maximum:
        raise _InvalidParamsError(f"Argument '{key}' must be between {minimum} and {maximum}.")
    return val


def _sanitize_uia_payload(raw_output: str, window_title: Optional[str]) -> Dict[str, Any]:
    parsed = json.loads(raw_output) if isinstance(raw_output, str) else raw_output
    if not isinstance(parsed, dict):
        raise ValueError("UIA inspection returned non-object payload.")
    title = str(parsed.get("window_title") or "")
    elements = parsed.get("elements")
    safe_elements: List[Dict[str, Any]] = []
    if isinstance(elements, list):
        for item in elements:
            if not isinstance(item, dict):
                continue
            is_pw = bool(item.get("is_password", False))
            safe_elements.append(
                {
                    "name": "" if is_pw else str(item.get("name") or ""),
                    "control_type": str(item.get("control_type") or ""),
                    "is_password": is_pw,
                    "rect": item.get("rect"),
                }
            )
    if window_title and window_title.lower() not in title.lower():
        return {
            "matched": False,
            "requested_window_title": window_title,
            "window_title": title,
            "elements": [],
        }
    return {
        "matched": True,
        "window_title": title,
        "hwnd": parsed.get("hwnd"),
        "pid": parsed.get("pid"),
        "elements": safe_elements,
    }


def _discard_overlong_line(stream: TextIO, max_chunks: int = 64) -> None:
    for _ in range(max_chunks):
        chunk = stream.readline(MAX_LINE_BYTES)
        if not chunk or chunk.endswith("\n"):
            return


class CaelusMcpServer:
    """Newline-delimited JSON-RPC 2.0 MCP server exposing safety-gated CAELUS tools."""

    def __init__(
        self,
        *,
        client_factory: Optional[Callable[[], Any]] = None,
        uia_inspect_fn: Optional[Callable[..., str]] = None,
        in_stream: Optional[TextIO] = None,
        out_stream: Optional[TextIO] = None,
    ) -> None:
        self._client_factory = client_factory or _default_client_factory
        self._uia_inspect_fn = uia_inspect_fn or _default_uia_inspect
        self._in_stream = in_stream if in_stream is not None else sys.stdin
        self._out_stream = out_stream if out_stream is not None else sys.stdout
        self._tool_handlers: Dict[str, Callable[[Dict[str, Any]], Dict[str, Any]]] = {
            "caelus_health": self._tool_health,
            "caelus_memory_search": self._tool_memory_search,
            "caelus_uia_inspect": self._tool_uia_inspect,
            "caelus_list_tools": self._tool_list_tools,
            "caelus_ask": self._tool_ask,
            "caelus_swarm": self._tool_swarm,
        }

    def _run_daemon_call(self, fn: Callable[[Any], Any]) -> Tuple[bool, Any]:
        client: Any = None
        try:
            client = self._client_factory()
            return True, fn(client)
        except (PipeConnectionError, ConnectionError, OSError, TimeoutError) as exc:
            logger.warning("MCP daemon call unreachable: %s", exc)
            return False, "CAELUS daemon is not running or unreachable: connection failed."
        except CaelusError as exc:
            logger.warning("MCP daemon call failed: %s", exc)
            return False, "CAELUS daemon is not running or unreachable: request failed."
        finally:
            close_fn = getattr(client, "close", None)
            if callable(close_fn):
                try:
                    close_fn()
                except Exception as exc:
                    logger.debug("Ignoring client close error: %s", exc)

    def _tool_health(self, args: Dict[str, Any]) -> Dict[str, Any]:
        ok, res = self._run_daemon_call(lambda c: c.health_check())
        return _tool_text_result(res, is_error=not ok)

    def _tool_memory_search(self, args: Dict[str, Any]) -> Dict[str, Any]:
        query = _require_str(args, "query")
        limit = _optional_int(args, "limit", DEFAULT_MEMORY_LIMIT, 1, MAX_MEMORY_LIMIT)
        ok, res = self._run_daemon_call(
            lambda c: c.call("caelus.query_memory", {"query": query, "limit": limit})
        )
        return _tool_text_result(res, is_error=not ok)

    def _tool_uia_inspect(self, args: Dict[str, Any]) -> Dict[str, Any]:
        window_title = _optional_str(args, "window_title")
        max_elements = _optional_int(
            args, "max_elements", DEFAULT_UIA_MAX_ELEMENTS, 1, MAX_UIA_MAX_ELEMENTS
        )
        try:
            raw = self._uia_inspect_fn(max_elements=max_elements)
            sanitized = _sanitize_uia_payload(raw, window_title)
            return _tool_text_result(sanitized, is_error=False)
        except Exception as exc:
            logger.warning("MCP UIA inspection failed: %s", exc)
            return _tool_text_result("UIA inspection failed.", is_error=True)

    def _tool_list_tools(self, args: Dict[str, Any]) -> Dict[str, Any]:
        ok, res = self._run_daemon_call(lambda c: c.list_mcp_tools())
        return _tool_text_result(res, is_error=not ok)

    def _tool_ask(self, args: Dict[str, Any]) -> Dict[str, Any]:
        prompt = _require_str(args, "prompt", max_len=MAX_ASK_PROMPT_CHARS)
        companion = _optional_str(args, "companion")
        role = _optional_str(args, "role")

        def _collect(client: Any) -> str:
            parts: List[str] = []
            total_chars = 0
            for idx, chunk in enumerate(
                client.stream_turn(
                    prompt=prompt,
                    session_id="mcp-server",
                    companion_id=companion,
                    role_id=role,
                    approval_callback=lambda _req: "deny",
                )
            ):
                if idx >= MAX_ASK_CHUNKS or total_chars >= MAX_ASK_RESPONSE_CHARS:
                    break
                piece = str(chunk)
                remaining = MAX_ASK_RESPONSE_CHARS - total_chars
                if len(piece) > remaining:
                    piece = piece[:remaining]
                parts.append(piece)
                total_chars += len(piece)
            return "".join(parts)

        ok, res = self._run_daemon_call(_collect)
        return _tool_text_result(res, is_error=not ok)

    def _tool_swarm(self, args: Dict[str, Any]) -> Dict[str, Any]:
        tasks = args.get("tasks")
        if not isinstance(tasks, list) or not tasks or len(tasks) > MAX_SWARM_TASKS:
            raise _InvalidParamsError(f"Argument 'tasks' must be a list of 1..{MAX_SWARM_TASKS} objects.")
        clean_tasks: List[Dict[str, Any]] = []
        for idx, item in enumerate(tasks):
            if not isinstance(item, dict):
                raise _InvalidParamsError(f"tasks[{idx}] must be an object.")
            extra_keys = set(item.keys()) - _ALLOWED_SWARM_TASK_KEYS
            if extra_keys:
                raise _InvalidParamsError(f"tasks[{idx}] contains unexpected keys: {sorted(extra_keys)}.")
            prompt = item.get("prompt")
            if not isinstance(prompt, str) or not prompt.strip():
                raise _InvalidParamsError(f"tasks[{idx}].prompt must be a non-empty string.")
            clean_prompt = prompt.strip()
            if len(clean_prompt) > MAX_ASK_PROMPT_CHARS:
                raise _InvalidParamsError(
                    f"tasks[{idx}].prompt exceeds maximum length of {MAX_ASK_PROMPT_CHARS} characters."
                )
            clean_item: Dict[str, Any] = {"prompt": clean_prompt}
            for opt_key in ("companion_id", "role_id", "task_id"):
                if opt_key in item and item[opt_key] is not None:
                    if not isinstance(item[opt_key], str):
                        raise _InvalidParamsError(f"tasks[{idx}].{opt_key} must be a string.")
                    clean_item[opt_key] = item[opt_key].strip()
            if "timeout_s" in item and item["timeout_s"] is not None:
                raw_t = item["timeout_s"]
                if isinstance(raw_t, bool) or not isinstance(raw_t, (int, float)):
                    raise _InvalidParamsError(f"tasks[{idx}].timeout_s must be a finite number.")
                t_val = float(raw_t)
                if not math.isfinite(t_val) or t_val <= 0.0 or t_val > MAX_SWARM_TIMEOUT_S:
                    raise _InvalidParamsError(
                        f"tasks[{idx}].timeout_s must be finite and in (0, {MAX_SWARM_TIMEOUT_S}]."
                    )
                clean_item["timeout_s"] = t_val
            clean_tasks.append(clean_item)
        max_concurrency = _optional_int(
            args, "max_concurrency", DEFAULT_SWARM_CONCURRENCY, 1, MAX_SWARM_CONCURRENCY
        )
        ok, res = self._run_daemon_call(
            lambda c: c.call(
                "caelus.run_swarm",
                {"tasks": clean_tasks, "max_concurrency": max_concurrency},
                timeout=185.0,
            )
        )
        return _tool_text_result(res, is_error=not ok)

    def _handle_tools_call(self, req_id: Any, params: Any) -> Dict[str, Any]:
        if not isinstance(params, dict):
            return _jsonrpc_error(req_id, ERR_INVALID_PARAMS, "params must be an object")
        name = params.get("name")
        if not isinstance(name, str) or name not in self._tool_handlers:
            return _jsonrpc_error(req_id, ERR_INVALID_PARAMS, f"Unknown tool: {name!r}")
        arguments = params.get("arguments", {})
        if not isinstance(arguments, dict):
            return _jsonrpc_error(req_id, ERR_INVALID_PARAMS, "params.arguments must be an object")
        try:
            result = self._tool_handlers[name](arguments)
        except _InvalidParamsError as exc:
            return _jsonrpc_error(req_id, ERR_INVALID_PARAMS, str(exc))
        except Exception as exc:
            logger.exception("Unhandled error in MCP tool '%s': %s", name, exc)
            return _jsonrpc_error(req_id, ERR_INTERNAL, "Internal tool error.")
        return _jsonrpc_result(req_id, result)

    def handle_message(self, message: Any) -> Optional[Dict[str, Any]]:
        """Processes one decoded JSON-RPC 2.0 message, returning a response dict or None."""
        if not isinstance(message, dict) or message.get("jsonrpc") != "2.0":
            raw_id = message.get("id") if isinstance(message, dict) else None
            valid_id = raw_id if isinstance(raw_id, (str, int)) and not isinstance(raw_id, bool) else None
            return _jsonrpc_error(valid_id, ERR_INVALID_REQUEST, "Invalid JSON-RPC 2.0 request")

        method = message.get("method")
        if not isinstance(method, str) or not method:
            raw_id = message.get("id")
            valid_id = raw_id if isinstance(raw_id, (str, int)) and not isinstance(raw_id, bool) else None
            return _jsonrpc_error(valid_id, ERR_INVALID_REQUEST, "Request method must be a non-empty string")

        has_id = "id" in message
        req_id = message.get("id")
        if has_id and req_id is not None and (isinstance(req_id, bool) or not isinstance(req_id, (str, int))):
            return _jsonrpc_error(None, ERR_INVALID_REQUEST, "Request id must be string, integer, or null")

        if method == "notifications/initialized" or (not has_id and method.startswith("notifications/")):
            return None

        params = message.get("params")
        try:
            if method == "initialize":
                return _jsonrpc_result(
                    req_id,
                    {
                        "protocolVersion": MCP_PROTOCOL_VERSION,
                        "capabilities": {"tools": {}},
                        "serverInfo": {"name": "caelus", "version": __version__},
                    },
                )
            if method == "ping":
                return _jsonrpc_result(req_id, {})
            if method == "tools/list":
                return _jsonrpc_result(req_id, {"tools": list(_TOOL_DEFS)})
            if method == "tools/call":
                return self._handle_tools_call(req_id, params)
            return _jsonrpc_error(req_id, ERR_METHOD_NOT_FOUND, f"Method not found: {method}")
        except Exception as exc:
            logger.exception("Unhandled error handling MCP method '%s': %s", method, exc)
            return _jsonrpc_error(req_id, ERR_INTERNAL, "Internal server error.")

    def _emit(self, response: Dict[str, Any]) -> None:
        self._out_stream.write(json.dumps(response, ensure_ascii=False) + "\n")
        self._out_stream.flush()

    def serve_stdio(self) -> int:
        """Runs the newline-delimited JSON-RPC 2.0 loop until EOF on in_stream."""
        while True:
            raw_line = self._in_stream.readline(MAX_LINE_BYTES + 1)
            if raw_line == "":
                return 0
            if len(raw_line) > MAX_LINE_BYTES:
                if not raw_line.endswith("\n"):
                    _discard_overlong_line(self._in_stream)
                self._emit(_jsonrpc_error(None, ERR_INVALID_REQUEST, "Request line exceeds size limit"))
                continue
            stripped = raw_line.strip()
            if not stripped:
                continue
            try:
                decoded = json.loads(stripped)
            except json.JSONDecodeError as exc:
                self._emit(_jsonrpc_error(None, ERR_PARSE, f"Parse error: {exc.msg}"))
                continue
            response = self.handle_message(decoded)
            if response is not None:
                self._emit(response)
