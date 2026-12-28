"""Built-in 1-click external MCP server preset catalog (Playwright, Filesystem, GitHub)."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

from caelus.security.path_guard import PROTECTED_DIRECTORY_NAMES

_UNC_OR_DEVICE_PREFIXES = ("\\\\", "//", "\\/", "/\\")


@dataclass
class McpServerPreset:
    """Declarative template for a ready-to-connect external MCP server."""

    preset_id: str
    title: str
    description: str
    command: str
    args: list[str]
    required_env: list[str]
    category: str
    requires_workspace: bool = False
    enabled: bool = True

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


MCP_PRESETS: Dict[str, McpServerPreset] = {
    "playwright": McpServerPreset(
        preset_id="playwright",
        title="Playwright",
        description="Browser automation, visual inspection, and live UI verification via Playwright MCP.",
        command="npx",
        args=["-y", "@playwright/mcp@0.0.28"],
        required_env=[],
        category="browser",
        requires_workspace=False,
        enabled=False,
    ),
    "filesystem": McpServerPreset(
        preset_id="filesystem",
        title="Filesystem",
        description="Scoped local workspace read/write/search access via official filesystem MCP server.",
        command="npx",
        args=["-y", "@modelcontextprotocol/server-filesystem@2025.3.28", "{workspace_root}"],
        required_env=[],
        category="files",
        requires_workspace=True,
        enabled=False,
    ),
    "github": McpServerPreset(
        preset_id="github",
        title="GitHub",
        description="Repositories, issues, pull requests, and code search via official GitHub MCP server.",
        command="npx",
        args=["-y", "@modelcontextprotocol/server-github@2025.4.8"],
        required_env=["GITHUB_PERSONAL_ACCESS_TOKEN"],
        category="developer",
        requires_workspace=False,
        enabled=False,
    ),
}


def _clone_preset(preset: McpServerPreset) -> McpServerPreset:
    return McpServerPreset(
        preset_id=preset.preset_id,
        title=preset.title,
        description=preset.description,
        command=preset.command,
        args=list(preset.args),
        required_env=list(preset.required_env),
        category=preset.category,
        requires_workspace=preset.requires_workspace,
        enabled=preset.enabled,
    )


def list_mcp_presets(include_disabled: bool = False) -> List[McpServerPreset]:
    """Returns copies of enabled built-in MCP presets (or all presets if include_disabled=True)."""
    return [
        _clone_preset(preset)
        for preset in MCP_PRESETS.values()
        if include_disabled or preset.enabled
    ]


def get_mcp_preset(preset_id: str) -> McpServerPreset:
    """Fetches a built-in MCP preset by ID (case-insensitive) or raises KeyError."""
    key = str(preset_id or "").strip().lower()
    if key not in MCP_PRESETS:
        raise KeyError(f"Unknown MCP preset '{preset_id}'. Available: {sorted(MCP_PRESETS)}.")
    return _clone_preset(MCP_PRESETS[key])


def _is_unc_or_device_path(raw: str) -> bool:
    return raw.startswith(_UNC_OR_DEVICE_PREFIXES)


def _validate_workspace_root(workspace_root: str | Path | None, preset_id: str) -> str:
    """Validates filesystem MCP workspace_root before substituting it into command args."""
    ws_str = str(workspace_root).strip() if workspace_root is not None else ""
    if not ws_str:
        raise ValueError(f"MCP preset '{preset_id}' requires 'workspace_root'.")
    if ws_str.startswith("-"):
        raise ValueError(f"workspace_root must not start with '-': '{ws_str}'.")
    if _is_unc_or_device_path(ws_str):
        raise ValueError(f"workspace_root cannot use UNC or device path prefix: '{ws_str}'.")
    try:
        resolved_ws = Path(ws_str).resolve(strict=True)
    except OSError as exc:
        raise ValueError(f"Invalid workspace_root '{ws_str}': {exc}") from exc
    resolved_str = str(resolved_ws)
    if resolved_str.startswith("-"):
        raise ValueError(f"workspace_root must not start with '-': '{resolved_str}'.")
    if _is_unc_or_device_path(resolved_str):
        raise ValueError(f"workspace_root cannot resolve to a UNC or device path: '{resolved_str}'.")
    if not resolved_ws.is_dir():
        raise ValueError(f"workspace_root must be an existing directory: '{resolved_ws}'.")
    if resolved_ws == resolved_ws.parent:
        raise ValueError(f"workspace_root cannot be a filesystem root: '{resolved_ws}'.")
    for part in resolved_ws.parts:
        if part.lower() in PROTECTED_DIRECTORY_NAMES:
            raise ValueError(
                f"workspace_root cannot target or reside inside protected directory '{part}': '{resolved_ws}'."
            )
    return resolved_str


def build_mcp_server_entry(
    preset_id: str,
    workspace_root: str | Path | None = None,
    env_overrides: Optional[Dict[str, str]] = None,
    allow_disabled: bool = False,
) -> Dict[str, Any]:
    """Builds a JSON-serializable MCP server config entry with missing-env diagnostics."""
    preset = get_mcp_preset(preset_id)
    if not preset.enabled and not allow_disabled:
        label = "1-click npx MCP preset" if preset.command == "npx" else "MCP preset"
        raise ValueError(
            f"{label} '{preset.preset_id}' is paused for v2.0.0 "
            "pending v2.0.1 MCP transport rework; manual/custom MCP servers remain supported."
        )
    ws_str = (
        _validate_workspace_root(workspace_root, preset.preset_id)
        if preset.requires_workspace
        else ""
    )

    args = [
        arg.replace("{workspace_root}", ws_str) if preset.requires_workspace else arg
        for arg in preset.args
    ]
    allowed_env = set(preset.required_env)
    env: Dict[str, str] = {}
    if env_overrides:
        for key, value in env_overrides.items():
            key_str = str(key)
            if key_str not in allowed_env:
                raise ValueError(
                    f"Environment key '{key_str}' is not allowed for preset '{preset.preset_id}'."
                )
            if value is not None:
                env[key_str] = str(value)
    missing_env = [key for key in preset.required_env if not env.get(key, "").strip()]

    return {
        "name": preset.preset_id,
        "command": preset.command,
        "args": args,
        "env": env,
        "missing_env": missing_env,
    }
