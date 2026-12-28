"""Offline unit tests for Pass J: v2.0.0 npx MCP preset gating & workspace_root hardening."""

from __future__ import annotations

from pathlib import Path

import pytest

from caelus.config import McpServerConfig
from caelus.tools.mcp_presets import (
    MCP_PRESETS,
    McpServerPreset,
    build_mcp_server_entry,
    list_mcp_presets,
)


def test_default_preset_listing_hides_npx_presets() -> None:
    assert list_mcp_presets() == []
    all_presets = list_mcp_presets(include_disabled=True)
    assert [p.preset_id for p in all_presets] == ["playwright", "filesystem", "github"]
    for preset in all_presets:
        assert preset.command == "npx"
        assert preset.enabled is False
        assert preset.to_dict()["enabled"] is False


@pytest.mark.parametrize("preset_id", ["playwright", "filesystem", "github"])
def test_build_mcp_server_entry_blocks_disabled_npx_presets_by_default(
    preset_id: str,
    tmp_path: Path,
) -> None:
    with pytest.raises(ValueError, match=r"v2\.0\.0.*v2\.0\.1.*transport rework"):
        build_mcp_server_entry(
            preset_id,
            workspace_root=tmp_path,
            env_overrides={"GITHUB_PERSONAL_ACCESS_TOKEN": "tok"} if preset_id == "github" else None,
        )


@pytest.mark.parametrize(
    "bad_path",
    [
        r"\\server\share",
        "//server/share",
        r"\\?\C:\foo",
        r"\\.\pipe\x",
        r"\/server/share",
    ],
)
def test_filesystem_preset_rejects_unc_and_device_paths(bad_path: str) -> None:
    with pytest.raises(ValueError, match="UNC or device"):
        build_mcp_server_entry("filesystem", workspace_root=bad_path, allow_disabled=True)


def test_filesystem_preset_rejects_post_resolve_unc_path(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ws = tmp_path / "workspace"
    ws.mkdir()

    orig_resolve = Path.resolve

    def _fake_resolve(self: Path, strict: bool = False) -> Path:
        if self == ws:
            return Path(r"\\server\share\workspace")
        return orig_resolve(self, strict=strict)

    monkeypatch.setattr(Path, "resolve", _fake_resolve)
    with pytest.raises(ValueError, match="UNC or device"):
        build_mcp_server_entry("filesystem", workspace_root=ws, allow_disabled=True)


@pytest.mark.parametrize(
    "rel_parts",
    [
        (".ssh",),
        (".aws",),
        (".caelus",),
        (".gnupg",),
        (".ssh", "sub"),
        (".caelus", "nested", "dir"),
    ],
)
def test_filesystem_preset_rejects_protected_directories(
    tmp_path: Path,
    rel_parts: tuple[str, ...],
) -> None:
    target = tmp_path.joinpath(*rel_parts)
    target.mkdir(parents=True)
    with pytest.raises(ValueError, match="protected directory"):
        build_mcp_server_entry("filesystem", workspace_root=target, allow_disabled=True)


def test_filesystem_preset_rejects_root_and_leading_dash_and_allows_normal_dir(
    tmp_path: Path,
) -> None:
    with pytest.raises(ValueError, match="filesystem root"):
        build_mcp_server_entry("filesystem", workspace_root=tmp_path.anchor, allow_disabled=True)
    with pytest.raises(ValueError, match="must not start with '-'"):
        build_mcp_server_entry("filesystem", workspace_root="-flag", allow_disabled=True)

    ws = tmp_path / "project"
    ws.mkdir()
    entry = build_mcp_server_entry("filesystem", workspace_root=ws, allow_disabled=True)
    assert entry["name"] == "filesystem"
    assert entry["args"][-1] == str(ws.resolve())


def test_custom_non_npx_preset_and_manual_mcp_config_unaffected(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    custom = McpServerPreset(
        preset_id="custom_py",
        title="Custom Python",
        description="Local Python stdio MCP server.",
        command="python.exe",
        args=["-m", "custom_mcp"],
        required_env=[],
        category="custom",
        requires_workspace=False,
        enabled=True,
    )
    monkeypatch.setitem(MCP_PRESETS, "custom_py", custom)

    enabled = list_mcp_presets()
    assert [p.preset_id for p in enabled] == ["custom_py"]
    entry = build_mcp_server_entry("custom_py")
    assert entry["command"] == "python.exe"
    assert entry["args"] == ["-m", "custom_mcp"]

    cfg = McpServerConfig(name="manual-py", command="python.exe", args=["-m", "my_mcp"])
    assert cfg.name == "manual-py"
    assert cfg.command == "python.exe"
