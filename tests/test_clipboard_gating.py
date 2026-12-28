import asyncio
from unittest.mock import patch

import pytest

from caelus.security.approval_manager import ApprovalManager, ApprovalResponse
from caelus.security.firewall import ExecutionFirewall, PermissionDeniedError
from caelus.types import PermissionTier


def test_clipboard_read_always_requires_approval_regardless_of_user_keywords(tmp_path):
    am = ApprovalManager()
    prompt_calls = []

    def _deny_handler(req):
        prompt_calls.append(req.tool_name)
        return ApprovalResponse(request_id=req.request_id, approved=False, reason="denied")

    am.register_handler(_deny_handler)
    fw = ExecutionFirewall(workspace_root=tmp_path, approval_manager=am)

    cap = fw.registry.get("clipboard_read")
    assert cap is not None
    assert cap.tier == PermissionTier.TIER_2_MUTATION

    messages = (
        "Open Notepad on my desktop.",
        "Read my clipboard",
        "What did I just copied?",
        "Check what is ready to paste",
        "don't read my clipboard",
        "toothpaste",
    )
    for idx, msg in enumerate(messages, start=1):
        # Fresh session per prompt so DenialTracker's 3-denial circuit breaker does not mask later prompts
        sid = f"s{idx}"
        fw.set_turn_user_message(sid, msg)
        with patch("caelus.tools.uia.clipboard_read", return_value="hello-clip") as clip_mock:
            with pytest.raises(PermissionDeniedError):
                asyncio.run(fw.execute_tool("clipboard_read", {}, session_id=sid, role_id="architect"))
        clip_mock.assert_not_called()
        assert len(prompt_calls) == idx
        assert prompt_calls[-1] == "clipboard_read"
