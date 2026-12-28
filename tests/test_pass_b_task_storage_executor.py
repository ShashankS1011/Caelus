"""Offline unit tests for Pass B: composite task_steps PK migration, cross-plan isolation,
COMMAND_SUCCESS fail-closed verification, and empty-plan guard.
"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import pytest

from caelus.protocols import ToolExecutionError
from caelus.security.approval_manager import ApprovalManager, ApprovalResponse
from caelus.security.firewall import ExecutionFirewall
from caelus.security.process_guard import ProcessResult, WindowsProcessGuard
from caelus.tasks.executor import (
    TaskExecutor,
    _extract_command_execution_status,
    verify_postcondition,
)
from caelus.tasks.models import (
    PlanCompletedEvent,
    StepVerification,
    TaskPlan,
    TaskStatus,
    TaskStep,
    VerificationType,
)
from caelus.tasks.storage import TaskStorage


def _read_pk_columns(db_path: Path) -> list[tuple[int, str]]:
    conn = sqlite3.connect(str(db_path))
    try:
        rows = conn.execute("PRAGMA table_info(task_steps);").fetchall()
        return sorted((int(r[5]), str(r[1])) for r in rows if int(r[5]) > 0)
    finally:
        conn.close()


def _read_index_names(db_path: Path) -> set[str]:
    conn = sqlite3.connect(str(db_path))
    try:
        rows = conn.execute(
            "SELECT name FROM sqlite_master "
            "WHERE type = 'index' AND tbl_name = 'task_steps' AND sql IS NOT NULL;"
        ).fetchall()
        return {str(r[0]) for r in rows}
    finally:
        conn.close()


def test_legacy_single_pk_migration_and_idempotency(tmp_path: Path) -> None:
    """Migrates legacy id TEXT PRIMARY KEY task_steps atomically and idempotently."""
    db_path = tmp_path / "legacy_tasks.db"
    conn = sqlite3.connect(str(db_path))
    try:
        conn.execute(
            """
            CREATE TABLE tasks (
                id TEXT PRIMARY KEY,
                objective TEXT NOT NULL,
                status TEXT NOT NULL,
                approved INTEGER NOT NULL DEFAULT 0,
                created_at REAL NOT NULL,
                updated_at REAL NOT NULL,
                summary TEXT DEFAULT '',
                final_summary TEXT DEFAULT '',
                execution_log TEXT DEFAULT '[]',
                parent_plan_id TEXT
            );
            """
        )
        conn.execute(
            """
            CREATE TABLE task_steps (
                id TEXT PRIMARY KEY,
                plan_id TEXT NOT NULL,
                step_index INTEGER NOT NULL,
                title TEXT NOT NULL,
                description TEXT DEFAULT '',
                tool_name TEXT,
                arguments_json TEXT DEFAULT '{}',
                dependencies_json TEXT DEFAULT '[]',
                status TEXT NOT NULL,
                result TEXT DEFAULT '',
                error TEXT DEFAULT '',
                verification_json TEXT,
                started_at REAL,
                completed_at REAL,
                FOREIGN KEY (plan_id) REFERENCES tasks (id) ON DELETE CASCADE
            );
            """
        )
        conn.execute(
            "CREATE INDEX idx_steps_plan_id ON task_steps(plan_id, step_index);"
        )
        conn.execute(
            "CREATE INDEX idx_steps_custom_status ON task_steps(status);"
        )
        conn.execute(
            """
            INSERT INTO tasks (id, objective, status, approved, created_at, updated_at)
            VALUES ('legacy-plan', 'Legacy objective', 'in_progress', 1, 10.0, 20.0);
            """
        )
        conn.execute(
            """
            INSERT INTO task_steps (
                id, plan_id, step_index, title, description, tool_name,
                arguments_json, dependencies_json, status, result, error,
                verification_json, started_at, completed_at
            ) VALUES (
                'step-1', 'legacy-plan', 0, 'Legacy step 1', 'desc', 'read_file',
                '{"path": "a.txt"}', '[]', 'completed', 'ok', '',
                NULL, 11.0, 12.0
            );
            """
        )
        conn.commit()
    finally:
        conn.close()

    assert _read_pk_columns(db_path) == [(1, "id")]
    assert {"idx_steps_plan_id", "idx_steps_custom_status"}.issubset(_read_index_names(db_path))

    # First open migrates schema in place
    with TaskStorage(db_path=db_path) as store1:
        migrated_plan = store1.get_plan("legacy-plan")
        assert migrated_plan is not None
        assert len(migrated_plan.steps) == 1
        s1 = migrated_plan.steps[0]
        assert s1.id == "step-1"
        assert s1.title == "Legacy step 1"
        assert s1.tool_name == "read_file"
        assert s1.arguments == {"path": "a.txt"}
        assert s1.status == TaskStatus.COMPLETED
        assert s1.result == "ok"
        assert s1.started_at == 11.0
        assert s1.completed_at == 12.0

    assert _read_pk_columns(db_path) == [(1, "plan_id"), (2, "id")]
    assert {"idx_steps_plan_id", "idx_steps_custom_status"}.issubset(_read_index_names(db_path))

    # Second open is an idempotent no-op with identical rows and indexes
    with TaskStorage(db_path=db_path) as store2:
        reloaded = store2.get_plan("legacy-plan")
        assert reloaded is not None
        assert len(reloaded.steps) == 1
        assert reloaded.steps[0].model_dump() == migrated_plan.steps[0].model_dump()

    assert _read_pk_columns(db_path) == [(1, "plan_id"), (2, "id")]
    assert {"idx_steps_plan_id", "idx_steps_custom_status"}.issubset(_read_index_names(db_path))


def test_cross_plan_step_id_isolation(tmp_path: Path) -> None:
    """Plans sharing step-1/step-2 stay strictly isolated across save, get, update, and delete."""
    db_path = tmp_path / "isolation.db"
    with TaskStorage(db_path=db_path) as store:
        plan_a = TaskPlan(
            id="plan-a",
            objective="Plan A",
            steps=[
                TaskStep(id="step-1", title="A step 1", status=TaskStatus.PENDING, result="a1"),
                TaskStep(id="step-2", title="A step 2", status=TaskStatus.PENDING, result="a2"),
            ],
        )
        plan_b = TaskPlan(
            id="plan-b",
            objective="Plan B",
            steps=[
                TaskStep(id="step-1", title="B step 1", status=TaskStatus.PENDING, result="b1"),
                TaskStep(id="step-2", title="B step 2", status=TaskStatus.PENDING, result="b2"),
            ],
        )
        store.save_plan(plan_a)
        store.save_plan(plan_b)

        loaded_a = store.get_plan("plan-a")
        loaded_b = store.get_plan("plan-b")
        assert loaded_a is not None and loaded_b is not None
        assert [(s.id, s.title) for s in loaded_a.steps] == [
            ("step-1", "A step 1"),
            ("step-2", "A step 2"),
        ]
        assert [(s.id, s.title) for s in loaded_b.steps] == [
            ("step-1", "B step 1"),
            ("step-2", "B step 2"),
        ]

        # Scoped update mutates only Plan B's step-1
        updated_b1 = TaskStep(
            id="step-1",
            title="B step 1",
            status=TaskStatus.COMPLETED,
            result="b1-updated",
        )
        assert store.update_step(updated_b1, plan_id="plan-b") is True

        got_a1 = store.get_step("step-1", plan_id="plan-a")
        got_b1 = store.get_step("step-1", plan_id="plan-b")
        assert got_a1 is not None and got_a1.status == TaskStatus.PENDING and got_a1.result == "a1"
        assert got_b1 is not None and got_b1.status == TaskStatus.COMPLETED and got_b1.result == "b1-updated"

        # Ambiguous lookups/updates without plan_id fail loudly
        with pytest.raises(ValueError, match="Ambiguous step_id 'step-1'"):
            store.get_step("step-1")
        with pytest.raises(ValueError, match="Ambiguous step_id 'step-1'"):
            store.update_step(
                TaskStep(id="step-1", title="oops", status=TaskStatus.FAILED, result="bad")
            )

        # Neither plan was mutated by the rejected ambiguous update
        assert store.get_step("step-1", plan_id="plan-a").status == TaskStatus.PENDING
        assert store.get_step("step-1", plan_id="plan-b").status == TaskStatus.COMPLETED

        # Deleting Plan B leaves Plan A intact; unambiguous lookup now works
        assert store.delete_plan("plan-b") is True
        assert store.get_step("step-1") is not None
        assert store.get_step("step-1").title == "A step 1"


def test_extract_command_execution_status_shapes() -> None:
    pr = ProcessResult(
        exit_code=3, stdout="", stderr="err", timed_out=False, duration_ms=5.0, command="cmd"
    )
    assert _extract_command_execution_status(pr) == (3, False)
    assert _extract_command_execution_status({"exit_code": -1, "timed_out": True}) == (-1, True)
    assert _extract_command_execution_status(json.dumps({"exit_code": 2, "timed_out": False})) == (
        2,
        False,
    )
    assert _extract_command_execution_status(json.dumps({"timed_out": True})) == (None, True)
    assert _extract_command_execution_status("plain legacy output") == (None, False)
    assert _extract_command_execution_status(None) == (None, False)


@pytest.mark.asyncio
async def test_command_success_fails_closed_on_nonzero_process_result(tmp_path: Path) -> None:
    pr_fail = ProcessResult(
        exit_code=1, stdout="", stderr="boom", timed_out=False, duration_ms=10.0, command="exit 1"
    )
    v_direct = StepVerification(type=VerificationType.COMMAND_SUCCESS, target="cmd")
    assert verify_postcondition(v_direct, tool_output=pr_fail) is False
    assert v_direct.passed is False
    assert "1" in (v_direct.message or "")

    fw = MagicMock()
    fw.workspace_root = tmp_path
    fw.quarantine_mode = True
    fw.approval_manager = None
    fw.execute_tool = AsyncMock(return_value=pr_fail)

    executor = TaskExecutor(firewall=fw)
    step = TaskStep(
        id="step-1",
        title="Run failing command",
        tool_name="powershell_exec",
        arguments={"command": "exit 1"},
        verification=StepVerification(type=VerificationType.COMMAND_SUCCESS, target="cmd"),
    )
    plan = TaskPlan(id="plan-cmd-fail", objective="Fail on exit 1", approved=True, steps=[step])

    report = await executor.execute(plan)
    assert report.status == TaskStatus.FAILED
    assert plan.status == TaskStatus.FAILED
    assert step.status == TaskStatus.FAILED
    assert step.verification.passed is False
    assert step.error is not None and "1" in step.error


@pytest.mark.asyncio
async def test_command_success_fails_closed_on_timed_out_dict(tmp_path: Path) -> None:
    out_timeout = {"exit_code": -1, "timed_out": True, "stdout": "", "stderr": "timeout"}
    v_direct = StepVerification(type=VerificationType.COMMAND_SUCCESS, target="tests")
    assert verify_postcondition(v_direct, tool_output=out_timeout) is False
    assert v_direct.passed is False
    assert "timed out" in (v_direct.message or "").lower()

    fw = MagicMock()
    fw.workspace_root = tmp_path
    fw.quarantine_mode = True
    fw.approval_manager = None
    fw.execute_tool = AsyncMock(return_value=out_timeout)

    executor = TaskExecutor(firewall=fw)
    step = TaskStep(
        id="step-1",
        title="Run timed-out tests",
        tool_name="run_build_tests",
        arguments={"action": "test"},
        verification=StepVerification(type=VerificationType.COMMAND_SUCCESS, target="tests"),
    )
    plan = TaskPlan(id="plan-cmd-timeout", objective="Fail on timeout", approved=True, steps=[step])

    report = await executor.execute(plan)
    assert report.status == TaskStatus.FAILED
    assert step.status == TaskStatus.FAILED
    assert step.verification.passed is False
    assert step.error is not None and "timed out" in step.error.lower()


@pytest.mark.asyncio
async def test_command_success_fails_even_without_verification_and_passes_on_zero(
    tmp_path: Path,
) -> None:
    # Unverified step still fails on non-zero exit_code
    pr_fail = ProcessResult(
        exit_code=2, stdout="", stderr="err", timed_out=False, duration_ms=5.0, command="bad"
    )
    fw = MagicMock()
    fw.workspace_root = tmp_path
    fw.quarantine_mode = True
    fw.approval_manager = None
    fw.execute_tool = AsyncMock(return_value=pr_fail)

    executor = TaskExecutor(firewall=fw)
    unverified_step = TaskStep(
        id="step-no-ver",
        title="No verification",
        tool_name="powershell_exec",
        arguments={"command": "exit 2"},
    )
    p_fail = TaskPlan(id="p-no-ver", objective="Fail without verifier", approved=True, steps=[unverified_step])
    rep_fail = await executor.execute(p_fail)
    assert rep_fail.status == TaskStatus.FAILED
    assert unverified_step.status == TaskStatus.FAILED
    assert unverified_step.error is not None and "2" in unverified_step.error

    # Zero exit_code object and dict pass; plain legacy string passes
    pr_ok = ProcessResult(
        exit_code=0, stdout="ok", stderr="", timed_out=False, duration_ms=5.0, command="ok"
    )
    dict_ok = {"exit_code": 0, "timed_out": False, "stdout": "ok"}
    assert verify_postcondition(
        StepVerification(type=VerificationType.COMMAND_SUCCESS, target="cmd"),
        tool_output=pr_ok,
    ) is True
    assert verify_postcondition(
        StepVerification(type=VerificationType.COMMAND_SUCCESS, target="tests"),
        tool_output=dict_ok,
    ) is True
    assert verify_postcondition(
        StepVerification(type=VerificationType.COMMAND_SUCCESS, target="legacy"),
        step=TaskStep(id="s-legacy", title="Legacy", result="Executed list_directory"),
    ) is True

    # JSON-string failure also fails direct verify_postcondition
    v_json = StepVerification(type=VerificationType.COMMAND_SUCCESS, target="json")
    assert verify_postcondition(
        v_json,
        tool_output=json.dumps({"exit_code": 4, "timed_out": False}),
    ) is False


@pytest.mark.asyncio
async def test_empty_plan_marks_failed(tmp_path: Path) -> None:
    fw = MagicMock()
    fw.workspace_root = tmp_path
    fw.quarantine_mode = True
    fw.approval_manager = None

    executor = TaskExecutor(firewall=fw)
    plan = TaskPlan(id="empty-plan", objective="Nothing here", approved=True, steps=[])

    events = []
    async for evt in executor.run_plan(plan):
        events.append(evt)

    assert plan.status == TaskStatus.FAILED
    report = executor.generate_report(plan)
    assert report.status == TaskStatus.FAILED
    assert "no steps" in (plan.final_summary or "").lower()
    completed_events = [e for e in events if isinstance(e, PlanCompletedEvent)]
    assert len(completed_events) == 1
    assert completed_events[0].success is False


class _FailOnRenameCursor(sqlite3.Cursor):
    def execute(self, sql: str, parameters=()):
        if "ALTER TABLE task_steps_new RENAME TO task_steps" in sql:
            raise sqlite3.OperationalError("injected failure between DROP and RENAME")
        return super().execute(sql, parameters)


class _FailOnRenameConnection(sqlite3.Connection):
    def cursor(self, factory=None):
        return super().cursor(factory or _FailOnRenameCursor)


class _FailOnRenameStorage(TaskStorage):
    def _open_connection(self) -> sqlite3.Connection:
        conn = sqlite3.connect(
            str(self.db_path),
            timeout=30.0,
            check_same_thread=False,
            isolation_level=None,
            factory=_FailOnRenameConnection,
        )
        conn.row_factory = sqlite3.Row
        cur = conn.cursor()
        try:
            cur.execute("PRAGMA busy_timeout = 30000;")
            cur.execute("PRAGMA journal_mode = WAL;")
            cur.execute("PRAGMA synchronous = NORMAL;")
            cur.execute("PRAGMA foreign_keys = ON;")
        finally:
            cur.close()
        return conn


def test_legacy_migration_rolls_back_atomically_on_rename_failure(tmp_path: Path) -> None:
    """An error after DROP TABLE task_steps rolls back cleanly and preserves all legacy rows."""
    db_path = tmp_path / "rollback_legacy.db"
    conn = sqlite3.connect(str(db_path))
    try:
        conn.execute(
            """
            CREATE TABLE tasks (
                id TEXT PRIMARY KEY,
                objective TEXT NOT NULL,
                status TEXT NOT NULL,
                approved INTEGER NOT NULL DEFAULT 0,
                created_at REAL NOT NULL,
                updated_at REAL NOT NULL,
                summary TEXT DEFAULT '',
                final_summary TEXT DEFAULT '',
                execution_log TEXT DEFAULT '[]',
                parent_plan_id TEXT
            );
            """
        )
        conn.execute(
            """
            CREATE TABLE task_steps (
                id TEXT PRIMARY KEY,
                plan_id TEXT NOT NULL,
                step_index INTEGER NOT NULL,
                title TEXT NOT NULL,
                description TEXT DEFAULT '',
                tool_name TEXT,
                arguments_json TEXT DEFAULT '{}',
                dependencies_json TEXT DEFAULT '[]',
                status TEXT NOT NULL,
                result TEXT DEFAULT '',
                error TEXT DEFAULT '',
                verification_json TEXT,
                started_at REAL,
                completed_at REAL,
                FOREIGN KEY (plan_id) REFERENCES tasks (id) ON DELETE CASCADE
            );
            """
        )
        conn.execute("CREATE INDEX idx_steps_custom_rb ON task_steps(status);")
        conn.execute(
            """
            INSERT INTO tasks (id, objective, status, approved, created_at, updated_at)
            VALUES ('rb-plan', 'Rollback check', 'in_progress', 1, 1.0, 2.0);
            """
        )
        conn.executemany(
            """
            INSERT INTO task_steps (
                id, plan_id, step_index, title, status, result
            ) VALUES (?, 'rb-plan', ?, ?, 'completed', ?);
            """,
            [("step-1", 0, "One", "r1"), ("step-2", 1, "Two", "r2")],
        )
        conn.commit()
    finally:
        conn.close()

    with pytest.raises(sqlite3.OperationalError, match="injected failure between DROP and RENAME"):
        _FailOnRenameStorage(db_path=db_path)

    # Original table, rows, legacy PK, and custom index survived rollback untouched
    assert _read_pk_columns(db_path) == [(1, "id")]
    assert "idx_steps_custom_rb" in _read_index_names(db_path)
    verify_conn = sqlite3.connect(str(db_path))
    try:
        rows = verify_conn.execute(
            "SELECT id, title, result FROM task_steps ORDER BY step_index ASC;"
        ).fetchall()
        assert rows == [("step-1", "One", "r1"), ("step-2", "Two", "r2")]
    finally:
        verify_conn.close()

    # Next clean startup migrates all rows to composite (plan_id, id)
    with TaskStorage(db_path=db_path) as store:
        plan = store.get_plan("rb-plan")
        assert plan is not None
        assert [(s.id, s.title, s.result) for s in plan.steps] == [
            ("step-1", "One", "r1"),
            ("step-2", "Two", "r2"),
        ]
    assert _read_pk_columns(db_path) == [(1, "plan_id"), (2, "id")]
    assert "idx_steps_custom_rb" in _read_index_names(db_path)


@pytest.mark.asyncio
async def test_command_step_clears_stale_error_on_rerun_and_retry(tmp_path: Path) -> None:
    pr_fail = ProcessResult(
        exit_code=1, stdout="", stderr="boom", timed_out=False, duration_ms=5.0, command="cmd"
    )
    pr_ok = ProcessResult(
        exit_code=0, stdout="ok", stderr="", timed_out=False, duration_ms=5.0, command="cmd"
    )

    fw = MagicMock()
    fw.workspace_root = tmp_path
    fw.quarantine_mode = True
    fw.approval_manager = None
    fw.execute_tool = AsyncMock(side_effect=[pr_fail, pr_ok])

    executor = TaskExecutor(firewall=fw)
    step = TaskStep(
        id="step-rerun",
        title="Fail once then pass",
        tool_name="powershell_exec",
        arguments={"command": "cmd"},
        verification=StepVerification(type=VerificationType.COMMAND_SUCCESS, target="cmd"),
    )
    plan = TaskPlan(id="p-rerun", objective="Rerun clears stale error", approved=True, steps=[step])

    rep1 = await executor.execute(plan)
    assert rep1.status == TaskStatus.FAILED
    assert step.status == TaskStatus.FAILED
    assert step.error is not None

    # Rerun same step instance when tool now succeeds
    step.status = TaskStatus.PENDING
    rep2 = await executor.execute(plan)
    assert rep2.status == TaskStatus.COMPLETED
    assert step.status == TaskStatus.COMPLETED
    assert step.error is None
    assert step.verification.passed is True

    # In-call retry with pre-existing stale step.error clears error on success
    fw.execute_tool = AsyncMock(side_effect=[ToolExecutionError("powershell_exec", "transient"), pr_ok])
    retry_step = TaskStep(
        id="step-retry",
        title="Retry clears stale error",
        tool_name="powershell_exec",
        arguments={"command": "cmd"},
        max_retries=1,
        error="Execution interrupted by system exit. Ready to resume.",
        verification=StepVerification(type=VerificationType.COMMAND_SUCCESS, target="cmd"),
    )
    p_retry = TaskPlan(id="p-retry", objective="Retry", approved=True, steps=[retry_step])
    rep_retry = await executor.execute(p_retry)
    assert rep_retry.status == TaskStatus.COMPLETED
    assert retry_step.status == TaskStatus.COMPLETED
    assert retry_step.error is None
    assert retry_step.verification.passed is True


@pytest.mark.asyncio
async def test_non_command_tool_json_exit_code_does_not_fail(tmp_path: Path) -> None:
    fw = MagicMock()
    fw.workspace_root = tmp_path
    fw.quarantine_mode = True
    fw.approval_manager = None
    fw.execute_tool = AsyncMock(return_value='{"exit_code": 1, "timed_out": true}')

    executor = TaskExecutor(firewall=fw)
    step = TaskStep(
        id="step-read",
        title="Read JSON fixture",
        tool_name="read_file",
        arguments={"path": "sample.json"},
    )
    plan = TaskPlan(id="p-read-json", objective="Read JSON", approved=True, steps=[step])

    report = await executor.execute(plan)
    assert report.status == TaskStatus.COMPLETED
    assert step.status == TaskStatus.COMPLETED
    assert step.error is None
    assert step.result == '{"exit_code": 1, "timed_out": true}'


@pytest.mark.asyncio
async def test_real_firewall_powershell_and_build_tests_fail_closed(tmp_path: Path) -> None:
    mgr = ApprovalManager()
    mgr.handler = lambda req: ApprovalResponse(
        request_id=req.request_id, approved=True, double_confirmed=True
    )
    guard = WindowsProcessGuard(workspace_root=tmp_path)
    guard.run_powershell = AsyncMock(
        return_value=ProcessResult(
            exit_code=1,
            stdout="",
            stderr="ps failed",
            timed_out=False,
            duration_ms=8.0,
            command="Write-Output fail",
        )
    )
    guard.run_command = AsyncMock(
        return_value=ProcessResult(
            exit_code=-1,
            stdout="",
            stderr="build timed out",
            timed_out=True,
            duration_ms=100.0,
            command="pytest",
        )
    )

    fw = ExecutionFirewall(
        workspace_root=tmp_path,
        approval_manager=mgr,
        process_guard=guard,
    )
    executor = TaskExecutor(firewall=fw, workspace_root=tmp_path)

    ps_step = TaskStep(
        id="step-ps",
        title="PowerShell failure",
        tool_name="powershell_exec",
        arguments={"command": "Write-Output 'hi'"},
        verification=StepVerification(type=VerificationType.COMMAND_SUCCESS, target="ps"),
    )
    build_step = TaskStep(
        id="step-build",
        title="Build timeout",
        tool_name="run_build_tests",
        arguments={"action": "pytest"},
        verification=StepVerification(type=VerificationType.COMMAND_SUCCESS, target="build"),
    )
    plan = TaskPlan(
        id="plan-real-fw",
        objective="Exercise real firewall command return shapes",
        approved=True,
        steps=[ps_step, build_step],
    )

    report = await executor.execute(plan, session_id="fw-pass-b2")
    assert report.status == TaskStatus.FAILED
    assert ps_step.status == TaskStatus.FAILED
    assert ps_step.verification.passed is False
    assert ps_step.error is not None and "1" in ps_step.error
    assert build_step.status == TaskStatus.FAILED
    assert build_step.verification.passed is False
    assert build_step.error is not None and "timed out" in build_step.error.lower()
    guard.run_powershell.assert_awaited_once()
    guard.run_command.assert_awaited_once()


@pytest.mark.asyncio
async def test_failed_command_not_cached_in_idempotency_and_reexecutes(tmp_path: Path) -> None:
    db_path = tmp_path / "idem.db"
    pr_fail = ProcessResult(
        exit_code=1, stdout="", stderr="err", timed_out=False, duration_ms=4.0, command="cmd"
    )
    pr_ok = ProcessResult(
        exit_code=0, stdout="ok", stderr="", timed_out=False, duration_ms=4.0, command="cmd"
    )

    fw = MagicMock()
    fw.workspace_root = tmp_path
    fw.quarantine_mode = True
    fw.approval_manager = None
    fw.execute_tool = AsyncMock(side_effect=[pr_fail, pr_ok])

    with TaskStorage(db_path=db_path) as store:
        executor = TaskExecutor(firewall=fw, storage=store)
        step = TaskStep(
            id="step-idem",
            title="Idempotent command",
            tool_name="powershell_exec",
            arguments={"command": "cmd"},
            verification=StepVerification(type=VerificationType.COMMAND_SUCCESS, target="cmd"),
        )
        plan = TaskPlan(id="plan-idem", objective="Idempotency check", approved=True, steps=[step])

        rep1 = await executor.execute(plan)
        assert rep1.status == TaskStatus.FAILED
        assert step.status == TaskStatus.FAILED
        assert step.idempotency_key is not None
        assert store.has_completed_idempotency_key(step.idempotency_key) is None
        assert fw.execute_tool.await_count == 1

        # Second run must NOT skip the failed command; it invokes execute_tool again
        step.status = TaskStatus.PENDING
        rep2 = await executor.execute(plan)
        assert rep2.status == TaskStatus.COMPLETED
        assert step.status == TaskStatus.COMPLETED
        assert step.error is None
        assert fw.execute_tool.await_count == 2
        cached = store.has_completed_idempotency_key(step.idempotency_key)
        assert cached is not None
        assert cached["status"] == "completed"
