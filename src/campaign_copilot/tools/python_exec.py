"""Stateful Python execution for the agent.

READ THIS BEFORE TRUSTING IT
----------------------------

This is a **resource limiter and a blast-radius reducer. It is not a security boundary.**

The code runs as the same UID, on the same kernel, with the same filesystem, as the agent
process. `os.setrlimit` caps memory and CPU. The runner neutralizes `socket` and
`subprocess` by rebinding names, which stops the accidental `pip install` and the careless
`requests.get`, and stops a *deliberate* attacker for about ninety seconds. Anyone who can
inject code here can read the process's environment, and therefore its API keys.

The production deployment (Phase 6) runs this inside a container with no network namespace,
a read-only rootfs, a dropped capability set, and a distinct UID. Everything in this module
is what remains useful *inside* that container: it turns a runaway `while True` from an
outage into a 10-second tool error. It is defence in depth, and it is the shallow layer.

`docs/threat-model.md` states this in the terms an interviewer will ask about.

Design notes
------------

State persists across turns by pickling the namespace between calls. The alternative --
replaying every prior cell -- is O(n^2) and re-runs side effects. Pickling loses anything
unpicklable (open file handles, generators, lambdas); those names are dropped and the
agent is told which, rather than silently losing them.

The pickle is written and read by the child only. This process keeps it as opaque bytes, in
memory: loading it here would run code chosen by the cell outside every limit above, and a file
per session in a shared directory could be opened by any other session's cell.
"""

from __future__ import annotations

import contextlib
import contextvars
import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, ClassVar

from campaign_copilot.grounding import extract_numbers
from campaign_copilot.tools.base import ToolResult, ToolSpec

__all__ = ["PythonSandbox", "SandboxConfig", "session_scope"]


#: The session whose namespace the sandbox may touch. Set by the server, per request.
#:
#: An earlier version accepted `session_id` as a tool argument, which put it in the model's
#: action space: a persuaded agent could name another user's session and read their variables
#: (docs/AUDIT.md, P1-4). A session id is server state. The model does not get to choose one.
session_scope: contextvars.ContextVar[str] = contextvars.ContextVar(
    "session_scope", default="default"
)

_RUNNER = Path(__file__).with_name("_runner.py")


@dataclass(frozen=True, slots=True)
class SandboxConfig:
    """Limits applied to every execution."""

    timeout_seconds: int = 10
    memory_mb: int = 768
    cpu_seconds: int = 10
    max_output_bytes: int = 64 * 1024
    max_file_bytes: int = 8 * 1024 * 1024
    #: The persisted namespace is pickled between cells. Without a cap it grows without bound
    #: across a long session, and every cell pays to load and re-dump the whole thing
    #: (docs/AUDIT.md, R7-1). When a cell pushes the namespace past this, the session is reset
    #: with a loud message rather than silently accumulating or silently dropping variables.
    max_namespace_bytes: int = 4 * 1024 * 1024
    #: How many sessions keep their variables. The least recently used is dropped first.
    max_sessions: int = 64


# `preexec_fn` used to live here. It ran arbitrary Python between fork() and exec(), where
# only async-signal-safe calls are legal, and the api service invokes the agent from a worker
# thread (docs/AUDIT.md, P1-5): a lock held by another thread at fork time is held forever in
# the child. The limits are now applied by `_runner.py` in the child *after* exec, where the
# process is single-threaded and `resource.setrlimit` is ordinary Python. `os.setsid()` has a
# dedicated, safe flag: `start_new_session=True`.


def _read_outcome(path: Path) -> dict[str, Any] | None:
    """Parse what the child reported, trusting nothing about its shape.

    The cell shares a process with the code that writes this file, so it can write anything
    here. The worst it can achieve is a wrong string.
    """
    if not path.is_file():  # missing, or a pipe that would block the read forever
        return None
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        return {
            "stdout": str(raw["stdout"]),
            "error": str(raw["error"]) if raw["error"] else "",
            "variables": sorted(str(name) for name in raw["variables"]),
            "dropped": sorted(str(name) for name in raw["dropped"]),
        }
    except (OSError, ValueError, KeyError, TypeError):
        return None


@dataclass
class PythonSandbox:
    """Executes agent-authored Python in a limited subprocess, one namespace per session."""

    config: SandboxConfig = field(default_factory=SandboxConfig)
    scratch: Path = field(default_factory=lambda: Path(tempfile.mkdtemp(prefix="cc-sandbox-")))
    _namespaces: OrderedDict[str, bytes] = field(
        default_factory=OrderedDict, init=False, repr=False
    )
    _lock: threading.Lock = field(default_factory=threading.Lock, init=False, repr=False)

    spec: ClassVar[ToolSpec] = ToolSpec(
        name="python_exec",
        description=(
            "Execute Python in a persistent session. Variables defined in one call are "
            "available in the next. Use it to reshape query results, compute deltas, and "
            "produce charts. There is no network access. Print what you want to read back. "
            "Paste inputs exactly as a query returned them: output calculated from any other "
            "number cannot be stated in the answer."
        ),
        input_schema={
            "type": "object",
            "properties": {"code": {"type": "string"}},
            "required": ["code"],
        },
    )

    # ------------------------------------------------------------------ internals

    def _load_namespace(self, session_id: str) -> bytes | None:
        with self._lock:
            blob = self._namespaces.get(session_id)
            if blob is not None:
                self._namespaces.move_to_end(session_id)
            return blob

    def _save_namespace(self, session_id: str, blob: bytes) -> None:
        with self._lock:
            self._namespaces[session_id] = blob
            self._namespaces.move_to_end(session_id)
            while len(self._namespaces) > self.config.max_sessions:
                self._namespaces.popitem(last=False)

    def reset(self, session_id: str = "default") -> None:
        """Drop a session's namespace."""
        with self._lock:
            self._namespaces.pop(session_id, None)

    def _spawn(self, work: Path) -> tuple[int, bytes]:
        """Run the child to completion or to the deadline. Nothing it started survives.

        ``subprocess.run(timeout=...)`` kills the process it launched and no other. A cell that
        forked left its child running after the timeout was reported (docs/AUDIT.md, R11-6),
        although this module said the group was killed. Now it is, on every path out.

        Raises:
            subprocess.TimeoutExpired: after the whole group has been killed.
        """
        process = subprocess.Popen(
            [sys.executable, "-I", str(_RUNNER), str(work)],
            cwd=work,
            env={
                "PATH": "/usr/bin:/bin",
                "HOME": str(work),
                "CC_MEMORY_MB": str(self.config.memory_mb),
                "CC_CPU_SECONDS": str(self.config.cpu_seconds),
                "CC_MAX_FILE_BYTES": str(self.config.max_file_bytes),
            },
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            start_new_session=True,  # the child leads its own process group
        )
        try:
            _, stderr = process.communicate(timeout=self.config.timeout_seconds)
            return process.returncode, stderr
        finally:
            # The group id is the child's pid. The group is empty, and this is a no-op, unless
            # the cell left something behind.
            with contextlib.suppress(ProcessLookupError, PermissionError):
                os.killpg(process.pid, signal.SIGKILL)
            process.wait()
            # Closed, not drained: a grandchild that left the group could hold the other end
            # open, and reading to the end would wait for it.
            if process.stderr is not None:
                process.stderr.close()

    # ---------------------------------------------------------------------- run

    def run(self, **kwargs: Any) -> ToolResult:
        """Execute ``code``, returning stdout and the names that survived."""
        code: str = kwargs.get("code", "")
        # Never from kwargs: see `session_scope`.
        session_id: str = session_scope.get()
        if not code.strip():
            return ToolResult.failure("EMPTY_CODE", "No code was provided.")

        work = Path(tempfile.mkdtemp(dir=self.scratch))
        try:
            return self._execute(code, session_id, work)
        finally:
            # One directory per cell, in a process that runs for weeks. Removing them is the
            # difference between a sandbox and a disk-exhaustion bug (docs/AUDIT.md, R2-8).
            shutil.rmtree(work, ignore_errors=True)

    def _execute(self, code: str, session_id: str, work: Path) -> ToolResult:
        """Run one cell in an already-created scratch directory."""
        (work / "code.py").write_text(code, encoding="utf-8")
        namespace_path, result_path = work / "namespace.pkl", work / "result.json"
        carried = self._load_namespace(session_id)
        if carried is not None:
            namespace_path.write_bytes(carried)

        try:
            returncode, stderr = self._spawn(work)
        except subprocess.TimeoutExpired:
            return ToolResult.failure(
                "TIMEOUT",
                f"Execution exceeded {self.config.timeout_seconds}s and was killed. "
                "Reduce the work, or push the aggregation into SQL where it belongs.",
            )

        outcome = _read_outcome(result_path)
        if outcome is None:
            message = stderr.decode("utf-8", "replace")[-2000:]
            code_name = "MEMORY_OR_CRASH" if returncode < 0 else "RUNTIME_ERROR"
            return ToolResult.failure(
                code_name, message or f"Interpreter exited with status {returncode}."
            )

        if outcome["error"]:
            return ToolResult.failure("EXECUTION_ERROR", outcome["error"])

        size = namespace_path.stat().st_size if namespace_path.is_file() else 0
        if size > self.config.max_namespace_bytes:
            # The cell succeeded, but keeping its state would push the persisted namespace past
            # the cap. Reset rather than accumulate: a session that silently grows a 4MB pickle
            # and reloads it every cell is a slow leak (docs/AUDIT.md, R7-1).
            self.reset(session_id)
            return ToolResult.failure(
                "NAMESPACE_TOO_LARGE",
                f"The cell ran, but carrying its variables forward would grow this session's "
                f"state to {size // 1024}KB, past the "
                f"{self.config.max_namespace_bytes // 1024}KB "
                "cap. The session has been reset. Keep large intermediates in the warehouse, "
                "not in Python variables that persist between cells.",
            )
        if size:
            self._save_namespace(session_id, namespace_path.read_bytes())

        stdout = outcome["stdout"][: self.config.max_output_bytes]
        truncated = len(outcome["stdout"]) > self.config.max_output_bytes
        content = stdout or "(no output; nothing was printed)"
        if truncated:
            content += f"\n\n(output truncated at {self.config.max_output_bytes} bytes)"
        if outcome["dropped"]:
            content += (
                "\n\nNOTE: these names could not be carried into the next call and were "
                f"dropped: {', '.join(outcome['dropped'])}"
            )
        return ToolResult.success(
            content,
            stdout=stdout,
            facts=[float(claim.value) for claim in extract_numbers(stdout)],
            variables=outcome["variables"],
            dropped=outcome["dropped"],
            truncated=truncated,
        )
