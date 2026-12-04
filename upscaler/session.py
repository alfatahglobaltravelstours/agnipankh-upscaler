"""Named projects + session index with checkpoints and resume.

Pattern adopted from ViMax (MIT): a hidden project directory holding a
file-locked sessions.json (read-modify-write under an fcntl lock so
concurrent writers cannot drop each other's updates), a memory.md for
standing notes, per-project logs, and a working directory. Each batch
run records per-clip checkpoints (pending / done / failed) so a crashed
or interrupted run resumes where it stopped instead of starting over.

This is our own implementation of that pattern (different layout, no
ViMax code copied). See THIRD-PARTY-LICENSES.md.
"""

from __future__ import annotations

import json
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

try:
    import fcntl
except ImportError:  # pragma: no cover - non-POSIX platforms
    fcntl = None


class SessionStore:
    """Per-project session + checkpoint store under <root>/.agnipankh/."""

    def __init__(self, root: str | Path, project: str):
        self.root = Path(root).resolve()
        self.project = project
        self.dir = self.root / ".agnipankh" / project
        self.dir.mkdir(parents=True, exist_ok=True)
        (self.dir / "logs").mkdir(exist_ok=True)
        self.sessions_path = self.dir / "sessions.json"
        self.memory_path = self.dir / "memory.md"
        if not self.memory_path.exists():
            self.memory_path.write_text("# Project notes\n", encoding="utf-8")
        if not self.sessions_path.exists():
            self._save({"active_session_id": "", "sessions": {}})

    @contextmanager
    def _locked(self):
        if fcntl is None:
            yield
            return
        lock_path = self.dir / "sessions.lock"
        with open(lock_path, "a+", encoding="utf-8") as handle:
            fcntl.flock(handle, fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(handle, fcntl.LOCK_UN)

    def _load(self) -> dict:
        return json.loads(self.sessions_path.read_text())

    def _save(self, data: dict) -> None:
        self.sessions_path.write_text(json.dumps(data, indent=2))

    def start_session(self, kind: str, params: dict | None = None) -> str:
        """Create a session and mark it active. Returns the session id."""
        now = datetime.now(timezone.utc).isoformat(timespec="seconds")
        session_id = f"{kind}-{now.replace(':', '').replace('-', '')}"
        with self._locked():
            data = self._load()
            data["sessions"][session_id] = {
                "kind": kind,
                "started_at": now,
                "params": params or {},
                "checkpoints": {},
                "status": "running",
            }
            data["active_session_id"] = session_id
            self._save(data)
        return session_id

    def checkpoint(self, session_id: str, key: str, status: str,
                   detail: dict | None = None) -> None:
        """Record a per-item checkpoint: pending | done | failed | skipped."""
        with self._locked():
            data = self._load()
            session = data["sessions"].setdefault(
                session_id, {"checkpoints": {}, "status": "running"})
            session["checkpoints"][key] = {
                "status": status,
                "at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                **(detail or {}),
            }
            self._save(data)

    def finish_session(self, session_id: str, status: str = "done") -> None:
        with self._locked():
            data = self._load()
            if session_id in data["sessions"]:
                data["sessions"][session_id]["status"] = status
            self._save(data)

    def pending_keys(self, session_id: str, keys: list[str]) -> list[str]:
        """Keys not yet marked done in this session (for resume)."""
        with self._locked():
            data = self._load()
        done = {
            k for k, v in
            data["sessions"].get(session_id, {}).get("checkpoints", {}).items()
            if v.get("status") == "done"
        }
        return [k for k in keys if k not in done]

    def summary(self, session_id: str) -> dict[str, Any]:
        with self._locked():
            data = self._load()
        session = data["sessions"].get(session_id, {})
        counts: dict[str, int] = {}
        for v in session.get("checkpoints", {}).values():
            counts[v.get("status", "?")] = counts.get(v.get("status", "?"), 0) + 1
        return {"session": session_id, "status": session.get("status"),
                "counts": counts}
