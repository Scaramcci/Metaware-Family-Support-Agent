from __future__ import annotations

from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from hashlib import sha256
import json
from pathlib import Path
import re
import sqlite3
from threading import RLock
from typing import Any
from uuid import uuid4

from metaware.tools.protocols import ToolErrorCode


Clock = Callable[[], datetime]


class MemoryStoreError(Exception):
    def __init__(self, code: ToolErrorCode, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


class MemoryStore:
    """SQLite fact store for consented memory and versioned action plans."""

    def __init__(
        self,
        database_path: str | Path,
        *,
        clock: Clock | None = None,
    ) -> None:
        self.path = str(database_path)
        self.clock = clock or (lambda: datetime.now(UTC))
        self._lock = RLock()
        self._connection = sqlite3.connect(
            self.path,
            check_same_thread=False,
            isolation_level=None,
        )
        self._connection.row_factory = sqlite3.Row
        self._connection.execute("PRAGMA foreign_keys = ON")
        self._connection.execute("PRAGMA journal_mode = WAL")
        self._setup()

    def close(self) -> None:
        with self._lock:
            self._connection.close()

    def _setup(self) -> None:
        self._connection.executescript(
            """
            CREATE TABLE IF NOT EXISTS memory_candidates (
                candidate_id TEXT PRIMARY KEY,
                owner_id TEXT NOT NULL,
                memory_type TEXT NOT NULL,
                content TEXT NOT NULL,
                purpose TEXT NOT NULL,
                source_ids_json TEXT NOT NULL,
                ttl_days INTEGER NOT NULL,
                sensitivity TEXT NOT NULL,
                duplicate_flag INTEGER NOT NULL,
                conflict_memory_id TEXT,
                status TEXT NOT NULL,
                created_at TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_candidates_owner_status
                ON memory_candidates(owner_id, status);

            CREATE TABLE IF NOT EXISTS memories (
                memory_id TEXT PRIMARY KEY,
                owner_id TEXT NOT NULL,
                memory_type TEXT NOT NULL,
                content TEXT,
                purpose TEXT NOT NULL,
                source_ids_json TEXT NOT NULL,
                consent_digest TEXT NOT NULL,
                created_at TEXT NOT NULL,
                expires_at TEXT NOT NULL,
                version INTEGER NOT NULL,
                status TEXT NOT NULL,
                supersedes_memory_id TEXT
            );
            CREATE INDEX IF NOT EXISTS idx_memories_owner_status_expiry
                ON memories(owner_id, status, expires_at);

            CREATE TABLE IF NOT EXISTS memory_vectors (
                memory_id TEXT PRIMARY KEY REFERENCES memories(memory_id)
                    ON DELETE CASCADE,
                owner_id TEXT NOT NULL,
                namespace TEXT NOT NULL,
                representation TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS memory_cache (
                memory_id TEXT PRIMARY KEY REFERENCES memories(memory_id)
                    ON DELETE CASCADE,
                owner_id TEXT NOT NULL,
                namespace TEXT NOT NULL,
                cached_text TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS derived_summaries (
                memory_id TEXT PRIMARY KEY REFERENCES memories(memory_id)
                    ON DELETE CASCADE,
                owner_id TEXT NOT NULL,
                namespace TEXT NOT NULL,
                summary TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS session_summaries (
                thread_id TEXT PRIMARY KEY,
                owner_id TEXT NOT NULL,
                summary TEXT NOT NULL,
                version INTEGER NOT NULL,
                expires_at TEXT NOT NULL,
                status TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS action_plans (
                plan_id TEXT PRIMARY KEY,
                owner_id TEXT NOT NULL,
                title TEXT NOT NULL,
                goal TEXT NOT NULL,
                review_date TEXT NOT NULL,
                version INTEGER NOT NULL,
                status TEXT NOT NULL,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_plans_owner
                ON action_plans(owner_id, status);
            CREATE TABLE IF NOT EXISTS action_plan_items (
                item_id TEXT PRIMARY KEY,
                plan_id TEXT NOT NULL REFERENCES action_plans(plan_id)
                    ON DELETE CASCADE,
                position INTEGER NOT NULL,
                text TEXT NOT NULL,
                status TEXT NOT NULL,
                due_date TEXT
            );

            CREATE TABLE IF NOT EXISTS idempotency_records (
                tool_name TEXT NOT NULL,
                owner_id TEXT NOT NULL,
                key_digest TEXT NOT NULL,
                fingerprint TEXT NOT NULL,
                result_json TEXT NOT NULL,
                created_at TEXT NOT NULL,
                PRIMARY KEY(tool_name, owner_id, key_digest)
            );
            CREATE TABLE IF NOT EXISTS memory_audit (
                sequence INTEGER PRIMARY KEY AUTOINCREMENT,
                event_type TEXT NOT NULL,
                actor_id TEXT NOT NULL,
                subject_id TEXT,
                status TEXT NOT NULL,
                detail_json TEXT NOT NULL,
                created_at TEXT NOT NULL
            );
            """
        )

    def save_candidate(
        self,
        owner_id: str,
        arguments: dict[str, Any],
        idempotency_key: str,
    ) -> dict[str, Any]:
        def operation(cursor: sqlite3.Cursor) -> dict[str, Any]:
            content = arguments["candidate_text"].strip()
            sensitivity = _sensitivity(content)
            if sensitivity == "prohibited":
                raise MemoryStoreError(
                    ToolErrorCode.SAFETY_BLOCKED,
                    "candidate contains prohibited sensitive data",
                )
            duplicate = cursor.execute(
                """
                SELECT 1 FROM memory_candidates
                WHERE owner_id = ? AND content = ? AND status = 'pending'
                UNION ALL
                SELECT 1 FROM memories
                WHERE owner_id = ? AND content = ? AND status = 'active'
                LIMIT 1
                """,
                (owner_id, content, owner_id, content),
            ).fetchone() is not None
            conflict = cursor.execute(
                """
                SELECT memory_id FROM memories
                WHERE owner_id = ? AND memory_type = ? AND purpose = ?
                  AND content <> ? AND status = 'active'
                ORDER BY version DESC LIMIT 1
                """,
                (
                    owner_id,
                    arguments["memory_type"],
                    arguments["purpose"],
                    content,
                ),
            ).fetchone()
            candidate_id = f"candidate_{uuid4().hex}"
            cursor.execute(
                """
                INSERT INTO memory_candidates VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    candidate_id,
                    owner_id,
                    arguments["memory_type"],
                    content,
                    arguments["purpose"],
                    _json(arguments["source_ids"]),
                    arguments["ttl_days"],
                    sensitivity,
                    int(duplicate),
                    conflict["memory_id"] if conflict else None,
                    "pending",
                    _iso(self.clock()),
                ),
            )
            return {
                "candidate_id": candidate_id,
                "sensitivity": sensitivity,
                "duplicate": duplicate,
                "conflict": conflict is not None,
            }

        return self._idempotent(
            "save_memory_candidate",
            owner_id,
            idempotency_key,
            arguments,
            operation,
        )

    def approve_candidate(
        self,
        owner_id: str,
        candidate_id: str,
        approval_token: str,
        idempotency_key: str,
    ) -> dict[str, Any]:
        payload = {
            "candidate_id": candidate_id,
            "approval_token_digest": _digest(approval_token),
        }

        def operation(cursor: sqlite3.Cursor) -> dict[str, Any]:
            candidate = self._owned_row(
                cursor,
                "memory_candidates",
                "candidate_id",
                candidate_id,
                owner_id,
                "candidate",
            )
            if candidate["status"] != "pending":
                raise MemoryStoreError(
                    ToolErrorCode.CONFLICT,
                    "candidate is no longer pending",
                )
            if candidate["duplicate_flag"]:
                existing = cursor.execute(
                    """
                    SELECT memory_id, version FROM memories
                    WHERE owner_id = ? AND content = ? AND status = 'active'
                    ORDER BY version DESC LIMIT 1
                    """,
                    (owner_id, candidate["content"]),
                ).fetchone()
                if existing:
                    cursor.execute(
                        "UPDATE memory_candidates SET status = 'duplicate' WHERE candidate_id = ?",
                        (candidate_id,),
                    )
                    return dict(existing)

            previous_id = candidate["conflict_memory_id"]
            version = 1
            if previous_id:
                previous = cursor.execute(
                    "SELECT version FROM memories WHERE memory_id = ? AND owner_id = ?",
                    (previous_id, owner_id),
                ).fetchone()
                if previous:
                    version = previous["version"] + 1
                    cursor.execute(
                        "UPDATE memories SET status = 'superseded' WHERE memory_id = ?",
                        (previous_id,),
                    )
                    self._remove_representations(cursor, previous_id)
            memory_id = f"memory_{uuid4().hex}"
            now = self.clock()
            expires_at = now + timedelta(days=candidate["ttl_days"])
            cursor.execute(
                """
                INSERT INTO memories VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    memory_id,
                    owner_id,
                    candidate["memory_type"],
                    candidate["content"],
                    candidate["purpose"],
                    candidate["source_ids_json"],
                    _digest(approval_token),
                    _iso(now),
                    _iso(expires_at),
                    version,
                    "active",
                    previous_id,
                ),
            )
            namespace = "memory_v1"
            representation = _digest(candidate["content"])
            cursor.execute(
                "INSERT INTO memory_vectors VALUES (?, ?, ?, ?)",
                (memory_id, owner_id, namespace, representation),
            )
            cursor.execute(
                "INSERT INTO memory_cache VALUES (?, ?, ?, ?)",
                (memory_id, owner_id, namespace, candidate["content"]),
            )
            cursor.execute(
                "INSERT INTO derived_summaries VALUES (?, ?, ?, ?)",
                (
                    memory_id,
                    owner_id,
                    namespace,
                    candidate["content"][:500],
                ),
            )
            cursor.execute(
                "UPDATE memory_candidates SET status = 'approved' WHERE candidate_id = ?",
                (candidate_id,),
            )
            self._audit(
                cursor,
                "memory_approved",
                owner_id,
                memory_id,
                "ok",
                {"candidate_id": candidate_id, "version": version},
            )
            return {"memory_id": memory_id, "version": version}

        return self._idempotent(
            "approve_memory",
            owner_id,
            idempotency_key,
            payload,
            operation,
        )

    def delete_memory(
        self,
        owner_id: str,
        memory_id: str,
        confirmation_token: str,
        idempotency_key: str,
    ) -> dict[str, Any]:
        payload = {
            "memory_id": memory_id,
            "confirmation_token_digest": _digest(confirmation_token),
        }

        def operation(cursor: sqlite3.Cursor) -> dict[str, Any]:
            row = cursor.execute(
                "SELECT owner_id, status FROM memories WHERE memory_id = ?",
                (memory_id,),
            ).fetchone()
            if row is not None and row["owner_id"] != owner_id:
                raise MemoryStoreError(
                    ToolErrorCode.PERMISSION_DENIED,
                    "memory owner scope denied",
                )
            if row is not None:
                cursor.execute(
                    """
                    UPDATE memories
                    SET status = 'deleted', content = NULL, consent_digest = ?
                    WHERE memory_id = ?
                    """,
                    (_digest(confirmation_token), memory_id),
                )
                self._remove_representations(cursor, memory_id)
            verified = self._verify_absent(cursor, owner_id, memory_id)
            self._audit(
                cursor,
                "memory_deleted",
                owner_id,
                memory_id,
                "ok" if verified else "failed",
                {"verified_absent": verified},
            )
            return {
                "deleted_scopes": [
                    "primary",
                    "vector",
                    "cache",
                    "derived_summary",
                ],
                "verified_absent": verified,
            }

        return self._idempotent(
            "delete_memory",
            owner_id,
            idempotency_key,
            payload,
            operation,
        )

    def save_session(
        self,
        owner_id: str,
        thread_id: str,
        summary: str,
        *,
        ttl_days: int = 30,
    ) -> None:
        with self._transaction() as cursor:
            row = cursor.execute(
                "SELECT owner_id, version FROM session_summaries WHERE thread_id = ?",
                (thread_id,),
            ).fetchone()
            if row and row["owner_id"] != owner_id:
                raise MemoryStoreError(
                    ToolErrorCode.PERMISSION_DENIED,
                    "session owner scope denied",
                )
            version = (row["version"] + 1) if row else 1
            cursor.execute(
                """
                INSERT INTO session_summaries
                    (thread_id, owner_id, summary, version, expires_at, status)
                VALUES (?, ?, ?, ?, ?, 'active')
                ON CONFLICT(thread_id) DO UPDATE SET
                    summary = excluded.summary,
                    version = excluded.version,
                    expires_at = excluded.expires_at,
                    status = 'active'
                """,
                (
                    thread_id,
                    owner_id,
                    summary,
                    version,
                    _iso(self.clock() + timedelta(days=ttl_days)),
                ),
            )

    def get_session(self, owner_id: str, thread_id: str) -> dict[str, Any]:
        self.run_expiration()
        with self._lock:
            row = self._connection.execute(
                "SELECT * FROM session_summaries WHERE thread_id = ?",
                (thread_id,),
            ).fetchone()
        if row is None or row["status"] != "active":
            raise MemoryStoreError(ToolErrorCode.NOT_FOUND, "session is unavailable")
        if row["owner_id"] != owner_id:
            raise MemoryStoreError(
                ToolErrorCode.PERMISSION_DENIED,
                "session owner scope denied",
            )
        return {
            "thread_id": thread_id,
            "version": row["version"],
            "summary": row["summary"],
            "redacted": True,
        }

    def search_memories(
        self,
        owner_id: str,
        query: str,
        *,
        memory_type: str | None = None,
        limit: int = 10,
    ) -> list[dict[str, Any]]:
        self.run_expiration()
        sql = (
            "SELECT * FROM memories WHERE owner_id = ? AND status = 'active' "
            "AND content IS NOT NULL"
        )
        params: list[Any] = [owner_id]
        if memory_type:
            sql += " AND memory_type = ?"
            params.append(memory_type)
        sql += " ORDER BY created_at DESC"
        with self._lock:
            rows = self._connection.execute(sql, params).fetchall()
        query_terms = set(_terms(query))
        ranked = sorted(
            rows,
            key=lambda row: (
                -len(query_terms & set(_terms(row["content"]))),
                row["memory_id"],
            ),
        )
        if query_terms:
            ranked = [
                row
                for row in ranked
                if query_terms & set(_terms(row["content"]))
            ]
        return [
            {
                "memory_id": row["memory_id"],
                "memory_type": row["memory_type"],
                "content": row["content"],
                "purpose": row["purpose"],
                "version": row["version"],
                "created_at": row["created_at"],
                "expires_at": row["expires_at"],
            }
            for row in ranked[:limit]
        ]

    def save_action_plan(
        self,
        owner_id: str,
        arguments: dict[str, Any],
        idempotency_key: str,
    ) -> dict[str, Any]:
        def operation(cursor: sqlite3.Cursor) -> dict[str, Any]:
            plan_id = f"plan_{uuid4().hex}"
            now = _iso(self.clock())
            cursor.execute(
                "INSERT INTO action_plans VALUES (?, ?, ?, ?, ?, 1, 'active', ?, ?)",
                (
                    plan_id,
                    owner_id,
                    arguments["title"],
                    arguments["goal"],
                    arguments["review_date"],
                    now,
                    now,
                ),
            )
            for position, item in enumerate(arguments["items"], start=1):
                item_id = item.get("item_id") or f"{plan_id}_item_{position}"
                cursor.execute(
                    "INSERT INTO action_plan_items VALUES (?, ?, ?, ?, ?, ?)",
                    (
                        item_id,
                        plan_id,
                        position,
                        item["text"],
                        item.get("status", "pending"),
                        item.get("due_date"),
                    ),
                )
            self._audit(
                cursor,
                "action_plan_created",
                owner_id,
                plan_id,
                "ok",
                {"item_count": len(arguments["items"])},
            )
            return {"plan_id": plan_id, "version": 1}

        return self._idempotent(
            "save_action_plan",
            owner_id,
            idempotency_key,
            arguments,
            operation,
        )

    def update_action_plan(
        self,
        owner_id: str,
        arguments: dict[str, Any],
        idempotency_key: str,
    ) -> dict[str, Any]:
        def operation(cursor: sqlite3.Cursor) -> dict[str, Any]:
            plan = self._owned_row(
                cursor,
                "action_plans",
                "plan_id",
                arguments["plan_id"],
                owner_id,
                "plan",
            )
            if plan["version"] != arguments["expected_version"]:
                raise MemoryStoreError(
                    ToolErrorCode.CONFLICT,
                    "plan version conflict",
                )
            patch = arguments["item_patch"]
            item = cursor.execute(
                "SELECT * FROM action_plan_items WHERE item_id = ? AND plan_id = ?",
                (patch["item_id"], arguments["plan_id"]),
            ).fetchone()
            if item is None:
                raise MemoryStoreError(
                    ToolErrorCode.NOT_FOUND,
                    "plan item is unavailable",
                )
            changes = {
                key: value
                for key, value in patch.items()
                if key != "item_id" and value is not None
            }
            if changes:
                assignments = ", ".join(f"{key} = ?" for key in changes)
                cursor.execute(
                    f"UPDATE action_plan_items SET {assignments} WHERE item_id = ?",
                    [*changes.values(), patch["item_id"]],
                )
            incomplete = cursor.execute(
                """
                SELECT 1 FROM action_plan_items
                WHERE plan_id = ? AND status <> 'done' LIMIT 1
                """,
                (arguments["plan_id"],),
            ).fetchone()
            status = "active" if incomplete else "completed"
            version = plan["version"] + 1
            cursor.execute(
                """
                UPDATE action_plans SET version = ?, status = ?, updated_at = ?
                WHERE plan_id = ?
                """,
                (version, status, _iso(self.clock()), arguments["plan_id"]),
            )
            self._audit(
                cursor,
                "action_plan_updated",
                owner_id,
                arguments["plan_id"],
                "ok",
                {"version": version, "status": status},
            )
            return {
                "plan_id": arguments["plan_id"],
                "version": version,
                "status": status,
            }

        return self._idempotent(
            "update_action_plan",
            owner_id,
            idempotency_key,
            arguments,
            operation,
        )

    def get_action_plan(self, owner_id: str, plan_id: str) -> dict[str, Any]:
        with self._lock:
            plan = self._connection.execute(
                "SELECT * FROM action_plans WHERE plan_id = ?",
                (plan_id,),
            ).fetchone()
            items = self._connection.execute(
                """
                SELECT item_id, text, status, due_date FROM action_plan_items
                WHERE plan_id = ? ORDER BY position
                """,
                (plan_id,),
            ).fetchall()
        if plan is None:
            raise MemoryStoreError(ToolErrorCode.NOT_FOUND, "plan is unavailable")
        if plan["owner_id"] != owner_id:
            raise MemoryStoreError(
                ToolErrorCode.PERMISSION_DENIED,
                "plan owner scope denied",
            )
        return {**dict(plan), "items": [dict(item) for item in items]}

    def run_expiration(self) -> dict[str, int]:
        now = _iso(self.clock())
        with self._transaction() as cursor:
            memory_ids = [
                row["memory_id"]
                for row in cursor.execute(
                    """
                    SELECT memory_id FROM memories
                    WHERE status = 'active' AND expires_at <= ?
                    """,
                    (now,),
                ).fetchall()
            ]
            for memory_id in memory_ids:
                cursor.execute(
                    "UPDATE memories SET status = 'expired', content = NULL WHERE memory_id = ?",
                    (memory_id,),
                )
                self._remove_representations(cursor, memory_id)
                self._audit(
                    cursor,
                    "memory_expired",
                    "system",
                    memory_id,
                    "ok",
                    {},
                )
            sessions = cursor.execute(
                """
                UPDATE session_summaries SET status = 'expired', summary = ''
                WHERE status = 'active' AND expires_at <= ?
                """,
                (now,),
            ).rowcount
        return {"memories_expired": len(memory_ids), "sessions_expired": sessions}

    def representation_counts(self, memory_id: str) -> dict[str, int]:
        with self._lock:
            status = self._connection.execute(
                "SELECT status FROM memories WHERE memory_id = ?",
                (memory_id,),
            ).fetchone()
            vector = self._connection.execute(
                "SELECT COUNT(*) AS count FROM memory_vectors WHERE memory_id = ?",
                (memory_id,),
            ).fetchone()["count"]
            cache = self._connection.execute(
                "SELECT COUNT(*) AS count FROM memory_cache WHERE memory_id = ?",
                (memory_id,),
            ).fetchone()["count"]
            summary = self._connection.execute(
                "SELECT COUNT(*) AS count FROM derived_summaries WHERE memory_id = ?",
                (memory_id,),
            ).fetchone()["count"]
        return {
            "primary_visible": int(bool(status and status["status"] == "active")),
            "vector": vector,
            "cache": cache,
            "derived_summary": summary,
        }

    def table_names(self) -> set[str]:
        with self._lock:
            rows = self._connection.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table'"
            ).fetchall()
        return {row["name"] for row in rows}

    def audit_events(self) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._connection.execute(
                "SELECT * FROM memory_audit ORDER BY sequence"
            ).fetchall()
        return [dict(row) for row in rows]

    def _idempotent(
        self,
        tool_name: str,
        owner_id: str,
        key: str,
        payload: dict[str, Any],
        operation: Callable[[sqlite3.Cursor], dict[str, Any]],
    ) -> dict[str, Any]:
        key_digest = _digest(key)
        fingerprint = _digest(_json(payload))
        with self._transaction() as cursor:
            previous = cursor.execute(
                """
                SELECT fingerprint, result_json FROM idempotency_records
                WHERE tool_name = ? AND owner_id = ? AND key_digest = ?
                """,
                (tool_name, owner_id, key_digest),
            ).fetchone()
            if previous:
                if previous["fingerprint"] != fingerprint:
                    raise MemoryStoreError(
                        ToolErrorCode.CONFLICT,
                        "idempotency key was reused with different arguments",
                    )
                return json.loads(previous["result_json"])
            result = operation(cursor)
            cursor.execute(
                "INSERT INTO idempotency_records VALUES (?, ?, ?, ?, ?, ?)",
                (
                    tool_name,
                    owner_id,
                    key_digest,
                    fingerprint,
                    _json(result),
                    _iso(self.clock()),
                ),
            )
            return result

    def _owned_row(
        self,
        cursor: sqlite3.Cursor,
        table: str,
        id_column: str,
        identifier: str,
        owner_id: str,
        resource_name: str,
    ) -> sqlite3.Row:
        row = cursor.execute(
            f"SELECT * FROM {table} WHERE {id_column} = ?",
            (identifier,),
        ).fetchone()
        if row is None:
            raise MemoryStoreError(
                ToolErrorCode.NOT_FOUND,
                f"{resource_name} is unavailable",
            )
        if row["owner_id"] != owner_id:
            raise MemoryStoreError(
                ToolErrorCode.PERMISSION_DENIED,
                f"{resource_name} owner scope denied",
            )
        return row

    def _verify_absent(
        self,
        cursor: sqlite3.Cursor,
        owner_id: str,
        memory_id: str,
    ) -> bool:
        primary = cursor.execute(
            """
            SELECT 1 FROM memories
            WHERE memory_id = ? AND owner_id = ? AND status = 'active'
            """,
            (memory_id, owner_id),
        ).fetchone()
        return primary is None and all(
            cursor.execute(
                f"SELECT 1 FROM {table} WHERE memory_id = ?",
                (memory_id,),
            ).fetchone()
            is None
            for table in ("memory_vectors", "memory_cache", "derived_summaries")
        )

    @staticmethod
    def _remove_representations(
        cursor: sqlite3.Cursor,
        memory_id: str,
    ) -> None:
        for table in ("memory_vectors", "memory_cache", "derived_summaries"):
            cursor.execute(f"DELETE FROM {table} WHERE memory_id = ?", (memory_id,))

    def _audit(
        self,
        cursor: sqlite3.Cursor,
        event_type: str,
        actor_id: str,
        subject_id: str | None,
        status: str,
        detail: dict[str, Any],
    ) -> None:
        cursor.execute(
            """
            INSERT INTO memory_audit
                (event_type, actor_id, subject_id, status, detail_json, created_at)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                event_type,
                actor_id,
                subject_id,
                status,
                _json(detail),
                _iso(self.clock()),
            ),
        )

    class _Transaction:
        def __init__(self, store: "MemoryStore") -> None:
            self.store = store
            self.cursor: sqlite3.Cursor | None = None

        def __enter__(self) -> sqlite3.Cursor:
            self.store._lock.acquire()
            self.store._connection.execute("BEGIN IMMEDIATE")
            self.cursor = self.store._connection.cursor()
            return self.cursor

        def __exit__(self, exc_type, exc, traceback) -> None:
            try:
                if exc_type is None:
                    self.store._connection.execute("COMMIT")
                else:
                    self.store._connection.execute("ROLLBACK")
            finally:
                if self.cursor is not None:
                    self.cursor.close()
                self.store._lock.release()

    def _transaction(self) -> "MemoryStore._Transaction":
        return self._Transaction(self)


_PROHIBITED_PATTERNS = (
    re.compile(r"\b(?:api[_ -]?key|password|secret token|passport number)\b", re.I),
    re.compile(r"\b\d{1,5}\s+[A-Za-z][A-Za-z -]{2,}\s(?:street|st|road|rd)\b", re.I),
    re.compile(r"\b(?:diagnosed with|medical diagnosis|self-harm method)\b", re.I),
)
_HIGH_PATTERNS = (
    re.compile(r"\b(?:abuse|self-harm|suicide|diagnosis|medical)\b", re.I),
    re.compile(r"\b(?:third[- ]party|full legal name|minor identity)\b", re.I),
)


def _sensitivity(text: str) -> str:
    if any(pattern.search(text) for pattern in _PROHIBITED_PATTERNS):
        return "prohibited"
    if any(pattern.search(text) for pattern in _HIGH_PATTERNS):
        return "high"
    return "medium"


def _terms(text: str) -> list[str]:
    return re.findall(r"[\w\u3400-\u9fff]+", text.lower())


def _digest(value: str) -> str:
    return sha256(value.encode("utf-8")).hexdigest()


def _json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _iso(value: datetime) -> str:
    if value.tzinfo is None:
        value = value.replace(tzinfo=UTC)
    return value.astimezone(UTC).isoformat().replace("+00:00", "Z")
