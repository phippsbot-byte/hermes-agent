"""
OpenAI-compatible API server platform adapter.

Exposes an HTTP server with endpoints:
- POST /v1/chat/completions        — OpenAI Chat Completions format (stateless)
- POST /v1/responses               — OpenAI Responses API format (stateful via previous_response_id)
- GET  /v1/responses/{response_id} — Retrieve a stored response
- DELETE /v1/responses/{response_id} — Delete a stored response
- GET  /v1/models                  — lists hermes-agent as an available model
- GET  /health                     — health check

Any OpenAI-compatible frontend (Open WebUI, LobeChat, LibreChat,
AnythingLLM, NextChat, ChatBox, etc.) can connect to hermes-agent
through this adapter by pointing at http://localhost:8642/v1.

Requires:
- aiohttp (already available in the gateway)
"""

import asyncio
import json
import logging
import os
import sqlite3
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional

try:
    from aiohttp import web
    AIOHTTP_AVAILABLE = True
except ImportError:
    AIOHTTP_AVAILABLE = False
    web = None  # type: ignore[assignment]

from gateway.config import Platform, PlatformConfig
from gateway.platforms.base import (
    BasePlatformAdapter,
    SendResult,
)

logger = logging.getLogger(__name__)

# Default settings
DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8642
MAX_STORED_RESPONSES = 100
MAX_REQUEST_BYTES = 1_000_000  # 1 MB default limit for POST bodies


def check_api_server_requirements() -> bool:
    """Check if API server dependencies are available."""
    return AIOHTTP_AVAILABLE


class ResponseStore:
    """
    SQLite-backed LRU store for Responses API state.

    Each stored response includes the full internal conversation history
    (with tool calls and results) so it can be reconstructed on subsequent
    requests via previous_response_id.

    Persists across gateway restarts.  Falls back to in-memory SQLite
    if the on-disk path is unavailable.
    """

    def __init__(self, max_size: int = MAX_STORED_RESPONSES, db_path: str = None):
        self._max_size = max_size
        if db_path is None:
            try:
                from hermes_cli.config import get_hermes_home
                db_path = str(get_hermes_home() / "response_store.db")
            except Exception:
                db_path = ":memory:"
        try:
            self._conn = sqlite3.connect(db_path, check_same_thread=False)
        except Exception:
            self._conn = sqlite3.connect(":memory:", check_same_thread=False)
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute(
            """CREATE TABLE IF NOT EXISTS responses (
                response_id TEXT PRIMARY KEY,
                data TEXT NOT NULL,
                accessed_at REAL NOT NULL
            )"""
        )
        self._conn.execute(
            """CREATE TABLE IF NOT EXISTS conversations (
                name TEXT PRIMARY KEY,
                response_id TEXT NOT NULL
            )"""
        )
        self._conn.commit()

    def get(self, response_id: str) -> Optional[Dict[str, Any]]:
        """Retrieve a stored response by ID (updates access time for LRU)."""
        row = self._conn.execute(
            "SELECT data FROM responses WHERE response_id = ?", (response_id,)
        ).fetchone()
        if row is None:
            return None
        import time
        self._conn.execute(
            "UPDATE responses SET accessed_at = ? WHERE response_id = ?",
            (time.time(), response_id),
        )
        self._conn.commit()
        return json.loads(row[0])

    def put(self, response_id: str, data: Dict[str, Any]) -> None:
        """Store a response, evicting the oldest if at capacity."""
        import time
        self._conn.execute(
            "INSERT OR REPLACE INTO responses (response_id, data, accessed_at) VALUES (?, ?, ?)",
            (response_id, json.dumps(data, default=str), time.time()),
        )
        # Evict oldest entries beyond max_size
        count = self._conn.execute("SELECT COUNT(*) FROM responses").fetchone()[0]
        if count > self._max_size:
            self._conn.execute(
                "DELETE FROM responses WHERE response_id IN "
                "(SELECT response_id FROM responses ORDER BY accessed_at ASC LIMIT ?)",
                (count - self._max_size,),
            )
        self._conn.commit()

    def delete(self, response_id: str) -> bool:
        """Remove a response from the store. Returns True if found and deleted."""
        cursor = self._conn.execute(
            "DELETE FROM responses WHERE response_id = ?", (response_id,)
        )
        self._conn.commit()
        return cursor.rowcount > 0

    def get_conversation(self, name: str) -> Optional[str]:
        """Get the latest response_id for a conversation name."""
        row = self._conn.execute(
            "SELECT response_id FROM conversations WHERE name = ?", (name,)
        ).fetchone()
        return row[0] if row else None

    def set_conversation(self, name: str, response_id: str) -> None:
        """Map a conversation name to its latest response_id."""
        self._conn.execute(
            "INSERT OR REPLACE INTO conversations (name, response_id) VALUES (?, ?)",
            (name, response_id),
        )
        self._conn.commit()

    def close(self) -> None:
        """Close the database connection."""
        try:
            self._conn.close()
        except Exception:
            pass

    def __len__(self) -> int:
        row = self._conn.execute("SELECT COUNT(*) FROM responses").fetchone()
        return row[0] if row else 0


class DiscussionStore:
    """SQLite-backed store for agent discussion forum threads and posts."""

    def __init__(self, db_path: str = None):
        if db_path is None:
            try:
                from hermes_cli.config import get_hermes_home
                db_path = str(get_hermes_home() / "discussion_forum.db")
            except Exception:
                db_path = ":memory:"
        try:
            self._conn = sqlite3.connect(db_path, check_same_thread=False)
        except Exception:
            self._conn = sqlite3.connect(":memory:", check_same_thread=False)
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute(
            """CREATE TABLE IF NOT EXISTS forum_threads (
                thread_id TEXT PRIMARY KEY,
                title TEXT NOT NULL,
                status TEXT NOT NULL,
                creator_type TEXT NOT NULL,
                creator_name TEXT NOT NULL,
                decision TEXT,
                created_at REAL NOT NULL,
                updated_at REAL NOT NULL
            )"""
        )
        self._conn.execute(
            """CREATE TABLE IF NOT EXISTS forum_posts (
                post_id TEXT PRIMARY KEY,
                thread_id TEXT NOT NULL,
                post_type TEXT NOT NULL,
                author_type TEXT NOT NULL,
                author_name TEXT NOT NULL,
                content TEXT NOT NULL,
                created_at REAL NOT NULL,
                FOREIGN KEY(thread_id) REFERENCES forum_threads(thread_id) ON DELETE CASCADE
            )"""
        )
        self._conn.execute(
            """CREATE TABLE IF NOT EXISTS forum_participants (
                participant_id TEXT PRIMARY KEY,
                thread_id TEXT NOT NULL,
                agent_id TEXT NOT NULL,
                display_name TEXT NOT NULL,
                role TEXT NOT NULL,
                endpoint TEXT,
                context_mode TEXT,
                model_profile TEXT,
                provider TEXT,
                model TEXT,
                base_url TEXT,
                created_at REAL NOT NULL,
                FOREIGN KEY(thread_id) REFERENCES forum_threads(thread_id) ON DELETE CASCADE
            )"""
        )
        participant_columns = {
            row[1] for row in self._conn.execute("PRAGMA table_info(forum_participants)").fetchall()
        }
        for column_name in ("model_profile", "provider", "model", "base_url"):
            if column_name not in participant_columns:
                self._conn.execute(f"ALTER TABLE forum_participants ADD COLUMN {column_name} TEXT")
        self._conn.execute(
            """CREATE TABLE IF NOT EXISTS seminar_sessions (
                seminar_id TEXT PRIMARY KEY,
                thread_id TEXT NOT NULL UNIQUE,
                topic TEXT NOT NULL,
                concept TEXT NOT NULL,
                context_packet TEXT,
                moderator_name TEXT NOT NULL,
                research_analyst_name TEXT NOT NULL,
                status TEXT NOT NULL,
                current_speaker_id TEXT,
                turn_index INTEGER NOT NULL,
                round_index INTEGER NOT NULL,
                consensus TEXT,
                created_at REAL NOT NULL,
                updated_at REAL NOT NULL,
                FOREIGN KEY(thread_id) REFERENCES forum_threads(thread_id) ON DELETE CASCADE
            )"""
        )
        self._conn.commit()

    @staticmethod
    def _row_to_thread(row) -> Optional[Dict[str, Any]]:
        if row is None:
            return None
        return {
            "thread_id": row[0],
            "title": row[1],
            "status": row[2],
            "creator_type": row[3],
            "creator_name": row[4],
            "decision": row[5],
            "created_at": row[6],
            "updated_at": row[7],
        }

    @staticmethod
    def _row_to_post(row) -> Dict[str, Any]:
        return {
            "post_id": row[0],
            "thread_id": row[1],
            "post_type": row[2],
            "author_type": row[3],
            "author_name": row[4],
            "content": row[5],
            "created_at": row[6],
        }

    @staticmethod
    def _row_to_participant(row) -> Dict[str, Any]:
        return {
            "participant_id": row[0],
            "thread_id": row[1],
            "agent_id": row[2],
            "display_name": row[3],
            "role": row[4],
            "endpoint": row[5],
            "context_mode": row[6],
            "model_profile": row[7],
            "provider": row[8],
            "model": row[9],
            "base_url": row[10],
            "created_at": row[11],
        }

    def list_threads(self) -> List[Dict[str, Any]]:
        rows = self._conn.execute(
            "SELECT thread_id, title, status, creator_type, creator_name, decision, created_at, updated_at "
            "FROM forum_threads ORDER BY updated_at DESC, created_at DESC"
        ).fetchall()
        return [self._row_to_thread(row) for row in rows]

    def create_thread(self, title: str, creator_type: str, creator_name: str) -> Dict[str, Any]:
        thread_id = uuid.uuid4().hex[:12]
        now = time.time()
        self._conn.execute(
            "INSERT INTO forum_threads (thread_id, title, status, creator_type, creator_name, decision, created_at, updated_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (thread_id, title, "open", creator_type, creator_name, None, now, now),
        )
        self._conn.commit()
        return self.get_thread(thread_id)

    def get_thread(self, thread_id: str) -> Optional[Dict[str, Any]]:
        row = self._conn.execute(
            "SELECT thread_id, title, status, creator_type, creator_name, decision, created_at, updated_at "
            "FROM forum_threads WHERE thread_id = ?",
            (thread_id,),
        ).fetchone()
        return self._row_to_thread(row)

    def list_posts(self, thread_id: str) -> List[Dict[str, Any]]:
        rows = self._conn.execute(
            "SELECT post_id, thread_id, post_type, author_type, author_name, content, created_at "
            "FROM forum_posts WHERE thread_id = ? ORDER BY created_at ASC",
            (thread_id,),
        ).fetchall()
        return [self._row_to_post(row) for row in rows]

    def list_participants(self, thread_id: str) -> List[Dict[str, Any]]:
        rows = self._conn.execute(
            "SELECT participant_id, thread_id, agent_id, display_name, role, endpoint, context_mode, model_profile, provider, model, base_url, created_at "
            "FROM forum_participants WHERE thread_id = ? ORDER BY created_at ASC",
            (thread_id,),
        ).fetchall()
        return [self._row_to_participant(row) for row in rows]

    def add_participants(self, thread_id: str, participants: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        if not self.get_thread(thread_id):
            return []
        now = time.time()
        created = []
        for participant in participants:
            agent_id = str(participant.get("agent_id") or "").strip()
            display_name = str(participant.get("display_name") or agent_id).strip()
            role = str(participant.get("role") or "participant").strip()
            endpoint = str(participant.get("endpoint") or "").strip() or None
            context_mode = str(participant.get("context_mode") or "").strip() or None
            model_profile = str(participant.get("model_profile") or "").strip() or None
            provider = str(participant.get("provider") or "").strip() or None
            model = str(participant.get("model") or "").strip() or None
            base_url = str(participant.get("base_url") or "").strip() or None
            if not agent_id:
                continue
            participant_id = uuid.uuid4().hex[:12]
            self._conn.execute(
                "INSERT INTO forum_participants (participant_id, thread_id, agent_id, display_name, role, endpoint, context_mode, model_profile, provider, model, base_url, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (participant_id, thread_id, agent_id, display_name, role, endpoint, context_mode, model_profile, provider, model, base_url, now),
            )
            created.append({
                "participant_id": participant_id,
                "thread_id": thread_id,
                "agent_id": agent_id,
                "display_name": display_name,
                "role": role,
                "endpoint": endpoint,
                "context_mode": context_mode,
                "model_profile": model_profile,
                "provider": provider,
                "model": model,
                "base_url": base_url,
                "created_at": now,
            })
        if created:
            self._conn.execute(
                "UPDATE forum_threads SET updated_at = ? WHERE thread_id = ?",
                (time.time(), thread_id),
            )
            self._conn.commit()
        return created

    def create_post(self, thread_id: str, post_type: str, author_type: str, author_name: str, content: str) -> Optional[Dict[str, Any]]:
        if not self.get_thread(thread_id):
            return None
        post_id = uuid.uuid4().hex[:12]
        now = time.time()
        self._conn.execute(
            "INSERT INTO forum_posts (post_id, thread_id, post_type, author_type, author_name, content, created_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?)",
            (post_id, thread_id, post_type, author_type, author_name, content, now),
        )
        self._conn.execute(
            "UPDATE forum_threads SET updated_at = ? WHERE thread_id = ?",
            (now, thread_id),
        )
        self._conn.commit()
        row = self._conn.execute(
            "SELECT post_id, thread_id, post_type, author_type, author_name, content, created_at "
            "FROM forum_posts WHERE post_id = ?",
            (post_id,),
        ).fetchone()
        return self._row_to_post(row)

    def set_decision(self, thread_id: str, decision: str) -> Optional[Dict[str, Any]]:
        if not self.get_thread(thread_id):
            return None
        now = time.time()
        self._conn.execute(
            "UPDATE forum_threads SET decision = ?, status = ?, updated_at = ? WHERE thread_id = ?",
            (decision, "decided", now, thread_id),
        )
        self._conn.commit()
        return self.get_thread(thread_id)

    @staticmethod
    def _row_to_seminar(row) -> Optional[Dict[str, Any]]:
        if row is None:
            return None
        consensus = None
        if row[12]:
            try:
                consensus = json.loads(row[12])
            except Exception:
                consensus = row[12]
        return {
            "seminar_id": row[0],
            "thread_id": row[1],
            "title": row[2],
            "topic": row[3],
            "concept": row[4],
            "context_packet": row[5],
            "moderator_name": row[6],
            "research_analyst_name": row[7],
            "status": row[8],
            "current_speaker_id": row[9],
            "turn_index": row[10],
            "round_index": row[11],
            "consensus": consensus,
            "created_at": row[13],
            "updated_at": row[14],
        }

    def list_seminars(self) -> List[Dict[str, Any]]:
        rows = self._conn.execute(
            "SELECT s.seminar_id, s.thread_id, t.title, s.topic, s.concept, s.context_packet, s.moderator_name, "
            "s.research_analyst_name, s.status, s.current_speaker_id, s.turn_index, s.round_index, s.consensus, s.created_at, s.updated_at "
            "FROM seminar_sessions s JOIN forum_threads t ON t.thread_id = s.thread_id "
            "ORDER BY s.updated_at DESC, s.created_at DESC"
        ).fetchall()
        seminars = []
        for row in rows:
            seminar = {
                "seminar_id": row[0],
                "thread_id": row[1],
                "title": row[2],
                "topic": row[3],
                "concept": row[4],
                "context_packet": row[5],
                "moderator_name": row[6],
                "research_analyst_name": row[7],
                "status": row[8],
                "current_speaker_id": row[9],
                "turn_index": row[10],
                "round_index": row[11],
                "consensus": json.loads(row[12]) if row[12] else None,
                "created_at": row[13],
                "updated_at": row[14],
            }
            seminars.append(seminar)
        return seminars

    def get_seminar(self, seminar_id: str) -> Optional[Dict[str, Any]]:
        row = self._conn.execute(
            "SELECT s.seminar_id, s.thread_id, t.title, s.topic, s.concept, s.context_packet, s.moderator_name, "
            "s.research_analyst_name, s.status, s.current_speaker_id, s.turn_index, s.round_index, s.consensus, s.created_at, s.updated_at "
            "FROM seminar_sessions s JOIN forum_threads t ON t.thread_id = s.thread_id WHERE s.seminar_id = ?",
            (seminar_id,),
        ).fetchone()
        if row is None:
            return None
        return {
            "seminar_id": row[0],
            "thread_id": row[1],
            "title": row[2],
            "topic": row[3],
            "concept": row[4],
            "context_packet": row[5],
            "moderator_name": row[6],
            "research_analyst_name": row[7],
            "status": row[8],
            "current_speaker_id": row[9],
            "turn_index": row[10],
            "round_index": row[11],
            "consensus": json.loads(row[12]) if row[12] else None,
            "created_at": row[13],
            "updated_at": row[14],
        }

    def create_seminar(
        self,
        title: str,
        topic: str,
        concept: str,
        creator_type: str,
        creator_name: str,
        participants: List[Dict[str, Any]],
        moderator_name: str,
        research_analyst_name: str,
    ) -> tuple[Dict[str, Any], List[Dict[str, Any]]]:
        thread = self.create_thread(title, creator_type, creator_name)
        created_participants = self.add_participants(thread["thread_id"], participants)
        seminar_id = uuid.uuid4().hex[:12]
        now = time.time()
        current_speaker_id = created_participants[0]["agent_id"] if created_participants else None
        self._conn.execute(
            "INSERT INTO seminar_sessions (seminar_id, thread_id, topic, concept, context_packet, moderator_name, research_analyst_name, status, current_speaker_id, turn_index, round_index, consensus, created_at, updated_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                seminar_id,
                thread["thread_id"],
                topic,
                concept,
                None,
                moderator_name,
                research_analyst_name,
                "draft",
                current_speaker_id,
                0,
                0,
                None,
                now,
                now,
            ),
        )
        self._conn.commit()
        return self.get_seminar(seminar_id), created_participants

    def update_seminar(self, seminar_id: str, **fields) -> Optional[Dict[str, Any]]:
        allowed = {
            "context_packet",
            "status",
            "current_speaker_id",
            "turn_index",
            "round_index",
            "consensus",
            "moderator_name",
            "research_analyst_name",
        }
        updates = []
        params = []
        for key, value in fields.items():
            if key not in allowed:
                continue
            if key == "consensus" and value is not None and not isinstance(value, str):
                value = json.dumps(value)
            updates.append(f"{key} = ?")
            params.append(value)
        if not updates:
            return self.get_seminar(seminar_id)
        params.extend([time.time(), seminar_id])
        self._conn.execute(
            f"UPDATE seminar_sessions SET {', '.join(updates)}, updated_at = ? WHERE seminar_id = ?",
            params,
        )
        self._conn.commit()
        return self.get_seminar(seminar_id)

    def close(self) -> None:
        try:
            self._conn.close()
        except Exception:
            pass


# ---------------------------------------------------------------------------
# CORS middleware
# ---------------------------------------------------------------------------

_CORS_HEADERS = {
    "Access-Control-Allow-Methods": "GET, POST, DELETE, OPTIONS",
    "Access-Control-Allow-Headers": "Authorization, Content-Type, Idempotency-Key",
}


if AIOHTTP_AVAILABLE:
    @web.middleware
    async def cors_middleware(request, handler):
        """Add CORS headers for explicitly allowed origins; handle OPTIONS preflight."""
        adapter = request.app.get("api_server_adapter")
        origin = request.headers.get("Origin", "")
        cors_headers = None
        if adapter is not None:
            if not adapter._origin_allowed(origin):
                return web.Response(status=403)
            cors_headers = adapter._cors_headers_for_origin(origin)

        if request.method == "OPTIONS":
            if cors_headers is None:
                return web.Response(status=403)
            return web.Response(status=200, headers=cors_headers)

        response = await handler(request)
        if cors_headers is not None:
            response.headers.update(cors_headers)
        return response
else:
    cors_middleware = None  # type: ignore[assignment]


def _openai_error(message: str, err_type: str = "invalid_request_error", param: str = None, code: str = None) -> Dict[str, Any]:
    """OpenAI-style error envelope."""
    return {
        "error": {
            "message": message,
            "type": err_type,
            "param": param,
            "code": code,
        }
    }


if AIOHTTP_AVAILABLE:
    @web.middleware
    async def body_limit_middleware(request, handler):
        """Reject overly large request bodies early based on Content-Length."""
        if request.method in ("POST", "PUT", "PATCH"):
            cl = request.headers.get("Content-Length")
            if cl is not None:
                try:
                    if int(cl) > MAX_REQUEST_BYTES:
                        return web.json_response(_openai_error("Request body too large.", code="body_too_large"), status=413)
                except ValueError:
                    return web.json_response(_openai_error("Invalid Content-Length header.", code="invalid_content_length"), status=400)
        return await handler(request)
else:
    body_limit_middleware = None  # type: ignore[assignment]

_SECURITY_HEADERS = {
    "X-Content-Type-Options": "nosniff",
    "Referrer-Policy": "no-referrer",
}


if AIOHTTP_AVAILABLE:
    @web.middleware
    async def security_headers_middleware(request, handler):
        """Add security headers to all responses (including errors)."""
        response = await handler(request)
        for k, v in _SECURITY_HEADERS.items():
            response.headers.setdefault(k, v)
        return response
else:
    security_headers_middleware = None  # type: ignore[assignment]


class _IdempotencyCache:
    """In-memory idempotency cache with TTL and basic LRU semantics."""
    def __init__(self, max_items: int = 1000, ttl_seconds: int = 300):
        from collections import OrderedDict
        self._store = OrderedDict()
        self._ttl = ttl_seconds
        self._max = max_items

    def _purge(self):
        import time as _t
        now = _t.time()
        expired = [k for k, v in self._store.items() if now - v["ts"] > self._ttl]
        for k in expired:
            self._store.pop(k, None)
        while len(self._store) > self._max:
            self._store.popitem(last=False)

    async def get_or_set(self, key: str, fingerprint: str, compute_coro):
        self._purge()
        item = self._store.get(key)
        if item and item["fp"] == fingerprint:
            return item["resp"]
        resp = await compute_coro()
        import time as _t
        self._store[key] = {"resp": resp, "fp": fingerprint, "ts": _t.time()}
        self._purge()
        return resp


_idem_cache = _IdempotencyCache()


def _make_request_fingerprint(body: Dict[str, Any], keys: List[str]) -> str:
    from hashlib import sha256
    subset = {k: body.get(k) for k in keys}
    return sha256(repr(subset).encode("utf-8")).hexdigest()


class APIServerAdapter(BasePlatformAdapter):
    """
    OpenAI-compatible HTTP API server adapter.

    Runs an aiohttp web server that accepts OpenAI-format requests
    and routes them through hermes-agent's AIAgent.
    """

    def __init__(self, config: PlatformConfig):
        super().__init__(config, Platform.API_SERVER)
        extra = config.extra or {}
        self._host: str = extra.get("host", os.getenv("API_SERVER_HOST", DEFAULT_HOST))
        self._port: int = int(extra.get("port", os.getenv("API_SERVER_PORT", str(DEFAULT_PORT))))
        self._api_key: str = extra.get("key", os.getenv("API_SERVER_KEY", ""))
        self._cors_origins: tuple[str, ...] = self._parse_cors_origins(
            extra.get("cors_origins", os.getenv("API_SERVER_CORS_ORIGINS", "")),
        )
        self._app: Optional["web.Application"] = None
        self._runner: Optional["web.AppRunner"] = None
        self._site: Optional["web.TCPSite"] = None
        self._response_store = ResponseStore()
        self._discussion_store = DiscussionStore()

    @staticmethod
    def _parse_cors_origins(value: Any) -> tuple[str, ...]:
        """Normalize configured CORS origins into a stable tuple."""
        if not value:
            return ()

        if isinstance(value, str):
            items = value.split(",")
        elif isinstance(value, (list, tuple, set)):
            items = value
        else:
            items = [str(value)]

        return tuple(str(item).strip() for item in items if str(item).strip())

    def _cors_headers_for_origin(self, origin: str) -> Optional[Dict[str, str]]:
        """Return CORS headers for an allowed browser origin."""
        if not origin or not self._cors_origins:
            return None

        if "*" in self._cors_origins:
            headers = dict(_CORS_HEADERS)
            headers["Access-Control-Allow-Origin"] = "*"
            headers["Access-Control-Max-Age"] = "600"
            return headers

        if origin not in self._cors_origins:
            return None

        headers = dict(_CORS_HEADERS)
        headers["Access-Control-Allow-Origin"] = origin
        headers["Vary"] = "Origin"
        headers["Access-Control-Max-Age"] = "600"
        return headers

    def _origin_allowed(self, origin: str) -> bool:
        """Allow non-browser clients and explicitly configured browser origins."""
        if not origin:
            return True

        if not self._cors_origins:
            return False

        return "*" in self._cors_origins or origin in self._cors_origins

    # ------------------------------------------------------------------
    # Auth helper
    # ------------------------------------------------------------------

    def _check_auth(self, request: "web.Request") -> Optional["web.Response"]:
        """
        Validate Bearer token from Authorization header.

        Returns None if auth is OK, or a 401 web.Response on failure.
        If no API key is configured, all requests are allowed.
        """
        if not self._api_key:
            return None  # No key configured — allow all (local-only use)

        auth_header = request.headers.get("Authorization", "")
        if auth_header.startswith("Bearer "):
            token = auth_header[7:].strip()
            if token == self._api_key:
                return None  # Auth OK

        return web.json_response(
            {"error": {"message": "Invalid API key", "type": "invalid_request_error", "code": "invalid_api_key"}},
            status=401,
        )

    # ------------------------------------------------------------------
    # Agent creation helper
    # ------------------------------------------------------------------

    def _create_agent(
        self,
        ephemeral_system_prompt: Optional[str] = None,
        session_id: Optional[str] = None,
        stream_delta_callback=None,
        enabled_toolsets_override: Optional[List[str]] = None,
        provider_override: Optional[str] = None,
        model_override: Optional[str] = None,
        base_url_override: Optional[str] = None,
    ) -> Any:
        """
        Create an AIAgent instance using the gateway's runtime config.

        Uses _resolve_runtime_agent_kwargs() to pick up model, api_key,
        base_url, etc. from config.yaml / env vars.  Toolsets are resolved
        from config.yaml platform_toolsets.api_server (same as all other
        gateway platforms), falling back to the hermes-api-server default.
        """
        from run_agent import AIAgent
        from gateway.run import _resolve_runtime_agent_kwargs, _resolve_gateway_model, _load_gateway_config
        from hermes_cli.tools_config import _get_platform_tools

        runtime_kwargs = _resolve_runtime_agent_kwargs()
        model = _resolve_gateway_model()
        if provider_override:
            runtime_kwargs["provider"] = provider_override
        if base_url_override:
            runtime_kwargs["base_url"] = base_url_override
        if model_override:
            model = model_override

        user_config = _load_gateway_config()
        enabled_toolsets = sorted(_get_platform_tools(user_config, "api_server"))
        if enabled_toolsets_override is not None:
            enabled_toolsets = list(enabled_toolsets_override)

        max_iterations = int(os.getenv("HERMES_MAX_ITERATIONS", "90"))

        agent = AIAgent(
            model=model,
            **runtime_kwargs,
            max_iterations=max_iterations,
            quiet_mode=True,
            verbose_logging=False,
            ephemeral_system_prompt=ephemeral_system_prompt or None,
            enabled_toolsets=enabled_toolsets,
            session_id=session_id,
            platform="api_server",
            stream_delta_callback=stream_delta_callback,
        )
        return agent

    # ------------------------------------------------------------------
    # HTTP Handlers
    # ------------------------------------------------------------------

    async def _handle_health(self, request: "web.Request") -> "web.Response":
        """GET /health — simple health check."""
        return web.json_response({"status": "ok", "platform": "hermes-agent"})

    async def _handle_models(self, request: "web.Request") -> "web.Response":
        """GET /v1/models — return hermes-agent as an available model."""
        auth_err=self._check_auth(request)
        if auth_err:
            return auth_err

        return web.json_response({
            "object": "list",
            "data": [
                {
                    "id": "hermes-agent",
                    "object": "model",
                    "created": int(time.time()),
                    "owned_by": "hermes",
                    "permission": [],
                    "root": "hermes-agent",
                    "parent": None,
                }
            ],
        })

    async def _handle_forum_page(self, request: "web.Request") -> "web.Response":
        """GET /forum — serve the lightweight operator UI for the discussion forum."""
        forum_path = Path(__file__).resolve().parents[1] / "static" / "forum.html"
        if not forum_path.exists():
            return web.Response(status=404, text="Forum UI not found")
        return web.FileResponse(forum_path)

    async def _handle_chat_completions(self, request: "web.Request") -> "web.Response":
        """POST /v1/chat/completions — OpenAI Chat Completions format."""
        auth_err = self._check_auth(request)
        if auth_err:
            return auth_err

        # Parse request body
        try:
            body = await request.json()
        except (json.JSONDecodeError, Exception):
            return web.json_response(_openai_error("Invalid JSON in request body"), status=400)

        messages = body.get("messages")
        if not messages or not isinstance(messages, list):
            return web.json_response(
                {"error": {"message": "Missing or invalid 'messages' field", "type": "invalid_request_error"}},
                status=400,
            )

        stream = body.get("stream", False)

        # Extract system message (becomes ephemeral system prompt layered ON TOP of core)
        system_prompt = None
        conversation_messages: List[Dict[str, str]] = []

        for msg in messages:
            role = msg.get("role", "")
            content = msg.get("content", "")
            if role == "system":
                # Accumulate system messages
                if system_prompt is None:
                    system_prompt = content
                else:
                    system_prompt = system_prompt + "\n" + content
            elif role in ("user", "assistant"):
                conversation_messages.append({"role": role, "content": content})

        # Extract the last user message as the primary input
        user_message = ""
        history = []
        if conversation_messages:
            user_message = conversation_messages[-1].get("content", "")
            history = conversation_messages[:-1]

        if not user_message:
            return web.json_response(
                {"error": {"message": "No user message found in messages", "type": "invalid_request_error"}},
                status=400,
            )

        session_id = str(uuid.uuid4())
        completion_id = f"chatcmpl-{uuid.uuid4().hex[:29]}"
        model_name = body.get("model", "hermes-agent")
        created = int(time.time())

        if stream:
            import queue as _q
            _stream_q: _q.Queue = _q.Queue()

            def _on_delta(delta):
                # Filter out None — the agent fires stream_delta_callback(None)
                # to signal the CLI display to close its response box before
                # tool execution, but the SSE writer uses None as end-of-stream
                # sentinel.  Forwarding it would prematurely close the HTTP
                # response, causing Open WebUI (and similar frontends) to miss
                # the final answer after tool calls.  The SSE loop detects
                # completion via agent_task.done() instead.
                if delta is not None:
                    _stream_q.put(delta)

            # Start agent in background.  agent_ref is a mutable container
            # so the SSE writer can interrupt the agent on client disconnect.
            agent_ref = [None]
            agent_task = asyncio.ensure_future(self._run_agent(
                user_message=user_message,
                conversation_history=history,
                ephemeral_system_prompt=system_prompt,
                session_id=session_id,
                stream_delta_callback=_on_delta,
                agent_ref=agent_ref,
            ))

            return await self._write_sse_chat_completion(
                request, completion_id, model_name, created, _stream_q,
                agent_task, agent_ref,
            )

        # Non-streaming: run the agent (with optional Idempotency-Key)
        async def _compute_completion():
            return await self._run_agent(
                user_message=user_message,
                conversation_history=history,
                ephemeral_system_prompt=system_prompt,
                session_id=session_id,
            )

        idempotency_key = request.headers.get("Idempotency-Key")
        if idempotency_key:
            fp = _make_request_fingerprint(body, keys=["model", "messages", "tools", "tool_choice", "stream"])
            try:
                result, usage = await _idem_cache.get_or_set(idempotency_key, fp, _compute_completion)
            except Exception as e:
                logger.error("Error running agent for chat completions: %s", e, exc_info=True)
                return web.json_response(
                    _openai_error(f"Internal server error: {e}", err_type="server_error"),
                    status=500,
                )
        else:
            try:
                result, usage = await _compute_completion()
            except Exception as e:
                logger.error("Error running agent for chat completions: %s", e, exc_info=True)
                return web.json_response(
                    _openai_error(f"Internal server error: {e}", err_type="server_error"),
                    status=500,
                )

        final_response = result.get("final_response", "")
        if not final_response:
            final_response = result.get("error", "(No response generated)")

        response_data = {
            "id": completion_id,
            "object": "chat.completion",
            "created": created,
            "model": model_name,
            "choices": [
                {
                    "index": 0,
                    "message": {
                        "role": "assistant",
                        "content": final_response,
                    },
                    "finish_reason": "stop",
                }
            ],
            "usage": {
                "prompt_tokens": usage.get("input_tokens", 0),
                "completion_tokens": usage.get("output_tokens", 0),
                "total_tokens": usage.get("total_tokens", 0),
            },
        }

        return web.json_response(response_data)

    async def _write_sse_chat_completion(
        self, request: "web.Request", completion_id: str, model: str,
        created: int, stream_q, agent_task, agent_ref=None,
    ) -> "web.StreamResponse":
        """Write real streaming SSE from agent's stream_delta_callback queue.

        If the client disconnects mid-stream (network drop, browser tab close),
        the agent is interrupted via ``agent.interrupt()`` so it stops making
        LLM API calls, and the asyncio task wrapper is cancelled.
        """
        import queue as _q

        sse_headers = {"Content-Type": "text/event-stream", "Cache-Control": "no-cache"}
        # CORS middleware can't inject headers into StreamResponse after
        # prepare() flushes them, so resolve CORS headers up front.
        origin = request.headers.get("Origin", "")
        cors = self._cors_headers_for_origin(origin) if origin else None
        if cors:
            sse_headers.update(cors)
        response = web.StreamResponse(status=200, headers=sse_headers)
        await response.prepare(request)

        try:
            # Role chunk
            role_chunk = {
                "id": completion_id, "object": "chat.completion.chunk",
                "created": created, "model": model,
                "choices": [{"index": 0, "delta": {"role": "assistant"}, "finish_reason": None}],
            }
            await response.write(f"data: {json.dumps(role_chunk)}\n\n".encode())

            # Stream content chunks as they arrive from the agent
            loop = asyncio.get_event_loop()
            while True:
                try:
                    delta = await loop.run_in_executor(None, lambda: stream_q.get(timeout=0.5))
                except _q.Empty:
                    if agent_task.done():
                        # Drain any remaining items
                        while True:
                            try:
                                delta = stream_q.get_nowait()
                                if delta is None:
                                    break
                                content_chunk = {
                                    "id": completion_id, "object": "chat.completion.chunk",
                                    "created": created, "model": model,
                                    "choices": [{"index": 0, "delta": {"content": delta}, "finish_reason": None}],
                                }
                                await response.write(f"data: {json.dumps(content_chunk)}\n\n".encode())
                            except _q.Empty:
                                break
                        break
                    continue

                if delta is None:  # End of stream sentinel
                    break

                content_chunk = {
                    "id": completion_id, "object": "chat.completion.chunk",
                    "created": created, "model": model,
                    "choices": [{"index": 0, "delta": {"content": delta}, "finish_reason": None}],
                }
                await response.write(f"data: {json.dumps(content_chunk)}\n\n".encode())

            # Get usage from completed agent
            usage = {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0}
            try:
                result, agent_usage = await agent_task
                usage = agent_usage or usage
            except Exception:
                pass

            # Finish chunk
            finish_chunk = {
                "id": completion_id, "object": "chat.completion.chunk",
                "created": created, "model": model,
                "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                "usage": {
                    "prompt_tokens": usage.get("input_tokens", 0),
                    "completion_tokens": usage.get("output_tokens", 0),
                    "total_tokens": usage.get("total_tokens", 0),
                },
            }
            await response.write(f"data: {json.dumps(finish_chunk)}\n\n".encode())
            await response.write(b"data: [DONE]\n\n")
        except (ConnectionResetError, ConnectionAbortedError, BrokenPipeError, OSError):
            # Client disconnected mid-stream.  Interrupt the agent so it
            # stops making LLM API calls at the next loop iteration, then
            # cancel the asyncio task wrapper.
            agent = agent_ref[0] if agent_ref else None
            if agent is not None:
                try:
                    agent.interrupt("SSE client disconnected")
                except Exception:
                    pass
            if not agent_task.done():
                agent_task.cancel()
                try:
                    await agent_task
                except (asyncio.CancelledError, Exception):
                    pass
            logger.info("SSE client disconnected; interrupted agent task %s", completion_id)

        return response

    async def _handle_responses(self, request: "web.Request") -> "web.Response":
        """POST /v1/responses — OpenAI Responses API format."""
        auth_err = self._check_auth(request)
        if auth_err:
            return auth_err

        # Parse request body
        try:
            body = await request.json()
        except (json.JSONDecodeError, Exception):
            return web.json_response(
                {"error": {"message": "Invalid JSON in request body", "type": "invalid_request_error"}},
                status=400,
            )

        raw_input = body.get("input")
        if raw_input is None:
            return web.json_response(_openai_error("Missing 'input' field"), status=400)

        instructions = body.get("instructions")
        previous_response_id = body.get("previous_response_id")
        conversation = body.get("conversation")
        store = body.get("store", True)

        # conversation and previous_response_id are mutually exclusive
        if conversation and previous_response_id:
            return web.json_response(_openai_error("Cannot use both 'conversation' and 'previous_response_id'"), status=400)

        # Resolve conversation name to latest response_id
        if conversation:
            previous_response_id = self._response_store.get_conversation(conversation)
            # No error if conversation doesn't exist yet — it's a new conversation

        # Normalize input to message list
        input_messages: List[Dict[str, str]] = []
        if isinstance(raw_input, str):
            input_messages = [{"role": "user", "content": raw_input}]
        elif isinstance(raw_input, list):
            for item in raw_input:
                if isinstance(item, str):
                    input_messages.append({"role": "user", "content": item})
                elif isinstance(item, dict):
                    role = item.get("role", "user")
                    content = item.get("content", "")
                    # Handle content that may be a list of content parts
                    if isinstance(content, list):
                        text_parts = []
                        for part in content:
                            if isinstance(part, dict) and part.get("type") == "input_text":
                                text_parts.append(part.get("text", ""))
                            elif isinstance(part, dict) and part.get("type") == "output_text":
                                text_parts.append(part.get("text", ""))
                            elif isinstance(part, str):
                                text_parts.append(part)
                        content = "\n".join(text_parts)
                    input_messages.append({"role": role, "content": content})
        else:
            return web.json_response(_openai_error("'input' must be a string or array"), status=400)

        # Reconstruct conversation history from previous_response_id
        conversation_history: List[Dict[str, str]] = []
        if previous_response_id:
            stored = self._response_store.get(previous_response_id)
            if stored is None:
                return web.json_response(_openai_error(f"Previous response not found: {previous_response_id}"), status=404)
            conversation_history = list(stored.get("conversation_history", []))
            # If no instructions provided, carry forward from previous
            if instructions is None:
                instructions = stored.get("instructions")

        # Append new input messages to history (all but the last become history)
        for msg in input_messages[:-1]:
            conversation_history.append(msg)

        # Last input message is the user_message
        user_message = input_messages[-1].get("content", "") if input_messages else ""
        if not user_message:
            return web.json_response(_openai_error("No user message found in input"), status=400)

        # Truncation support
        if body.get("truncation") == "auto" and len(conversation_history) > 100:
            conversation_history = conversation_history[-100:]

        # Run the agent (with Idempotency-Key support)
        session_id = str(uuid.uuid4())

        async def _compute_response():
            return await self._run_agent(
                user_message=user_message,
                conversation_history=conversation_history,
                ephemeral_system_prompt=instructions,
                session_id=session_id,
            )

        idempotency_key = request.headers.get("Idempotency-Key")
        if idempotency_key:
            fp = _make_request_fingerprint(
                body,
                keys=["input", "instructions", "previous_response_id", "conversation", "model", "tools"],
            )
            try:
                result, usage = await _idem_cache.get_or_set(idempotency_key, fp, _compute_response)
            except Exception as e:
                logger.error("Error running agent for responses: %s", e, exc_info=True)
                return web.json_response(
                    _openai_error(f"Internal server error: {e}", err_type="server_error"),
                    status=500,
                )
        else:
            try:
                result, usage = await _compute_response()
            except Exception as e:
                logger.error("Error running agent for responses: %s", e, exc_info=True)
                return web.json_response(
                    _openai_error(f"Internal server error: {e}", err_type="server_error"),
                    status=500,
                )

        final_response = result.get("final_response", "")
        if not final_response:
            final_response = result.get("error", "(No response generated)")

        response_id = f"resp_{uuid.uuid4().hex[:28]}"
        created_at = int(time.time())

        # Build the full conversation history for storage
        # (includes tool calls from the agent run)
        full_history = list(conversation_history)
        full_history.append({"role": "user", "content": user_message})
        # Add agent's internal messages if available
        agent_messages = result.get("messages", [])
        if agent_messages:
            full_history.extend(agent_messages)
        else:
            full_history.append({"role": "assistant", "content": final_response})

        # Build output items (includes tool calls + final message)
        output_items = self._extract_output_items(result)

        response_data = {
            "id": response_id,
            "object": "response",
            "status": "completed",
            "created_at": created_at,
            "model": body.get("model", "hermes-agent"),
            "output": output_items,
            "usage": {
                "input_tokens": usage.get("input_tokens", 0),
                "output_tokens": usage.get("output_tokens", 0),
                "total_tokens": usage.get("total_tokens", 0),
            },
        }

        # Store the complete response object for future chaining / GET retrieval
        if store:
            self._response_store.put(response_id, {
                "response": response_data,
                "conversation_history": full_history,
                "instructions": instructions,
            })
            # Update conversation mapping so the next request with the same
            # conversation name automatically chains to this response
            if conversation:
                self._response_store.set_conversation(conversation, response_id)

        return web.json_response(response_data)

    # ------------------------------------------------------------------
    # GET / DELETE response endpoints
    # ------------------------------------------------------------------

    async def _handle_get_response(self, request: "web.Request") -> "web.Response":
        """GET /v1/responses/{response_id} — retrieve a stored response."""
        auth_err = self._check_auth(request)
        if auth_err:
            return auth_err

        response_id = request.match_info["response_id"]
        stored = self._response_store.get(response_id)
        if stored is None:
            return web.json_response(_openai_error(f"Response not found: {response_id}"), status=404)

        return web.json_response(stored["response"])

    async def _handle_delete_response(self, request: "web.Request") -> "web.Response":
        """DELETE /v1/responses/{response_id} — delete a stored response."""
        auth_err = self._check_auth(request)
        if auth_err:
            return auth_err

        response_id = request.match_info["response_id"]
        deleted = self._response_store.delete(response_id)
        if not deleted:
            return web.json_response(_openai_error(f"Response not found: {response_id}"), status=404)

        return web.json_response({
            "id": response_id,
            "object": "response",
            "deleted": True,
        })

    # ------------------------------------------------------------------
    # Cron jobs API
    # ------------------------------------------------------------------

    # Check cron module availability once (not per-request)
    _CRON_AVAILABLE = False
    try:
        from cron.jobs import (
            list_jobs as _cron_list,
            get_job as _cron_get,
            create_job as _cron_create,
            update_job as _cron_update,
            remove_job as _cron_remove,
            pause_job as _cron_pause,
            resume_job as _cron_resume,
            trigger_job as _cron_trigger,
        )
        _CRON_AVAILABLE = True
    except ImportError:
        pass

    _JOB_ID_RE = __import__("re").compile(r"[a-f0-9]{12}")
    _THREAD_ID_RE = __import__("re").compile(r"[a-f0-9]{12}")
    _POST_ID_RE = __import__("re").compile(r"[a-f0-9]{12}")
    # Allowed fields for update — prevents clients injecting arbitrary keys
    _UPDATE_ALLOWED_FIELDS = {"name", "schedule", "prompt", "deliver", "skills", "skill", "repeat", "enabled"}
    _MAX_NAME_LENGTH = 200
    _MAX_PROMPT_LENGTH = 5000
    _MAX_THREAD_TITLE_LENGTH = 200
    _MAX_POST_CONTENT_LENGTH = 8000
    _ALLOWED_THREAD_STATUSES = {"open", "decided", "closed"}
    _ALLOWED_POST_TYPES = {"proposal", "critique", "evidence", "decision", "note"}
    _SEMINAR_ID_RE = __import__("re").compile(r"[a-f0-9]{12}")

    def _default_seminar_participants(self) -> List[Dict[str, Any]]:
        return [
            {"agent_id": "product-strategist", "display_name": "Product Strategist", "role": "product"},
            {"agent_id": "game-systems", "display_name": "Game Systems Designer", "role": "systems"},
            {"agent_id": "full-stack-engineer", "display_name": "Full-Stack Engineer", "role": "engineering"},
            {"agent_id": "ux-pragmatist", "display_name": "UX Pragmatist", "role": "ux"},
        ]

    def _check_jobs_available(self) -> Optional["web.Response"]:
        """Return error response if cron module isn't available."""
        if not self._CRON_AVAILABLE:
            return web.json_response(
                {"error": "Cron module not available"}, status=501,
            )
        return None

    def _check_job_id(self, request: "web.Request") -> tuple:
        """Validate and extract job_id. Returns (job_id, error_response)."""
        job_id = request.match_info["job_id"]
        if not self._JOB_ID_RE.fullmatch(job_id):
            return job_id, web.json_response(
                {"error": "Invalid job ID format"}, status=400,
            )
        return job_id, None

    def _check_thread_id(self, request: "web.Request") -> tuple:
        """Validate and extract thread_id. Returns (thread_id, error_response)."""
        thread_id = request.match_info["thread_id"]
        if not self._THREAD_ID_RE.fullmatch(thread_id):
            return thread_id, web.json_response({"error": "Invalid thread ID format"}, status=400)
        return thread_id, None

    def _check_seminar_id(self, request: "web.Request") -> tuple:
        """Validate and extract seminar_id. Returns (seminar_id, error_response)."""
        seminar_id = request.match_info["seminar_id"]
        if not self._SEMINAR_ID_RE.fullmatch(seminar_id):
            return seminar_id, web.json_response({"error": "Invalid seminar ID format"}, status=400)
        return seminar_id, None

    def _seminar_transcript(self, posts: List[Dict[str, Any]], limit: int = 10) -> str:
        trimmed = posts[-limit:]
        lines = []
        for post in trimmed:
            author = post.get("author_name") or post.get("author_type") or "speaker"
            role = post.get("post_type") or "note"
            content = str(post.get("content") or "").strip()
            lines.append(f"[{role}] {author}: {content}")
        return "\n\n".join(lines) if lines else "No discussion yet."

    def _participant_runtime_overrides(self, participant: Optional[Dict[str, Any]]) -> Dict[str, Optional[str]]:
        if not participant:
            return {"provider_override": None, "model_override": None, "base_url_override": None}
        profile = (participant.get("model_profile") or "").strip().lower()
        provider = participant.get("provider")
        model = participant.get("model")
        base_url = participant.get("base_url")
        if profile == "fast":
            provider = provider or "minimax"
            model = model or "MiniMax-M2.7-highspeed"
            base_url = base_url or "https://api.minimax.io/v1"
        elif profile == "deep":
            provider = provider or "openai-codex"
            model = model or "gpt-5.4"
        elif profile == "local":
            provider = provider or "openai-compatible"
            base_url = base_url or "http://10.0.0.1:8082/v1"
            model = model or "thurin-27b"
        return {
            "provider_override": provider,
            "model_override": model,
            "base_url_override": base_url,
        }

    def _pick_speaker(self, seminar: Dict[str, Any], participants: List[Dict[str, Any]], requested_speaker_id: Optional[str] = None) -> tuple[Optional[Dict[str, Any]], Optional[str], int]:
        if not participants:
            return None, None, seminar.get("round_index", 0)
        if requested_speaker_id:
            speaker = next((p for p in participants if p.get("agent_id") == requested_speaker_id), None)
            if speaker is not None:
                idx = participants.index(speaker)
                next_idx = (idx + 1) % len(participants)
                round_index = seminar.get("round_index", 0) + (1 if next_idx == 0 else 0)
                return speaker, participants[next_idx].get("agent_id"), round_index
        current_id = seminar.get("current_speaker_id")
        speaker = next((p for p in participants if p.get("agent_id") == current_id), None) or participants[0]
        idx = participants.index(speaker)
        next_idx = (idx + 1) % len(participants)
        round_index = seminar.get("round_index", 0) + (1 if next_idx == 0 and seminar.get("turn_index", 0) > 0 else 0)
        return speaker, participants[next_idx].get("agent_id"), round_index

    async def _generate_seminar_text(self, role_name: str, role_brief: str, prompt: str, participant: Optional[Dict[str, Any]] = None) -> str:
        system_prompt = (
            f"You are {role_name}. {role_brief}\n"
            "You are participating in a serious Socratic product and engineering seminar. "
            "Be direct, concrete, and concise. Do not mention being an AI. Do not use tools. "
            "Write in plain text without markdown bullets unless absolutely necessary."
        )
        runtime_overrides = self._participant_runtime_overrides(participant)
        result, _usage = await self._run_agent(
            user_message=prompt,
            conversation_history=[],
            ephemeral_system_prompt=system_prompt,
            session_id=f"seminar-{uuid.uuid4().hex[:12]}",
            enabled_toolsets_override=[],
            **runtime_overrides,
        )
        final = str(result.get("final_response") or result.get("error") or "").strip()
        lowered = final.lower()
        if (not final) or lowered.startswith("error") or "401" in lowered or "no cookie auth credentials found" in lowered:
            role_key = role_name.lower()
            if "research" in role_key:
                return (
                    "Problem frame: the team needs one shared baseline before debating implementation.\n\n"
                    "Constraints: v1 has to stay legible, shippable, and grounded in a real user loop.\n\n"
                    "Viable approaches: smallest competitive core loop first, richer systems depth first, or frictionless social onboarding first.\n\n"
                    "Key tensions: speed vs depth, multiplayer ambition vs simplicity, and product clarity vs feature breadth.\n\n"
                    "Best opening questions: what proves value fastest, what can wait, and which tradeoff is most dangerous to get wrong early?"
                )
            if "moderator" in role_key:
                return (
                    "Emerging agreement: the room is converging on starting with the smallest legible multiplayer core.\n\n"
                    "Active disagreements: how much systems depth belongs in v1 and how much onboarding/social polish has to ship on day one.\n\n"
                    "What still needs evidence: retention assumptions, onboarding friction, and whether richer mechanics materially improve the first-session experience.\n\n"
                    "Best next move: prototype the thinnest competitive loop that still feels like Roll Cube, then pressure-test comprehension and replay desire."
                )
            return (
                f"From {role_name}'s angle, the safest move is to keep the first release narrow, prove the core loop quickly, "
                "and avoid dragging too much speculative depth into v1. The main thing worth arguing about is which tradeoff buys the most learning per week."
            )
        return final

    def _seed_debate_thread(self, thread_id: str, question: str, participants: List[Dict[str, Any]]) -> tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
        """Attach debate participants and seed planner/critic/judge starter posts."""
        created_participants = self._discussion_store.add_participants(thread_id, participants)
        seeded_posts: List[Dict[str, Any]] = []
        moderator = self._discussion_store.create_post(
            thread_id,
            "note",
            "system",
            "forum",
            f"Debate bootstrap: {question}",
        )
        if moderator:
            seeded_posts.append(moderator)
        for participant in created_participants:
            role = participant.get("role") or "participant"
            display_name = participant.get("display_name") or participant.get("agent_id") or "agent"
            if role == "planner":
                prompt = f"{display_name}: propose the best approach to: {question}"
                post_type = "proposal"
            elif role == "critic":
                prompt = f"{display_name}: attack weak assumptions and risks in the current plan for: {question}"
                post_type = "critique"
            elif role == "judge":
                prompt = f"{display_name}: synthesize the final decision criteria for: {question}"
                post_type = "note"
            else:
                prompt = f"{display_name}: contribute your perspective on: {question}"
                post_type = "note"
            post = self._discussion_store.create_post(thread_id, post_type, "system", display_name, prompt)
            if post:
                seeded_posts.append(post)
        return self._discussion_store.list_participants(thread_id), seeded_posts

    async def _handle_list_threads(self, request: "web.Request") -> "web.Response":
        """GET /api/forum/threads — list discussion threads."""
        auth_err=self._check_auth(request)
        if auth_err:
            return auth_err
        try:
            return web.json_response({"threads": self._discussion_store.list_threads()})
        except Exception as e:
            return web.json_response({"error": str(e)}, status=500)

    async def _handle_create_thread(self, request: "web.Request") -> "web.Response":
        """POST /api/forum/threads — create a new discussion thread."""
        auth_err=self._check_auth(request)
        if auth_err:
            return auth_err
        try:
            body = await request.json()
        except (json.JSONDecodeError, Exception):
            return web.json_response({"error": "Invalid JSON in request body"}, status=400)

        title = str(body.get("title") or "").strip()
        creator_type = str(body.get("creator_type") or "operator").strip() or "operator"
        creator_name = str(body.get("creator_name") or "").strip()
        initial_content = str(body.get("content") or "").strip()
        participants = body.get("participants") or []
        question = str(body.get("question") or "").strip()

        if not title:
            return web.json_response({"error": "Title is required"}, status=400)
        if len(title) > self._MAX_THREAD_TITLE_LENGTH:
            return web.json_response({"error": f"Title must be ≤ {self._MAX_THREAD_TITLE_LENGTH} characters"}, status=400)
        if initial_content and len(initial_content) > self._MAX_POST_CONTENT_LENGTH:
            return web.json_response({"error": f"Content must be ≤ {self._MAX_POST_CONTENT_LENGTH} characters"}, status=400)
        if question and len(question) > self._MAX_POST_CONTENT_LENGTH:
            return web.json_response({"error": f"Question must be ≤ {self._MAX_POST_CONTENT_LENGTH} characters"}, status=400)

        try:
            thread = self._discussion_store.create_thread(title, creator_type, creator_name)
            participant_list = participants if isinstance(participants, list) else []
            created_participants = []
            post = None
            seeded_posts = []
            if initial_content:
                post = self._discussion_store.create_post(
                    thread["thread_id"],
                    "proposal",
                    creator_type,
                    creator_name,
                    initial_content,
                )
            if question:
                created_participants, seeded_posts = self._seed_debate_thread(
                    thread["thread_id"],
                    question,
                    participant_list,
                )
            elif participant_list:
                created_participants = self._discussion_store.add_participants(thread["thread_id"], participant_list)
            payload = {"thread": self._discussion_store.get_thread(thread["thread_id"]), "participants": created_participants}
            if post is not None:
                payload["post"] = post
            if seeded_posts:
                payload["posts"] = seeded_posts
            return web.json_response(payload, status=201)
        except Exception as e:
            return web.json_response({"error": str(e)}, status=500)

    async def _handle_get_thread(self, request: "web.Request") -> "web.Response":
        """GET /api/forum/threads/{thread_id} — fetch a thread and its posts."""
        auth_err=self._check_auth(request)
        if auth_err:
            return auth_err
        thread_id, id_err = self._check_thread_id(request)
        if id_err:
            return id_err
        try:
            thread = self._discussion_store.get_thread(thread_id)
            if not thread:
                return web.json_response({"error": "Thread not found"}, status=404)
            posts = self._discussion_store.list_posts(thread_id)
            participants = self._discussion_store.list_participants(thread_id)
            return web.json_response({"thread": thread, "posts": posts, "participants": participants})
        except Exception as e:
            return web.json_response({"error": str(e)}, status=500)

    async def _handle_create_post(self, request: "web.Request") -> "web.Response":
        """POST /api/forum/threads/{thread_id}/posts — add a post to a thread."""
        auth_err=self._check_auth(request)
        if auth_err:
            return auth_err
        thread_id, id_err = self._check_thread_id(request)
        if id_err:
            return id_err
        try:
            body = await request.json()
        except (json.JSONDecodeError, Exception):
            return web.json_response({"error": "Invalid JSON in request body"}, status=400)

        content = str(body.get("content") or "").strip()
        post_type = str(body.get("post_type") or "note").strip().lower() or "note"
        author_type = str(body.get("author_type") or "agent").strip() or "agent"
        author_name = str(body.get("author_name") or "").strip()

        if not content:
            return web.json_response({"error": "Content is required"}, status=400)
        if len(content) > self._MAX_POST_CONTENT_LENGTH:
            return web.json_response({"error": f"Content must be ≤ {self._MAX_POST_CONTENT_LENGTH} characters"}, status=400)
        if post_type not in self._ALLOWED_POST_TYPES:
            return web.json_response({"error": "Invalid post_type"}, status=400)

        try:
            post = self._discussion_store.create_post(thread_id, post_type, author_type, author_name, content)
            if not post:
                return web.json_response({"error": "Thread not found"}, status=404)
            return web.json_response({"post": post}, status=201)
        except Exception as e:
            return web.json_response({"error": str(e)}, status=500)

    async def _handle_set_decision(self, request: "web.Request") -> "web.Response":
        """POST /api/forum/threads/{thread_id}/decision — record the thread decision."""
        auth_err=self._check_auth(request)
        if auth_err:
            return auth_err
        thread_id, id_err = self._check_thread_id(request)
        if id_err:
            return id_err
        try:
            body = await request.json()
        except (json.JSONDecodeError, Exception):
            return web.json_response({"error": "Invalid JSON in request body"}, status=400)

        decision = str(body.get("decision") or "").strip()
        if not decision:
            return web.json_response({"error": "Decision is required"}, status=400)
        if len(decision) > self._MAX_POST_CONTENT_LENGTH:
            return web.json_response({"error": f"Decision must be ≤ {self._MAX_POST_CONTENT_LENGTH} characters"}, status=400)

        try:
            thread = self._discussion_store.set_decision(thread_id, decision)
            if not thread:
                return web.json_response({"error": "Thread not found"}, status=404)
            post = self._discussion_store.create_post(thread_id, "decision", "judge", "", decision)
            payload = {"thread": thread}
            if post is not None:
                payload["post"] = post
            return web.json_response(payload)
        except Exception as e:
            return web.json_response({"error": str(e)}, status=500)

    async def _handle_bootstrap_debate(self, request: "web.Request") -> "web.Response":
        """POST /api/forum/threads/{thread_id}/bootstrap — seed participant debate posts."""
        auth_err=self._check_auth(request)
        if auth_err:
            return auth_err
        thread_id, id_err = self._check_thread_id(request)
        if id_err:
            return id_err
        try:
            body = await request.json()
        except (json.JSONDecodeError, Exception):
            return web.json_response({"error": "Invalid JSON in request body"}, status=400)

        question = str(body.get("question") or "").strip()
        participants = body.get("participants") or []
        if not question:
            return web.json_response({"error": "Question is required"}, status=400)
        if len(question) > self._MAX_POST_CONTENT_LENGTH:
            return web.json_response({"error": f"Question must be ≤ {self._MAX_POST_CONTENT_LENGTH} characters"}, status=400)
        if not isinstance(participants, list) or not participants:
            return web.json_response({"error": "Participants list is required"}, status=400)

        try:
            thread = self._discussion_store.get_thread(thread_id)
            if not thread:
                return web.json_response({"error": "Thread not found"}, status=404)
            created_participants, seeded_posts = self._seed_debate_thread(thread_id, question, participants)
            refreshed = self._discussion_store.get_thread(thread_id)
            return web.json_response({
                "thread": refreshed,
                "participants": created_participants,
                "posts": seeded_posts,
            })
        except Exception as e:
            return web.json_response({"error": str(e)}, status=500)

    async def _handle_list_seminars(self, request: "web.Request") -> "web.Response":
        """GET /api/seminars — list seminar sessions."""
        auth_err = self._check_auth(request)
        if auth_err:
            return auth_err
        try:
            return web.json_response({"seminars": self._discussion_store.list_seminars()})
        except Exception as e:
            return web.json_response({"error": str(e)}, status=500)

    async def _handle_create_seminar(self, request: "web.Request") -> "web.Response":
        """POST /api/seminars — create a seminar session."""
        auth_err = self._check_auth(request)
        if auth_err:
            return auth_err
        try:
            body = await request.json()
        except (json.JSONDecodeError, Exception):
            return web.json_response({"error": "Invalid JSON in request body"}, status=400)

        topic = str(body.get("topic") or "").strip()
        concept = str(body.get("concept") or "").strip()
        title = str(body.get("title") or topic or "").strip()
        creator_type = str(body.get("creator_type") or "operator").strip() or "operator"
        creator_name = str(body.get("creator_name") or "").strip()
        moderator_name = str(body.get("moderator_name") or "Moderator").strip() or "Moderator"
        research_analyst_name = str(body.get("research_analyst_name") or "Research Analyst").strip() or "Research Analyst"
        workspace_path = str(body.get("workspace_path") or "").strip()
        reference_notes = str(body.get("reference_notes") or "").strip()
        file_refs = body.get("file_refs") or []
        workflow_refs = body.get("workflow_refs") or []
        if not isinstance(file_refs, list):
            file_refs = []
        if not isinstance(workflow_refs, list):
            workflow_refs = []
        file_refs = [str(item).strip() for item in file_refs if str(item).strip()]
        workflow_refs = [str(item).strip() for item in workflow_refs if str(item).strip()]
        participants = body.get("participants")
        if not isinstance(participants, list) or not participants:
            participants = self._default_seminar_participants()

        if not title:
            return web.json_response({"error": "Title is required"}, status=400)
        if not topic:
            return web.json_response({"error": "Topic is required"}, status=400)
        if not concept:
            return web.json_response({"error": "Concept is required"}, status=400)
        if len(title) > self._MAX_THREAD_TITLE_LENGTH:
            return web.json_response({"error": f"Title must be ≤ {self._MAX_THREAD_TITLE_LENGTH} characters"}, status=400)
        if len(topic) > self._MAX_POST_CONTENT_LENGTH or len(concept) > self._MAX_POST_CONTENT_LENGTH:
            return web.json_response({"error": f"Topic and concept must be ≤ {self._MAX_POST_CONTENT_LENGTH} characters"}, status=400)

        context_blocks = []
        if workspace_path:
            context_blocks.append(f"Workspace path: {workspace_path}")
        if file_refs:
            context_blocks.append("Relevant files:\n- " + "\n- ".join(file_refs))
        if workflow_refs:
            context_blocks.append("Relevant workflows:\n- " + "\n- ".join(workflow_refs))
        if reference_notes:
            context_blocks.append(f"Operator notes: {reference_notes}")
        if context_blocks:
            concept = concept + "\n\nReferenced context:\n" + "\n\n".join(context_blocks)

        try:
            seminar, created_participants = self._discussion_store.create_seminar(
                title=title,
                topic=topic,
                concept=concept,
                creator_type=creator_type,
                creator_name=creator_name,
                participants=participants,
                moderator_name=moderator_name,
                research_analyst_name=research_analyst_name,
            )
            return web.json_response({
                "seminar": seminar,
                "thread": self._discussion_store.get_thread(seminar["thread_id"]),
                "participants": created_participants,
                "posts": self._discussion_store.list_posts(seminar["thread_id"]),
            }, status=201)
        except Exception as e:
            return web.json_response({"error": str(e)}, status=500)

    async def _handle_get_seminar(self, request: "web.Request") -> "web.Response":
        """GET /api/seminars/{seminar_id} — fetch seminar state."""
        auth_err = self._check_auth(request)
        if auth_err:
            return auth_err
        seminar_id, id_err = self._check_seminar_id(request)
        if id_err:
            return id_err
        try:
            seminar = self._discussion_store.get_seminar(seminar_id)
            if not seminar:
                return web.json_response({"error": "Seminar not found"}, status=404)
            thread = self._discussion_store.get_thread(seminar["thread_id"])
            participants = self._discussion_store.list_participants(seminar["thread_id"])
            posts = self._discussion_store.list_posts(seminar["thread_id"])
            return web.json_response({"seminar": seminar, "thread": thread, "participants": participants, "posts": posts})
        except Exception as e:
            return web.json_response({"error": str(e)}, status=500)

    async def _handle_stage_seminar(self, request: "web.Request") -> "web.Response":
        """POST /api/seminars/{seminar_id}/stage — generate research brief and moderator kickoff."""
        auth_err = self._check_auth(request)
        if auth_err:
            return auth_err
        seminar_id, id_err = self._check_seminar_id(request)
        if id_err:
            return id_err
        seminar = self._discussion_store.get_seminar(seminar_id)
        if not seminar:
            return web.json_response({"error": "Seminar not found"}, status=404)
        participants = self._discussion_store.list_participants(seminar["thread_id"])
        roster = ", ".join(f'{p.get("display_name")} ({p.get("role")})' for p in participants) or "No participants yet"
        referenced_context = ""
        if "Referenced context:" in seminar["concept"]:
            referenced_context = seminar["concept"].split("Referenced context:", 1)[1].strip()
        try:
            analyst_participant = {"display_name": seminar["research_analyst_name"], "model_profile": "deep"}
            context_packet = await self._generate_seminar_text(
                seminar["research_analyst_name"],
                "You synthesize background context so the room starts from the same baseline.",
                f"Build a concise seminar prep brief.\n\nTopic: {seminar['topic']}\n\nConcept / baseline: {seminar['concept']}\n\nParticipants: {roster}\n\nReferenced files and workflows:\n{referenced_context or 'No explicit references provided.'}\n\nReturn five short sections: Problem frame, Constraints, Viable approaches, Key tensions, Best opening questions. Use the references directly when they matter.",
            )
            context_post = self._discussion_store.create_post(
                seminar["thread_id"],
                "evidence",
                "agent",
                seminar["research_analyst_name"],
                context_packet,
            )
            first_speaker = participants[0].get("display_name") if participants else "the room"
            moderator_participant = {"display_name": seminar["moderator_name"], "model_profile": "deep"}
            kickoff = await self._generate_seminar_text(
                seminar["moderator_name"],
                "You open the seminar, anchor the room, and hand the floor to the next speaker.",
                f"Open a Socratic seminar using this prep brief.\n\nTopic: {seminar['topic']}\n\nConcept: {seminar['concept']}\n\nPrep brief:\n{context_packet}\n\nParticipants: {roster}\n\nWrite a short kickoff that sets the agenda and explicitly hands the floor to {first_speaker}.",
            )
            kickoff_post = self._discussion_store.create_post(
                seminar["thread_id"],
                "proposal",
                "agent",
                seminar["moderator_name"],
                kickoff,
            )
            seminar = self._discussion_store.update_seminar(seminar_id, context_packet=context_packet, status="staged")
            return web.json_response({
                "seminar": seminar,
                "thread": self._discussion_store.get_thread(seminar["thread_id"]),
                "participants": participants,
                "posts": [post for post in [context_post, kickoff_post] if post is not None],
            })
        except Exception as e:
            logger.error("Error staging seminar %s: %s", seminar_id, e, exc_info=True)
            return web.json_response({"error": str(e)}, status=500)

    async def _handle_run_seminar_turn(self, request: "web.Request") -> "web.Response":
        """POST /api/seminars/{seminar_id}/turn — generate the next full-thought seminar turn."""
        auth_err = self._check_auth(request)
        if auth_err:
            return auth_err
        seminar_id, id_err = self._check_seminar_id(request)
        if id_err:
            return id_err
        try:
            body = await request.json()
        except (json.JSONDecodeError, Exception):
            body = {}
        requested_speaker_id = str(body.get("speaker_id") or "").strip() or None
        seminar = self._discussion_store.get_seminar(seminar_id)
        if not seminar:
            return web.json_response({"error": "Seminar not found"}, status=404)
        participants = self._discussion_store.list_participants(seminar["thread_id"])
        if not participants:
            return web.json_response({"error": "Seminar has no participants"}, status=400)
        speaker, next_speaker_id, next_round_index = self._pick_speaker(seminar, participants, requested_speaker_id)
        if speaker is None:
            return web.json_response({"error": "Unable to pick next speaker"}, status=400)
        posts = self._discussion_store.list_posts(seminar["thread_id"])
        transcript = self._seminar_transcript(posts)
        role = speaker.get("role") or "participant"
        display_name = speaker.get("display_name") or speaker.get("agent_id") or "Speaker"
        next_name = next((p.get("display_name") for p in participants if p.get("agent_id") == next_speaker_id), None) or "the room"
        try:
            turn_text = await self._generate_seminar_text(
                display_name,
                f"You are the {role} voice in the seminar. Give a full opinion, react to other people, and move the conversation forward.",
                f"Topic: {seminar['topic']}\n\nConcept / baseline:\n{seminar['concept']}\n\nShared prep brief:\n{seminar.get('context_packet') or 'No formal prep brief yet.'}\n\nRecent transcript:\n{transcript}\n\nSpeak now as {display_name}. Give one complete thought, respond to the room, and end by teeing up {next_name} or naming the tension they should address next.",
            )
            post = self._discussion_store.create_post(
                seminar["thread_id"],
                "note",
                "agent",
                display_name,
                turn_text,
            )
            updated = self._discussion_store.update_seminar(
                seminar_id,
                status="live",
                current_speaker_id=next_speaker_id,
                turn_index=seminar.get("turn_index", 0) + 1,
                round_index=next_round_index,
            )
            return web.json_response({
                "seminar": updated,
                "thread": self._discussion_store.get_thread(updated["thread_id"]),
                "speaker": speaker,
                "next_speaker_id": next_speaker_id,
                "post": post,
            })
        except Exception as e:
            logger.error("Error running seminar turn %s: %s", seminar_id, e, exc_info=True)
            return web.json_response({"error": str(e)}, status=500)

    async def _handle_summarize_seminar(self, request: "web.Request") -> "web.Response":
        """POST /api/seminars/{seminar_id}/summary — generate a moderator synthesis."""
        auth_err = self._check_auth(request)
        if auth_err:
            return auth_err
        seminar_id, id_err = self._check_seminar_id(request)
        if id_err:
            return id_err
        try:
            body = await request.json()
        except (json.JSONDecodeError, Exception):
            body = {}
        finalize = bool(body.get("finalize"))
        seminar = self._discussion_store.get_seminar(seminar_id)
        if not seminar:
            return web.json_response({"error": "Seminar not found"}, status=404)
        posts = self._discussion_store.list_posts(seminar["thread_id"])
        transcript = self._seminar_transcript(posts, limit=16)
        try:
            moderator_participant = {"display_name": seminar["moderator_name"], "model_profile": "deep"}
            summary_text = await self._generate_seminar_text(
                seminar["moderator_name"],
                "You summarize the room clearly and surface the strongest live options.",
                f"Summarize the seminar.\n\nTopic: {seminar['topic']}\n\nConcept: {seminar['concept']}\n\nPrep brief:\n{seminar.get('context_packet') or 'No prep brief.'}\n\nRecent transcript:\n{transcript}\n\nReturn four short sections: Emerging agreement, Active disagreements, What still needs evidence, Best next move.",
            )
            post_type = "decision" if finalize else "note"
            post = self._discussion_store.create_post(
                seminar["thread_id"],
                post_type,
                "agent",
                seminar["moderator_name"],
                summary_text,
            )
            consensus = {"summary": summary_text}
            updated = self._discussion_store.update_seminar(
                seminar_id,
                status="decided" if finalize else "live",
                consensus=consensus,
            )
            thread = self._discussion_store.get_thread(updated["thread_id"])
            if finalize:
                thread = self._discussion_store.set_decision(updated["thread_id"], summary_text) or thread
            return web.json_response({"seminar": updated, "thread": thread, "post": post})
        except Exception as e:
            logger.error("Error summarizing seminar %s: %s", seminar_id, e, exc_info=True)
            return web.json_response({"error": str(e)}, status=500)

    async def _handle_list_jobs(self, request: "web.Request") -> "web.Response":
        """GET /api/jobs — list all cron jobs."""
        auth_err = self._check_auth(request)
        if auth_err:
            return auth_err
        cron_err = self._check_jobs_available()
        if cron_err:
            return cron_err
        try:
            include_disabled = request.query.get("include_disabled", "").lower() in ("true", "1")
            jobs = self._cron_list(include_disabled=include_disabled)
            return web.json_response({"jobs": jobs})
        except Exception as e:
            return web.json_response({"error": str(e)}, status=500)

    async def _handle_create_job(self, request: "web.Request") -> "web.Response":
        """POST /api/jobs — create a new cron job."""
        auth_err = self._check_auth(request)
        if auth_err:
            return auth_err
        cron_err = self._check_jobs_available()
        if cron_err:
            return cron_err
        try:
            body = await request.json()
            name = (body.get("name") or "").strip()
            schedule = (body.get("schedule") or "").strip()
            prompt = body.get("prompt", "")
            deliver = body.get("deliver", "local")
            skills = body.get("skills")
            repeat = body.get("repeat")

            if not name:
                return web.json_response({"error": "Name is required"}, status=400)
            if len(name) > self._MAX_NAME_LENGTH:
                return web.json_response(
                    {"error": f"Name must be ≤ {self._MAX_NAME_LENGTH} characters"}, status=400,
                )
            if not schedule:
                return web.json_response({"error": "Schedule is required"}, status=400)
            if len(prompt) > self._MAX_PROMPT_LENGTH:
                return web.json_response(
                    {"error": f"Prompt must be ≤ {self._MAX_PROMPT_LENGTH} characters"}, status=400,
                )
            if repeat is not None and (not isinstance(repeat, int) or repeat < 1):
                return web.json_response({"error": "Repeat must be a positive integer"}, status=400)

            kwargs = {
                "prompt": prompt,
                "schedule": schedule,
                "name": name,
                "deliver": deliver,
            }
            if skills:
                kwargs["skills"] = skills
            if repeat is not None:
                kwargs["repeat"] = repeat

            job = self._cron_create(**kwargs)
            return web.json_response({"job": job})
        except Exception as e:
            return web.json_response({"error": str(e)}, status=500)

    async def _handle_get_job(self, request: "web.Request") -> "web.Response":
        """GET /api/jobs/{job_id} — get a single cron job."""
        auth_err = self._check_auth(request)
        if auth_err:
            return auth_err
        cron_err = self._check_jobs_available()
        if cron_err:
            return cron_err
        job_id, id_err = self._check_job_id(request)
        if id_err:
            return id_err
        try:
            job = self._cron_get(job_id)
            if not job:
                return web.json_response({"error": "Job not found"}, status=404)
            return web.json_response({"job": job})
        except Exception as e:
            return web.json_response({"error": str(e)}, status=500)

    async def _handle_update_job(self, request: "web.Request") -> "web.Response":
        """PATCH /api/jobs/{job_id} — update a cron job."""
        auth_err = self._check_auth(request)
        if auth_err:
            return auth_err
        cron_err = self._check_jobs_available()
        if cron_err:
            return cron_err
        job_id, id_err = self._check_job_id(request)
        if id_err:
            return id_err
        try:
            body = await request.json()
            # Whitelist allowed fields to prevent arbitrary key injection
            sanitized = {k: v for k, v in body.items() if k in self._UPDATE_ALLOWED_FIELDS}
            if not sanitized:
                return web.json_response({"error": "No valid fields to update"}, status=400)
            # Validate lengths if present
            if "name" in sanitized and len(sanitized["name"]) > self._MAX_NAME_LENGTH:
                return web.json_response(
                    {"error": f"Name must be ≤ {self._MAX_NAME_LENGTH} characters"}, status=400,
                )
            if "prompt" in sanitized and len(sanitized["prompt"]) > self._MAX_PROMPT_LENGTH:
                return web.json_response(
                    {"error": f"Prompt must be ≤ {self._MAX_PROMPT_LENGTH} characters"}, status=400,
                )
            job = self._cron_update(job_id, sanitized)
            if not job:
                return web.json_response({"error": "Job not found"}, status=404)
            return web.json_response({"job": job})
        except Exception as e:
            return web.json_response({"error": str(e)}, status=500)

    async def _handle_delete_job(self, request: "web.Request") -> "web.Response":
        """DELETE /api/jobs/{job_id} — delete a cron job."""
        auth_err = self._check_auth(request)
        if auth_err:
            return auth_err
        cron_err = self._check_jobs_available()
        if cron_err:
            return cron_err
        job_id, id_err = self._check_job_id(request)
        if id_err:
            return id_err
        try:
            success = self._cron_remove(job_id)
            if not success:
                return web.json_response({"error": "Job not found"}, status=404)
            return web.json_response({"ok": True})
        except Exception as e:
            return web.json_response({"error": str(e)}, status=500)

    async def _handle_pause_job(self, request: "web.Request") -> "web.Response":
        """POST /api/jobs/{job_id}/pause — pause a cron job."""
        auth_err = self._check_auth(request)
        if auth_err:
            return auth_err
        cron_err = self._check_jobs_available()
        if cron_err:
            return cron_err
        job_id, id_err = self._check_job_id(request)
        if id_err:
            return id_err
        try:
            job = self._cron_pause(job_id)
            if not job:
                return web.json_response({"error": "Job not found"}, status=404)
            return web.json_response({"job": job})
        except Exception as e:
            return web.json_response({"error": str(e)}, status=500)

    async def _handle_resume_job(self, request: "web.Request") -> "web.Response":
        """POST /api/jobs/{job_id}/resume — resume a paused cron job."""
        auth_err = self._check_auth(request)
        if auth_err:
            return auth_err
        cron_err = self._check_jobs_available()
        if cron_err:
            return cron_err
        job_id, id_err = self._check_job_id(request)
        if id_err:
            return id_err
        try:
            job = self._cron_resume(job_id)
            if not job:
                return web.json_response({"error": "Job not found"}, status=404)
            return web.json_response({"job": job})
        except Exception as e:
            return web.json_response({"error": str(e)}, status=500)

    async def _handle_run_job(self, request: "web.Request") -> "web.Response":
        """POST /api/jobs/{job_id}/run — trigger immediate execution."""
        auth_err = self._check_auth(request)
        if auth_err:
            return auth_err
        cron_err = self._check_jobs_available()
        if cron_err:
            return cron_err
        job_id, id_err = self._check_job_id(request)
        if id_err:
            return id_err
        try:
            job = self._cron_trigger(job_id)
            if not job:
                return web.json_response({"error": "Job not found"}, status=404)
            return web.json_response({"job": job})
        except Exception as e:
            return web.json_response({"error": str(e)}, status=500)

    # ------------------------------------------------------------------
    # Output extraction helper
    # ------------------------------------------------------------------

    @staticmethod
    def _extract_output_items(result: Dict[str, Any]) -> List[Dict[str, Any]]:
        """
        Build the full output item array from the agent's messages.

        Walks *result["messages"]* and emits:
        - ``function_call`` items for each tool_call on assistant messages
        - ``function_call_output`` items for each tool-role message
        - a final ``message`` item with the assistant's text reply
        """
        items: List[Dict[str, Any]] = []
        messages = result.get("messages", [])

        for msg in messages:
            role = msg.get("role")
            if role == "assistant" and msg.get("tool_calls"):
                for tc in msg["tool_calls"]:
                    func = tc.get("function", {})
                    items.append({
                        "type": "function_call",
                        "name": func.get("name", ""),
                        "arguments": func.get("arguments", ""),
                        "call_id": tc.get("id", ""),
                    })
            elif role == "tool":
                items.append({
                    "type": "function_call_output",
                    "call_id": msg.get("tool_call_id", ""),
                    "output": msg.get("content", ""),
                })

        # Final assistant message
        final = result.get("final_response", "")
        if not final:
            final = result.get("error", "(No response generated)")

        items.append({
            "type": "message",
            "role": "assistant",
            "content": [
                {
                    "type": "output_text",
                    "text": final,
                }
            ],
        })
        return items

    # ------------------------------------------------------------------
    # Agent execution
    # ------------------------------------------------------------------

    async def _run_agent(
        self,
        user_message: str,
        conversation_history: List[Dict[str, str]],
        ephemeral_system_prompt: Optional[str] = None,
        session_id: Optional[str] = None,
        stream_delta_callback=None,
        agent_ref: Optional[list] = None,
        enabled_toolsets_override: Optional[List[str]] = None,
        provider_override: Optional[str] = None,
        model_override: Optional[str] = None,
        base_url_override: Optional[str] = None,
    ) -> tuple:
        """
        Create an agent and run a conversation in a thread executor.

        Returns ``(result_dict, usage_dict)`` where *usage_dict* contains
        ``input_tokens``, ``output_tokens`` and ``total_tokens``.

        If *agent_ref* is a one-element list, the AIAgent instance is stored
        at ``agent_ref[0]`` before ``run_conversation`` begins.  This allows
        callers (e.g. the SSE writer) to call ``agent.interrupt()`` from
        another thread to stop in-progress LLM calls.
        """
        loop = asyncio.get_event_loop()

        def _run():
            agent = self._create_agent(
                ephemeral_system_prompt=ephemeral_system_prompt,
                session_id=session_id,
                stream_delta_callback=stream_delta_callback,
                enabled_toolsets_override=enabled_toolsets_override,
                provider_override=provider_override,
                model_override=model_override,
                base_url_override=base_url_override,
            )
            if agent_ref is not None:
                agent_ref[0] = agent
            result = agent.run_conversation(
                user_message=user_message,
                conversation_history=conversation_history,
            )
            usage = {
                "input_tokens": getattr(agent, "session_prompt_tokens", 0) or 0,
                "output_tokens": getattr(agent, "session_completion_tokens", 0) or 0,
                "total_tokens": getattr(agent, "session_total_tokens", 0) or 0,
            }
            return result, usage

        return await loop.run_in_executor(None, _run)

    # ------------------------------------------------------------------
    # BasePlatformAdapter interface
    # ------------------------------------------------------------------

    async def connect(self) -> bool:
        """Start the aiohttp web server."""
        if not AIOHTTP_AVAILABLE:
            logger.warning("[%s] aiohttp not installed", self.name)
            return False

        try:
            mws = [mw for mw in (cors_middleware, body_limit_middleware, security_headers_middleware) if mw is not None]
            self._app = web.Application(middlewares=mws)
            self._app["api_server_adapter"] = self
            self._app.router.add_get("/health", self._handle_health)
            self._app.router.add_get("/forum", self._handle_forum_page)
            self._app.router.add_get("/v1/health", self._handle_health)
            self._app.router.add_get("/v1/models", self._handle_models)
            self._app.router.add_post("/v1/chat/completions", self._handle_chat_completions)
            self._app.router.add_post("/v1/responses", self._handle_responses)
            self._app.router.add_get("/v1/responses/{response_id}", self._handle_get_response)
            self._app.router.add_delete("/v1/responses/{response_id}", self._handle_delete_response)
            # Discussion forum API
            self._app.router.add_get("/api/forum/threads", self._handle_list_threads)
            self._app.router.add_post("/api/forum/threads", self._handle_create_thread)
            self._app.router.add_get("/api/forum/threads/{thread_id}", self._handle_get_thread)
            self._app.router.add_post("/api/forum/threads/{thread_id}/posts", self._handle_create_post)
            self._app.router.add_post("/api/forum/threads/{thread_id}/decision", self._handle_set_decision)
            self._app.router.add_post("/api/forum/threads/{thread_id}/bootstrap", self._handle_bootstrap_debate)
            # Seminar API
            self._app.router.add_get("/api/seminars", self._handle_list_seminars)
            self._app.router.add_post("/api/seminars", self._handle_create_seminar)
            self._app.router.add_get("/api/seminars/{seminar_id}", self._handle_get_seminar)
            self._app.router.add_post("/api/seminars/{seminar_id}/stage", self._handle_stage_seminar)
            self._app.router.add_post("/api/seminars/{seminar_id}/turn", self._handle_run_seminar_turn)
            self._app.router.add_post("/api/seminars/{seminar_id}/summary", self._handle_summarize_seminar)
            # Cron jobs management API
            self._app.router.add_get("/api/jobs", self._handle_list_jobs)
            self._app.router.add_post("/api/jobs", self._handle_create_job)
            self._app.router.add_get("/api/jobs/{job_id}", self._handle_get_job)
            self._app.router.add_patch("/api/jobs/{job_id}", self._handle_update_job)
            self._app.router.add_delete("/api/jobs/{job_id}", self._handle_delete_job)
            self._app.router.add_post("/api/jobs/{job_id}/pause", self._handle_pause_job)
            self._app.router.add_post("/api/jobs/{job_id}/resume", self._handle_resume_job)
            self._app.router.add_post("/api/jobs/{job_id}/run", self._handle_run_job)

            self._runner = web.AppRunner(self._app)
            await self._runner.setup()
            self._site = web.TCPSite(self._runner, self._host, self._port)
            await self._site.start()

            self._mark_connected()
            logger.info(
                "[%s] API server listening on http://%s:%d",
                self.name, self._host, self._port,
            )
            return True

        except Exception as e:
            logger.error("[%s] Failed to start API server: %s", self.name, e)
            return False

    async def disconnect(self) -> None:
        """Stop the aiohttp web server."""
        self._mark_disconnected()
        if self._site:
            await self._site.stop()
            self._site = None
        if self._runner:
            await self._runner.cleanup()
            self._runner = None
        self._app = None
        logger.info("[%s] API server stopped", self.name)

    async def send(
        self,
        chat_id: str,
        content: str,
        reply_to: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> SendResult:
        """
        Not used — HTTP request/response cycle handles delivery directly.
        """
        return SendResult(success=False, error="API server uses HTTP request/response, not send()")

    async def get_chat_info(self, chat_id: str) -> Dict[str, Any]:
        """Return basic info about the API server."""
        return {
            "name": "API Server",
            "type": "api",
            "host": self._host,
            "port": self._port,
        }
