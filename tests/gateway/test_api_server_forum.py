import pytest
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer

from gateway.config import PlatformConfig
from gateway.platforms.api_server import APIServerAdapter, cors_middleware, security_headers_middleware


def _make_adapter(api_key: str = "") -> APIServerAdapter:
    extra = {}
    if api_key:
        extra["key"] = api_key
    return APIServerAdapter(PlatformConfig(enabled=True, extra=extra))


def _create_app(adapter: APIServerAdapter) -> web.Application:
    mws = [mw for mw in (cors_middleware, security_headers_middleware) if mw is not None]
    app = web.Application(middlewares=mws)
    app["api_server_adapter"] = adapter
    app.router.add_get("/health", adapter._handle_health)
    app.router.add_get("/forum", adapter._handle_forum_page)
    app.router.add_get("/api/forum/threads", adapter._handle_list_threads)
    app.router.add_post("/api/forum/threads", adapter._handle_create_thread)
    app.router.add_get("/api/forum/threads/{thread_id}", adapter._handle_get_thread)
    app.router.add_post("/api/forum/threads/{thread_id}/posts", adapter._handle_create_post)
    app.router.add_post("/api/forum/threads/{thread_id}/decision", adapter._handle_set_decision)
    app.router.add_post("/api/forum/threads/{thread_id}/bootstrap", adapter._handle_bootstrap_debate)
    return app


@pytest.fixture
def adapter(tmp_path):
    adapter = _make_adapter()
    adapter._discussion_store.close()
    from gateway.platforms.api_server import DiscussionStore
    adapter._discussion_store = DiscussionStore(db_path=str(tmp_path / "discussion_forum.db"))
    return adapter


@pytest.fixture
def auth_adapter(tmp_path):
    adapter = _make_adapter(api_key="sk-secret")
    adapter._discussion_store.close()
    from gateway.platforms.api_server import DiscussionStore
    adapter._discussion_store = DiscussionStore(db_path=str(tmp_path / "discussion_forum.db"))
    return adapter


class TestForumAPI:
    @pytest.mark.asyncio
    async def test_forum_page_serves_html(self, adapter):
        app = _create_app(adapter)
        async with TestClient(TestServer(app)) as cli:
            resp = await cli.get("/forum")
            assert resp.status == 200
            text = await resp.text()
            assert "Discussion Forum" in text
            assert "/api/forum/threads" in text

    @pytest.mark.asyncio
    async def test_create_thread_succeeds(self, adapter):
        app = _create_app(adapter)
        async with TestClient(TestServer(app)) as cli:
            resp = await cli.post("/api/forum/threads", json={"title": "Planner vs Critic"})
            assert resp.status == 201
            data = await resp.json()
            assert data["thread"]["title"] == "Planner vs Critic"
            assert data["thread"]["status"] == "open"
            assert len(data["thread"]["thread_id"]) == 12

    @pytest.mark.asyncio
    async def test_create_thread_with_initial_content_creates_first_post(self, adapter):
        app = _create_app(adapter)
        async with TestClient(TestServer(app)) as cli:
            resp = await cli.post(
                "/api/forum/threads",
                json={"title": "Auth flow", "content": "We should deep-link straight to account."},
            )
            assert resp.status == 201
            data = await resp.json()
            assert data["post"]["post_type"] == "proposal"
            assert "deep-link" in data["post"]["content"]

    @pytest.mark.asyncio
    async def test_create_thread_with_participants_persists_them(self, adapter):
        app = _create_app(adapter)
        async with TestClient(TestServer(app)) as cli:
            resp = await cli.post(
                "/api/forum/threads",
                json={
                    "title": "Agent council",
                    "participants": [
                        {"agent_id": "phipps", "display_name": "Phipps", "role": "planner"},
                        {"agent_id": "frick", "display_name": "Frick", "role": "critic"},
                    ],
                },
            )
            assert resp.status == 201
            data = await resp.json()
            assert len(data["participants"]) == 2
            assert data["participants"][0]["agent_id"] == "phipps"

    @pytest.mark.asyncio
    async def test_create_thread_with_question_seeds_debate(self, adapter):
        app = _create_app(adapter)
        async with TestClient(TestServer(app)) as cli:
            resp = await cli.post(
                "/api/forum/threads",
                json={
                    "title": "Start debate",
                    "question": "Should planner and critic both weigh in before execution?",
                    "participants": [
                        {"agent_id": "phipps", "display_name": "Phipps", "role": "planner"},
                        {"agent_id": "frick", "display_name": "Frick", "role": "critic"},
                        {"agent_id": "studio", "display_name": "Studio", "role": "judge"},
                    ],
                },
            )
            assert resp.status == 201
            data = await resp.json()
            assert len(data["participants"]) == 3
            assert len(data["posts"]) == 4
            assert data["posts"][0]["author_name"] == "forum"
            assert any(post["post_type"] == "proposal" for post in data["posts"])
            assert any(post["post_type"] == "critique" for post in data["posts"])

    @pytest.mark.asyncio
    async def test_list_threads_returns_newest_first(self, adapter):
        first = adapter._discussion_store.create_thread("First", "operator", "")
        second = adapter._discussion_store.create_thread("Second", "operator", "")
        app = _create_app(adapter)
        async with TestClient(TestServer(app)) as cli:
            resp = await cli.get("/api/forum/threads")
            assert resp.status == 200
            data = await resp.json()
            ids = [t["thread_id"] for t in data["threads"]]
            assert ids[:2] == [second["thread_id"], first["thread_id"]]

    @pytest.mark.asyncio
    async def test_get_thread_returns_thread_posts_and_participants(self, adapter):
        thread = adapter._discussion_store.create_thread("Routing", "operator", "")
        adapter._discussion_store.create_post(thread["thread_id"], "proposal", "agent", "planner", "Use LangGraph.")
        adapter._discussion_store.add_participants(thread["thread_id"], [{"agent_id": "phipps", "display_name": "Phipps", "role": "planner"}])
        app = _create_app(adapter)
        async with TestClient(TestServer(app)) as cli:
            resp = await cli.get(f"/api/forum/threads/{thread['thread_id']}")
            assert resp.status == 200
            data = await resp.json()
            assert data["thread"]["title"] == "Routing"
            assert len(data["posts"]) == 1
            assert data["posts"][0]["author_name"] == "planner"
            assert len(data["participants"]) == 1
            assert data["participants"][0]["display_name"] == "Phipps"

    @pytest.mark.asyncio
    async def test_add_post_succeeds(self, adapter):
        thread = adapter._discussion_store.create_thread("Debate", "operator", "")
        app = _create_app(adapter)
        async with TestClient(TestServer(app)) as cli:
            resp = await cli.post(
                f"/api/forum/threads/{thread['thread_id']}/posts",
                json={"content": "Counterpoint.", "post_type": "critique", "author_name": "critic"},
            )
            assert resp.status == 201
            data = await resp.json()
            assert data["post"]["post_type"] == "critique"
            assert data["post"]["author_name"] == "critic"

    @pytest.mark.asyncio
    async def test_set_decision_updates_status_and_creates_decision_post(self, adapter):
        thread = adapter._discussion_store.create_thread("Decision", "operator", "")
        app = _create_app(adapter)
        async with TestClient(TestServer(app)) as cli:
            resp = await cli.post(
                f"/api/forum/threads/{thread['thread_id']}/decision",
                json={"decision": "Use bounded planner/critic/judge."},
            )
            assert resp.status == 200
            data = await resp.json()
            assert data["thread"]["status"] == "decided"
            assert data["thread"]["decision"] == "Use bounded planner/critic/judge."
            assert data["post"]["post_type"] == "decision"

    @pytest.mark.asyncio
    async def test_bootstrap_debate_seeds_participants_and_posts(self, adapter):
        thread = adapter._discussion_store.create_thread("Bootstrap", "operator", "")
        app = _create_app(adapter)
        async with TestClient(TestServer(app)) as cli:
            resp = await cli.post(
                f"/api/forum/threads/{thread['thread_id']}/bootstrap",
                json={
                    "question": "Should we use the forum as the agent council substrate?",
                    "participants": [
                        {"agent_id": "phipps", "display_name": "Phipps", "role": "planner"},
                        {"agent_id": "frick", "display_name": "Frick", "role": "critic"},
                        {"agent_id": "studio", "display_name": "Studio", "role": "judge"},
                    ],
                },
            )
            assert resp.status == 200
            data = await resp.json()
            assert len(data["participants"]) == 3
            assert len(data["posts"]) == 4
            assert any(post["post_type"] == "proposal" for post in data["posts"])
            assert any(post["post_type"] == "critique" for post in data["posts"])

    @pytest.mark.asyncio
    async def test_unknown_thread_returns_404(self, adapter):
        app = _create_app(adapter)
        async with TestClient(TestServer(app)) as cli:
            resp = await cli.get("/api/forum/threads/deadbeefcafe")
            assert resp.status == 404

    @pytest.mark.asyncio
    async def test_missing_title_returns_400(self, adapter):
        app = _create_app(adapter)
        async with TestClient(TestServer(app)) as cli:
            resp = await cli.post("/api/forum/threads", json={})
            assert resp.status == 400

    @pytest.mark.asyncio
    async def test_oversized_content_returns_400(self, adapter):
        thread = adapter._discussion_store.create_thread("Big", "operator", "")
        app = _create_app(adapter)
        async with TestClient(TestServer(app)) as cli:
            resp = await cli.post(
                f"/api/forum/threads/{thread['thread_id']}/posts",
                json={"content": "x" * 9001},
            )
            assert resp.status == 400

    @pytest.mark.asyncio
    async def test_forum_page_is_public_even_when_api_key_configured(self, auth_adapter):
        app = _create_app(auth_adapter)
        async with TestClient(TestServer(app)) as cli:
            resp = await cli.get("/forum")
            assert resp.status == 200
            text = await resp.text()
            assert "Discussion Forum" in text

    @pytest.mark.asyncio
    async def test_auth_required_when_api_key_configured(self, auth_adapter):
        app = _create_app(auth_adapter)
        async with TestClient(TestServer(app)) as cli:
            resp = await cli.get("/api/forum/threads")
            assert resp.status == 401
            ok = await cli.get("/api/forum/threads", headers={"Authorization": "Bearer sk-secret"})
            assert ok.status == 200
