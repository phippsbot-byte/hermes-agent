import pytest
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer

from gateway.config import PlatformConfig
from gateway.platforms.api_server import APIServerAdapter, DiscussionStore, cors_middleware, security_headers_middleware


def _make_adapter(api_key: str = "") -> APIServerAdapter:
    extra = {}
    if api_key:
        extra["key"] = api_key
    return APIServerAdapter(PlatformConfig(enabled=True, extra=extra))


def _create_app(adapter: APIServerAdapter) -> web.Application:
    mws = [mw for mw in (cors_middleware, security_headers_middleware) if mw is not None]
    app = web.Application(middlewares=mws)
    app["api_server_adapter"] = adapter
    app.router.add_get("/api/seminars", adapter._handle_list_seminars)
    app.router.add_post("/api/seminars", adapter._handle_create_seminar)
    app.router.add_get("/api/seminars/{seminar_id}", adapter._handle_get_seminar)
    app.router.add_post("/api/seminars/{seminar_id}/stage", adapter._handle_stage_seminar)
    app.router.add_post("/api/seminars/{seminar_id}/turn", adapter._handle_run_seminar_turn)
    app.router.add_post("/api/seminars/{seminar_id}/summary", adapter._handle_summarize_seminar)
    return app


@pytest.fixture
def adapter(tmp_path):
    adapter = _make_adapter()
    adapter._discussion_store.close()
    adapter._discussion_store = DiscussionStore(db_path=str(tmp_path / "discussion_forum.db"))
    return adapter


@pytest.fixture
def auth_adapter(tmp_path):
    adapter = _make_adapter(api_key="***")
    adapter._discussion_store.close()
    adapter._discussion_store = DiscussionStore(db_path=str(tmp_path / "discussion_forum.db"))
    return adapter


class TestSeminarAPI:
    @pytest.mark.asyncio
    async def test_create_seminar_uses_default_roster(self, adapter):
        app = _create_app(adapter)
        async with TestClient(TestServer(app)) as cli:
            resp = await cli.post(
                "/api/seminars",
                json={
                    "title": "Roll Cube kickoff",
                    "topic": "How should we build Roll Cube?",
                    "concept": "We want a sharp multiplayer dice game with fast comprehension.",
                    "creator_name": "Nate",
                },
            )
            assert resp.status == 201
            data = await resp.json()
            assert data["seminar"]["title"] == "Roll Cube kickoff"
            assert len(data["participants"]) == 4
            assert data["seminar"]["current_speaker_id"] == data["participants"][0]["agent_id"]

    @pytest.mark.asyncio
    async def test_create_seminar_persists_participant_model_routing(self, adapter):
        app = _create_app(adapter)
        async with TestClient(TestServer(app)) as cli:
            resp = await cli.post(
                "/api/seminars",
                json={
                    "title": "Model routing",
                    "topic": "Who should speak with which model?",
                    "concept": "We want mixed model routing.",
                    "participants": [
                        {
                            "display_name": "Fast voice",
                            "agent_id": "fast-voice",
                            "role": "product",
                            "model_profile": "fast",
                            "provider": "minimax",
                            "model": "MiniMax-M2.7-highspeed",
                            "base_url": "https://api.minimax.io/v1",
                        }
                    ],
                },
            )
            assert resp.status == 201
            data = await resp.json()
            participant = data["participants"][0]
            assert participant["model_profile"] == "fast"
            assert participant["provider"] == "minimax"
            assert participant["model"] == "MiniMax-M2.7-highspeed"
            assert participant["base_url"] == "https://api.minimax.io/v1"

    @pytest.mark.asyncio
    async def test_stage_seminar_generates_brief_and_kickoff(self, adapter, monkeypatch):
        async def fake_generate(role_name, role_brief, prompt):
            return f"{role_name} says: {prompt.splitlines()[0]}"

        monkeypatch.setattr(adapter, "_generate_seminar_text", fake_generate)
        seminar, _participants = adapter._discussion_store.create_seminar(
            title="Seminar",
            topic="Topic",
            concept="Concept",
            creator_type="operator",
            creator_name="Nate",
            participants=[
                {"agent_id": "a", "display_name": "Agent A", "role": "product"},
                {"agent_id": "b", "display_name": "Agent B", "role": "engineering"},
            ],
            moderator_name="Moderator",
            research_analyst_name="Research Analyst",
        )

        app = _create_app(adapter)
        async with TestClient(TestServer(app)) as cli:
            resp = await cli.post(f"/api/seminars/{seminar['seminar_id']}/stage", json={})
            assert resp.status == 200
            data = await resp.json()
            assert data["seminar"]["status"] == "staged"
            assert len(data["posts"]) == 2
            assert data["posts"][0]["author_name"] == "Research Analyst"
            assert data["posts"][1]["author_name"] == "Moderator"

    @pytest.mark.asyncio
    async def test_run_turn_rotates_speaker(self, adapter, monkeypatch):
        async def fake_generate(role_name, role_brief, prompt):
            return f"{role_name} full thought"

        monkeypatch.setattr(adapter, "_generate_seminar_text", fake_generate)
        seminar, _participants = adapter._discussion_store.create_seminar(
            title="Seminar",
            topic="Topic",
            concept="Concept",
            creator_type="operator",
            creator_name="Nate",
            participants=[
                {"agent_id": "a", "display_name": "Agent A", "role": "product"},
                {"agent_id": "b", "display_name": "Agent B", "role": "engineering"},
            ],
            moderator_name="Moderator",
            research_analyst_name="Research Analyst",
        )
        adapter._discussion_store.update_seminar(seminar["seminar_id"], status="staged")

        app = _create_app(adapter)
        async with TestClient(TestServer(app)) as cli:
            first = await cli.post(f"/api/seminars/{seminar['seminar_id']}/turn", json={})
            assert first.status == 200
            first_data = await first.json()
            assert first_data["speaker"]["agent_id"] == "a"
            assert first_data["seminar"]["current_speaker_id"] == "b"
            assert first_data["seminar"]["turn_index"] == 1

            second = await cli.post(f"/api/seminars/{seminar['seminar_id']}/turn", json={})
            assert second.status == 200
            second_data = await second.json()
            assert second_data["speaker"]["agent_id"] == "b"
            assert second_data["seminar"]["current_speaker_id"] == "a"
            assert second_data["seminar"]["turn_index"] == 2
            assert second_data["seminar"]["round_index"] == 1

    @pytest.mark.asyncio
    async def test_summary_can_finalize_seminar(self, adapter, monkeypatch):
        async def fake_generate(role_name, role_brief, prompt):
            return "Emerging agreement: build the thin multiplayer core first."

        monkeypatch.setattr(adapter, "_generate_seminar_text", fake_generate)
        seminar, _participants = adapter._discussion_store.create_seminar(
            title="Seminar",
            topic="Topic",
            concept="Concept",
            creator_type="operator",
            creator_name="Nate",
            participants=[{"agent_id": "a", "display_name": "Agent A", "role": "product"}],
            moderator_name="Moderator",
            research_analyst_name="Research Analyst",
        )

        app = _create_app(adapter)
        async with TestClient(TestServer(app)) as cli:
            resp = await cli.post(f"/api/seminars/{seminar['seminar_id']}/summary", json={"finalize": True})
            assert resp.status == 200
            data = await resp.json()
            assert data["seminar"]["status"] == "decided"
            assert data["thread"]["status"] == "decided"
            assert data["post"]["post_type"] == "decision"

    @pytest.mark.asyncio
    async def test_auth_required_when_api_key_configured(self, auth_adapter):
        app = _create_app(auth_adapter)
        async with TestClient(TestServer(app)) as cli:
            resp = await cli.get("/api/seminars")
            assert resp.status == 401
            ok = await cli.get("/api/seminars", headers={"Authorization": f"Bearer {auth_adapter._api_key}"})
            assert ok.status == 200
