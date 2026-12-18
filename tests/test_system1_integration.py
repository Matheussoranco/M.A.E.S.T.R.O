from __future__ import annotations

import asyncio
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace

import pytest

pytest.importorskip("fastapi")
from httpx import ASGITransport, AsyncClient

from maestro import system1_serve as server
from maestro.agents.decision_agent import JevAgent, NoulQuestion
from maestro.orchestrator import Orchestrator
from maestro.telemetry.usage import UsageTotals

API_KEY = "***"
AUTH = {"Authorization": f"Bearer {API_KEY}"}
WRONG_TOKEN_AUTH = {"Authorization": AUTH["Authorization"].replace(API_KEY, "denied")}

QUESTIONS = {
    "department": {
        "type": "choice",
        "instructions": "Which department should handle this?",
        "criteria": {"billing": "invoices and refunds", "technical": "bugs"},
    },
    "urgency": {
        "type": "score",
        "instructions": "How urgent is this?",
        "criteria": ["not urgent", "soon", "critical"],
    },
    "churn_risk": {"type": "noul", "instructions": "Does the user threaten to leave?"},
}


def _default_decision(body: dict) -> dict:
    answers: dict = {}
    for qid, q in (body.get("questions") or {}).items():
        qtype = q.get("type")
        if qtype == "choice":
            criteria = list((q.get("criteria") or {}).keys())
            chosen = criteria[0] if criteria else ""
            answers[qid] = {
                "type": "choice",
                "choice": chosen,
                "probabilities": {c: (0.9 if c == chosen else 0.1) for c in criteria},
                "confidence": 0.9,
            }
        elif qtype == "score":
            criteria = list(q.get("criteria") or [])
            answers[qid] = {
                "type": "score",
                "score": float(len(criteria) - 1) if criteria else 0.0,
                "probabilities": {str(i): 0.1 for i in range(len(criteria))},
                "confidence": 0.9,
                "legend": {str(i): c for i, c in enumerate(criteria)},
            }
        elif qtype == "noul":
            answers[qid] = {"type": "noul", "noul": 0.8}
    return {
        "answers": answers,
        "usage": {"input_tokens": 11, "output_tokens": 3},
        "model": body.get("model") or "jev-test",
    }


@pytest.fixture
def fake_jev():
    """A real local HTTP server standing in for the Jev API."""
    received: list[dict] = []
    state: dict = {"responder": None}

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            pass

        def do_POST(self):
            length = int(self.headers.get("Content-Length") or 0)
            try:
                body = json.loads(self.rfile.read(length) or b"{}")
            except json.JSONDecodeError:
                body = {}
            received.append(body)
            if self.headers.get("Authorization") != AUTH["Authorization"]:
                self.send_error(403)
                return
            payload = (state["responder"] or _default_decision)(body)
            data = json.dumps(payload).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

    httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    host, port = httpd.server_address[0], httpd.server_address[1]
    yield SimpleNamespace(base_url=f"http://{host}:{port}", received=received, state=state)
    httpd.shutdown()
    httpd.server_close()
    thread.join(timeout=5)


@pytest.fixture
def app(monkeypatch, fake_jev):
    monkeypatch.setenv("MAESTRO_SYSTEM1_API_KEY", API_KEY)
    monkeypatch.setenv("MAESTRO_ALLOW_PRIVATE_URLS", "true")
    orchestrator = Orchestrator.from_dict(
        {
            "name": "system1-integration",
            "topology": "system1",
            "agents": [
                {
                    "name": "triage",
                    "type": "jev",
                    "model": "jev-test",
                    "base_url": fake_jev.base_url,
                    "api_key": API_KEY,
                }
            ],
        }
    )
    monkeypatch.setattr(server, "_orchestrator", orchestrator)
    return server.app


def test_systemone_full_roundtrip(app, fake_jev):
    """The whole chain for real: FastAPI -> orchestrator -> JevAgent -> HTTP -> back."""
    payload = {
        "state": "Customer says: I was charged twice. Refund one charge or I cancel.",
        "questions": QUESTIONS,
    }

    async def exercise():
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            return await client.post("/v1/systemone", json=payload, headers=AUTH)

    response = asyncio.run(exercise())
    assert response.status_code == 200, response.text
    body = response.json()
    assert set(body["answers"]) == {"department", "urgency", "churn_risk"}
    assert body["answers"]["department"]["type"] == "choice"
    assert body["answers"]["department"]["choice"] == "billing"
    assert body["answers"]["urgency"]["type"] == "score"
    assert body["answers"]["urgency"]["legend"]["2"] == "critical"
    assert body["answers"]["churn_risk"] == {"type": "noul", "noul": 0.8}
    assert body["model"] == "jev-test"
    assert body["usage"] == {"input_tokens": 11, "output_tokens": 3}

    # Regression for the broken serve-agent contract: question dicts arriving
    # through the run context used to be dropped by isinstance checks, so the
    # decision model received none of them.
    sent = fake_jev.received[-1]
    assert set(sent["questions"]) == {"department", "urgency", "churn_risk"}
    assert sent["questions"]["department"]["type"] == "choice"
    assert sent["questions"]["department"]["criteria"] == {
        "billing": "invoices and refunds",
        "technical": "bugs",
    }
    assert sent["questions"]["urgency"]["criteria"] == ["not urgent", "soon", "critical"]
    assert sent["questions"]["churn_risk"] == {
        "type": "noul",
        "instructions": "Does the user threaten to leave?",
    }
    assert sent["state"] == payload["state"]
    assert sent["model"] == "jev-test"


def test_models_endpoint_requires_auth(app):
    async def exercise():
        results = {}
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            results["no_auth"] = await client.get("/v1/models")
            results["wrong"] = await client.get("/v1/models", headers=WRONG_TOKEN_AUTH)
            results["ok"] = await client.get("/v1/models", headers=AUTH)
        return results

    results = asyncio.run(exercise())
    assert results["no_auth"].status_code == 401
    assert results["wrong"].status_code == 403
    assert results["ok"].status_code == 200
    data = results["ok"].json()["data"]
    assert data[0]["id"] == "jev-test"


def test_min_confidence_filters_low_confidence_answers(app, fake_jev):
    fake_jev.state["responder"] = lambda body: {
        "answers": {
            "department": {
                "type": "choice",
                "choice": "billing",
                "probabilities": {"billing": 0.9},
                "confidence": 0.9,
            },
            "urgency": {
                "type": "score",
                "score": 2.0,
                "probabilities": {"2": 0.7},
                "confidence": 0.2,
                "legend": {"2": "critical"},
            },
            "churn_risk": {"type": "noul", "noul": 0.1},
        },
        "usage": {"input_tokens": 5, "output_tokens": 2},
        "model": "jev-test",
    }
    payload = {"state": "refund me or I cancel", "questions": QUESTIONS, "min_confidence": 0.5}

    async def exercise():
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            return await client.post("/v1/systemone", json=payload, headers=AUTH)

    response = asyncio.run(exercise())
    assert response.status_code == 200, response.text
    assert set(response.json()["answers"]) == {"department"}


def test_state_length_limits_are_honored(app, fake_jev):
    long_state = "x" * 500
    cases = [
        ({}, 500),
        ({"max_len": 50}, 50),
        ({"head_max_len": 10}, 10),
        ({"head_max_len": 100, "max_len": 30}, 30),
        ({"head_max_len": 30, "max_len": 100}, 30),
    ]
    for extra, expected_len in cases:
        fake_jev.received.clear()
        payload = {"state": long_state, "questions": QUESTIONS, **extra}

        async def exercise(payload=payload):
            async with AsyncClient(
                transport=ASGITransport(app=app), base_url="http://test"
            ) as client:
                return await client.post("/v1/systemone", json=payload, headers=AUTH)

        response = asyncio.run(exercise())
        assert response.status_code == 200, response.text
        assert len(fake_jev.received[-1]["state"]) == expected_len


def test_missing_usage_is_unmeasured_not_zero(monkeypatch, fake_jev):
    monkeypatch.setenv("MAESTRO_ALLOW_PRIVATE_URLS", "true")
    fake_jev.state["responder"] = lambda body: {
        "answers": {"q": {"type": "noul", "noul": 0.5}},
        "model": "jev-test",
    }
    agent = JevAgent(
        name="j",
        api_key=API_KEY,
        base_url=fake_jev.base_url,
        model="jev-test",
        default_questions={"q": NoulQuestion(instructions="Decide")},
    )
    result = agent.run("some state")
    assert result.ok(), result.error
    usage = result.usage[0]
    assert usage.input_tokens is None
    assert usage.output_tokens is None
    assert not usage.measured
    totals = UsageTotals.from_agent_usage({"j": result.usage})
    assert totals.unmeasured_calls == 1
    assert totals.input_tokens == 0
