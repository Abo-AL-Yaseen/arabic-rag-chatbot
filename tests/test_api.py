import pytest
from fastapi.testclient import TestClient
from qdrant_client import models


class PromptTokenizer:
    def apply_chat_template(self, messages, *, tokenize, add_generation_prompt):
        return "\n".join(message["content"] for message in messages)


@pytest.fixture
def api_client(monkeypatch, app_settings, embedding_model):
    from app import main
    from app.services import rag
    from app.services.ingestion import ingest_text

    def fake_generate(prompt, tokenizer, model):
        assert "سياق عربي تجريبي" in prompt
        assert "ما السؤال؟" in prompt
        return "إجابة تجريبية"

    monkeypatch.setattr(main, "load_models", lambda: (embedding_model, PromptTokenizer(), None))
    monkeypatch.setattr(rag, "generate_answer", fake_generate)

    db = main.connect_qdrant()
    try:
        db.create_collection(
            collection_name=app_settings.collection_name,
            vectors_config=models.VectorParams(size=2, distance=models.Distance.COSINE),
        )
        ingest_text("سياق عربي تجريبي", embedding_model, db)
    finally:
        db.close()

    with TestClient(main.app) as client:
        yield client


@pytest.fixture
def api_headers(app_settings):
    return {"X-API-Key": app_settings.api_key.get_secret_value()}


def test_health(api_client):
    response = api_client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "healthy"}


def test_query(api_client, api_headers):
    response = api_client.post("/query", json={"question": " ما السؤال؟ "}, headers=api_headers)
    assert response.status_code == 200
    assert response.json() == {"answer": "إجابة تجريبية"}


@pytest.mark.parametrize("body", [{}, {"question": 123}, {"question": ""}, {"question": " \t\n "}])
def test_query_rejects_invalid_body(api_client, api_headers, body):
    response = api_client.post("/query", json=body, headers=api_headers)
    assert response.status_code == 422


def test_ingest(api_client, api_headers, app_settings):
    response = api_client.post(
        "/ingest", json={"text": "واحد اثنان ثلاثة أربعة خمسة ستة سبعة ثمانية"}, headers=api_headers
    )
    assert response.status_code == 200
    assert response.json() == {"status": "success", "chunks_added": 3}
    assert api_client.app.state.client.count(app_settings.collection_name, exact=True).count == 4


@pytest.mark.parametrize("text", ["", " \t\n "])
def test_ingest_rejects_empty_text(api_client, api_headers, text):
    response = api_client.post("/ingest", json={"text": text}, headers=api_headers)
    assert response.status_code == 422


@pytest.mark.parametrize("path,body", [
    ("/query", {"question": "ما السؤال؟"}),
    ("/ingest", {"text": "سياق عربي تجريبي"}),
])
@pytest.mark.parametrize("headers", [{}, {"X-API-Key": "incorrect"}])
def test_protected_endpoints_reject_unauthorized_requests(api_client, path, body, headers):
    response = api_client.post(path, json=body, headers=headers)
    assert response.status_code == 401
    assert response.json() == {"detail": "Invalid or missing API key"}


@pytest.mark.parametrize("path,body,service,detail", [
    ("/query", {"question": "ما السؤال؟"}, "rag_pipeline", "Failed to generate answer"),
    ("/ingest", {"text": "سياق عربي تجريبي"}, "ingest_text", "Failed to ingest text"),
])
def test_failure_does_not_expose_exception(
    api_client, api_headers, monkeypatch, caplog, path, body, service, detail
):
    from app.api import routes

    def fail(*args):
        raise RuntimeError(api_headers["X-API-Key"])

    monkeypatch.setattr(routes, service, fail)
    response = api_client.post(path, json=body, headers=api_headers)
    assert response.status_code == 500
    assert response.json() == {"detail": detail}
    assert "RuntimeError" in caplog.text
    assert api_headers["X-API-Key"] not in caplog.text
