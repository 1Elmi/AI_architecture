import os

os.environ["DATABASE_URL"] = "sqlite://"

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from db import Base, User, get_session, hash_api_key
from main import app, ml
from schemas import ModerationRequest

API_KEY = "sk-test-key"
HEADERS = {"Authorization": f"Bearer {API_KEY}"}


def fake_classifier(text: str):
    if "bad" in text.lower() or "awful" in text.lower():
        return [{"label": "NEGATIVE", "score": 0.99}]
    return [{"label": "POSITIVE", "score": 0.98}]


@pytest.fixture
def client():
    engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(engine)
    TestingSession = sessionmaker(bind=engine)

    def override_session():
        with TestingSession() as session:
            yield session

    app.dependency_overrides[get_session] = override_session

    with TestingSession() as session:
        session.add(User(api_key_hash=hash_api_key(API_KEY)))
        session.commit()

    ml["sentiment"] = fake_classifier

    yield TestClient(app)

    app.dependency_overrides.clear()
    ml.clear()


def test_valid_moderation_request_strips_whitespace():
    req = ModerationRequest(text="   Hello world!   ")
    assert req.text == "Hello world!"


def test_validator_rejects_whitespace_only():
    with pytest.raises(ValidationError) as exc_info:
        ModerationRequest(text="     ")
    assert "String should have at least 2 characters" in str(exc_info.value)


def test_validator_rejects_urls():
    with pytest.raises(ValidationError) as exc_info:
        ModerationRequest(text="Click https://example.com now")
    assert "URLs are not permitted" in str(exc_info.value)


def test_validator_rejects_repetitive_spam():
    with pytest.raises(ValidationError) as exc_info:
        ModerationRequest(text="aaaaaaaaaa")
    assert "repetitive spam" in str(exc_info.value)


def test_health_check(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "healthy", "model_loaded": True}


def test_health_reports_degraded(client):
    ml.clear()
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "degraded", "model_loaded": False}


def test_auth_missing_and_invalid(client):
    payload = {"text": "Nice job"}
    assert client.post("/v1/moderate", json=payload).status_code == 401
    assert client.post(
        "/v1/moderate",
        json=payload,
        headers={"Authorization": "Bearer nope"},
    ).status_code == 401


def test_moderate_positive_and_negative(client):
    pos = client.post(
        "/v1/moderate",
        json={"text": "Love this"},
        headers=HEADERS,
    )
    assert pos.status_code == 200
    assert pos.json()["user_id"] == 1
    assert pos.json()["decision"] == "approved"
    assert pos.json()["confidence"] > 0.9

    neg = client.post(
        "/v1/moderate",
        json={"text": "This is bad"},
        headers=HEADERS,
    )
    assert neg.status_code == 200
    assert neg.json()["decision"] == "flagged"
    assert neg.json()["confidence"] > 0.9


def test_invalid_url_returns_422(client):
    response = client.post(
        "/v1/moderate",
        json={"text": "Visit https://spam.example.com"},
        headers=HEADERS,
    )
    assert response.status_code == 422


def test_rate_limit_and_usage(client):
    payload = {"text": "Nice job"}
    for _ in range(5):
        response = client.post("/v1/moderate", json=payload, headers=HEADERS)
        assert response.status_code == 200

    limited = client.post("/v1/moderate", json=payload, headers=HEADERS)
    assert limited.status_code == 429

    usage = client.get("/v1/usage", headers=HEADERS)
    assert usage.status_code == 200
    assert usage.json() == {"user_id": 1, "total_requests": 5}


def test_usage_requires_auth(client):
    assert client.get("/v1/usage").status_code == 401
