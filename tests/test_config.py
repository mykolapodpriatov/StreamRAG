"""Qdrant settings follow the documented defaults unless the env var is set."""

from config import qdrant_collection, qdrant_url


def test_empty_environment_uses_the_documented_defaults(monkeypatch):
    monkeypatch.delenv("QDRANT_URL", raising=False)
    monkeypatch.delenv("QDRANT_COLLECTION", raising=False)
    monkeypatch.setenv("QDRANT_URL", "   ")
    monkeypatch.setenv("QDRANT_COLLECTION", "")

    assert qdrant_url() == "http://localhost:6333"
    assert qdrant_collection() == "streamrag_entries"


def test_a_set_env_var_wins(monkeypatch):
    monkeypatch.setenv("QDRANT_URL", "http://qdrant:6333")
    monkeypatch.setenv("QDRANT_COLLECTION", "news")

    assert qdrant_url() == "http://qdrant:6333"
    assert qdrant_collection() == "news"
