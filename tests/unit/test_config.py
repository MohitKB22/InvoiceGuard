from __future__ import annotations

from app.config import Settings


def test_list_settings_read_from_environment_as_csv(monkeypatch):  # type: ignore[no-untyped-def]
    monkeypatch.setenv("API_KEYS", "04Wo-key, second-key")
    monkeypatch.setenv("EXTRACTION_CHAIN", "rules,anthropic")
    s = Settings(_env_file=None)
    assert s.api_keys == ["04Wo-key", "second-key"]
    assert s.extraction_chain == ["rules", "anthropic"]


def test_json_list_still_accepted(monkeypatch):  # type: ignore[no-untyped-def]
    monkeypatch.setenv("API_KEYS", '["a", "b"]')
    assert Settings(_env_file=None).api_keys == ["a", "b"]


def test_database_url_normalised_for_psycopg3():
    s = Settings(_env_file=None, database_url="postgres://u:p@h/db?sslmode=require")
    assert s.sqlalchemy_url == "postgresql+psycopg://u:p@h/db?sslmode=require"
    assert s.psycopg_url == "postgresql://u:p@h/db?sslmode=require"
