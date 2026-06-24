"""Tests for the no-default-server policy (gh-96).

After the self-hosting pivot the SDK has no default server. The base URL must
come from an explicit ``base_url`` argument or the ``METALINS_BASE_URL``
environment variable; otherwise a ``ConfigurationError`` is raised.

Resolution order covered:
  - explicit base_url wins.
  - else METALINS_BASE_URL env var.
  - else ConfigurationError with setup guidance.
"""
from __future__ import annotations

import pytest

import metalins_drift
from metalins_drift.client import BASE_URL_ENV, Client, resolve_base_url
from metalins_drift.errors import ConfigurationError


@pytest.fixture(autouse=True)
def _clear_base_url_env(monkeypatch):
    """Every test starts with METALINS_BASE_URL unset for isolation."""
    monkeypatch.delenv(BASE_URL_ENV, raising=False)


def test_missing_base_url_raises_configuration_error():
    with pytest.raises(ConfigurationError) as exc:
        Client(api_key="ml_test")
    msg = str(exc.value)
    assert "METALINS_BASE_URL is required" in msg
    assert "self-hosted Drift Engine" in msg


def test_explicit_base_url_is_used():
    c = Client(api_key="ml_test", base_url="https://my-server.example.com/")
    # Trailing slash is normalized away.
    assert c.base_url == "https://my-server.example.com"


def test_env_var_supplies_base_url(monkeypatch):
    monkeypatch.setenv(BASE_URL_ENV, "http://localhost:8000")
    c = Client(api_key="ml_test")
    assert c.base_url == "http://localhost:8000"


def test_explicit_arg_overrides_env(monkeypatch):
    monkeypatch.setenv(BASE_URL_ENV, "http://localhost:8000")
    c = Client(api_key="ml_test", base_url="https://override.example.com")
    assert c.base_url == "https://override.example.com"


def test_blank_base_url_is_rejected():
    with pytest.raises(ConfigurationError):
        Client(api_key="ml_test", base_url="   ")


def test_resolve_base_url_helper():
    assert resolve_base_url("http://h:1/") == "http://h:1"
    with pytest.raises(ConfigurationError):
        resolve_base_url(None)


def test_agent_create_requires_base_url(monkeypatch):
    """The Asqav-compatible Agent facade surfaces the same error."""
    with pytest.raises(ConfigurationError):
        metalins_drift.Agent.create("bot", api_key="ml_test")


def test_configuration_error_is_exported():
    assert metalins_drift.ConfigurationError is ConfigurationError
