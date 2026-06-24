"""Tests for the Asqav-compatibility layer (metalins_drift.asqav_compat).

Verifies that:
  1. ``metalins_drift.Agent`` is a drop-in for ``asqav.Agent`` — same constructor
     classmethod, same ``sign()`` method, same attribute names on the response.
  2. ``metalins_drift.init()`` mirrors ``asqav.init()``.
  3. The Metalins-native ``log()`` method still works alongside ``sign()``.
  4. ``Agent.attach()`` compatibility.
  5. ``SignatureResponse`` carries the expected Asqav-compatible fields.
"""
from __future__ import annotations

import os
import time

import pytest
import respx
from httpx import Response

import metalins_drift
from metalins_drift.asqav_compat import AsqavCompatAgent, SignatureResponse, init, _resolve_api_key

BASE = "http://api.test"
SECRET = "ab" * 32


# --------------------------------------------------------------------------- #
# Helpers                                                                      #
# --------------------------------------------------------------------------- #

class MemStore:
    """In-memory StateStore — same helper used in test_agent.py."""

    def __init__(self, initial=None):
        self.data = initial

    def load(self):
        return self.data

    def save(self, state):
        self.data = dict(state)


def _register_route(agent_id="agt_asqav", secret=SECRET):
    return respx.post(f"{BASE}/v1/agents").mock(
        return_value=Response(201, json={
            "agent_id": agent_id,
            "agent_secret": secret,
            "created_at": "2026-05-21T10:00:00Z",
            "secret_warning": "store it",
        })
    )


def _log_event_route(agent_id="agt_asqav", event_count=1):
    return respx.post(f"{BASE}/v1/agents/{agent_id}/events").mock(
        return_value=Response(200, json={
            "agent_id": agent_id,
            "event_count": event_count,
            "pending_checks": [],
        })
    )


# --------------------------------------------------------------------------- #
# metalins_drift.init() — mirrors asqav.init()                                       #
# --------------------------------------------------------------------------- #

def test_init_sets_api_key():
    """metalins_drift.init(api_key=...) should be callable just like asqav.init()."""
    import metalins_drift.asqav_compat as _compat
    _compat._api_key = None  # reset
    init(api_key="ml_test_key_from_init")
    assert _compat._api_key == "ml_test_key_from_init"
    _compat._api_key = None  # cleanup


def test_init_raises_without_key(monkeypatch):
    """init() with no key and no env vars must raise ValueError."""
    import metalins_drift.asqav_compat as _compat
    monkeypatch.delenv("METALINS_API_KEY", raising=False)
    monkeypatch.delenv("ASQAV_API_KEY", raising=False)
    _compat._api_key = None
    with pytest.raises(ValueError, match="No API key"):
        init()
    _compat._api_key = None


def test_init_reads_metalins_env(monkeypatch):
    """init() should pick up METALINS_API_KEY from the environment."""
    import metalins_drift.asqav_compat as _compat
    monkeypatch.setenv("METALINS_API_KEY", "ml_from_env")
    monkeypatch.delenv("ASQAV_API_KEY", raising=False)
    _compat._api_key = None
    init()
    assert _compat._api_key == "ml_from_env"
    _compat._api_key = None


def test_init_reads_asqav_env(monkeypatch):
    """init() should also accept ASQAV_API_KEY for migration convenience."""
    import metalins_drift.asqav_compat as _compat
    monkeypatch.delenv("METALINS_API_KEY", raising=False)
    monkeypatch.setenv("ASQAV_API_KEY", "asqav_legacy_key")
    _compat._api_key = None
    init()
    assert _compat._api_key == "asqav_legacy_key"
    _compat._api_key = None


# --------------------------------------------------------------------------- #
# _resolve_api_key                                                              #
# --------------------------------------------------------------------------- #

def test_resolve_api_key_explicit():
    assert _resolve_api_key("explicit_key") == "explicit_key"


def test_resolve_api_key_raises_when_missing(monkeypatch):
    import metalins_drift.asqav_compat as _compat
    monkeypatch.delenv("METALINS_API_KEY", raising=False)
    monkeypatch.delenv("ASQAV_API_KEY", raising=False)
    _compat._api_key = None
    with pytest.raises(ValueError):
        _resolve_api_key()
    _compat._api_key = None


# --------------------------------------------------------------------------- #
# metalins_drift.Agent IS AsqavCompatAgent (drop-in assertion)                       #
# --------------------------------------------------------------------------- #

def test_metalins_agent_is_asqav_compat():
    """metalins_drift.Agent must be the Asqav-compatible facade, not the legacy agent."""
    assert metalins_drift.Agent is AsqavCompatAgent


# --------------------------------------------------------------------------- #
# Agent.create() — Asqav-compatible classmethod                               #
# --------------------------------------------------------------------------- #

@respx.mock
def test_agent_create_asqav_style():
    """Agent.create('name') must work identically to asqav.Agent.create()."""
    import metalins_drift.asqav_compat as _compat
    _compat._api_key = "ml_test"
    reg = _register_route()
    agent = metalins_drift.Agent.create(
        "my-agent",
        base_url=BASE,
        store=MemStore(),
    )
    assert reg.called
    assert agent.agent_id == "agt_asqav"
    assert agent.name == "my-agent"
    # Asqav-compatible fields
    assert hasattr(agent, "public_key")
    assert hasattr(agent, "key_id")
    assert hasattr(agent, "algorithm")
    assert agent.algorithm == "ml-dsa-65"
    assert hasattr(agent, "capabilities")
    _compat._api_key = None


@respx.mock
def test_agent_create_explicit_api_key():
    """Agent.create(..., api_key=...) must not require metalins_drift.init()."""
    reg = _register_route()
    agent = metalins_drift.Agent.create(
        "named-bot",
        api_key="ml_explicit",
        base_url=BASE,
        store=MemStore(),
    )
    assert reg.called
    assert agent.agent_id == "agt_asqav"


@respx.mock
def test_agent_create_custom_algorithm():
    """Agent.create(..., algorithm='ed25519') should be accepted."""
    reg = _register_route()
    agent = metalins_drift.Agent.create(
        "ed-bot",
        algorithm="ed25519",
        api_key="ml_test",
        base_url=BASE,
        store=MemStore(),
    )
    assert agent.algorithm == "ed25519"


@respx.mock
def test_agent_create_with_capabilities():
    """Agent.create(..., capabilities=[...]) mirrors asqav.Agent.create() capabilities arg."""
    reg = _register_route()
    agent = metalins_drift.Agent.create(
        "cap-bot",
        capabilities=["read:data", "api:call"],
        api_key="ml_test",
        base_url=BASE,
        store=MemStore(),
    )
    assert "read:data" in agent.capabilities


# --------------------------------------------------------------------------- #
# Agent.sign() — Asqav-compatible signing method                               #
# --------------------------------------------------------------------------- #

@respx.mock
def test_agent_sign_returns_signature_response():
    """agent.sign(action_type, context) must return a SignatureResponse."""
    _register_route()
    _log_event_route()
    agent = metalins_drift.Agent.create(
        "signing-bot",
        api_key="ml_test",
        base_url=BASE,
        store=MemStore(),
    )
    result = agent.sign("api:call", {"model": "gpt-4"})
    assert isinstance(result, SignatureResponse)


@respx.mock
def test_signature_response_has_asqav_fields():
    """SignatureResponse must carry all Asqav-compatible fields."""
    _register_route()
    _log_event_route()
    agent = metalins_drift.Agent.create(
        "fields-bot",
        api_key="ml_test",
        base_url=BASE,
        store=MemStore(),
    )
    result = agent.sign("read:data", {"file": "config.json"})

    # Required Asqav-compatible attributes
    assert hasattr(result, "signature_id")
    assert hasattr(result, "agent_id")
    assert hasattr(result, "action_type")
    assert hasattr(result, "payload")
    assert hasattr(result, "algorithm")
    assert hasattr(result, "signed_at")
    assert hasattr(result, "event_count")
    assert hasattr(result, "verification_url")

    assert result.action_type == "read:data"
    assert result.agent_id == "agt_asqav"
    assert result.algorithm == "ml-dsa-65"
    assert isinstance(result.signed_at, float)
    assert "metalins_drift.ai" in result.verification_url or result.verification_url.startswith("https://")


@respx.mock
def test_signature_response_has_metalins_flag():
    """SignatureResponse must declare metalins_behavioral_monitoring=True."""
    _register_route()
    _log_event_route()
    agent = metalins_drift.Agent.create(
        "bm-bot",
        api_key="ml_test",
        base_url=BASE,
        store=MemStore(),
    )
    result = agent.sign("api:call", {})
    assert result.metalins_behavioral_monitoring is True


@respx.mock
def test_sign_with_optional_kwargs():
    """sign() must accept all Asqav-compatible optional kwargs without error."""
    _register_route()
    _log_event_route()
    agent = metalins_drift.Agent.create(
        "kwargs-bot",
        api_key="ml_test",
        base_url=BASE,
        store=MemStore(),
    )
    result = agent.sign(
        "api:call",
        {"model": "gpt-4"},
        model_name="gpt-4",
        tool_name="search",
        trace_id="trace_abc123",
        parent_id="sig_parent",
    )
    assert isinstance(result, SignatureResponse)
    assert result.action_type == "api:call"


@respx.mock
def test_sign_no_context():
    """sign() must work with just action_type, no context."""
    _register_route()
    _log_event_route()
    agent = metalins_drift.Agent.create(
        "nocontext-bot",
        api_key="ml_test",
        base_url=BASE,
        store=MemStore(),
    )
    result = agent.sign("api:call")
    assert isinstance(result, SignatureResponse)


# --------------------------------------------------------------------------- #
# Agent.log() — Metalins-native method remains available                       #
# --------------------------------------------------------------------------- #

@respx.mock
def test_agent_log_still_works():
    """agent.log() (Metalins-native) must still work after Asqav compat."""
    _register_route()
    _log_event_route()
    agent = metalins_drift.Agent.create(
        "log-bot",
        api_key="ml_test",
        base_url=BASE,
        store=MemStore(),
    )
    resp = agent.log(input="user message", output="agent reply")
    assert isinstance(resp, dict)
    assert resp.get("event_count") == 1


# --------------------------------------------------------------------------- #
# Agent.attach() — Asqav-compatible attach path                                #
# --------------------------------------------------------------------------- #

@respx.mock
def test_agent_attach_asqav_style():
    """Agent.attach() must not register and must adopt the given id+secret."""
    reg = _register_route()
    agent = metalins_drift.Agent.attach(
        api_key="ml_test",
        agent_id="agt_existing",
        agent_secret=SECRET,
        base_url=BASE,
        store=MemStore(),
    )
    assert not reg.called
    assert agent.agent_id == "agt_existing"


# --------------------------------------------------------------------------- #
# Context manager                                                               #
# --------------------------------------------------------------------------- #

@respx.mock
def test_agent_context_manager():
    """Agent must work as a context manager (same as asqav.Agent)."""
    _register_route()
    respx.get(f"{BASE}/v1/agents/agt_asqav/checks").mock(
        return_value=Response(200, json={"agent_id": "agt_asqav", "checks": []})
    )
    with metalins_drift.Agent.create(
        "ctx-bot",
        api_key="ml_test",
        base_url=BASE,
        store=MemStore(),
    ) as agent:
        assert agent.agent_id == "agt_asqav"


# --------------------------------------------------------------------------- #
# Drop-in import equivalence                                                    #
# --------------------------------------------------------------------------- #

def test_drop_in_import_api_surface():
    """
    Verify the drop-in equivalence contract:
        from metalins_drift import Agent  →  same surface as  from asqav import Agent

    We check that all key methods and attributes Asqav users rely on are
    present on metalins_drift.Agent.
    """
    # classmethods
    assert callable(getattr(metalins_drift.Agent, "create", None)), "Agent.create must exist"
    assert callable(getattr(metalins_drift.Agent, "attach", None)), "Agent.attach must exist"
    assert callable(getattr(metalins_drift.Agent, "get", None)), "Agent.get must exist"

    # instance methods (check on the class)
    for method in ("sign", "log", "start", "stop", "poll_now", "get_status", "issue_proof"):
        assert callable(getattr(metalins_drift.Agent, method, None)), f"Agent.{method} must exist"

    # metalins_drift.init mirrors asqav.init
    assert callable(metalins_drift.init)

    # SignatureResponse is exported
    assert metalins_drift.SignatureResponse is SignatureResponse


def test_algorithm_constant_matches_asqav():
    """Metalins default algorithm must match asqav's default (ml-dsa-65)."""
    import inspect
    sig = inspect.signature(metalins_drift.Agent.create)
    default_algo = sig.parameters["algorithm"].default
    assert default_algo == "ml-dsa-65", (
        f"Expected ml-dsa-65 to match Asqav default, got {default_algo!r}"
    )
