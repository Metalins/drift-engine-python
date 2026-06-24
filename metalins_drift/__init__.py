"""Drift Engine SDK (metalins-drift) — client for AI agent identity verification.

Apache 2.0. Copyright 2026 Jose Hernandez (Metalins).

A thin wrapper over the Drift Engine developer API. It handles the client
side of the verification protocol:
- captures your agent's behavior and reports it to the Metalins server,
- answers the server's verification checks automatically,
- receives signed identity claims.

All scoring and comparison logic runs server-side.

Metalins is API-compatible with Asqav (github.com/jagmarques/asqav-sdk).
Users migrating from Asqav can change their import without modifying
any other code::

    # Before:
    from asqav import Agent
    asqav.init(api_key="sk_...")

    # After (same API, adds behavioral monitoring):
    from metalins_drift import Agent
    metalins_drift.init(api_key="ml_live_...")

Two entry points:
- `Agent` — the high-level facade: Asqav-compatible ``create()`` +
  ``sign()``, plus Metalins-native ``log()``. Background loop answers
  verification checks, ``start()/log()/stop()``.
- `Client` + `AgentSession` — the lower-level primitives `Agent` is
  built from, for callers that want to drive the protocol themselves.
"""
from metalins_drift.client import Client
# Agent is the Asqav-compatible high-level facade (superset of the legacy Agent).
from metalins_drift.asqav_compat import AsqavCompatAgent as Agent, init, SignatureResponse
from metalins_drift.worker import CheckWorker
from metalins_drift.state import FileStateStore, StateStore, default_state_path
from metalins_drift.mcp_session import (
    AgentSession,
    compute_check_answer,
    derive_initial_digest,
    derive_next_digest,
)
from metalins_drift.errors import (
    MetalinsError,
    AuthenticationError,
    AgentNotFound,
    ServerError,
    ConfigurationError,
)

__version__ = "0.5.0"

__all__ = [
    # Primary entry points
    "Agent",            # Asqav-compatible high-level facade
    "init",             # Module-level init (mirrors asqav.init)
    "SignatureResponse", # Asqav-compatible response type
    # Lower-level primitives
    "Client",
    "CheckWorker",
    "StateStore",
    "FileStateStore",
    "default_state_path",
    "AgentSession",
    "compute_check_answer",
    "derive_initial_digest",
    "derive_next_digest",
    # Exceptions
    "MetalinsError",
    "AuthenticationError",
    "AgentNotFound",
    "ServerError",
    "ConfigurationError",
]
