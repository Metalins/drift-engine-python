"""Asqav-compatible API layer for Metalins.

Allows drop-in replacement for ``asqav.Agent`` — a user migrating from Asqav
can change their import without modifying any other code:

    # Before (Asqav):
    from asqav import Agent
    asqav.init(api_key="sk_...")
    agent = Agent.create("my-agent")
    sig = agent.sign("api:call", {"model": "gpt-4"})

    # After (Drift Engine — same API, adds behavioral monitoring):
    from metalins_drift import Agent
    metalins_drift.init(api_key="ml_live_...")  # or METALINS_API_KEY env var
    agent = Agent.create("my-agent")
    sig = agent.sign("api:call", {"model": "gpt-4"})  # same call, same shape

Metalins is a superset of Asqav:
  - Same ``Agent.create()`` classmethod signature.
  - Same ``agent.sign()`` method (maps to log_event under the hood).
  - Additional behavioral monitoring (ICR/TWC/TTM/MVS) runs server-side
    and is transparent to the caller.
  - Algorithm: ``ml-dsa-65`` (FIPS 204) matching Asqav's default.

API key resolution order (mirrors Asqav):
  1. ``metalins.init(api_key=...)`` call.
  2. ``METALINS_API_KEY`` env var.
  3. ``ASQAV_API_KEY`` env var (migration convenience — same key shape won't
     work, but helps users find the right env var to rename).
"""
from __future__ import annotations

import hashlib
import os
from dataclasses import dataclass, field
from typing import Any

from metalins_drift.client import Client
from metalins_drift.mcp_session import AgentSession, derive_initial_digest
from metalins_drift.state import FileStateStore, StateStore, default_state_path
from metalins_drift.worker import CheckWorker

# Module-level API key set via metalins.init()
_api_key: str | None = None


def init(
    api_key: str | None = None,
    *,
    base_url: str | None = None,
) -> None:
    """Initialize the Metalins SDK with your API key.

    Mirrors ``asqav.init()``. Must be called once before using
    ``Agent.create()`` without passing an explicit api_key.

    Args:
        api_key: Your Metalins API key (``ml_live_...``). If None,
            the ``METALINS_API_KEY`` environment variable is used.
        base_url: Override the API base URL (for testing).
    """
    global _api_key
    _api_key = api_key or os.environ.get("METALINS_API_KEY") or os.environ.get("ASQAV_API_KEY")
    if not _api_key:
        raise ValueError(
            "No API key provided. Pass api_key= or set the METALINS_API_KEY "
            "environment variable."
        )


def _resolve_api_key(explicit: str | None = None) -> str:
    """Resolve the API key from explicit arg, module state, or env vars."""
    key = (
        explicit
        or _api_key
        or os.environ.get("METALINS_API_KEY")
        or os.environ.get("ASQAV_API_KEY")
    )
    if not key:
        raise ValueError(
            "No API key found. Call metalins.init(api_key='ml_live_...') "
            "or set the METALINS_API_KEY environment variable."
        )
    return key


@dataclass
class SignatureResponse:
    """Response from agent.sign() — mirrors asqav.SignatureResponse shape.

    Fields use the same names as Asqav's SignatureResponse so callers
    that introspect the response shape stay compatible.
    """
    signature_id: str
    agent_id: str
    action_type: str
    payload: dict[str, Any] | None
    algorithm: str
    signed_at: float
    event_count: int
    verification_url: str
    # Metalins-specific: behavioral monitoring is happening server-side
    metalins_behavioral_monitoring: bool = True

    def __repr__(self) -> str:
        return (
            f"SignatureResponse(agent_id={self.agent_id!r}, "
            f"action_type={self.action_type!r}, "
            f"signature_id={self.signature_id!r})"
        )


class AsqavCompatAgent:
    """Asqav-compatible Agent class for Metalins.

    Drop-in replacement for ``asqav.Agent``. Metalins is a superset:
    the same API surface, plus behavioral monitoring (ICR/TWC/TTM/MVS)
    that runs transparently server-side.

    Usage mirrors Asqav exactly::

        from metalins_drift import Agent
        import metalins_drift

        metalins.init(api_key="ml_live_...")
        agent = Agent.create("my-agent")
        sig = agent.sign("api:call", {"model": "gpt-4"})
    """

    def __init__(
        self,
        api_key: str,
        name: str | None = None,
        *,
        algorithm: str = "ml-dsa-65",
        capabilities: list[str] | None = None,
        base_url: str | None = None,
        store: StateStore | None = None,
        model: str | None = None,
        framework: str | None = None,
        metadata: dict[str, Any] | None = None,
        poll_interval: float = 30.0,
        _adopt: tuple[str, str] | None = None,
    ):
        """Create or resume an agent.

        Prefer ``Agent.create()`` for new agents (Asqav-compatible path).
        """
        if _adopt is None and not name:
            raise ValueError(
                "Agent(...) needs a name — or use Agent.attach() to connect "
                "an existing agent."
            )
        self.name = name
        self.algorithm = algorithm
        self.capabilities = capabilities or []
        self._api_key = api_key
        self._base_url = base_url
        self._client = Client(api_key, base_url=base_url)
        store_key = name or (_adopt[0] if _adopt else "agent")
        self._store: StateStore = store or FileStateStore(
            default_state_path(store_key)
        )
        self._session = self._register_or_attach(
            model=model, framework=framework, metadata=metadata, adopt=_adopt
        )
        self._worker = CheckWorker(self._session, interval=poll_interval)
        # Asqav-compatible fields (from AgentResponse shape)
        self.agent_id: str = self._session.agent_id
        self.public_key: str = ""  # Metalins keys are server-side; not exposed
        self.key_id: str = f"metalins-{self._session.agent_id}"

    @classmethod
    def create(
        cls,
        name: str,
        algorithm: str = "ml-dsa-65",
        capabilities: list[str] | None = None,
        *,
        api_key: str | None = None,
        base_url: str | None = None,
        store: StateStore | None = None,
        model: str | None = None,
        framework: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> "AsqavCompatAgent":
        """Create a new agent (Asqav-compatible classmethod).

        Mirrors ``asqav.Agent.create()``. The API key is resolved from
        ``metalins.init()`` or the ``METALINS_API_KEY`` env var.

        Args:
            name: Human-readable name for the agent.
            algorithm: Signing algorithm. ``ml-dsa-65`` (FIPS 204) is the
                default, matching Asqav. Metalins also supports ``ed25519``
                and ``es256``.
            capabilities: Optional list of capability strings.
            api_key: Explicit API key override.

        Returns:
            An AsqavCompatAgent instance, ready to use.
        """
        resolved_key = _resolve_api_key(api_key)
        return cls(
            resolved_key,
            name=name,
            algorithm=algorithm,
            capabilities=capabilities,
            base_url=base_url,
            store=store,
            model=model,
            framework=framework,
            metadata=metadata,
        )

    @classmethod
    def attach(
        cls,
        api_key: str,
        agent_id: str,
        agent_secret: str,
        *,
        name: str | None = None,
        base_url: str | None = None,
        store: StateStore | None = None,
        poll_interval: float = 30.0,
    ) -> "AsqavCompatAgent":
        """Connect to an agent that already exists."""
        return cls(
            api_key,
            name=name,
            base_url=base_url,
            store=store,
            poll_interval=poll_interval,
            _adopt=(agent_id, agent_secret),
        )

    @classmethod
    def get(
        cls,
        agent_id: str,
        agent_secret: str,
        *,
        api_key: str | None = None,
        base_url: str | None = None,
        store: StateStore | None = None,
        poll_interval: float = 30.0,
    ) -> "AsqavCompatAgent":
        """Retrieve an agent by ID (Asqav-compatible classmethod).

        Mirrors ``asqav.Agent.get(agent_id)``. Because Metalins stores
        the secret locally (not on the server), the caller must supply
        the ``agent_secret`` that was issued at registration time.

        Args:
            agent_id: The agent ID to retrieve.
            agent_secret: The agent secret issued at registration.
            api_key: Explicit API key override (or use metalins.init()).

        Returns:
            An AsqavCompatAgent instance ready to use.
        """
        resolved_key = _resolve_api_key(api_key)
        return cls(
            resolved_key,
            base_url=base_url,
            store=store,
            poll_interval=poll_interval,
            _adopt=(agent_id, agent_secret),
        )

    def _register_or_attach(
        self,
        *,
        model: str | None,
        framework: str | None,
        metadata: dict[str, Any] | None,
        adopt: tuple[str, str] | None,
    ) -> AgentSession:
        saved = self._store.load()
        if saved is not None:
            return self._client.attach_session(AgentSession.from_dict(saved))
        if adopt is not None:
            agent_id, secret = adopt
            session = AgentSession(
                agent_id=agent_id,
                agent_secret=secret,
                event_count=0,
                digest_history={0: derive_initial_digest(secret)},
                _client=self._client,
            )
            self._store.save(session.to_dict())
            return session
        session = self._client.start_session(
            name=self.name,
            model=model,
            framework=framework,
            metadata=metadata,
        )
        self._store.save(session.to_dict())
        return session

    # ------------------------------------------------------------------ API

    @property
    def session(self) -> AgentSession:
        """The underlying ``AgentSession`` — for callers that need the
        lower-level primitives directly.

        Mirrors the ``session`` property on the legacy ``Agent`` class so
        existing code that accesses ``agent.session`` keeps working.
        """
        return self._session

    def sign(
        self,
        action_type: str,
        context: dict[str, Any] | None = None,
        *,
        # Asqav compatibility kwargs — accepted and stored in metadata
        model_name: str | None = None,
        tool_name: str | None = None,
        trace_id: str | None = None,
        parent_id: str | None = None,
        **kwargs: Any,
    ) -> SignatureResponse:
        """Sign an action (Asqav-compatible).

        Maps to Metalins ``agent.log()`` under the hood. The action_type and
        context are hashed and recorded as the event payload. This is the
        core Asqav-compatible signing method.

        Args:
            action_type: Type of action, e.g. ``"api:call"``, ``"read:data"``.
            context: Optional dict with additional context. The values are
                hashed before transmission (privacy-preserving).
            model_name: Optional model name (metadata).
            tool_name: Optional tool name (metadata).
            trace_id: Optional trace correlation ID.
            parent_id: Optional parent action ID.

        Returns:
            A ``SignatureResponse`` with signature details.
        """
        # Hash input/output — raw data never leaves the process (privacy-preserving)
        input_str = action_type
        output_str = (
            context if isinstance(context, str)
            else str(context) if context is not None
            else "{}"
        )
        input_hash = hashlib.sha256(input_str.encode("utf-8")).hexdigest()
        output_hash = hashlib.sha256(output_str.encode("utf-8")).hexdigest()

        # Build metadata for the event record
        meta: dict[str, Any] = {"action_type": action_type, "algorithm": self.algorithm}
        if context:
            meta["context_hash"] = output_hash
        if model_name:
            meta["model_name"] = model_name
        if tool_name:
            meta["tool_name"] = tool_name
        if trace_id:
            meta["trace_id"] = trace_id
        if parent_id:
            meta["parent_id"] = parent_id

        # Log the event via the Metalins session
        resp = self._session.log_event(
            input_str.encode("utf-8"),
            output_str.encode("utf-8"),
            metadata=meta,
        )
        self._store.save(self._session.to_dict())

        import time as _time
        return SignatureResponse(
            signature_id=f"sig_{self.agent_id}_{resp.get('event_count', 0)}",
            agent_id=self.agent_id,
            action_type=action_type,
            payload=context,
            algorithm=self.algorithm,
            signed_at=_time.time(),
            event_count=resp.get("event_count", 0),
            verification_url=(
                f"https://metalins.ai/verify/{self.agent_id}"
            ),
        )

    def log(
        self,
        input: str | bytes,
        output: str | bytes,
        metadata: dict[str, Any] | None = None,
    ) -> dict:
        """Record one interaction (Metalins native API).

        Also available as ``sign()`` for Asqav compatibility.
        """
        response = self._session.log_event(input, output, metadata=metadata)
        self._store.save(self._session.to_dict())
        return response

    def start(self) -> "AsqavCompatAgent":
        """Begin answering verification checks in the background."""
        self._worker.start()
        return self

    def stop(self) -> None:
        """Stop the background loop and close the HTTP client."""
        self._worker.stop()
        self._store.save(self._session.to_dict())
        self._client.close()

    def poll_now(self) -> int:
        """Answer any pending checks immediately."""
        return self._worker.poll_once()

    def get_status(self) -> dict:
        """Read this agent's verification status from the server."""
        return self._session.get_status()

    def issue_proof(self, *, ttl_seconds: int = 3600, scope: str | None = None) -> dict:
        """Issue a signed identity proof for this agent."""
        return self._session.issue_proof(ttl_seconds=ttl_seconds, scope=scope)

    def __enter__(self) -> "AsqavCompatAgent":
        return self.start()

    def __exit__(self, *_exc: object) -> None:
        self.stop()

    def __repr__(self) -> str:
        return (
            f"Agent(agent_id={self.agent_id!r}, name={self.name!r}, "
            f"algorithm={self.algorithm!r})"
        )
