"""Model backend for the Anthropic Messages API (official SDK, no agent framework).

Each call is one stateless Messages request: system prompt, one user message that
carries the context items and the instruction, and (for subagents and the planner)
a structured-output JSON schema. Context items are rendered as tagged text, which
means the receiving model prefills them again; that is exactly the cost a
cache-transfer backend would remove (see backend.py and the README).

Retries: the SDK retries transport failures itself (429, 5xx, connection errors,
honouring retry-after). Those inner retries are not visible in our trace. Errors
that still escape become ``BackendError`` and the executor's own policy applies.
Server-side refusal fallbacks are deliberately not enabled: the harness owns
escalation, so the trace always shows which model really answered.

Credentials: ``SUBROUTER_ANTHROPIC_API_KEY`` if set (a project-specific name, so it
does not affect other tools that read ANTHROPIC_API_KEY), otherwise the SDK's
default resolution (ANTHROPIC_API_KEY, ANTHROPIC_AUTH_TOKEN, an ``ant auth login``
profile). The key is never printed or logged.

Endpoint: always the public API (``https://api.anthropic.com``), or
``SUBROUTER_ANTHROPIC_BASE_URL`` if set. The SDK would otherwise honour an inherited
``ANTHROPIC_BASE_URL``; some developer tools set that variable for their own
traffic, and this project must not send its calls there.
"""

from __future__ import annotations

import os
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import anthropic

from subrouter.backend import (
    BackendError,
    GenerationRequest,
    GenerationResult,
    ModelBackend,
    StopReason,
    Usage,
)

API_KEY_ENV = "SUBROUTER_ANTHROPIC_API_KEY"
BASE_URL_ENV = "SUBROUTER_ANTHROPIC_BASE_URL"
PUBLIC_API_URL = "https://api.anthropic.com"

_STOP_REASONS: dict[str, StopReason] = {
    "end_turn": StopReason.END_TURN,
    "max_tokens": StopReason.MAX_TOKENS,
    "refusal": StopReason.REFUSAL,
    "stop_sequence": StopReason.STOP_SEQUENCE,
}


def credentials_source() -> str | None:
    """Where credentials would come from, without reading or revealing them."""
    for name in (API_KEY_ENV, "ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN"):
        if os.environ.get(name):
            return f"environment variable {name}"
    candidates: list[Path] = []
    if config_dir := os.environ.get("ANTHROPIC_CONFIG_DIR"):
        candidates.append(Path(config_dir))
    if appdata := os.environ.get("APPDATA"):
        candidates.append(Path(appdata) / "Anthropic")
    candidates.append(Path.home() / ".config" / "anthropic")
    for directory in candidates:
        if (directory / "credentials" / "default.json").exists():
            return f"ant auth login profile in {directory}"
    return None


def base_url() -> str:
    return os.environ.get(BASE_URL_ENV) or PUBLIC_API_URL


def make_client(*, timeout_s: float, max_retries: int = 2) -> anthropic.AsyncAnthropic:
    key = os.environ.get(API_KEY_ENV)
    if key:
        return anthropic.AsyncAnthropic(
            api_key=key, base_url=base_url(), timeout=timeout_s, max_retries=max_retries
        )
    return anthropic.AsyncAnthropic(base_url=base_url(), timeout=timeout_s, max_retries=max_retries)


def render_user_content(request: GenerationRequest) -> str:
    """Context items as tagged blocks, then the instruction."""
    parts: list[str] = []
    for item in request.context:
        source = f"model:{item.produced_by}" if item.produced_by else "user"
        parts.append(f'<context name="{item.label}" source="{source}">\n{item.text}\n</context>')
    parts.append(f"<task>\n{request.instruction}\n</task>")
    return "\n\n".join(parts)


def render_user_blocks(request: GenerationRequest) -> list[dict[str, Any]]:
    """One text block per context item, then the instruction.

    The last context block carries an explicit cache breakpoint, so the shared
    prefix (system + context) is cached and the next turn, which appends to it,
    can read it back. Automatic caching would put the breakpoint after the
    instruction, which changes every turn, and would only ever pay the write.
    """
    blocks: list[dict[str, Any]] = []
    for item in request.context:
        source = f"model:{item.produced_by}" if item.produced_by else "user"
        blocks.append(
            {
                "type": "text",
                "text": f'<context name="{item.label}" source="{source}">\n{item.text}\n</context>',
            }
        )
    blocks[-1]["cache_control"] = {"type": "ephemeral"}
    blocks.append({"type": "text", "text": f"<task>\n{request.instruction}\n</task>"})
    return blocks


class AnthropicBackend:
    """``ModelBackend`` over ``client.messages.create``."""

    provider = "anthropic"

    def __init__(self, client: Any) -> None:
        # Typed as Any so tests can pass a stub with the same ``messages.create`` shape.
        self._client = client

    @staticmethod
    def build_params(request: GenerationRequest) -> dict[str, Any]:
        system = "\n\n".join(p for p in (request.system, request.model.system_prompt) if p)
        content: str | list[dict[str, Any]]
        if request.cache_context and request.context:
            content = render_user_blocks(request)
        else:
            content = render_user_content(request)
        params: dict[str, Any] = {
            "model": request.model.api_model,
            "max_tokens": request.max_tokens,
            "messages": [{"role": "user", "content": content}],
        }
        if system:
            params["system"] = system
        output_config: dict[str, Any] = {}
        if request.output_schema is not None:
            output_config["format"] = {"type": "json_schema", "schema": request.output_schema}
        if request.model.effort is not None:
            output_config["effort"] = request.model.effort
        if output_config:
            params["output_config"] = output_config
        return params

    async def generate(self, request: GenerationRequest) -> GenerationResult:
        if request.model.provider != self.provider:
            raise BackendError(
                f"AnthropicBackend cannot serve provider {request.model.provider!r}", transient=False
            )
        params = self.build_params(request)
        started = time.perf_counter()
        try:
            message = await self._client.messages.create(**params)
        except anthropic.APIConnectionError as exc:  # includes APITimeoutError
            raise BackendError(f"connection error: {exc}", transient=True) from exc
        except anthropic.RateLimitError as exc:
            raise BackendError(f"rate limited (HTTP 429): {exc.message}", transient=True) from exc
        except anthropic.APIStatusError as exc:
            transient = exc.status_code >= 500  # 500, 529 overloaded, ...
            raise BackendError(f"HTTP {exc.status_code}: {exc.message}", transient=transient) from exc
        latency = time.perf_counter() - started

        text = "".join(block.text for block in message.content if block.type == "text")
        usage = message.usage
        return GenerationResult(
            text=text,
            stop_reason=_STOP_REASONS.get(message.stop_reason or "", StopReason.OTHER),
            usage=Usage(
                input_tokens=usage.input_tokens,
                output_tokens=usage.output_tokens,
                cache_read_tokens=usage.cache_read_input_tokens or 0,
                cache_write_tokens=usage.cache_creation_input_tokens or 0,
            ),
            latency_s=latency,
            model_name=request.model.name,
            api_model=message.model,
        )


class DispatchBackend:
    """Sends each request to the backend registered for its model's ``provider``.

    Adding a model of a known provider (e.g. a finetuned Anthropic-hosted model, or
    a stand-in) is config-only. A new provider needs one backend class, once.
    """

    def __init__(self, backends: Mapping[str, ModelBackend]) -> None:
        self._backends = dict(backends)

    async def generate(self, request: GenerationRequest) -> GenerationResult:
        backend = self._backends.get(request.model.provider)
        if backend is None:
            known = ", ".join(sorted(self._backends)) or "none"
            raise BackendError(
                f"no backend for provider {request.model.provider!r} (known: {known})", transient=False
            )
        return await backend.generate(request)
