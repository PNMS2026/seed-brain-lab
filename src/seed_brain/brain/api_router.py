"""Multi-API LLM router with automatic quota/429 fallback across Gemini, NVIDIA NIM & OpenRouter."""

from __future__ import annotations

from dataclasses import dataclass, field
import os
from pathlib import Path
import time
from typing import Any, Callable

import httpx


def load_dotenv_if_present(env_path: str | Path) -> None:
    """Load non-empty KEY=VALUE lines into os.environ without overriding existing env vars."""
    p = Path(env_path)
    if not p.is_file():
        return
    for raw_line in p.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        key = k.strip()
        val = v.strip().strip('"').strip("'")
        if key and val and key not in os.environ:
            os.environ[key] = val


@dataclass
class ProviderPoolConfig:
    """Configuration for one API provider and its ordered fallback model list."""

    name: str
    models: list[str]
    api_key_env: str = ""
    base_url: str = ""
    rpm_cooldown_s: float = 60.0
    daily_cooldown_s: float = 3600.0
    timeout_s: float = 35.0


@dataclass
class ModelSlotStatus:
    """Live quota, latency, and health state for one (provider, model) slot."""

    provider: str
    model: str
    calls: int = 0
    successes: int = 0
    failures: int = 0
    cooldown_until: float = 0.0
    cooldown_reason: str = ""
    last_error: str = ""
    last_latency_ms: float = 0.0

    def is_available(self, now: float) -> bool:
        return now >= self.cooldown_until

    def to_dict(self, now: float) -> dict[str, Any]:
        rem = max(0.0, self.cooldown_until - now)
        return {
            "provider": self.provider,
            "model": self.model,
            "calls": self.calls,
            "successes": self.successes,
            "failures": self.failures,
            "available": rem <= 0.0,
            "cooldown_remaining_s": round(rem, 1),
            "cooldown_reason": self.cooldown_reason,
            "last_error": self.last_error,
            "last_latency_ms": round(self.last_latency_ms, 1),
        }


@dataclass
class RouterResponse:
    """Unified generation output annotated with the winning provider/model & failover trace."""

    text: str
    provider: str
    model: str
    latency_ms: float
    attempts: list[dict[str, Any]] = field(default_factory=list)


class AllModelsExhaustedError(RuntimeError):
    """Raised when every configured provider/model slot failed or is on cooldown."""


def classify_api_error(exc: Exception) -> str:
    """Classify an API failure into daily_limit, rate_limit, auth_error, or transient."""
    msg = str(exc).lower()
    if any(tok in msg for tok in ("401", "403", "invalid api key", "unauthorized", "permission denied")):
        return "auth_error"
    if any(
        tok in msg
        for tok in (
            "daily",
            "per day",
            "rpd",
            "insufficient_quota",
            "credit",
            "payment required",
            "402",
            "exceeded your current quota",
        )
    ):
        return "daily_limit"
    if any(tok in msg for tok in ("429", "resource_exhausted", "rate limit", "too many requests", "rpm")):
        return "rate_limit"
    if any(tok in msg for tok in ("503", "502", "504", "overloaded", "timeout", "timed out")):
        return "transient"
    return "error"


class MultiProviderRouter:
    """Resilient multi-API chat/code completion router with cooldown failover."""

    def __init__(
        self,
        pools: list[ProviderPoolConfig] | None = None,
        dotenv_path: str | Path | None = None,
        custom_backends: dict[str, Callable[[str, list[dict[str, str]], float, int], str]] | None = None,
        clock_fn: Callable[[], float] = time.monotonic,
    ) -> None:
        if dotenv_path is not None:
            load_dotenv_if_present(dotenv_path)
        self.pools = pools or [
            ProviderPoolConfig(
                name="gemini",
                api_key_env="GEMINI_API_KEY",
                timeout_s=25.0,
                models=[
                    "gemini-4-hydrogen",
                    "gemini-3.8-flash",
                    "gemini-3.6-flash",
                    "gemini-3.5-flash-lite",
                    "gemma-4-26b-a4b-it",
                    "gemma-4-31b-it",
                ],
            ),
            ProviderPoolConfig(
                name="nvidia_nim",
                api_key_env="NVIDIA_API_KEY",
                base_url="https://integrate.api.nvidia.com/v1",
                timeout_s=30.0,
                models=[
                    "mistralai/mistral-large-4-1t-a52b",
                    "minimaxai/minimax-m3.1-flash",
                    "nvidia/nemotron-3-ultra-550b-a55b",
                ],
            ),
            ProviderPoolConfig(
                name="openrouter",
                api_key_env="OPENROUTER_API_KEY",
                base_url="https://openrouter.ai/api/v1",
                timeout_s=30.0,
                models=[
                    "nvidia/nemotron-3-ultra-550b-a55b:free",
                    "nvidia/nemotron-3.5-lightning:free",
                    "google/gemma-4-31b-it:free",
                    "google/gemma-4-26b-a4b-it:free",
                ],
            ),
        ]
        self.custom_backends = custom_backends or {}
        self._clock = clock_fn
        self.slots: dict[tuple[str, str], ModelSlotStatus] = {}
        self.pool_map: dict[str, ProviderPoolConfig] = {}
        self.pinned_slot: tuple[str, str] | None = None
        self.last_used: tuple[str, str] | None = None

        for pool in self.pools:
            self.pool_map[pool.name] = pool
            for m in pool.models:
                self.slots[(pool.name, m)] = ModelSlotStatus(provider=pool.name, model=m)

    def has_any_configured_key(self) -> bool:
        """Return True if at least one provider has a non-empty API key or custom backend."""
        for pool in self.pools:
            if pool.name in self.custom_backends:
                return True
            if pool.api_key_env and os.environ.get(pool.api_key_env, "").strip():
                return True
        return False

    def clear_cooldowns(self) -> None:
        """Reset temporary cooldown timers across all slots."""
        for slot in self.slots.values():
            slot.cooldown_until = 0.0
            slot.cooldown_reason = ""

    def set_pinned_slot(self, provider: str | None, model: str | None) -> None:
        if provider and model and (provider, model) in self.slots:
            self.pinned_slot = (provider, model)
        else:
            self.pinned_slot = None

    def _ordered_candidates(self) -> list[tuple[ProviderPoolConfig, ModelSlotStatus]]:
        now = self._clock()
        ordered: list[tuple[ProviderPoolConfig, ModelSlotStatus]] = []
        seen: set[tuple[str, str]] = set()

        if self.pinned_slot and self.pinned_slot in self.slots:
            p_name, _ = self.pinned_slot
            s = self.slots[self.pinned_slot]
            if s.is_available(now):
                ordered.append((self.pool_map[p_name], s))
                seen.add(self.pinned_slot)

        for pool in self.pools:
            has_key = pool.name in self.custom_backends or (
                not pool.api_key_env or bool(os.environ.get(pool.api_key_env, "").strip())
            )
            if not has_key:
                continue
            for m in pool.models:
                key = (pool.name, m)
                if key in seen:
                    continue
                slot = self.slots[key]
                if slot.is_available(now):
                    ordered.append((pool, slot))
                    seen.add(key)
        return ordered

    def _invoke_gemini(
        self,
        pool: ProviderPoolConfig,
        model: str,
        messages: list[dict[str, str]],
        temperature: float,
        max_tokens: int,
    ) -> str:
        from google import genai
        from google.genai import types

        api_key = os.environ[pool.api_key_env].strip()
        system_parts = [m["content"] for m in messages if m.get("role") == "system"]
        convo_parts = [
            f"{m.get('role', 'user').upper()}: {m.get('content', '')}"
            for m in messages
            if m.get("role") != "system"
        ]
        is_gemma = "gemma" in model.lower()
        body_text = "\n\n".join(convo_parts)
        if is_gemma and system_parts:
            body_text = "\n\n".join(system_parts) + "\n\n" + body_text
        cfg = types.GenerateContentConfig(
            system_instruction=None if (is_gemma or not system_parts) else "\n\n".join(system_parts),
            temperature=temperature,
            max_output_tokens=max(max_tokens, 1536),
        )
        client = genai.Client(
            api_key=api_key,
            http_options=types.HttpOptions(timeout=int(pool.timeout_s * 1000)),
        )
        resp = client.models.generate_content(
            model=model,
            contents=body_text,
            config=cfg,
        )
        text = getattr(resp, "text", None)
        if not text:
            raise RuntimeError("Empty text response from Gemini model")
        return str(text)

    def _invoke_openai_compat(
        self,
        pool: ProviderPoolConfig,
        model: str,
        messages: list[dict[str, str]],
        temperature: float,
        max_tokens: int,
    ) -> str:
        api_key = os.environ[pool.api_key_env].strip()
        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        }
        if pool.name == "openrouter":
            headers["HTTP-Referer"] = "https://localhost/seed-brain"
            headers["X-Title"] = "Seed Brain Stage 7"

        url = f"{pool.base_url.rstrip('/')}/chat/completions"
        payload = {
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max(max_tokens, 1536),
        }
        with httpx.Client(timeout=pool.timeout_s) as client:
            res = client.post(url, headers=headers, json=payload)
            if res.status_code >= 400:
                raise RuntimeError(f"HTTP {res.status_code} from {pool.name}/{model}: {res.text[:240]}")
            data = res.json()
        choices = data.get("choices") or []
        if not choices:
            raise RuntimeError(f"No choices returned by {pool.name}/{model}")
        msg_obj = choices[0].get("message") or {}
        content = msg_obj.get("content") or msg_obj.get("reasoning_content") or ""
        if not content:
            raise RuntimeError(f"Empty content returned by {pool.name}/{model}")
        return str(content)

    def _dispatch(
        self,
        pool: ProviderPoolConfig,
        model: str,
        messages: list[dict[str, str]],
        temperature: float,
        max_tokens: int,
    ) -> str:
        if pool.name in self.custom_backends:
            return self.custom_backends[pool.name](model, messages, temperature, max_tokens)
        if pool.name == "gemini":
            return self._invoke_gemini(pool, model, messages, temperature, max_tokens)
        if pool.name in ("nvidia_nim", "openrouter") or pool.base_url:
            return self._invoke_openai_compat(pool, model, messages, temperature, max_tokens)
        raise ValueError(f"Unsupported provider pool={pool.name!r}")

    def complete(
        self,
        messages: list[dict[str, str]],
        temperature: float = 0.2,
        max_tokens: int = 768,
    ) -> RouterResponse:
        """Generate completion across priority pools, rotating automatically on quota/errors."""
        candidates = self._ordered_candidates()
        if not candidates:
            raise AllModelsExhaustedError(
                "No available API models (all missing keys or on cooldown)."
            )

        attempts: list[dict[str, Any]] = []
        for pool, slot in candidates:
            if not slot.is_available(self._clock()):
                continue
            t0 = self._clock()
            slot.calls += 1
            try:
                text = self._dispatch(pool, slot.model, messages, temperature, max_tokens)
                lat_ms = max(0.0, (self._clock() - t0) * 1000.0)
                slot.successes += 1
                slot.last_latency_ms = lat_ms
                slot.last_error = ""
                self.last_used = (slot.provider, slot.model)
                attempts.append(
                    {"provider": slot.provider, "model": slot.model, "ok": True, "latency_ms": round(lat_ms, 1)}
                )
                return RouterResponse(
                    text=text,
                    provider=slot.provider,
                    model=slot.model,
                    latency_ms=lat_ms,
                    attempts=attempts,
                )
            except Exception as exc:
                lat_ms = max(0.0, (self._clock() - t0) * 1000.0)
                kind = classify_api_error(exc)
                slot.failures += 1
                slot.last_error = f"{kind}: {str(exc)[:180]}"
                now = self._clock()
                if kind == "daily_limit":
                    slot.cooldown_until = now + pool.daily_cooldown_s
                    slot.cooldown_reason = "daily_limit"
                elif kind == "auth_error":
                    # Auth failure invalidates every model using the same API key pool
                    for m_name in pool.models:
                        s_other = self.slots[(pool.name, m_name)]
                        s_other.cooldown_until = now + pool.daily_cooldown_s
                        s_other.cooldown_reason = "auth_error"
                        s_other.last_error = slot.last_error
                elif kind in ("rate_limit", "transient"):
                    slot.cooldown_until = now + pool.rpm_cooldown_s
                    slot.cooldown_reason = kind
                else:
                    slot.cooldown_until = now + min(15.0, pool.rpm_cooldown_s)
                    slot.cooldown_reason = kind

                attempts.append(
                    {"provider": slot.provider, "model": slot.model, "ok": False, "reason": kind}
                )

        raise AllModelsExhaustedError(
            f"All candidate models exhausted after {len(attempts)} attempts: {attempts}"
        )

    def status_summary(self) -> dict[str, Any]:
        """Return sanitized provider/model status (zero secret keys exposed)."""
        now = self._clock()
        slots_out = []
        for pool in self.pools:
            has_key = pool.name in self.custom_backends or (
                not pool.api_key_env or bool(os.environ.get(pool.api_key_env, "").strip())
            )
            for m in pool.models:
                entry = self.slots[(pool.name, m)].to_dict(now)
                entry["key_configured"] = bool(has_key)
                slots_out.append(entry)
        return {
            "active": {"provider": self.last_used[0], "model": self.last_used[1]}
            if self.last_used
            else None,
            "pinned": {"provider": self.pinned_slot[0], "model": self.pinned_slot[1]}
            if self.pinned_slot
            else None,
            "slots": slots_out,
        }
