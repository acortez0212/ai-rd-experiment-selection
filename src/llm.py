"""Minimal stdlib OpenRouter HTTPS client with spend cap, retries, and .env loading."""

from __future__ import annotations

from decimal import Decimal
import json
import os
from pathlib import Path
import time
from typing import Any
from urllib import error, request

OPENROUTER_CHAT_URL = "https://openrouter.ai/api/v1/chat/completions"
OPENROUTER_MODELS_URL = "https://openrouter.ai/api/v1/models"


class LLMError(RuntimeError):
    """Raised on transport, API, or budget errors."""


def load_api_key(env_name: str = "OPENROUTER_API_KEY", root: Path | None = None) -> str:
    """Read API key from environment or local gitignored .env file."""
    key = os.environ.get(env_name, "").strip()
    if key:
        return key
    env_path = (root or Path.cwd()) / ".env"
    if env_path.is_file():
        for raw in env_path.read_text(encoding="utf-8").splitlines():
            line = raw.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            if k.strip() == env_name:
                return v.strip().strip('"').strip("'")
    raise LLMError(f"Missing {env_name} in environment or .env")


def check_models(models_cfg: dict[str, Any]) -> list[dict[str, Any]]:
    """Query OpenRouter's free public model catalog to verify model availability."""
    req = request.Request(OPENROUTER_MODELS_URL, headers={"Accept": "application/json"})
    with request.urlopen(req, timeout=30) as resp:
        catalog = {m["id"]: m for m in json.loads(resp.read().decode("utf-8")).get("data", [])}
    out = []
    for entry in models_cfg["models"]:
        mid = entry["model_id"]
        info = catalog.get(mid)
        out.append({
            "slot": entry["slot"],
            "model_id": mid,
            "available": info is not None,
            "prompt_price": (info.get("pricing") or {}).get("prompt") if info else None,
            "completion_price": (info.get("pricing") or {}).get("completion") if info else None,
        })
    return out


class OpenRouterClient:
    """Simple OpenRouter chat-completions client with hard USD spend cap."""

    def __init__(self, models_cfg: dict[str, Any], root: Path | None = None) -> None:
        if not models_cfg.get("network_enabled"):
            raise LLMError("Network execution is disabled in config/models.json (set network_enabled=true to run live).")
        self.api_key = load_api_key(models_cfg.get("api_key_env", "OPENROUTER_API_KEY"), root=root)
        self.gen = models_cfg["generation"]
        self.retries = models_cfg["retries"]
        self.budget_cap = Decimal(str(models_cfg["budget_cap_usd"]))
        self.total_cost = Decimal("0")
        self.calls = 0

    def _redact(self, text: str) -> str:
        return text.replace(self.api_key, "[REDACTED]") if self.api_key else text

    def call(self, model_id: str, system_prompt: str, user_payload: Any) -> tuple[str, dict[str, Any]]:
        """Send one chat completion call and return (content_text, usage_metadata)."""
        if self.total_cost >= self.budget_cap:
            raise LLMError(f"Budget cap reached: ${self.total_cost} >= ${self.budget_cap}")

        user_text = user_payload if isinstance(user_payload, str) else json.dumps(user_payload, ensure_ascii=False)
        body: dict[str, Any] = {
            "model": model_id,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_text},
            ],
            "max_tokens": self.gen["max_tokens"],
            "reasoning": {"effort": self.gen["reasoning_effort"]},
            "provider": {"allow_fallbacks": False, "require_parameters": True},
        }
        if self.gen.get("temperature") is not None:
            body["temperature"] = self.gen["temperature"]

        data = json.dumps(body).encode("utf-8")
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
            "HTTP-Referer": "https://github.com/ai-rd-experiment-selection",
            "X-Title": "ai-rd-experiment-selection",
        }

        max_attempts = 1 + int(self.retries["transport"])
        backoff = float(self.retries["backoff_seconds"])
        retryable = set(self.retries["retryable_statuses"])
        last_err = ""

        for attempt in range(1, max_attempts + 1):
            t0 = time.monotonic()
            try:
                req = request.Request(OPENROUTER_CHAT_URL, data=data, headers=headers, method="POST")
                with request.urlopen(req, timeout=self.gen["timeout_seconds"]) as resp:
                    payload = json.loads(resp.read().decode("utf-8"))
                choice = (payload.get("choices") or [{}])[0]
                content = (choice.get("message") or {}).get("content") or ""
                if isinstance(content, list):
                    content = "".join(p.get("text", "") for p in content if isinstance(p, dict))
                content = content.strip()
                usage = payload.get("usage") or {}
                cost = Decimal(str(usage.get("cost") or "0"))
                self.total_cost += cost
                self.calls += 1
                meta = {
                    "model_id": model_id,
                    "served_model_id": payload.get("model"),
                    "finish_reason": choice.get("finish_reason"),
                    "prompt_tokens": usage.get("prompt_tokens"),
                    "completion_tokens": usage.get("completion_tokens"),
                    "reasoning_tokens": (usage.get("completion_tokens_details") or {}).get("reasoning_tokens"),
                    "cost_usd": str(cost),
                    "latency_ms": int((time.monotonic() - t0) * 1000),
                }
                if content:
                    return content, meta
                last_err = f"empty content (finish_reason={meta['finish_reason']})"
            except error.HTTPError as exc:
                msg = self._redact(exc.read().decode("utf-8", errors="replace")[:400])
                last_err = f"HTTP {exc.code}: {msg}"
                if exc.code not in retryable:
                    raise LLMError(last_err) from exc
            except Exception as exc:
                last_err = self._redact(str(exc))

            if attempt < max_attempts:
                time.sleep(backoff * (2 ** (attempt - 1)))

        raise LLMError(f"OpenRouter call failed after {max_attempts} attempts: {last_err}")
