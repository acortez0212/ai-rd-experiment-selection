"""Simple OpenRouter HTTPS client using only the Python standard library.

Reads OPENROUTER_API_KEY from the environment or a local .env file,
enforces a hard USD spend cap, and retries transient HTTP/network errors.
"""

from __future__ import annotations

from decimal import Decimal
import json
import os
from pathlib import Path
import time
from typing import Any
from urllib import error, request

CHAT_URL = "https://openrouter.ai/api/v1/chat/completions"
MODELS_URL = "https://openrouter.ai/api/v1/models"


class LLMError(RuntimeError):
    """Raised when an API call fails or exceeds the USD budget cap."""


def load_api_key(env_name: str = "OPENROUTER_API_KEY", root: Path | None = None) -> str:
    """Look up the API key in environment variables first, then local .env."""
    if os.environ.get(env_name, "").strip():
        return os.environ[env_name].strip()

    env_file = (root or Path.cwd()) / ".env"
    if env_file.is_file():
        for line in env_file.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, val = line.split("=", 1)
            if key.strip() == env_name:
                return val.strip().strip('"').strip("'")

    raise LLMError(f"Missing {env_name} in environment or .env")


def check_models(models_cfg: dict[str, Any]) -> list[dict[str, Any]]:
    """Query OpenRouter's free model catalog to check model IDs and token prices."""
    req = request.Request(MODELS_URL, headers={"Accept": "application/json"})
    with request.urlopen(req, timeout=30) as resp:
        catalog = {m["id"]: m for m in json.loads(resp.read().decode("utf-8")).get("data", [])}

    results = []
    for entry in models_cfg["models"]:
        info = catalog.get(entry["model_id"])
        pricing = (info or {}).get("pricing") or {}
        results.append({
            "slot": entry["slot"],
            "model_id": entry["model_id"],
            "available": info is not None,
            "prompt_price": pricing.get("prompt"),
            "completion_price": pricing.get("completion"),
        })
    return results


class OpenRouterClient:
    """Minimal OpenRouter chat client with retries and hard USD budget cap."""

    def __init__(self, models_cfg: dict[str, Any], root: Path | None = None) -> None:
        if not models_cfg.get("network_enabled"):
            raise LLMError("Live API calls are disabled in config/models.json.")
        self.api_key = load_api_key(models_cfg.get("api_key_env", "OPENROUTER_API_KEY"), root=root)
        self.gen = models_cfg["generation"]
        self.retries = models_cfg["retries"]
        self.budget_cap = Decimal(str(models_cfg["budget_cap_usd"]))
        self.total_cost = Decimal("0")
        self.calls = 0

    def call(self, model_id: str, system_prompt: str, user_payload: Any) -> str:
        """Send one chat completion request and return the model's text response."""
        if self.total_cost >= self.budget_cap:
            raise LLMError(f"Budget cap reached (${self.total_cost} >= ${self.budget_cap})")

        # Build request JSON (omit temperature when null so reasoning models accept it)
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
        }

        max_attempts = 1 + int(self.retries["transport"])
        retryable = set(self.retries["retryable_statuses"])
        last_err = ""

        for attempt in range(1, max_attempts + 1):
            try:
                req = request.Request(CHAT_URL, data=data, headers=headers, method="POST")
                with request.urlopen(req, timeout=self.gen["timeout_seconds"]) as resp:
                    payload = json.loads(resp.read().decode("utf-8"))

                # Track exact OpenRouter USD spend
                cost = Decimal(str((payload.get("usage") or {}).get("cost") or "0"))
                self.total_cost += cost
                self.calls += 1

                # Extract assistant message content
                msg = (payload.get("choices") or [{}])[0].get("message") or {}
                content = msg.get("content") or ""
                if isinstance(content, list):
                    content = "".join(part.get("text", "") for part in content if isinstance(part, dict))
                if content.strip():
                    return content.strip()
                last_err = "empty response content"

            except error.HTTPError as exc:
                msg = exc.read().decode("utf-8", errors="replace")[:300].replace(self.api_key, "[REDACTED]")
                last_err = f"HTTP {exc.code}: {msg}"
                if exc.code not in retryable:
                    raise LLMError(last_err) from exc
            except Exception as exc:
                last_err = str(exc).replace(self.api_key, "[REDACTED]")

            # Exponential backoff before retrying transient errors
            if attempt < max_attempts:
                time.sleep(float(self.retries["backoff_seconds"]) * (2 ** (attempt - 1)))

        raise LLMError(f"OpenRouter call failed after {max_attempts} attempts: {last_err}")
