"""Standard-library OpenRouter HTTPS client with strict authorization and spend caps.

No external dependencies are required. Secrets are read only from the environment
and redacted from all errors and logs. No silent model or provider fallback is
permitted, and prompt caching is disabled per study protocol.
"""
from decimal import Decimal
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import time
import urllib.error
import urllib.parse
import urllib.request

from spooky_data import canonical, loads, require

OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
CHAT_COMPLETIONS_URL = f"{OPENROUTER_BASE_URL}/chat/completions"
MODELS_URL = f"{OPENROUTER_BASE_URL}/models"
CLIENT_VERSION = "openrouter-http/1"

_SECRET_PATTERNS = (
    re.compile(r"Bearer\s+[A-Za-z0-9._~+/=-]+", re.I),
    re.compile(r"sk-or-v1-[A-Za-z0-9._-]+", re.I),
)


class TransportError(RuntimeError):
    """Unrecoverable or exhausted HTTP/network transport failure."""


class BudgetExceededError(TransportError):
    """Hard USD budget cap or request limit reached before issuing a call."""


def redact_secrets(text, secret=None):
    cleaned = str(text)
    if secret:
        cleaned = cleaned.replace(secret, "[REDACTED]")
    for pattern in _SECRET_PATTERNS:
        cleaned = pattern.sub("[REDACTED]", cleaned)
    return cleaned


def _load_key_from_env_or_dotenv(env_var, dotenv_path=None):
    value = os.environ.get(env_var, "")
    if value and value.strip():
        return value.strip()
    path = Path(dotenv_path) if dotenv_path is not None else Path(__file__).resolve().parents[1] / ".env"
    if path.is_file():
        for raw_line in path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            if line.startswith("export "):
                line = line[len("export "):].strip()
            k, v = line.split("=", 1)
            if k.strip() == env_var:
                v = v.strip()
                if len(v) >= 2 and v[0] == v[-1] and v[0] in ("'", '"'):
                    v = v[1:-1]
                return v.strip()
    return ""


def _validate_openrouter_url(url):
    parsed = urllib.parse.urlparse(url)
    require(parsed.scheme == "https" and parsed.netloc == "openrouter.ai", "outbound requests are restricted to https://openrouter.ai")


def render_messages(kind, model_input, prompts):
    """Build deterministic system + user chat messages from frozen templates.

    No prompt caching markers, empirical base rates, or Arm C priors are added.
    Arm A ('direct') and the rating call ('ratings') serialize the exact same
    blind candidate payload.
    """
    require(prompts.get("version") == "spooky-prompts/1", "unsupported prompt template version")
    require(prompts.get("prompt_caching_enabled") is False, "prompt caching must remain disabled")
    require(prompts.get("prior_information_policy") == "none_supplied", "prior policy mismatch")
    require(kind in ("author", "author_repair", "direct", "ratings"), "unknown prompt kind")
    system_text = prompts["system_common"]
    if kind == "author":
        body = {
            "task": model_input["task"],
            "task_description": model_input["task_description"],
            "event": model_input["event"],
            "rubric": model_input["rubric"],
            "language": model_input["language"],
            "json_contract": prompts["author"]["json_contract"],
            "instruction": prompts["author"]["instruction"],
        }
    elif kind == "author_repair":
        body = {
            "task": model_input["task"],
            "task_description": model_input["task_description"],
            "event": model_input["event"],
            "rubric": model_input["rubric"],
            "language": model_input["language"],
            "json_contract": prompts["author"]["json_contract"],
            "validator_only_repair": model_input["validator_only_repair"],
            "instruction": prompts["author_repair"]["instruction"],
        }
    elif kind == "direct":
        body = {
            "blind_input": model_input["blind_input"],
            "instruction": prompts["direct"]["instruction"],
        }
    else:
        body = {
            "blind_input": model_input["blind_input"],
            "rubric": model_input["rubric"],
            "instruction": prompts["ratings"]["instruction"],
        }
    user_text = json.dumps(body, indent=2, sort_keys=True, allow_nan=False)
    return [
        {"role": "system", "content": system_text},
        {"role": "user", "content": user_text},
    ]


def _default_http(request, timeout):
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return response.status, response.read().decode("utf-8")


def _extract_content(body):
    choices = body.get("choices")
    if not isinstance(choices, list) or not choices:
        raise TransportError("OpenRouter response missing choices")
    choice = choices[0]
    finish_reason = choice.get("finish_reason")
    message = choice.get("message")
    if not isinstance(message, dict):
        raise TransportError("OpenRouter response missing message")
    content = message.get("content")
    if isinstance(content, list):
        parts = [item.get("text", "") for item in content if isinstance(item, dict) and item.get("type") == "text"]
        content = "".join(parts)
    if not isinstance(content, str) or not content.strip():
        raise TransportError(f"OpenRouter response returned empty content (finish_reason={finish_reason})")
    return content, finish_reason


def _extract_usage(body):
    usage = body.get("usage") if isinstance(body.get("usage"), dict) else {}
    comp_details = usage.get("completion_tokens_details") if isinstance(usage.get("completion_tokens_details"), dict) else {}
    out_details = usage.get("output_tokens_details") if isinstance(usage.get("output_tokens_details"), dict) else {}
    prompt_tokens = int(usage.get("prompt_tokens") or 0)
    completion_tokens = int(usage.get("completion_tokens") or 0)
    total_tokens = int(usage.get("total_tokens") or (prompt_tokens + completion_tokens))
    reasoning_tokens = int(
        comp_details.get("reasoning_tokens")
        or out_details.get("reasoning_tokens")
        or usage.get("reasoning_tokens")
        or 0
    )
    raw_cost = usage.get("cost")
    cost_reported = raw_cost is not None
    cost_usd = Decimal(str(raw_cost)) if cost_reported else Decimal("0")
    if not cost_usd.is_finite() or cost_usd < 0:
        raise TransportError("invalid nonfinite or negative usage cost")
    return {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "reasoning_tokens": reasoning_tokens,
        "total_tokens": total_tokens,
        "cost_usd": cost_usd,
        "cost_reported": cost_reported,
    }


class OpenRouterProvider:
    """Authorized OpenRouter provider with hard budget cap and no silent fallback."""

    name = "openrouter"
    version = CLIENT_VERSION

    def __init__(self, config, prompts, *, api_key=None, opener=None, sleep=time.sleep):
        require(config.get("gateway_requested") == "openrouter", "unsupported gateway")
        require(config.get("network_execution_enabled") is True, "network_execution_enabled must be true for live runs")
        require(config.get("paid_calls_authorized") is True, "paid_calls_authorized must be true for live runs")
        require(config.get("automatic_model_fallback") is False, "automatic model fallback must remain disabled")
        require(config.get("provider_fallback_enabled") is False, "provider fallback must remain disabled")
        require(config.get("prompt_caching_enabled") is False, "prompt caching must remain disabled")
        request_limit = config.get("request_limit")
        require(type(request_limit) is int and request_limit > 0, "request_limit must be a positive integer for live runs")
        budget = config.get("budget_cap_usd")
        require(type(budget) in (int, float) and budget > 0, "budget_cap_usd must be positive for live runs")
        env_var = config.get("secret_environment_variable_for_future_use") or "OPENROUTER_API_KEY"
        key = api_key if api_key is not None else _load_key_from_env_or_dotenv(env_var)
        require(type(key) is str and bool(key.strip()), f"missing API key in environment or .env ({env_var})")

        self._api_key = key.strip()
        self.prompts = prompts
        self.request_limit = request_limit
        self.budget_cap_usd = Decimal(str(budget))
        self.routing_provider = config.get("routing_provider")
        gen = config.get("generation_settings") or {}
        retry = config.get("retry_policy") or {}
        self.temperature = gen.get("temperature")
        self.max_tokens = int(gen.get("max_tokens", 32768))
        self.reasoning_effort = gen.get("reasoning_effort")
        self.timeout_seconds = float(gen.get("timeout_seconds", 300))
        self.max_transport_retries = int(retry.get("max_transport_retries", 2))
        self.backoff_initial = float(retry.get("backoff_initial_seconds", 2.0))
        self.backoff_multiplier = float(retry.get("backoff_multiplier", 2.0))
        self.retryable_statuses = set(retry.get("retryable_http_statuses", [429, 500, 502, 503, 504]))
        self.enabled_models = {m["model_id"] for m in config.get("models", []) if m.get("enabled") is True}
        require(bool(self.enabled_models), "no models are enabled in config/models.json")

        self._opener = opener or _default_http
        self._sleep = sleep
        self.requests_made = 0
        self.total_cost_usd = Decimal("0")
        self.usage_by_model = {}

    def _record_usage(self, model_id, usage):
        self.total_cost_usd += usage["cost_usd"]
        slot = self.usage_by_model.setdefault(
            model_id,
            {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0, "reasoning_tokens": 0, "total_tokens": 0, "cost_usd": Decimal("0")},
        )
        slot["calls"] += 1
        slot["prompt_tokens"] += usage["prompt_tokens"]
        slot["completion_tokens"] += usage["completion_tokens"]
        slot["reasoning_tokens"] += usage["reasoning_tokens"]
        slot["total_tokens"] += usage["total_tokens"]
        slot["cost_usd"] += usage["cost_usd"]

    def usage_summary(self):
        return {
            "requests_made": self.requests_made,
            "request_limit": self.request_limit,
            "budget_cap_usd": str(self.budget_cap_usd),
            "total_cost_usd": str(self.total_cost_usd),
            "by_model": {
                model_id: {**stats, "cost_usd": str(stats["cost_usd"])}
                for model_id, stats in sorted(self.usage_by_model.items())
            },
        }

    def call_messages(self, messages, model_id):
        """Send pre-rendered [system, user] messages with full cap/retry/redaction enforcement."""
        require(model_id in self.enabled_models, f"model {model_id} is not enabled in config/models.json")
        if self.requests_made >= self.request_limit:
            raise BudgetExceededError(f"request_limit ({self.request_limit}) reached")
        if self.total_cost_usd >= self.budget_cap_usd:
            raise BudgetExceededError(f"budget_cap_usd (${self.budget_cap_usd}) reached")

        _validate_openrouter_url(CHAT_COMPLETIONS_URL)
        payload = {
            "model": model_id,
            "messages": messages,
            "max_tokens": self.max_tokens,
            "provider": {"allow_fallbacks": False, "require_parameters": True},
        }
        if self.temperature is not None:
            payload["temperature"] = self.temperature
        if self.routing_provider:
            payload["provider"]["order"] = [self.routing_provider]
        if self.reasoning_effort:
            payload["reasoning"] = {"effort": self.reasoning_effort}

        data = json.dumps(payload, allow_nan=False).encode("utf-8")
        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
            "HTTP-Referer": "https://local.ling3800/ai-rd-experiment-selection",
            "X-Title": "LING3800 Spooky Experiment Selection",
        }

        last_error = None
        attempts = 0
        for attempt in range(self.max_transport_retries + 1):
            attempts = attempt + 1
            request = urllib.request.Request(CHAT_COMPLETIONS_URL, data=data, headers=headers, method="POST")
            started = time.monotonic()
            try:
                status, raw_body = self._opener(request, self.timeout_seconds)
                latency_ms = int((time.monotonic() - started) * 1000)
                if status in self.retryable_statuses and attempt < self.max_transport_retries:
                    last_error = f"HTTP {status}"
                    self._sleep(self.backoff_initial * (self.backoff_multiplier ** attempt))
                    continue
                if status != 200:
                    raise TransportError(redact_secrets(f"OpenRouter HTTP {status}: {raw_body[:240]}", self._api_key))
                body = loads(raw_body)
                usage = _extract_usage(body)
                try:
                    content, finish_reason = _extract_content(body)
                except TransportError as exc:
                    self.requests_made += 1
                    self._record_usage(model_id, usage)
                    last_error = str(exc)
                    if attempt < self.max_transport_retries and self.requests_made < self.request_limit and self.total_cost_usd < self.budget_cap_usd:
                        self._sleep(self.backoff_initial * (self.backoff_multiplier ** attempt))
                        continue
                    raise
                self.requests_made += 1
                self._record_usage(model_id, usage)
                meta = {
                    "served_model_id": body.get("model") or model_id,
                    "serving_provider": body.get("provider"),
                    "generation_id": body.get("id"),
                    "finish_reason": finish_reason,
                    "http_status": status,
                    "transport_attempts": attempts,
                    "latency_ms": latency_ms,
                    "prompt_tokens": usage["prompt_tokens"],
                    "completion_tokens": usage["completion_tokens"],
                    "reasoning_tokens": usage["reasoning_tokens"],
                    "total_tokens": usage["total_tokens"],
                    "cost_usd": str(usage["cost_usd"]),
                    "cost_reported": usage["cost_reported"],
                    "messages_sha256": sha256(canonical(messages).encode()).hexdigest(),
                }
                return content, meta
            except urllib.error.HTTPError as exc:
                status = exc.code
                detail = ""
                try:
                    detail = exc.read().decode("utf-8", errors="replace")[:240]
                except Exception:
                    detail = str(exc)
                last_error = redact_secrets(f"OpenRouter HTTP {status}: {detail}", self._api_key)
                if status in self.retryable_statuses and attempt < self.max_transport_retries:
                    self._sleep(self.backoff_initial * (self.backoff_multiplier ** attempt))
                    continue
                raise TransportError(last_error) from None
            except (urllib.error.URLError, TimeoutError, OSError) as exc:
                last_error = redact_secrets(f"OpenRouter network error: {exc}", self._api_key)
                if attempt < self.max_transport_retries:
                    self._sleep(self.backoff_initial * (self.backoff_multiplier ** attempt))
                    continue
                raise TransportError(last_error) from None
        raise TransportError(last_error or "OpenRouter request failed")

    def call_with_meta(self, kind, model_id, model_input):
        messages = render_messages(kind, model_input, self.prompts)
        return self.call_messages(messages, model_id)


def check_openrouter_models(config, *, api_key=None, opener=None):
    """Read-only $0 metadata lookup of the 4 configured models on OpenRouter."""
    _validate_openrouter_url(MODELS_URL)
    env_var = config.get("secret_environment_variable_for_future_use") or "OPENROUTER_API_KEY"
    key = api_key if api_key is not None else _load_key_from_env_or_dotenv(env_var)
    headers = {"Accept": "application/json"}
    if key and key.strip():
        headers["Authorization"] = f"Bearer {key.strip()}"
    request = urllib.request.Request(MODELS_URL, headers=headers, method="GET")
    http = opener or _default_http
    try:
        status, raw_body = http(request, 30.0)
    except Exception as exc:
        raise TransportError(redact_secrets(f"OpenRouter model check failed: {exc}", key)) from None
    if status != 200:
        raise TransportError(redact_secrets(f"OpenRouter model check HTTP {status}", key))
    body = loads(raw_body)
    catalog = {item["id"]: item for item in body.get("data", []) if isinstance(item, dict) and "id" in item}
    report = []
    for entry in config.get("models", []):
        model_id = entry["model_id"]
        found = catalog.get(model_id)
        pricing = found.get("pricing", {}) if found else {}
        report.append({
            "slot": entry["slot"],
            "model_id": model_id,
            "available_on_openrouter": found is not None,
            "context_length": found.get("context_length") if found else None,
            "prompt_price_per_token": pricing.get("prompt"),
            "completion_price_per_token": pricing.get("completion"),
            "supported_parameters": found.get("supported_parameters") if found else None,
        })
    return {"checked_endpoint": MODELS_URL, "paid_calls": 0, "models": report}
