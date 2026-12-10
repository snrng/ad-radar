"""Thin wrapper over the LLM providers for structured outputs.

All LLM calls go through ``structured_call`` which returns a validated
Pydantic object (or raises). The rest of the code never parses free text.

Two providers:

* ``gemini`` (default): Google AI Studio / Gemini API via ``google-genai``.
  Key from ``GEMINI_API_KEY`` (or ``GOOGLE_API_KEY``).
* ``claude``: Anthropic API via ``anthropic``. Key from ``ANTHROPIC_API_KEY``.

``ADRADAR_PROVIDER`` picks one explicitly. Without it, Gemini is used when a
Gemini key is set, otherwise Claude when an Anthropic key is set. Keys are
only ever read from the environment, never from files in the repository.

Callers pass message content in one neutral shape: a string, or a list of
blocks ``{"type": "text", "text": ...}`` and
``{"type": "image", "source": {"type": "base64", "media_type": ..., "data": ...}}``.
Each provider converts that to its own format.
"""
from __future__ import annotations

import base64
import contextlib
import hashlib
import json
import os
import re
import time
from pathlib import Path
from typing import Optional, TypeVar

from pydantic import BaseModel

PROMPT_DIR = Path(__file__).resolve().parent / "analysis" / "prompts"
REPO_ROOT = Path(__file__).resolve().parent.parent
PROVIDERS = ("gemini", "claude")
# gemini-3.5-flash: fast and reliably available on AI Studio as of 2026-12-07
# (gemini-3.8-flash returned "high demand" 503s that day). Override with
# ADRADAR_GEMINI_MODEL.
DEFAULT_MODELS = {"gemini": "gemini-3.5-flash", "claude": "claude-opus-5-5"}
MODEL_ENV = {"gemini": "ADRADAR_GEMINI_MODEL", "claude": "ADRADAR_CLAUDE_MODEL"}
DEFAULT_EFFORT = os.environ.get("ADRADAR_EFFORT", "medium")

T = TypeVar("T", bound=BaseModel)


class LLMUnavailable(RuntimeError):
    pass


class QuotaExhausted(RuntimeError):
    """The provider's daily quota is used up. Finished calls are cached, so
    running the same command again after the reset continues where it stopped."""


# --------------------------------------------------------------------------
# Response cache: every successful call is stored on disk, keyed by a hash of
# everything that determines the answer (model, effort, prompt, input incl.
# images, output schema). A rerun returns cached answers without an API call,
# which is what lets one analysis be spread over several days on a free tier.
# --------------------------------------------------------------------------
STATS = {"cache_hits": 0, "api_calls": 0}
_cache_off = {"on": False}  # process-wide: classify_all uses worker threads
_quota_hit: dict[str, str] = {}


def cache_dir() -> Path:
    return Path(os.environ.get("ADRADAR_CACHE_DIR") or REPO_ROOT / "data" / "cache" / "llm")


def cache_enabled() -> bool:
    return not os.environ.get("ADRADAR_NO_CACHE") and not _cache_off["on"]


@contextlib.contextmanager
def cache_disabled():
    """Force fresh calls (e.g. measuring run-to-run consistency)."""
    _cache_off["on"] = True
    try:
        yield
    finally:
        _cache_off["on"] = False


def request_key(system: str, user, output_model, model: str, effort: str) -> str:
    blob = json.dumps([model, effort, system, user, output_model.model_json_schema()], sort_keys=True, default=str)
    return hashlib.sha256(blob.encode()).hexdigest()[:32]


def _cache_path(key: str) -> Path:
    return cache_dir() / key[:2] / f"{key}.json"


def resolve(model: Optional[str] = None, effort: Optional[str] = None) -> tuple[Optional[str], Optional[str], str]:
    provider = provider_of(model) if model else active_provider()
    return provider, (model or model_for(provider)), (effort or DEFAULT_EFFORT)


def is_cached(system: str, user, output_model, *, model: Optional[str] = None, effort: Optional[str] = None) -> bool:
    _, model, effort = resolve(model, effort)
    return bool(model) and _cache_path(request_key(system, user, output_model, model, effort)).exists()


def quota_message(model: Optional[str] = None) -> Optional[str]:
    return _quota_hit.get(model) if model else next(iter(_quota_hit.values()), None)


def reset_quota_flags() -> None:
    _quota_hit.clear()


def load_prompt(name: str) -> str:
    return (PROMPT_DIR / f"{name}.md").read_text(encoding="utf-8")


# --------------------------------------------------------------------------
# Provider selection
# --------------------------------------------------------------------------
def _gemini_key() -> Optional[str]:
    return os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")


def _has_claude() -> bool:
    try:
        import anthropic  # noqa: F401
    except ImportError:
        return False
    return bool(os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("ANTHROPIC_AUTH_TOKEN")
                or os.environ.get("ANTHROPIC_PROFILE") or Path.home().joinpath(".config", "anthropic").exists())


def _has_gemini() -> bool:
    try:
        from google import genai  # noqa: F401
    except ImportError:
        return False
    return bool(_gemini_key())


def provider_available(provider: str) -> bool:
    if os.environ.get("ADRADAR_DISABLE_LLM"):
        return False
    return _has_gemini() if provider == "gemini" else _has_claude() if provider == "claude" else False


def available_providers() -> list[str]:
    return [p for p in PROVIDERS if provider_available(p)]


def active_provider() -> Optional[str]:
    """The provider used when a call does not name a model."""
    if os.environ.get("ADRADAR_DISABLE_LLM"):
        return None
    chosen = (os.environ.get("ADRADAR_PROVIDER") or "").strip().lower()
    if chosen in PROVIDERS:
        return chosen if provider_available(chosen) else None
    for p in PROVIDERS:  # gemini first
        if provider_available(p):
            return p
    return None


def model_for(provider: Optional[str]) -> Optional[str]:
    if provider is None:
        return None
    legacy = os.environ.get("ADRADAR_MODEL")  # older single-model setting
    if legacy and provider_of(legacy) == provider:
        return legacy
    return os.environ.get(MODEL_ENV[provider]) or DEFAULT_MODELS[provider]


def current_model() -> Optional[str]:
    return model_for(active_provider())


def provider_of(model: str) -> str:
    m = model.lower()
    if m.startswith(("gemini", "gemma", "models/gemini")):
        return "gemini"
    return "claude"


def llm_available() -> bool:
    return active_provider() is not None


def set_provider(provider: Optional[str]) -> None:
    """Used by the app's model picker."""
    if provider:
        os.environ["ADRADAR_PROVIDER"] = provider
    else:
        os.environ.pop("ADRADAR_PROVIDER", None)


# Kept for older imports; prefer current_model().
DEFAULT_MODEL = DEFAULT_MODELS["gemini"]


# --------------------------------------------------------------------------
# Calls
# --------------------------------------------------------------------------
def structured_call(system: str, user, output_model: type[T], *, model: Optional[str] = None,
                    effort: Optional[str] = None, max_tokens: int = 16000) -> T:
    """``user`` is a string or a list of neutral content blocks (text + images).
    ``model`` picks the provider by its name; omitted, the active provider's
    default model is used."""
    provider, model, effort = resolve(model, effort)
    if provider is None or not provider_available(provider):
        raise LLMUnavailable("No LLM credentials found (set GEMINI_API_KEY or ANTHROPIC_API_KEY).")
    key = request_key(system, user, output_model, model, effort)
    path = _cache_path(key)
    if cache_enabled() and path.exists():
        try:
            out = output_model.model_validate_json(json.loads(path.read_text(encoding="utf-8"))["output"])
            STATS["cache_hits"] += 1
            return out
        except Exception:  # noqa: BLE001 - a corrupt or outdated entry is simply re-fetched
            pass
    if model in _quota_hit:  # don't spend time on calls that will fail until the reset
        raise QuotaExhausted(_quota_hit[model])
    if provider == "gemini":
        out = _gemini_call(system, user, output_model, model, effort, max_tokens)
    else:
        out = _claude_call(system, user, output_model, model, effort, max_tokens)
    STATS["api_calls"] += 1
    if cache_enabled():
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps({"model": model, "schema": output_model.__name__,
                                   "saved": time.strftime("%Y-%m-%dT%H:%M:%S"), "output": out.model_dump_json()}), encoding="utf-8")
        tmp.replace(path)
    return out


_clients: dict = {}


def _claude_call(system, user, output_model, model, effort, max_tokens):
    if "claude" not in _clients:
        import anthropic
        _clients["claude"] = anthropic.Anthropic()
    resp = _clients["claude"].beta.messages.parse(
        model=model,
        max_tokens=max_tokens,
        system=system,
        messages=[{"role": "user", "content": user}],
        output_format=output_model,
        output_config={"effort": effort},
        # On a safety refusal the API reruns the request on a fallback model.
        betas=["server-side-fallback-2026-07-01"],
        fallbacks="default",
    )
    if resp.stop_reason == "refusal":
        raise RuntimeError("Model declined the request (stop_reason=refusal).")
    if resp.stop_reason == "max_tokens":
        raise RuntimeError("Output truncated (max_tokens). Increase max_tokens or reduce batch size.")
    parsed = resp.parsed_output
    if parsed is None:
        raise RuntimeError("No structured output returned.")
    return parsed


def to_gemini_parts(user) -> list:
    from google.genai import types
    if isinstance(user, str):
        return [types.Part.from_text(text=user)]
    parts = []
    for b in user:
        if b.get("type") == "text":
            parts.append(types.Part.from_text(text=b["text"]))
        elif b.get("type") == "image":
            src = b["source"]
            parts.append(types.Part.from_bytes(data=base64.standard_b64decode(src["data"]), mime_type=src["media_type"]))
        else:
            raise ValueError(f"unsupported content block type: {b.get('type')}")
    return parts


_THINKING = {"low": "LOW", "medium": "MEDIUM", "high": "HIGH", "max": "HIGH", "xhigh": "HIGH", "minimal": "MINIMAL"}


def _gemini_call(system, user, output_model, model, effort, max_tokens):
    from google import genai
    from google.genai import errors, types
    if "gemini" not in _clients:
        _clients["gemini"] = genai.Client(api_key=_gemini_key())
    cfg = types.GenerateContentConfig(
        system_instruction=system,
        response_mime_type="application/json",
        response_json_schema=output_model.model_json_schema(),
        # Gemini counts thinking tokens against the output limit, so leave room.
        max_output_tokens=max(max_tokens * 2, 16000),
        thinking_config=types.ThinkingConfig(thinking_level=_THINKING.get(effort, "MEDIUM")),
    )
    contents = [types.Content(role="user", parts=to_gemini_parts(user))]
    for attempt in range(5):
        try:
            resp = _clients["gemini"].models.generate_content(model=model, contents=contents, config=cfg)
            break
        except errors.APIError as e:
            code, text = getattr(e, "code", None), str(e)
            if code == 429 and "PerDay" in text:
                msg = (f"Daily quota for {model} is used up (free tier: about 20 requests per day). Finished "
                       "creatives are saved; run the same command again after the quota resets to continue.")
                _quota_hit[model] = msg
                raise QuotaExhausted(msg) from e
            if code in (429, 500, 503) and attempt < 4:
                m = re.search(r"retry in ([0-9.]+)s|'retryDelay': '([0-9]+)s'", text)
                wait = float(m.group(1) or m.group(2)) + 1 if m else 5 * (attempt + 1)
                time.sleep(min(wait, 65))  # per-minute limits: wait as long as the API asks
                continue
            if code == 503:
                raise RuntimeError(f"{model} is overloaded (503). Try again later or set ADRADAR_GEMINI_MODEL "
                                   "to another model.") from e
            raise
    fb = getattr(resp, "prompt_feedback", None)
    if fb is not None and getattr(fb, "block_reason", None):
        raise RuntimeError(f"Gemini blocked the request ({fb.block_reason}).")
    cand = (resp.candidates or [None])[0]
    reason = str(getattr(cand, "finish_reason", "") or "")
    if "MAX_TOKENS" in reason:
        raise RuntimeError("Output truncated (max_tokens). Increase max_tokens or reduce batch size.")
    if any(r in reason for r in ("SAFETY", "PROHIBITED", "BLOCKLIST", "RECITATION")):
        raise RuntimeError(f"Gemini declined the request (finish_reason={reason}).")
    if not resp.text:
        raise RuntimeError(f"No structured output returned (finish_reason={reason}).")
    return output_model.model_validate_json(resp.text)
