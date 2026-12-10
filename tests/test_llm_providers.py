"""Provider selection and Gemini content conversion (no network calls)."""
import base64
import io

from PIL import Image

from adradar import llm


def test_provider_selection(monkeypatch):
    for k in ("ADRADAR_DISABLE_LLM", "ADRADAR_PROVIDER", "ANTHROPIC_API_KEY", "GEMINI_API_KEY", "GOOGLE_API_KEY",
              "ADRADAR_MODEL", "ADRADAR_GEMINI_MODEL"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setattr(llm, "_has_claude", lambda: False)
    assert llm.active_provider() is None and not llm.llm_available()
    monkeypatch.setenv("GEMINI_API_KEY", "test-key-not-real")
    assert llm.active_provider() == "gemini" and llm.current_model() == llm.DEFAULT_MODELS["gemini"]
    monkeypatch.setattr(llm, "_has_claude", lambda: True)
    assert llm.active_provider() == "gemini"          # gemini is the default when both exist
    monkeypatch.setenv("ADRADAR_PROVIDER", "claude")
    assert llm.active_provider() == "claude" and llm.current_model().startswith("claude")
    monkeypatch.setenv("ADRADAR_DISABLE_LLM", "1")
    assert llm.active_provider() is None
    assert llm.provider_of("gemini-3.5-flash") == "gemini" and llm.provider_of("claude-opus-5-5") == "claude"


def test_gemini_parts_from_neutral_blocks():
    buf = io.BytesIO()
    Image.new("RGB", (8, 8), "red").save(buf, "JPEG")
    raw = buf.getvalue()
    blocks = [{"type": "text", "text": "[frame at 0.5s]"},
              {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": base64.standard_b64encode(raw).decode()}}]
    parts = llm.to_gemini_parts(blocks)
    assert parts[0].text == "[frame at 0.5s]"
    assert parts[1].inline_data.data == raw and parts[1].inline_data.mime_type == "image/jpeg"
    assert llm.to_gemini_parts("hello")[0].text == "hello"


def test_cache_and_quota_resume(monkeypatch, tmp_path):
    """A rerun reuses finished answers; after the daily quota is hit, the
    remaining calls fail fast and a later run picks them up."""
    from pydantic import BaseModel

    class Out(BaseModel):
        label: str

    monkeypatch.setenv("ADRADAR_CACHE_DIR", str(tmp_path))
    monkeypatch.delenv("ADRADAR_NO_CACHE", raising=False)
    monkeypatch.setattr(llm, "provider_available", lambda p: True)
    monkeypatch.setattr(llm, "active_provider", lambda: "gemini")
    llm.reset_quota_flags()
    calls = []
    budget = {"left": 2}

    def fake(system, user, output_model, model, effort, max_tokens):
        if budget["left"] == 0:
            llm._quota_hit[model] = "quota"
            raise llm.QuotaExhausted("quota")
        budget["left"] -= 1
        calls.append(user)
        return output_model(label=f"L-{user}")

    monkeypatch.setattr(llm, "_gemini_call", fake)
    results, pending = {}, []
    for ad in ("a", "b", "c"):          # day 1: quota allows 2
        try:
            results[ad] = llm.structured_call("sys", ad, Out).label
        except llm.QuotaExhausted:
            pending.append(ad)
    assert results == {"a": "L-a", "b": "L-b"} and pending == ["c"]
    assert llm.is_cached("sys", "a", Out) and not llm.is_cached("sys", "c", Out)
    llm.reset_quota_flags(); budget["left"] = 2  # day 2: quota reset
    assert [llm.structured_call("sys", x, Out).label for x in ("a", "b", "c")] == ["L-a", "L-b", "L-c"]
    assert calls == ["a", "b", "c"]      # a and b came from the cache
    with llm.cache_disabled():
        llm.structured_call("sys", "a", Out)
    assert calls[-1] == "a"
    llm.reset_quota_flags()
