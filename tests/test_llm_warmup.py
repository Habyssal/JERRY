"""LOT 2a — warm-start du LLM front (cold start Ollama après 5 min d'inactivité)."""

from __future__ import annotations

import json
import urllib.request
from datetime import date

import pytest

from front.llm.service import DEFAULT_BASE_URL, llm_model, warm_up_llm

from tests.test_llm_pipeline import _ollama_up


async def test_unreachable_ollama_does_not_block_startup(monkeypatch):
    monkeypatch.setenv("JERRY_LLM_BASE_URL", "http://127.0.0.1:9/v1")
    assert await warm_up_llm() is False


@pytest.mark.skipif(not _ollama_up(), reason="Ollama injoignable")
async def test_warm_up_pins_model_in_memory():
    assert await warm_up_llm() is True
    ps_url = DEFAULT_BASE_URL.removesuffix("/v1") + "/api/ps"
    with urllib.request.urlopen(ps_url, timeout=5) as resp:
        loaded = json.load(resp)["models"]
    model = next(m for m in loaded if m["name"] == llm_model())
    # keep_alive=-1 → Ollama renvoie une expiration à des siècles (pas les 5 min par défaut).
    assert int(model["expires_at"][:4]) > date.today().year + 10
