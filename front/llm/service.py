"""LLM front servi via Ollama (LOT 2a).

Modèle par défaut : **Ministral 3 3B Instruct** — bascule actée au LOT 2a.
Le plan désignait **xLAM-2-1b-fc-r** en principal, mais son tool-calling via
Ollama est cassé : llama-server renvoie une 500 en tentant de parser le format
de sortie natif de xLAM (`[nom_fonction](...)` pythonic, pas des `tool_calls`
OpenAI). Cf. `tests/manual_llm_toolcall.py` et `ENVIRONMENT.jerry.md`.
Ministral fait du function calling OpenAI-compatible propre out of the box
(args typés corrects, pas de faux appel, FR + EN). xLAM reste accessible via
`JERRY_LLM_MODEL` si un template Ollama correct est trouvé plus tard.

Ollama expose une API OpenAI-compatible sur `/v1` ; pipecat 1.3.0 fournit
`OLLamaLLMService` (sous-classe de `OpenAILLMService`) pour ça.

Config par variables d'environnement :
- `JERRY_LLM_MODEL`    — tag Ollama du modèle (défaut : Ministral).
- `JERRY_LLM_BASE_URL` — endpoint OpenAI-compat d'Ollama (défaut : localhost:11434).
- `JERRY_LLM_TEMPERATURE` — défaut 0.4.
- `JERRY_LLM_KEEP_ALIVE`  — durée de maintien en VRAM côté Ollama (défaut `-1` =
  indéfiniment). Sans ça, Ollama décharge le modèle après 5 min d'inactivité et la
  question suivante paie un cold start (~2,4 s mesurés contre ~0,25 s à chaud).

Warm-start : `warm_up_llm()` charge le modèle au démarrage via l'API native
`/api/generate` avec `keep_alive` (l'endpoint OpenAI-compat ne le porte pas). Un
`keep_alive` posé ainsi n'est pas réinitialisé par les complétions `/v1`
suivantes (vérifié sur Ollama 0.30.8).
"""

from __future__ import annotations

import os

import aiohttp
from loguru import logger

from pipecat.services.ollama.llm import OLLamaLLMService

# Tags Ollama — cf. ENVIRONMENT.jerry.md (pull fait au LOT 0).
XLAM_MODEL = "hf.co/Salesforce/xLAM-2-1b-fc-r-gguf:Q4_K_M"
MINISTRAL_MODEL = "hf.co/mistralai/Ministral-3-3B-Instruct-2512-GGUF:Q4_K_M"

DEFAULT_MODEL = MINISTRAL_MODEL  # bascule LOT 2a — xLAM tool-calling cassé via Ollama
DEFAULT_BASE_URL = "http://localhost:11434/v1"


def llm_model() -> str:
    return os.environ.get("JERRY_LLM_MODEL", DEFAULT_MODEL)


def build_llm_service() -> OLLamaLLMService:
    """Construit le service LLM front. Ne charge rien : le chargement en VRAM
    se fait au démarrage via `warm_up_llm()`."""
    model = llm_model()
    base_url = os.environ.get("JERRY_LLM_BASE_URL", DEFAULT_BASE_URL)
    temperature = float(os.environ.get("JERRY_LLM_TEMPERATURE", "0.4"))

    logger.info(f"LLM front : {model} via {base_url} (temp={temperature})")
    return OLLamaLLMService(
        base_url=base_url,
        settings=OLLamaLLMService.Settings(model=model, temperature=temperature),
    )


async def warm_up_llm() -> bool:
    """Charge le modèle dans Ollama et l'y épingle (`keep_alive`). Retourne False
    (sans lever) si Ollama est injoignable : le front démarre quand même, la
    première question paiera alors le cold start."""
    model = llm_model()
    base_url = os.environ.get("JERRY_LLM_BASE_URL", DEFAULT_BASE_URL)
    native_url = base_url.removesuffix("/").removesuffix("/v1") + "/api/generate"
    keep_alive = os.environ.get("JERRY_LLM_KEEP_ALIVE", "-1")
    payload = {"model": model, "keep_alive": int(keep_alive) if keep_alive.lstrip("-").isdigit() else keep_alive}
    try:
        async with aiohttp.ClientSession() as session:
            async with session.post(
                native_url, json=payload, timeout=aiohttp.ClientTimeout(total=60)
            ) as resp:
                resp.raise_for_status()
                await resp.read()
    except Exception as e:  # noqa: BLE001 — dégradé, pas bloquant
        logger.warning(f"Warm-start LLM impossible ({native_url}) : {e}")
        return False
    logger.info(f"Warm-start LLM : {model} chargé (keep_alive={keep_alive})")
    return True
