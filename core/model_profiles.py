# core/model_profiles.py
# ─── Perfis de definições por modelo Ollama ──────────────────────────────────
# Os parâmetros de análise dependem do modelo: um 27B denso em Q4 ocupa ~17 GB
# e deixa pouca VRAM para o KV cache; um 7B deixa muito mais. Guardar um único
# conjunto de valores "globais" obriga a reajustar tudo sempre que se troca de
# modelo — e um valor bom para um modelo pode provocar offload de CPU (lento)
# ou truncar o JSON noutro.
#
# Cada modelo tem o seu perfil em `config/user_settings.json`:
#
#   "model_profiles": {
#       "gemma3:27b": {"max_block_size": 8000, "ollama_num_ctx": 16384, ...},
#       "qwen3:14b":  {"max_block_size": 8000, "ollama_num_ctx": 32768, ...}
#   }
#
# A análise carrega o perfil do modelo com que vai correr (`load_settings`),
# sem tocar nas definições dos outros modelos. Chaves fora de PROFILE_KEYS
# (motor TTS, pausas, cache, modo de teste) continuam globais.

from __future__ import annotations

import re
from typing import Any, Dict

# Só estas chaves variam com o modelo. Bloco, contexto, tokens e timeouts são
# os que interagem com o tamanho dos pesos / contexto nativo; o resto é
# preferência do utilizador e fica global.
PROFILE_KEYS = (
    "max_block_size",
    "phase1_chunk_size",
    "ollama_timeout_small",
    "ollama_timeout_medium",
    "ollama_timeout_large",
    "ollama_warmup_timeout",
    "ollama_temperature",
    "ollama_num_predict",
    "ollama_num_ctx",
    "ollama_batch_size",
)

# Valores conservadores para qualquer modelo não listado. Servem de base aos
# perfis por família e são o que a app usava antes de existirem perfis.
GENERIC_PROFILE: Dict[str, Any] = {
    "max_block_size": 8000,
    "phase1_chunk_size": 12000,
    "ollama_timeout_small": 180,
    "ollama_timeout_medium": 480,
    "ollama_timeout_large": 900,
    "ollama_warmup_timeout": 300,
    "ollama_temperature": 0.1,
    "ollama_num_predict": 8192,
    "ollama_num_ctx": 16384,
    "ollama_batch_size": 1,
}

# ─── Gemma 3 27B ─────────────────────────────────────────────────────────────
# Porque estes valores (e não outros) para ESTE modelo:
#
# * Pesos Q4_K_M = 17,4 GB + projector de visão ~0,9 GB numa RTX 3090 de 24 GB.
# * 62 camadas, 8 cabeças KV, head_dim 128, KV em fp16 → ~0,25 MB por token.
#   num_ctx=16384 reserva ~4,2 GB de KV: 17,4 + 0,9 + 4,2 + ~1,0 de runtime
#   ≈ 23,5 GB → cabe, sem offload (medido: 100% em VRAM). 32768 exigiria mais
#   ~4 GB e passaria a offload parcial, tornando cada bloco muito mais lento.
# * max_block_size=8000 chars ≈ 2200-2600 tokens de entrada; com
#   num_predict=8192 o pior caso (~10,5k) continua dentro dos 16k.
#   Blocos maiores não caberiam com saída longa; menores fragmentariam cenas.
# * phase1_chunk_size=12000 chars ≈ 3300 tokens (medido: 3263) + 4096 de
#   saída = ~7,4k, folgado em 16k. É o tamanho que a Fase 1 usa por omissão;
#   baixar melhora o foco por excerto (mais personagens nomeadas por bloco),
#   subir dá mais contexto ao modelo.
# * temperature=0.1: extração de factos (nomes, falas), não escrita criativa.
# * batch_size=1: o Ollama processa pedidos em série; batch>1 só enche a fila.
GEMMA3_27B_PROFILE: Dict[str, Any] = {
    **GENERIC_PROFILE,
    "max_block_size": 8000,
    "phase1_chunk_size": 12000,
    "ollama_num_ctx": 16384,
    "ollama_num_predict": 8192,
    "ollama_temperature": 0.1,
}

# Modelos densos grandes (≥30B) em Q4 ficam com pouca folga de VRAM: 20 GB de
# pesos + 16k de KV (~4 GB) excedem 24 GB. 12k de contexto poupa ~1 GB e ainda
# cobre um bloco de 8000 chars com saída longa.
_LARGE_DENSE_NUM_CTX = 12288

_BILLIONS_RX = re.compile(r"(?:^|[:/])\s*(\d+(?:\.\d+)?)\s*b\b", re.IGNORECASE)
_MOE_RX = re.compile(r"a\d+(?:\.\d+)?b\b", re.IGNORECASE)


def model_family(model: str) -> str:
    """Família do modelo a partir da tag Ollama (`gemma3:27b` → `gemma3`)."""
    tag = (model or "").strip().lower()
    for family in ("gemma3", "gemma4", "qwen3", "mistral", "llama", "phi"):
        if tag.startswith(family):
            return family
    return "default"


def _billions(model: str) -> float | None:
    match = _BILLIONS_RX.search((model or "").lower())
    if not match:
        return None
    try:
        return float(match.group(1))
    except ValueError:
        return None


def defaults_for_model(model: str) -> Dict[str, Any]:
    """Perfil de referência para `model`, derivado dos seus parâmetros.

    Não consulta o Ollama (a janela de definições pode abrir antes de o
    servidor responder); usa a tag, que inclui o tamanho em milhares de
    milhões de parâmetros. Modelos desconhecidos ficam com o perfil genérico.
    """
    tag = (model or "").strip().lower()
    profile = dict(GENERIC_PROFILE)

    if tag.startswith("gemma3"):
        profile.update(GEMMA3_27B_PROFILE)

    billions = _billions(tag)
    if billions and billions >= 30 and not _MOE_RX.search(tag):
        profile["ollama_num_ctx"] = _LARGE_DENSE_NUM_CTX

    return profile


def profile_for(settings: Dict[str, Any], model: str) -> Dict[str, Any]:
    """Perfil efetivo de `model`: referência do modelo + o que está guardado."""
    profile = defaults_for_model(model)
    stored = (settings.get("model_profiles") or {}).get(model)
    if isinstance(stored, dict):
        for key in PROFILE_KEYS:
            if key in stored:
                profile[key] = stored[key]
    return profile


def remember_profile(settings: Dict[str, Any], model: str,
                     values: Dict[str, Any]) -> None:
    """Guarda em `settings["model_profiles"][model]` só as chaves de perfil."""
    if not model:
        return
    profiles = settings.setdefault("model_profiles", {})
    current = profiles.get(model)
    if not isinstance(current, dict):
        current = {}
    for key in PROFILE_KEYS:
        if key in values:
            current[key] = values[key]
    profiles[model] = current
