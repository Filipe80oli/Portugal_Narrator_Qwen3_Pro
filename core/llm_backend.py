# core/llm_backend.py
# ─── Motor de análise local: Ollama ou Basalt ────────────────────────────────
# O projeto fala com o modelo local através da API do Ollama (/api/generate).
# O Basalt (github.com/dunkman/Basalt-Ampere) é outro servidor local, mas fala
# a API OpenAI (/v1/chat/completions, /v1/models, /health, /v1/unload).
#
# Este módulo é o único sítio que sabe isso: `llm_post` recebe o mesmo pedido
# no formato Ollama que o resto do código já constrói e:
#   - com o motor "ollama" (por omissão), faz exatamente o POST de sempre;
#   - com o motor "basalt", traduz o pedido para a API OpenAI, envia-o ao
#     servidor Basalt e devolve uma resposta com a forma da do Ollama
#     (`{"response": ...}`), para nada mais mudar.
#
# A escolha vive nas definições (`llm_backend` em config/user_settings.json);
# a app aplica-a com `configure(settings)`.
#
# Com `basalt_model` vazio nas definições (automático), o id do modelo vem
# de `/v1/models` (o alias do config ou o nome do modelo); o nome do único
# `.basalt` instalado serve só para arrancar o servidor sem config.

from __future__ import annotations

import json
import logging
import os
import re
import subprocess
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import requests

from config.settings import (
    BASALT_AUTO_START,
    BASALT_BASE_URL,
    BASALT_CONFIG_FILE,
    BASALT_INSTALL_DIR,
    BASALT_LOG_FILE,
    BASALT_MODEL_DEFAULT,
    DEFAULT_OLLAMA_MODEL,
    LLM_BACKEND_DEFAULT,
    LLM_BACKEND_LABELS,
)

logger = logging.getLogger(__name__)

OLLAMA = "ollama"
BASALT = "basalt"
LABELS = dict(LLM_BACKEND_LABELS)


def _defaults() -> Dict[str, Any]:
    return {
        "backend": OLLAMA,
        "basalt_base_url": BASALT_BASE_URL.rstrip("/"),
        "basalt_model": BASALT_MODEL_DEFAULT,
        "basalt_install_dir": BASALT_INSTALL_DIR,
        "basalt_config": BASALT_CONFIG_FILE,
        "basalt_auto_start": bool(BASALT_AUTO_START),
        "basalt_api_key": "",
    }


_lock = threading.Lock()
_state: Optional[Dict[str, Any]] = None


def normalize_backend(value: Any) -> str:
    """'basalt' (sem distinguir maiúsculas/espaços) ou 'ollama'."""
    text = str(value or "").strip().lower()
    return BASALT if text == BASALT else OLLAMA


def discover_basalt_model(install_dir: Optional[str] = None) -> str:
    """O único `.basalt` da pasta `models/` do Basalt (nome do ficheiro), ou "".

    Serve para arrancar o servidor sem `basalt_config.json`
    (`basalt serve models/NOME.basalt`) e como sugestão na UI. Não é o
    id de `/v1/models` (esse é o alias do config, ou o nome do modelo
    lido do ficheiro): esse vem sempre do servidor.
    """
    base = str(install_dir or configuration()["basalt_install_dir"] or "").strip()
    if not base:
        return ""
    try:
        files = sorted((Path(base) / "models").glob("*.basalt"))
    except OSError:
        return ""
    return files[0].name if len(files) == 1 else ""


def configure(settings: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """Fixa o motor ativo a partir das definições (ou repõe os defaults)."""
    global _state
    data = _defaults()
    source = settings if isinstance(settings, dict) else {}
    data["backend"] = normalize_backend(source.get("llm_backend", LLM_BACKEND_DEFAULT))
    base = str(source.get("basalt_base_url") or "").strip() or BASALT_BASE_URL
    data["basalt_base_url"] = base.rstrip("/")
    # Vazio = automático (o 1.º modelo que o servidor listar).
    data["basalt_model"] = str(source.get("basalt_model") or "").strip()
    data["basalt_install_dir"] = (
        str(source.get("basalt_install_dir") or "").strip() or BASALT_INSTALL_DIR
    )
    data["basalt_config"] = (
        str(source.get("basalt_config") or "").strip() or BASALT_CONFIG_FILE
    )
    data["basalt_auto_start"] = bool(source.get("basalt_auto_start", BASALT_AUTO_START))
    data["basalt_api_key"] = str(source.get("basalt_api_key") or "").strip()
    with _lock:
        _state = data
    return dict(data)


def reset_configuration() -> None:
    """Volta ao estado por omissão (Ollama). Usado nos testes."""
    global _state
    with _lock:
        _state = None


def configuration() -> Dict[str, Any]:
    with _lock:
        return dict(_state) if _state is not None else _defaults()


def active_backend() -> str:
    return configuration()["backend"]


def backend_label() -> str:
    return LABELS.get(active_backend(), active_backend())


def model_from_settings(settings: Optional[Dict[str, Any]]) -> str:
    """Modelo guardado nas definições do motor escolhido (ou o default)."""
    source = settings if isinstance(settings, dict) else {}
    if normalize_backend(source.get("llm_backend", LLM_BACKEND_DEFAULT)) == BASALT:
        # "" = automático: usa-se o 1.º modelo que o servidor listar.
        return str(source.get("basalt_model") or "").strip()
    return str(source.get("ollama_model") or "").strip() or DEFAULT_OLLAMA_MODEL


def fallback_model(settings: Optional[Dict[str, Any]] = None) -> str:
    """Modelo a mostrar quando o servidor não responde."""
    if settings is not None:
        source = settings if isinstance(settings, dict) else {}
        if normalize_backend(source.get("llm_backend", LLM_BACKEND_DEFAULT)) == BASALT:
            return (str(source.get("basalt_model") or "").strip()
                    or BASALT_MODEL_DEFAULT)
        return str(source.get("ollama_model") or "").strip() or DEFAULT_OLLAMA_MODEL
    cfg = configuration()
    if cfg["backend"] == BASALT:
        return cfg["basalt_model"] or BASALT_MODEL_DEFAULT
    return DEFAULT_OLLAMA_MODEL


def basalt_missing_install_message() -> str:
    """Mensagem única quando falta a pasta do Basalt nas Definições."""
    return (
        "Pasta do Basalt não definida. Escolhe nas Definições → Motor de "
        "análise a pasta onde instalaste o Basalt (a que contém "
        "bin/basalt.exe)."
    )


def basalt_install_dir_missing(settings: Optional[Dict[str, Any]]) -> bool:
    """Verdadeiro se o Basalt está ativo, com auto-start, e sem pasta."""
    source = settings if isinstance(settings, dict) else {}
    return (
        normalize_backend(source.get("llm_backend", LLM_BACKEND_DEFAULT)) == BASALT
        and bool(source.get("basalt_auto_start", BASALT_AUTO_START))
        and not str(source.get("basalt_install_dir") or "").strip()
    )


def load_user_settings() -> Dict[str, Any]:
    """Lê config/user_settings.json sem importar a GUI (para as ferramentas CLI)."""
    path = Path(__file__).resolve().parent.parent / "config" / "user_settings.json"
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:  # noqa: BLE001 — sem ficheiro/ilegível: defaults
        return {}


# ═══════════════════════════════════════════════════════════════════════════
# RESPOSTA COM A FORMA DA DO OLLAMA
# ═══════════════════════════════════════════════════════════════════════════
class LLMUnreachableError(RuntimeError):
    """O motor não respondeu (ligação recusada)."""


class LLMResponse:
    """Mínimo de `requests.Response` que o projeto usa (status/json/raise)."""

    def __init__(self, status_code: int, payload: Optional[Dict[str, Any]] = None,
                 text: str = ""):
        self.status_code = int(status_code)
        self._payload = payload
        self.text = text or ""
        self.ok = 200 <= self.status_code < 400

    def json(self) -> Dict[str, Any]:
        return self._payload if isinstance(self._payload, dict) else {}

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise requests.HTTPError(
                f"HTTP {self.status_code}: {self.text[:300]}", response=self
            )


# ═══════════════════════════════════════════════════════════════════════════
# TRADUÇÃO OLLAMA -> OPENAI (Basalt)
# ═══════════════════════════════════════════════════════════════════════════
def _choose_model(payload_model: Any, override: Optional[str] = None) -> str:
    """Alias do Basalt para o pedido.

    O nome que vem do código é, em regra, o modelo do motor ativo: quando a
    app está no Basalt já é um id de `/v1/models` (o alias do config ou o
    nome do modelo). Uma tag do Ollama (`gemma4:26b` — tem `:`) ou vazio
    usa o modelo guardado nas definições (`basalt_model`), ou o default.
    """
    cfg = configuration()
    name = str(override or payload_model or "").strip()
    saved = str(cfg.get("basalt_model") or "").strip()
    if name and name != DEFAULT_OLLAMA_MODEL and ":" not in name:
        return name
    return saved or BASALT_MODEL_DEFAULT


def _response_format(fmt: Any) -> Optional[Dict[str, Any]]:
    """`format` do Ollama (JSON schema ou "json") -> `response_format` OpenAI."""
    if fmt is None:
        return None
    if isinstance(fmt, dict) and fmt:
        # A gramática do Basalt quer um schema com `properties` na raiz; um
        # schema só com `additionalProperties` (aliases) vai como json_object
        # e a instrução do prompt garante a forma.
        if fmt.get("type") == "object" and isinstance(fmt.get("properties"), dict):
            return {
                "type": "json_schema",
                "json_schema": {"name": "resposta", "schema": fmt},
            }
        return {"type": "json_object"}
    return {"type": "json_object"}


def translate_payload(payload: Dict[str, Any],
                      model: Optional[str] = None) -> Dict[str, Any]:
    """Converte um pedido `/api/generate` do Ollama no pedido OpenAI do Basalt."""
    payload = payload if isinstance(payload, dict) else {}
    options = payload.get("options") if isinstance(payload.get("options"), dict) else {}

    messages: List[Dict[str, str]] = []
    raw_messages = payload.get("messages")
    if isinstance(raw_messages, list) and raw_messages:
        for msg in raw_messages:
            if isinstance(msg, dict):
                item = {
                    "role": str(msg.get("role") or "user"),
                    "content": str(msg.get("content") or ""),
                }
                messages.append(item)
    else:
        system = payload.get("system")
        if system:
            messages.append({"role": "system", "content": str(system)})
        messages.append({"role": "user", "content": str(payload.get("prompt") or "")})

    out: Dict[str, Any] = {
        "model": _choose_model(payload.get("model"), model),
        "messages": messages,
        "stream": False,
    }

    fmt = _response_format(payload.get("format"))
    if fmt is not None:
        out["response_format"] = fmt

    # `think: false` (Qwen/gemma com raciocínio) = reasoning_effort "none"
    # no Basalt. Sem isto o modelo pode gastar max_tokens a pensar.
    if payload.get("think") is False:
        out["reasoning_effort"] = "none"

    if options.get("temperature") is not None:
        try:
            out["temperature"] = float(options["temperature"])
        except (TypeError, ValueError):
            pass
    if options.get("num_predict") is not None:
        try:
            limit = int(options["num_predict"])
            if limit > 0:
                out["max_tokens"] = limit
        except (TypeError, ValueError):
            pass
    for key in ("top_k", "top_p", "min_p", "seed",
                "presence_penalty", "frequency_penalty"):
        if options.get(key) is not None:
            out[key] = options[key]
    # No Ollama chama-se repeat_penalty; no Basalt, repetition_penalty.
    if options.get("repeat_penalty") is not None:
        out["repetition_penalty"] = options["repeat_penalty"]
    # num_ctx, mirostat, top_k fora de gama: o Basalt define o contexto no
    # config do modelo e não aceita mirostat; ficam de fora de propósito.
    if isinstance(payload.get("stop"), list) and payload["stop"]:
        out["stop"] = payload["stop"]
    return out


def _is_unload(payload: Dict[str, Any]) -> bool:
    """`keep_alive: 0` sem prompt é o pedido de descarregar o modelo."""
    if payload.get("prompt") or payload.get("messages"):
        return False
    keep = payload.get("keep_alive")
    if isinstance(keep, str):
        keep = keep.strip()
    return str(keep) == "0"


def _basalt_headers() -> Dict[str, str]:
    key = configuration().get("basalt_api_key") or ""
    return {"Authorization": f"Bearer {key}"} if key else {}


def _safe_json(resp: Any) -> Any:
    try:
        return resp.json()
    except Exception:  # noqa: BLE001
        return None


_CTX_LIMIT_RE = re.compile(r"at most\s+(\d+)\s+here", re.IGNORECASE)
_CTX_USAGE_RE = re.compile(
    r"prompt\s*\((\d+)\s*tokens?\).*?context\s*\((\d+)", re.IGNORECASE | re.DOTALL
)


def _max_tokens_after_context_400(resp: Any, current: int) -> Optional[int]:
    """Novo `max_tokens` quando o Basalt recusa o pedido por exceder o contexto.

    O Basalt recusa (HTTP 400) um pedido cujo prompt + max_tokens não cabe no
    contexto do modelo, e diz quanto cabe: «Send a smaller max_tokens (at most
    N here)». Sem isto, um `num_predict` pensado para o Ollama maior do que o
    contexto do modelo Basalt (ex.: 7936 num modelo de 8192 tokens) fazia
    falhar todos os blocos da análise.
    """
    text = str(getattr(resp, "text", "") or "")
    data = _safe_json(resp)
    if isinstance(data, dict):
        err = data.get("error")
        if isinstance(err, dict):
            text += "\n" + str(err.get("message") or "")
        elif err:
            text += "\n" + str(err)
    limit: Optional[int] = None
    m = _CTX_LIMIT_RE.search(text)
    if m:
        limit = int(m.group(1))
    else:
        m = _CTX_USAGE_RE.search(text)
        if m:
            limit = int(m.group(2)) - int(m.group(1))
    if limit is None or limit < 1 or limit >= current:
        return None
    return limit


# Estatísticas acumuladas do adaptador Basalt (por pedido e por modelo).
_BASALT_COUNTERS = (
    "requests", "ok", "errors", "memory_errors", "json_valid", "empty",
    "finish_stop", "finish_length", "reasoning_tokens", "completion_tokens",
    "prompt_tokens",
)

# Falta de memória ao carregar o modelo no Basalt (ex.: «RAM ran out
# loading (763 MiB free); use --resident-experts or --mmap-experts»).
_BASALT_MEMORY_ERROR_RX = re.compile(
    r"ram ran out loading|out of memory|out-of-memory|not enough (?:ram|memory|vram)|"
    r"insufficient (?:ram|memory|vram)|failed to allocate|allocation failed|"
    r"cudaerror(?:outofmemory|memoryallocation)|cuda error: out of memory",
    re.IGNORECASE,
)
_BASALT_LAST_MEMORY_ERROR = ""


def _new_basalt_stats(include_models: bool = False) -> Dict[str, Any]:
    stats: Dict[str, Any] = {key: 0 for key in _BASALT_COUNTERS}
    stats["last_elapsed_s"] = 0.0
    stats["last_finish_reason"] = ""
    if include_models:
        stats["by_model"] = {}
    return stats


_BASALT_STATS: Dict[str, Any] = _new_basalt_stats(include_models=True)


def reset_basalt_stats() -> None:
    """Zera o diagnóstico acumulado do Basalt (útil entre testes)."""
    global _BASALT_LAST_MEMORY_ERROR
    _BASALT_LAST_MEMORY_ERROR = ""
    _BASALT_STATS.clear()
    _BASALT_STATS.update(_new_basalt_stats(include_models=True))


def _is_basalt_memory_error(text: str) -> bool:
    return bool(text and _BASALT_MEMORY_ERROR_RX.search(text))


def basalt_memory_error_count() -> int:
    """Número total de respostas do Basalt por falta de memória ao carregar."""
    return int(_BASALT_STATS.get("memory_errors") or 0)


def basalt_memory_snapshot() -> int:
    """Contador para comparar antes/depois de uma operação com o Basalt."""
    return basalt_memory_error_count()


def basalt_memory_failed_since(snapshot: int) -> bool:
    """Verdadeiro se houve falha de memória do Basalt desde `snapshot`."""
    return basalt_memory_error_count() > int(snapshot or 0)


def basalt_memory_warning() -> str:
    """Aviso claro para o registo quando o Basalt não carrega o modelo."""
    detail = " ".join((_BASALT_LAST_MEMORY_ERROR or "").split())
    extra = f" Detalhe do Basalt: «{detail[:240]}»." if detail else ""
    return (
        "⚠️ O Basalt não conseguiu carregar o modelo por falta de memória "
        "(«RAM ran out loading»). Os pedidos que falharam não receberam "
        "resposta do modelo; se não houver propostas, não é que não haja "
        "correções a fazer. Liberta memória (por exemplo, desliga o Qwen3 "
        "TTS ou outros programas) ou arranca o Basalt com --mmap-experts ou "
        "--resident-experts e repete." + extra
    )


def basalt_stats() -> Dict[str, Any]:
    """Cópia das estatísticas do Basalt, incluindo taxa de JSON válido."""
    out = dict(_BASALT_STATS)
    out["by_model"] = {
        name: dict(bucket) for name, bucket in _BASALT_STATS["by_model"].items()
    }
    total_ok = int(out.get("ok") or 0)
    out["json_valid_rate"] = (
        round(int(out.get("json_valid") or 0) / total_ok, 4)
        if total_ok else 0.0
    )
    return out


def _json_content_valid(text: str) -> bool:
    try:
        json.loads(text)
        return True
    except (TypeError, ValueError):
        return False


def basalt_post(payload: Dict[str, Any], timeout: float = 300) -> LLMResponse:
    """Envia `payload` (formato Ollama) ao Basalt e devolve resposta estilo Ollama."""
    cfg = configuration()
    url = cfg["basalt_base_url"].rstrip("/") + "/v1/chat/completions"
    request = translate_payload(payload)
    headers = _basalt_headers()
    model_name = str(request.get("model") or "(desconhecido)")
    bucket = _BASALT_STATS["by_model"].setdefault(
        model_name, _new_basalt_stats(include_models=False)
    )
    _BASALT_STATS["requests"] += 1
    bucket["requests"] += 1
    started = time.perf_counter()

    def _set_last(elapsed_s: float, reason: str) -> None:
        rounded = round(elapsed_s, 3)
        _BASALT_STATS["last_elapsed_s"] = rounded
        _BASALT_STATS["last_finish_reason"] = reason
        bucket["last_elapsed_s"] = rounded
        bucket["last_finish_reason"] = reason

    def _bump(key: str) -> None:
        _BASALT_STATS[key] += 1
        bucket[key] += 1

    resp = requests.post(url, json=request, headers=headers, timeout=timeout)
    if resp.status_code == 400 and request.get("max_tokens"):
        try:
            current = int(request["max_tokens"])
        except (TypeError, ValueError):
            current = 0
        limit = _max_tokens_after_context_400(resp, current) if current > 0 else None
        if limit:
            # O `max_tokens` do Ollama não cabe no contexto do modelo Basalt:
            # repetir com o máximo que o servidor disse caber.
            request = dict(request, max_tokens=limit)
            resp = requests.post(url, json=request, headers=headers, timeout=timeout)
    elapsed = time.perf_counter() - started
    if resp.status_code != 200:
        _bump("errors")
        _set_last(elapsed, "error")
        data = _safe_json(resp)
        text = getattr(resp, "text", "") or ""
        if not isinstance(data, dict):
            data = {"error": text[:500]}
        error_text = text
        if isinstance(data, dict):
            err = data.get("error")
            if isinstance(err, dict):
                error_text += "\n" + str(err.get("message") or "")
            elif err:
                error_text += "\n" + str(err)
        if _is_basalt_memory_error(error_text):
            global _BASALT_LAST_MEMORY_ERROR
            _BASALT_LAST_MEMORY_ERROR = error_text.strip()[:500]
            _bump("memory_errors")
        return LLMResponse(resp.status_code, data, text)

    data = _safe_json(resp)
    if not isinstance(data, dict):
        _bump("errors")
        _set_last(elapsed, "error")
        return LLMResponse(502, {"error": "resposta inválida do Basalt"},
                           getattr(resp, "text", "") or "")
    choices = data.get("choices") or []
    choice = choices[0] if choices and isinstance(choices[0], dict) else {}
    message = choice.get("message") if isinstance(choice.get("message"), dict) else {}
    content = message.get("content")
    if content is None:
        content = ""
    # Alguns backends devolvem o texto em `reasoning_content`/`reasoning` ou
    # `text` quando `content` fica vazio (ex.: modelos com raciocínio).
    if not str(content).strip():
        for field_name in ("reasoning_content", "reasoning", "text"):
            candidate = message.get(field_name, choice.get(field_name))
            if isinstance(candidate, str) and candidate.strip():
                content = candidate
                break
    content = str(content)
    finish = choice.get("finish_reason")
    finish_reason = "length" if finish == "length" else "stop"
    usage = data.get("usage") if isinstance(data.get("usage"), dict) else {}
    details = (usage.get("completion_tokens_details")
               if isinstance(usage.get("completion_tokens_details"), dict) else {})
    reasoning_tokens = int(details.get("reasoning_tokens") or 0)
    prompt_tokens = int(usage.get("prompt_tokens") or 0)
    completion_tokens = int(usage.get("completion_tokens") or 0)
    json_ok = _json_content_valid(content)
    empty = not content.strip()
    _bump("ok")
    _bump("finish_stop" if finish_reason == "stop" else "finish_length")
    _BASALT_STATS["reasoning_tokens"] += reasoning_tokens
    bucket["reasoning_tokens"] += reasoning_tokens
    _BASALT_STATS["prompt_tokens"] += prompt_tokens
    bucket["prompt_tokens"] += prompt_tokens
    _BASALT_STATS["completion_tokens"] += completion_tokens
    bucket["completion_tokens"] += completion_tokens
    if empty:
        _bump("empty")
    if json_ok:
        _bump("json_valid")
    _set_last(elapsed, finish_reason)
    logger.debug(
        "Basalt: finish=%s tokens(prompt=%d, resposta=%d, raciocínio=%d) "
        "tempo=%.2fs json=%s vazio=%s",
        finish_reason, prompt_tokens, completion_tokens, reasoning_tokens,
        elapsed, json_ok, empty,
    )
    out = {
        "model": data.get("model") or request.get("model"),
        "response": content,
        "done": True,
        "done_reason": finish_reason,
        "message": {"role": "assistant", "content": content},
        "usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "reasoning_tokens": reasoning_tokens,
        },
        "basalt_elapsed_s": round(elapsed, 3),
    }
    return LLMResponse(200, out, "")


def basalt_unload(model_name: Optional[str] = None, timeout: float = 30) -> LLMResponse:
    """Descarrega o modelo do Basalt (liberta a VRAM)."""
    cfg = configuration()
    url = cfg["basalt_base_url"].rstrip("/") + "/v1/unload"
    body: Dict[str, Any] = {}
    name = str(model_name or "").strip()
    if name and ":" not in name and name != DEFAULT_OLLAMA_MODEL:
        body["model"] = name
    elif cfg.get("basalt_model"):
        body["model"] = cfg["basalt_model"]
    resp = requests.post(url, json=body, headers=_basalt_headers(), timeout=timeout)
    if resp.status_code == 200:
        return LLMResponse(200, {"response": "", "done": True}, getattr(resp, "text", "") or "")
    data = _safe_json(resp)
    text = getattr(resp, "text", "") or ""
    return LLMResponse(resp.status_code, data if isinstance(data, dict) else {"error": text[:500]}, text)


def llm_post(url: str, json: Optional[Dict[str, Any]] = None, timeout: float = 300):
    """POST ao motor ativo.

    Motor Ollama: `requests.post(url, json=..., timeout=...)` exatamente como
    antes. Motor Basalt: o mesmo pedido (formato Ollama) vai traduzido para
    `/v1/chat/completions` (ou `/v1/unload` quando é um descarregamento) e a
    resposta tem a forma da do Ollama (`{"response": texto}`).
    """
    payload = json if isinstance(json, dict) else {}
    if active_backend() != BASALT:
        return requests.post(url, json=json, timeout=timeout)
    if _is_unload(payload):
        return basalt_unload(
            str(payload.get("model") or ""),
            timeout=min(float(timeout or 30), 60.0),
        )
    return basalt_post(payload, timeout=timeout)


# ═══════════════════════════════════════════════════════════════════════════
# LISTA DE MODELOS / SAÚDE / ARRANQUE
# ═══════════════════════════════════════════════════════════════════════════
def basalt_list_models(timeout: float = 10, base_url: Optional[str] = None,
                       api_key: Optional[str] = None) -> List[str]:
    """Aliases dos modelos do servidor Basalt (GET /v1/models)."""
    cfg = configuration()
    base = str(base_url or cfg["basalt_base_url"]).rstrip("/")
    if api_key is None:
        api_key = cfg.get("basalt_api_key") or ""
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
    r = requests.get(base + "/v1/models", headers=headers, timeout=timeout)
    r.raise_for_status()
    data = r.json()
    rows = data.get("data") if isinstance(data, dict) else None
    models: List[str] = []
    for row in rows or []:
        if isinstance(row, dict) and row.get("id"):
            models.append(str(row["id"]))
    return models


# Tempo (s) que o probe espera pelo id estável do Basalt quando
# `/v1/models` ainda só lista o id transitório do ficheiro (`NOME.basalt`).
BASALT_ID_WAIT = 5.0
BASALT_ID_POLL = 0.25


def is_transient_basalt_id(model_id: Any) -> bool:
    """True para o id transitório do ficheiro (`NOME.basalt`) do arranque.

    Com o servidor acabado de arrancar, `/v1/models` lista o nome do ficheiro
    (`Muse-Glimmer-1.5-30B-NVFP4.basalt`) durante ~2 s e só depois o id
    estável (o nome do modelo, ou o alias do config).
    """
    return str(model_id or "").strip().lower().endswith(".basalt")


def confirmed_basalt_model_id(model_name: Optional[str] = None, timeout: float = 5,
                              wait: float = 0.0,
                              interval: float = BASALT_ID_POLL) -> Optional[str]:
    """Id estável do Basalt confirmado por `/v1/models`, ou None.

    Devolve `model_name` se o servidor já o listar como id estável; senão, o
    único id estável que o servidor listar (o pedido era o id transitório do
    ficheiro, ou um nome que o servidor já não lista). Nunca devolve um id
    transitório (`NOME.basalt`) nem um nome que o servidor não lista: nesses
    casos devolve None.

    Ao arrancar, `/v1/models` mostra primeiro o nome do ficheiro
    (`NOME.basalt`) e, quando o ficheiro é lido, o nome do modelo (`Nome ...`)
    ou o alias do config. `wait` > 0 volta a perguntar (de `interval` em
    `interval`) até `wait` segundos enquanto só houver o id transitório.
    """
    name = str(model_name or "").strip()
    if active_backend() != BASALT:
        return None
    deadline = time.monotonic() + max(0.0, float(wait or 0.0))
    while True:
        try:
            ids = basalt_list_models(timeout=timeout)
        except Exception:  # noqa: BLE001 — sem resposta não há id confirmado
            return None
        stable = [m for m in ids if not is_transient_basalt_id(m)]
        if name and name in stable:
            return name
        if len(stable) == 1:
            return stable[0]
        # Só o id transitório (servidor a arrancar) ou vários modelos:
        # espera-se, se houver `wait`, por uma lista com id estável.
        restante = deadline - time.monotonic()
        if restante <= 0:
            return None
        time.sleep(min(max(0.01, float(interval or 0.0)), restante))


def settle_basalt_model_name(model_name: Optional[str] = None, timeout: float = 5,
                             wait: float = 0.0,
                             interval: float = BASALT_ID_POLL) -> str:
    """Id estável do modelo Basalt (o mesmo que `/v1/models` lista agora).

    Com o servidor acabado de arrancar, `/v1/models` mostra primeiro o nome do
    ficheiro (`NOME.basalt`) e, quando o ficheiro é lido, o nome do modelo
    (`Nome ...`): o mesmo modelo com dois ids. O cache incremental guarda os
    resultados pelo id do modelo, por isso uma análise feita com o id do
    ficheiro não era reaproveitada numa sessão seguinte (com o modelo já
    carregado). Adota-se o id estável confirmado pelo servidor; sem id
    confirmado (ver `confirmed_basalt_model_id`), fica o que já havia.
    """
    name = str(model_name or "").strip()
    found = confirmed_basalt_model_id(name, timeout=timeout, wait=wait,
                                      interval=interval)
    if not found or found == name:
        return name
    logger.info("Modelo Basalt: id '%s' -> '%s' (id do servidor).", name, found)
    return found


def list_ollama_models(base_url: str, timeout: float = 10) -> List[str]:
    """Modelos do Ollama (GET /api/tags), mesmo com o Basalt ativo.

    As definições usam-no para o seletor "Modelo Ollama", que continua a
    mostrar a lista do Ollama para se poder voltar ao outro motor.
    """
    r = requests.get(f"{base_url}/api/tags", timeout=timeout)
    r.raise_for_status()
    return [
        m["name"] for m in r.json().get("models", [])
        if isinstance(m, dict) and m.get("name")
    ]


def list_models(base_url: str, timeout: float = 10) -> List[str]:
    """Modelos do motor ativo (Ollama: /api/tags; Basalt: /v1/models)."""
    if active_backend() == BASALT:
        return basalt_list_models(timeout=timeout)
    return list_ollama_models(base_url, timeout=timeout)


def basalt_health(timeout: float = 3) -> Optional[Dict[str, Any]]:
    """Resposta de /health do Basalt (200 ou 503 a arrancar), ou None."""
    cfg = configuration()
    try:
        r = requests.get(
            cfg["basalt_base_url"].rstrip("/") + "/health",
            headers=_basalt_headers(), timeout=timeout,
        )
    except Exception:  # noqa: BLE001 — servidor em baixo
        return None
    if r.status_code not in (200, 503):
        return None
    data = _safe_json(r)
    return data if isinstance(data, dict) else {}


def basalt_context_warning(health: Optional[Dict[str, Any]],
                           block_size: Any = 8000) -> str:
    """Aviso se o `max_context` do Basalt for pequeno para os blocos.

    O Basalt não recebe `num_ctx`: o contexto é o `max-context` do config
    (ou o do modelo). Blocos grandes com um contexto pequeno podem acabar
    em «revisão». Devolve "" quando não há aviso ou não há dados.
    """
    if not isinstance(health, dict):
        return ""
    try:
        max_context = int(health.get("max_context") or 0)
        chars = int(block_size or 0)
    except (TypeError, ValueError):
        return ""
    if max_context <= 0 or chars <= 0:
        return ""
    prompt_tokens = 1200 + int(chars / 2.5)
    response_tokens = max(1536, int(prompt_tokens * 1.3) + 512)
    needed = prompt_tokens + response_tokens
    if max_context >= needed:
        return ""
    return (
        f"⚠️ Contexto do Basalt pequeno: max-context={max_context} tokens; "
        f"blocos de {chars} caracteres podem precisar de ~{needed} tokens e "
        "ficar em «revisão». Baixa o tamanho do bloco nas Definições ou "
        "aumenta o max-context no basalt_config.json."
    )


def _basalt_alive(timeout: float = 2) -> bool:
    """Verdadeiro só se /health responder 200 ou 503 (Basalt a arrancar).

    Outro serviço na mesma porta (404, 500, etc.) não conta como Basalt.
    """
    url = configuration()["basalt_base_url"].rstrip("/") + "/health"
    try:
        r = requests.get(url, timeout=timeout)
    except requests.exceptions.Timeout:
        # No Windows uma porta fechada em 127.0.0.1 pode demorar ~2 s a
        # recusar a ligacao: um timeout curto nao prova que o servidor
        # esta vivo. Confirma com mais tempo antes de nao o arrancar.
        try:
            r = requests.get(url, timeout=max(10.0, timeout))
        except requests.exceptions.RequestException:
            return False
    except requests.exceptions.RequestException:
        return False
    return r.status_code in (200, 503)


def ensure_basalt_server(timeout: int = 30, log_fn=None) -> bool:
    """Confirma o Basalt e arranca `bin/basalt.exe serve --config ...` se preciso."""
    log = log_fn or logger.info
    if _basalt_alive():
        logger.info("✅ Servidor Basalt já está em execução.")
        return True
    cfg = configuration()
    if not cfg.get("basalt_auto_start", True):
        return False

    raw_install = str(cfg.get("basalt_install_dir") or "").strip()
    if not raw_install:
        log("❌ " + basalt_missing_install_message())
        return False
    install = Path(raw_install)
    exe_name = "basalt.exe" if os.name == "nt" else "basalt"
    exe = install / "bin" / exe_name
    conf = Path(cfg.get("basalt_config") or BASALT_CONFIG_FILE)
    if not conf.is_absolute():
        conf = install / conf
    if not exe.is_file():
        log(f"❌ Basalt não encontrado em {exe}. Confirma a pasta nas Definições.")
        return False
    if conf.is_file():
        args = [str(exe), "serve", "--config", str(conf)]
    elif str(cfg.get("basalt_config") or BASALT_CONFIG_FILE) == BASALT_CONFIG_FILE:
        # Sem basalt_config.json: `basalt serve MODELO.basalt` corre o único
        # modelo da pasta models/ (o id em /v1/models é o nome do ficheiro).
        model = discover_basalt_model(str(install))
        if not model:
            log(f"❌ Config do Basalt não encontrado: {conf}. Cria o "
                "basalt_config.json com os modelos ou deixa um único "
                ".basalt na pasta models/.")
            return False
        args = [str(exe), "serve", str(install / "models" / model)]
    else:
        log(f"❌ Config do Basalt não encontrado: {conf}.")
        return False

    creation_flags = 0
    if os.name == "nt":
        creation_flags = subprocess.CREATE_NO_WINDOW | subprocess.CREATE_NEW_PROCESS_GROUP
    log_path = Path(BASALT_LOG_FILE)
    log_handle = None
    stdout_target = subprocess.DEVNULL
    stderr_target = subprocess.DEVNULL
    try:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log_handle = open(log_path, "ab")
        stdout_target = log_handle
        stderr_target = subprocess.STDOUT
    except OSError as exc:
        logger.warning("Não foi possível abrir o registo do Basalt (%s): %s",
                       log_path, exc)
        log(f"⚠️ Não foi possível abrir o registo do Basalt ({log_path}): {exc}")
    try:
        try:
            subprocess.Popen(
                args,
                cwd=str(install),
                stdout=stdout_target,
                stderr=stderr_target,
                creationflags=creation_flags,
            )
        finally:
            if log_handle is not None:
                log_handle.close()
    except OSError as exc:
        log(f"❌ Não foi possível arrancar o Basalt: {exc}")
        return False

    for _ in range(max(1, int(timeout))):
        time.sleep(1)
        if _basalt_alive():
            logger.info("✅ Servidor Basalt arrancado pela app.")
            return True
    log(f"❌ O servidor Basalt não respondeu. Verifica o config e o registo "
        f"em {log_path}.")
    return False


def basalt_warmup(model_name: Optional[str] = None, timeout: float = 600) -> bool:
    """Pede ao Basalt para carregar o modelo (pedido mínimo, 1 token)."""
    payload = {
        "model": model_name or "",
        "prompt": "ok",
        "stream": False,
        "think": False,
        "options": {"temperature": 0, "num_predict": 1},
    }
    try:
        resp = basalt_post(payload, timeout=timeout)
    except Exception as exc:  # noqa: BLE001 — não crítico
        logger.warning("Warmup do Basalt falhou: %s", exc)
        return False
    if resp.status_code != 200:
        logger.warning("Warmup do Basalt falhou: HTTP %s %s",
                       resp.status_code, resp.text[:200])
        return False
    return True
