# core/cloud_audit.py
# ─── Motor alternativo da auditoria (Cloudflare Workers AI / OpenRouter) ─────
#
# O Gemini continua a ser o motor principal (core.gemini_audit). Este módulo
# acrescenta dois motores gratuitos com o MESMO prompt, checklist, janela de
# cena e validação: o Cloudflare Workers AI (GLM-4.7-Flash; 10.000 neurons/dia
# sem cartão) e o OpenRouter (GLM-5.3:free; 20 pedidos/min e 50/dia).
#
# `motor_auditoria` nas definições escolhe a ordem:
#   auto       Gemini -> Cloudflare -> OpenRouter (os que tiverem chave)
#   gemini     só Gemini
#   cloudflare Cloudflare e, se falhar, OpenRouter
#   openrouter só OpenRouter
#
# As chaves vêm de `cloudflare_account_id` + `cloudflare_api_token` e
# `openrouter_api_key` (config/user_settings.json) ou das variáveis de
# ambiente CLOUDFLARE_ACCOUNT_ID, CLOUDFLARE_API_TOKEN e OPENROUTER_API_KEY.
# Nenhuma chave é mostrada no log nem enviada no URL (vai no header
# Authorization).

from __future__ import annotations

import os
from typing import Callable, Optional, Tuple

import requests

from config.settings import (
    AUDITORIA_MOTOR_DEFAULT,
    CLOUDFLARE_ACCOUNT_ID_ENV,
    CLOUDFLARE_API_TOKEN_ENV,
    CLOUDFLARE_API_URL,
    CLOUDFLARE_MODEL_DEFAULT,
    CLOUDFLARE_TIMEOUT,
    GEMINI_TIMEOUT,
    OPENROUTER_API_KEY_ENV,
    OPENROUTER_API_URL,
    OPENROUTER_MODEL_DEFAULT,
    OPENROUTER_TIMEOUT,
)
from core import gemini_audit
from core.gemini_audit import (
    RESPONSE_SCHEMA,
    GeminiError,
    _clip,
    _error_detail,
    _is_retryable,
    _parse_json_text,
)

AUDIT_ENGINES = ("auto", "gemini", "cloudflare", "openrouter")
_SYSTEM_PROMPT = "Responde apenas com JSON válido, sem texto à volta."
_JSON_SCHEMA_NAME = "auditoria_vozes"
_AUTO_LABEL = "Gemini → Cloudflare → OpenRouter"
# Teto de tokens da resposta JSON. Com 8 correções por lote (motivos curtos)
# a resposta fica em ~400 tokens; 4096 era apertado se o modelo se alongasse
# ou se o raciocínio não fosse desligado. O GLM-4.7-Flash aceita 131k.
_MAX_TOKENS_RESPOSTA = 8192


def _model_name(model: Optional[str], default: str) -> str:
    return str(model or "").strip() or default


def _engine_label(engine: str, gemini_model: str, cloud_cfg: Optional[dict] = None) -> str:
    cloud = cloud_cfg or {}
    if engine == "gemini":
        return f"Gemini {gemini_model}"
    if engine == "cloudflare":
        model = _model_name(cloud.get("cloudflare_model"), CLOUDFLARE_MODEL_DEFAULT)
        return f"Cloudflare Workers AI {model}"
    if engine == "openrouter":
        model = _model_name(cloud.get("openrouter_model"), OPENROUTER_MODEL_DEFAULT)
        return f"OpenRouter {model}"
    return _AUTO_LABEL


def describe_engine(
    engine: str, *, gemini_model: str, cloud_cfg: Optional[dict] = None,
) -> str:
    """Rótulo legível do motor/ordem de motores para o log."""
    eng = str(engine or AUDITORIA_MOTOR_DEFAULT).strip().lower()
    if eng not in AUDIT_ENGINES:
        eng = AUDITORIA_MOTOR_DEFAULT
    return _engine_label(eng, gemini_model, cloud_cfg)


def load_cloud_settings(user_settings: Optional[dict] = None) -> dict:
    """Lê o motor e as chaves Cloudflare/OpenRouter das definições e do ambiente."""
    data = (
        dict(user_settings) if isinstance(user_settings, dict)
        else gemini_audit._read_user_settings()
    )
    engine = str(data.get("motor_auditoria") or AUDITORIA_MOTOR_DEFAULT).strip().lower()
    if engine not in AUDIT_ENGINES:
        engine = AUDITORIA_MOTOR_DEFAULT

    cf_token = str(data.get("cloudflare_api_token") or "").strip()
    cf_source = "definições" if cf_token else ""
    if not cf_token:
        cf_token = str(os.environ.get(CLOUDFLARE_API_TOKEN_ENV) or "").strip()
        cf_source = "ambiente" if cf_token else ""
    cf_account = str(data.get("cloudflare_account_id") or "").strip()
    if not cf_account:
        cf_account = str(os.environ.get(CLOUDFLARE_ACCOUNT_ID_ENV) or "").strip()

    or_key = str(data.get("openrouter_api_key") or "").strip()
    or_source = "definições" if or_key else ""
    if not or_key:
        or_key = str(os.environ.get(OPENROUTER_API_KEY_ENV) or "").strip()
        or_source = "ambiente" if or_key else ""

    return {
        "engine": engine,
        "cloudflare_account_id": cf_account,
        "cloudflare_api_token": cf_token,
        "cloudflare_api_token_source": cf_source,
        "cloudflare_model": (
            str(data.get("cloudflare_model") or "").strip()
            or CLOUDFLARE_MODEL_DEFAULT
        ),
        "cloudflare_ready": bool(cf_account and cf_token),
        "openrouter_api_key": or_key,
        "openrouter_api_key_source": or_source,
        "openrouter_model": (
            str(data.get("openrouter_model") or "").strip()
            or OPENROUTER_MODEL_DEFAULT
        ),
        "openrouter_ready": bool(or_key),
    }


def _post_json(url: str, headers: dict, body: dict, timeout: int, service: str) -> dict:
    try:
        resp = requests.post(url, headers=headers, json=body, timeout=timeout)
    except requests.RequestException as exc:
        raise GeminiError(f"Não foi possível contactar {service}: {exc}") from exc
    if resp.status_code != 200:
        raise GeminiError(
            f"{service} respondeu HTTP {resp.status_code}: {_error_detail(resp)}",
            status_code=resp.status_code,
        )
    try:
        payload = resp.json()
    except ValueError as exc:
        raise GeminiError(f"{service} devolveu uma resposta que não é JSON.") from exc
    if not isinstance(payload, dict):
        raise GeminiError(f"{service} devolveu uma resposta inesperada.")
    return payload


def _parse_content(text: str, service: str) -> dict:
    """Converte o texto JSON do modelo em dicionário, com erro do serviço certo."""
    try:
        return _parse_json_text(text)
    except GeminiError as exc:
        raise GeminiError(
            f"{service} devolveu uma resposta que não é JSON válido: "
            f"{_clip(text, 200)}",
            retryable=True,
        ) from exc


def _finish_reason(payload: dict) -> str:
    """`finish_reason` da primeira escolha (Cloudflare ou OpenRouter)."""
    origens = [payload]
    result = payload.get("result")
    if isinstance(result, dict):
        origens.append(result)
    for origem in origens:
        choices = origem.get("choices") if isinstance(origem, dict) else None
        if not isinstance(choices, list) or not choices:
            continue
        first = choices[0] if isinstance(choices[0], dict) else {}
        motivo = first.get("finish_reason")
        if isinstance(motivo, str) and motivo.strip():
            return motivo.strip().lower()
    return ""


def _openai_text(payload: dict) -> str:
    """Texto do primeiro `choices[0].message.content` (formato OpenAI)."""
    choices = payload.get("choices")
    if not isinstance(choices, list) or not choices:
        return ""
    first = choices[0] if isinstance(choices[0], dict) else {}
    message = first.get("message") if isinstance(first.get("message"), dict) else {}
    content = message.get("content")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(
            str(part.get("text") or "") for part in content if isinstance(part, dict)
        )
    return ""


def _cloudflare_text(payload: dict) -> str:
    """Texto da resposta do Workers AI (`result.response` ou `result.choices`)."""
    result = payload.get("result")
    if isinstance(result, dict):
        for key in ("response", "content", "text"):
            value = result.get(key)
            if isinstance(value, str) and value.strip():
                return value
        if result.get("choices"):
            return _openai_text(result)
    return _openai_text(payload)


def _request_body(
    prompt: str,
    schema: Optional[dict],
    *,
    max_tokens_key: str = "max_tokens",
    extra: Optional[dict] = None,
) -> dict:
    """Corpo do pedido de chat, com o mesmo schema JSON para os dois serviços."""
    body: dict = {
        "messages": [
            {"role": "system", "content": _SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ],
        "temperature": 0.0,
        "stream": False,
        max_tokens_key: _MAX_TOKENS_RESPOSTA,
        **(extra or {}),
    }
    if schema:
        body["response_format"] = {
            "type": "json_schema",
            "json_schema": {
                "name": _JSON_SCHEMA_NAME, "strict": True, "schema": schema,
            },
        }
    return body


def _run_completion(
    *,
    service: str,
    url: str,
    api_key: str,
    body: dict,
    timeout: int,
    model_name: str,
    extract_text: Callable[[dict], str],
    payload_error: Callable[[dict], str],
    extra_headers: Optional[dict] = None,
) -> Tuple[dict, str]:
    """Envia o pedido e trata os erros comuns: HTTP, recusa, vazio e JSON inválido."""
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        **(extra_headers or {}),
    }
    payload = _post_json(url, headers, body, timeout, service)
    problem = payload_error(payload)
    if problem:
        raise GeminiError(f"{service} recusou o pedido: {problem}")
    text = extract_text(payload)
    if not text.strip():
        raise GeminiError(
            f"{service} devolveu uma resposta vazia.", retryable=True
        )
    if _finish_reason(payload) == "length":
        raise GeminiError(
            f"{service} cortou a resposta no limite de tokens "
            f"({_MAX_TOKENS_RESPOSTA}): {_clip(text, 120)}",
            retryable=True,
        )
    return _parse_content(text, service), model_name


def _cloudflare_payload_error(payload: dict) -> str:
    """Mensagem de erro do Workers AI (`success: false`), ou string vazia."""
    if payload.get("success") is not False:
        return ""
    errors = payload.get("errors") or []
    detail = "; ".join(
        str(e.get("message") or e) if isinstance(e, dict) else str(e)
        for e in errors[:2]
    )
    return detail or str(payload)


def _openrouter_payload_error(payload: dict) -> str:
    """Mensagem de erro do OpenRouter (`error`), ou string vazia."""
    err = payload.get("error")
    if not err:
        return ""
    if isinstance(err, dict):
        return str(err.get("message") or err)
    return str(err)


def cloudflare_generate_json(
    prompt: str,
    *,
    account_id: str,
    api_token: str,
    model: str = CLOUDFLARE_MODEL_DEFAULT,
    timeout: int = CLOUDFLARE_TIMEOUT,
    schema: Optional[dict] = None,
) -> Tuple[dict, str]:
    """Pede uma resposta JSON ao Cloudflare Workers AI e devolve (dados, modelo).

    Usa o endpoint nativo `/accounts/{id}/ai/run/{model}` com
    `response_format` json_schema (strict) quando há schema. O raciocínio do
    GLM-4.7-Flash é desligado (`enable_thinking=False`) para a resposta JSON
    chegar mais depressa e gastar menos tokens.
    """
    key = str(api_token or "").strip()
    account = str(account_id or "").strip()
    if not key or not account:
        raise GeminiError(
            "Falta a conta ou o token do Cloudflare Workers AI. Põe «Cloudflare "
            "Account ID» e «Cloudflare API token» nas definições (ou as "
            f"variáveis {CLOUDFLARE_ACCOUNT_ID_ENV} e {CLOUDFLARE_API_TOKEN_ENV})."
        )
    model_name = _model_name(model, CLOUDFLARE_MODEL_DEFAULT)
    return _run_completion(
        service="O Cloudflare Workers AI",
        url=CLOUDFLARE_API_URL.format(account_id=account, model=model_name),
        api_key=key,
        body=_request_body(
            prompt, schema,
            max_tokens_key="max_completion_tokens",
            extra={"chat_template_kwargs": {"enable_thinking": False}},
        ),
        timeout=timeout,
        model_name=model_name,
        extract_text=_cloudflare_text,
        payload_error=_cloudflare_payload_error,
    )


def openrouter_generate_json(
    prompt: str,
    *,
    api_key: str,
    model: str = OPENROUTER_MODEL_DEFAULT,
    timeout: int = OPENROUTER_TIMEOUT,
    schema: Optional[dict] = None,
) -> Tuple[dict, str]:
    """Pede uma resposta JSON ao OpenRouter e devolve (dados, modelo)."""
    key = str(api_key or "").strip()
    if not key:
        raise GeminiError(
            "Falta a chave da API OpenRouter. Põe «OpenRouter API key» nas "
            f"definições ou define {OPENROUTER_API_KEY_ENV} no ambiente."
        )
    model_name = _model_name(model, OPENROUTER_MODEL_DEFAULT)
    return _run_completion(
        service="O OpenRouter",
        url=OPENROUTER_API_URL,
        api_key=key,
        body=_request_body(prompt, schema, extra={"model": model_name}),
        timeout=timeout,
        model_name=model_name,
        extract_text=_openai_text,
        payload_error=_openrouter_payload_error,
        extra_headers={
            "HTTP-Referer": "https://localhost/portugal-narrator-pro",
            "X-Title": "Portugal Narrator Pro",
        },
    )


def make_ai_ask(
    user_settings: Optional[dict] = None,
    *,
    gemini_cfg: Optional[dict] = None,
    cloud_cfg: Optional[dict] = None,
    timeout: Optional[int] = None,
    log_fn: Optional[Callable[[str], None]] = None,
) -> Tuple[Callable[[str], Tuple[dict, str]], str]:
    """Devolve ``(ask, rótulo)``: ``ask(prompt) -> (dados, modelo)``.

    Com ``motor_auditoria="auto"`` a ordem é Gemini → Cloudflare → OpenRouter
    (só os que tiverem chave); o último motor que respondeu passa a ser o
    primeiro nos lotes seguintes. ``gemini`` usa só o Gemini; ``cloudflare``
    usa Cloudflare e, se falhar, OpenRouter; ``openrouter`` usa só OpenRouter.
    """
    gem = (
        gemini_cfg if isinstance(gemini_cfg, dict)
        else gemini_audit.load_gemini_settings(user_settings)
    )
    cloud = (
        cloud_cfg if isinstance(cloud_cfg, dict)
        else load_cloud_settings(user_settings)
    )
    engine = str(cloud.get("engine") or AUDITORIA_MOTOR_DEFAULT).strip().lower()
    if engine not in AUDIT_ENGINES:
        engine = AUDITORIA_MOTOR_DEFAULT
    gem_model = str(gem.get("model") or "").strip() or "gemini"
    cf_model = _model_name(cloud.get("cloudflare_model"), CLOUDFLARE_MODEL_DEFAULT)
    or_model = _model_name(cloud.get("openrouter_model"), OPENROUTER_MODEL_DEFAULT)
    labels = {
        eng: _engine_label(eng, gem_model, cloud)
        for eng in ("gemini", "cloudflare", "openrouter")
    }

    available = []
    if gem.get("api_key"):
        available.append("gemini")
    if cloud.get("cloudflare_ready"):
        available.append("cloudflare")
    if cloud.get("openrouter_ready"):
        available.append("openrouter")
    if engine == "gemini":
        order = ["gemini"] if "gemini" in available else []
    elif engine == "cloudflare":
        order = [e for e in ("cloudflare", "openrouter") if e in available]
    elif engine == "openrouter":
        order = ["openrouter"] if "openrouter" in available else []
    else:
        order = [e for e in ("gemini", "cloudflare", "openrouter") if e in available]

    def _missing_key_message() -> str:
        if engine == "gemini":
            return (
                "Falta a chave da API Gemini. Define a variável de ambiente "
                "GEMINI_API_KEY ou preenche «Chave da API Gemini» em "
                "Definições → Auditoria Gemini."
            )
        if engine == "cloudflare":
            return (
                "Falta a conta ou o token do Cloudflare Workers AI (e não há "
                "chave OpenRouter). Põe «Cloudflare Account ID» e «Cloudflare "
                "API token» nas definições ou as variáveis "
                f"{CLOUDFLARE_ACCOUNT_ID_ENV} e {CLOUDFLARE_API_TOKEN_ENV}."
            )
        if engine == "openrouter":
            return (
                "Falta a chave da API OpenRouter. Põe «OpenRouter API key» nas "
                f"definições ou define {OPENROUTER_API_KEY_ENV} no ambiente."
            )
        return (
            "Nenhum motor de IA tem chave. Põe a chave Gemini (GEMINI_API_KEY), "
            "a conta e o token Cloudflare (CLOUDFLARE_ACCOUNT_ID + "
            "CLOUDFLARE_API_TOKEN) ou a chave OpenRouter (OPENROUTER_API_KEY) "
            "nas definições ou no ambiente."
        )

    state = {"start": 0}

    def ask(prompt: str) -> Tuple[dict, str]:
        if not order:
            raise GeminiError(_missing_key_message())
        total = len(order)
        start = state["start"] % total
        rotated = order[start:] + order[:start]
        errors = []
        falhas: list[BaseException] = []
        for pos, eng in enumerate(rotated):
            try:
                if eng == "gemini":
                    data, used = gemini_audit.gemini_generate_json_with_model(
                        prompt, api_key=gem["api_key"], model=gem_model,
                        timeout=timeout or GEMINI_TIMEOUT,
                        schema=RESPONSE_SCHEMA,
                    )
                elif eng == "cloudflare":
                    data, used = cloudflare_generate_json(
                        prompt,
                        account_id=cloud.get("cloudflare_account_id") or "",
                        api_token=cloud.get("cloudflare_api_token") or "",
                        model=cf_model,
                        timeout=timeout or CLOUDFLARE_TIMEOUT,
                        schema=RESPONSE_SCHEMA,
                    )
                else:
                    data, used = openrouter_generate_json(
                        prompt,
                        api_key=cloud.get("openrouter_api_key") or "",
                        model=or_model,
                        timeout=timeout or OPENROUTER_TIMEOUT,
                        schema=RESPONSE_SCHEMA,
                    )
            except Exception as exc:
                errors.append(f"{labels.get(eng, eng)}: {exc}")
                falhas.append(exc)
                if pos + 1 < len(rotated) and log_fn is not None:
                    nxt = rotated[pos + 1]
                    log_fn(
                        f"   ℹ️ {labels.get(eng, eng)} falhou "
                        f"({_clip(str(exc), 140)}); a usar {labels.get(nxt, nxt)}."
                    )
                continue
            state["start"] = (start + pos) % total
            return data, used
        raise GeminiError(
            "Nenhum motor de IA respondeu. " + " | ".join(errors[-2:]),
            retryable=any(_is_retryable(e) for e in falhas),
        )

    # Marca as chamadas reais: core.gemini_audit só faz a pausa entre lotes
    # quando `ask_fn` é None ou tem `real=True` (os testes ficam rápidos).
    ask.real = True  # type: ignore[attr-defined]
    label = _AUTO_LABEL if engine == "auto" else labels.get(engine, engine)
    return ask, label


def audit_with_ai(
    segments,
    characters,
    aliases=None,
    *,
    scope: str = "todos",
    max_segmentos: int = 300,
    user_settings: Optional[dict] = None,
    engine: Optional[str] = None,
    log_fn: Optional[Callable[[str], None]] = None,
    timeout: Optional[int] = None,
    **kwargs,
):
    """Auditoria com IA (Gemini, Cloudflare e/ou OpenRouter).

    Usa o mesmo prompt, checklist, janela de cena e validação de
    `core.gemini_audit.audit_with_gemini`; o Gemini continua a ser o motor
    principal e o Cloudflare/OpenRouter entram como alternativa (ver
    ``motor_auditoria``).
    """
    gem_cfg = gemini_audit.load_gemini_settings(user_settings)
    cloud_cfg = load_cloud_settings(user_settings)
    if engine:
        eng = str(engine).strip().lower()
        if eng in AUDIT_ENGINES:
            cloud_cfg["engine"] = eng
    eff = cloud_cfg["engine"]
    ask, label = make_ai_ask(
        gemini_cfg=gem_cfg, cloud_cfg=cloud_cfg, timeout=timeout, log_fn=log_fn,
    )
    audit_engine = eff if eff in ("gemini", "cloudflare", "openrouter") else "multi"
    return gemini_audit.audit_with_gemini(
        segments, characters, aliases, scope=scope,
        api_key=gem_cfg.get("api_key") or "ask",
        model=label,
        max_segmentos=max_segmentos,
        log_fn=log_fn,
        ask_fn=ask,
        engine=audit_engine,
        **kwargs,
    )
