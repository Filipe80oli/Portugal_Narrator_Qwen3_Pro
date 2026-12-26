# core/gemini_audit.py
# ─── Auditoria da análise com a API Gemini (opcional) ───────────────────────
#
# O método antigo (core.analysis_reviser) manda ao Ollama cada fala sozinha,
# sem contexto. Este módulo usa a API Gemini para rever a atribuição de vozes
# com a cena à volta: cada lote de falas é avaliado dentro de uma janela de
# segmentos vizinhos (quem fala antes, o que acontece depois, quem responde),
# com o elenco e um checklist fixo de critérios.
#
# O checklist de utilização (usar ou não o Gemini em vez do Ollama) vive nas
# definições: `usar_gemini_auditoria` (checkbox "Usar API Gemini para auditar
# e corrigir vozes") e `gemini_auditar_todas` (rever todas as falas ou só as
# que estão no narrador). A chave vem de `gemini_api_key` (user_settings.json)
# ou da variável de ambiente GEMINI_API_KEY / GOOGLE_API_KEY.
#
# Uso típico:
#   from core.gemini_audit import audit_with_gemini, format_gemini_result
#   res = audit_with_gemini(segments, characters, scope="todos")
#   print(format_gemini_result(res))
#
# O módulo não grava nada: devolve as correções propostas. Quem aplica (GUI ou
# CLI) usa `core.analysis_cache.update_analysis_segments`, que cria o backup
# `.json.bak` e preserva o resto da análise.

from __future__ import annotations

import json
import logging
import os
import re
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import requests

from config.settings import (
    GEMINI_API_KEY_ENV,
    GEMINI_API_URL,
    GEMINI_FALLBACK_MODELS,
    GEMINI_LOTE_ESPERA,
    GEMINI_LOTE_PAUSA,
    GEMINI_LOTE_TENTATIVAS,
    GEMINI_MODEL_DEFAULT,
    GEMINI_TIMEOUT,
    PROJECT_ROOT,
)
from core.speaker_attribution import (
    _CharacterIndex,
    _character_gender,
    _norm,
    _slug,
)

logger = logging.getLogger(__name__)

USER_SETTINGS_FILE = PROJECT_ROOT / "config" / "user_settings.json"

# ─── Checklist de auditoria (vai no prompt e no relatório) ──────────────────
# Estes critérios são o que o modelo tem de verificar antes de propor uma
# mudança. Ficam aqui (e não escondidos no prompt) para aparecerem no relatório
# e para poderem ser lidos por quem afina a qualidade da narração.
GEMINI_CHECKLIST: Tuple[str, ...] = (
    "Tag nominal: quem introduz ou conclui a fala («disse X», «X respondeu», "
    "«perguntou X») é o falante dessa fala.",
    "Ordem da conversa: numa troca sem tags, a fala pertence a quem responde; "
    "as réplicas alternam entre os presentes na cena.",
    "Voz narrativa: narração, pensamentos e tags puras («disse ele») ficam no "
    "narrador; não dês voz de personagem a uma tag.",
    "Interlocutor não é falante: um nome dentro da fala («John, vem cá») é "
    "quem ouve ou o assunto, nunca quem fala.",
    "Discurso indireto não é tag: «Ele disse que…» não atribui a fala a Ele.",
    "Género e idade: «disse ela/ele», «o rapaz», «a mulher» têm de concordar "
    "com a personagem; não dês a fala de um adulto à sua versão jovem.",
    "Evidência à volta: usa os segmentos anteriores e seguintes (quem age, "
    "sai, responde) para decidir; não decidas só pela frase.",
    "Só o elenco: usa um nome exato da lista; nunca inventes personagens nem "
    "uses nomes que não existam.",
    "Consistência: o mesmo falante para falas equivalentes na mesma cena; não "
    "troques uma fala que já está bem atribuída.",
    "Dúvida: sem evidência suficiente, não proponhas alteração; só propõe "
    "mudanças com confiança alta ou média.",
)

# Quantos segmentos de cada lado entram na janela de contexto (por lote).
DEFAULT_WINDOW = 10
# Falas por pedido: respostas curtas e JSON sempre completo.
DEFAULT_BATCH = 8
# Limite de caracteres do prompt de um lote (reduz a janela se exceder).
MAX_PROMPT_CHARS = 18000
# Texto de cada segmento mostrado no prompt.
MAX_SEGMENT_CHARS = 600

_NARRATOR_WORDS = {
    "narrator", "narrador", "narradora", "narração", "narracao",
    "voz narrativa", "voz do narrador", "unknown", "desconhecido",
    "desconhecida", "indefinido", "nenhum", "ninguém", "ninguem", "",
}
_ACCEPTED_CONFIDENCE = {"alta", "media", "média"}
# Para passar uma fala de personagem a narração (a mudança mais arriscada), o
# motivo tem de citar a pista que a justifica.
_NARRATOR_EVIDENCE_RX = re.compile(
    r"\b(tag|tags|narra[çc][ãa]o|narrativ[oa]|pensamento|discurso\s+indireto|"
    r"cita[çc][ãa]o)\b",
    re.IGNORECASE,
)

RESPONSE_SCHEMA = {
    "type": "object",
    "properties": {
        "correcoes": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "id": {"type": "integer"},
                    "falante": {"type": "string"},
                    "confianca": {"type": "string"},
                    "motivo": {"type": "string"},
                },
                "required": ["id", "falante", "confianca", "motivo"],
            },
        }
    },
    "required": ["correcoes"],
}


class GeminiError(RuntimeError):
    """Falha da API Gemini ou configuração em falta (mensagem em PT-PT)."""

    def __init__(self, message: str, status_code: Optional[int] = None,
                 retryable: bool = False):
        super().__init__(message)
        self.status_code = status_code
        # Resposta vazia/inválida (JSON): o mesmo lote pode ser repetido.
        self.retryable = bool(retryable)


# Códigos HTTP em que vale a pena tentar o modelo seguinte: modelo sobrecarregado
# (503), retirado (404), erro do servidor (5xx) ou limite de quota do modelo
# (429 — cada modelo tem a sua quota). Um 400/401/403 é do pedido ou da chave e
# não melhora com outro modelo.
_FALLBACK_STATUS = {404, 429, 500, 502, 503, 504}


@dataclass
class GeminiAuditResult:
    """Resultado de uma auditoria Gemini (sem alterar a análise)."""

    corrections: Dict[int, str] = field(default_factory=dict)
    details: List[dict] = field(default_factory=list)
    checklist: List[str] = field(default_factory=list)
    scope: str = "narrador"
    candidates: int = 0
    batches: int = 0
    calls_ok: int = 0
    calls_failed: int = 0
    errors: List[str] = field(default_factory=list)
    model: str = ""
    engine: str = "gemini"


# ─── Definições (checklist de utilização) ───────────────────────────────────

def _read_user_settings() -> dict:
    try:
        if USER_SETTINGS_FILE.is_file():
            data = json.loads(USER_SETTINGS_FILE.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                return data
    except Exception as exc:  # ficheiro ilegível: usa só o ambiente
        logger.debug("user_settings.json ilegível: %s", exc)
    return {}


def load_gemini_settings(user_settings: Optional[dict] = None) -> dict:
    """Lê as opções Gemini das definições e do ambiente.

    Devolve ``enabled`` (checklist: usar Gemini em vez do Ollama),
    ``all_speakers`` (rever todas as falas, não só as do narrador), ``api_key``,
    ``api_key_source`` (``definições``/``ambiente``/``""``) e ``model``.
    """
    data = dict(user_settings) if isinstance(user_settings, dict) else _read_user_settings()
    key = str(data.get("gemini_api_key") or "").strip()
    source = "definições" if key else ""
    if not key:
        key = str(
            os.environ.get(GEMINI_API_KEY_ENV)
            or os.environ.get("GOOGLE_API_KEY")
            or ""
        ).strip()
        source = "ambiente" if key else ""
    model = str(data.get("gemini_model") or "").strip() or GEMINI_MODEL_DEFAULT
    return {
        "enabled": bool(data.get("usar_gemini_auditoria", False)),
        "all_speakers": bool(data.get("gemini_auditar_todas", True)),
        "api_key": key,
        "api_key_source": source,
        "model": model,
    }


# ─── Cliente REST da API Gemini ─────────────────────────────────────────────

def _error_detail(resp) -> str:
    """Mensagem de erro da API, sem expor a chave (que vai num header)."""
    try:
        payload = resp.json()
        err = payload.get("error") if isinstance(payload, dict) else None
        if isinstance(err, dict):
            status = str(err.get("status") or "").strip()
            message = str(err.get("message") or "").strip()
            if message:
                return f"{status}: {message}" if status else message
    except Exception:
        pass
    return " ".join(str(getattr(resp, "text", "") or "").split())[:300]


def _extract_text(payload: dict) -> str:
    feedback = payload.get("promptFeedback") if isinstance(payload, dict) else None
    if isinstance(feedback, dict) and feedback.get("blockReason"):
        raise GeminiError(
            f"A API Gemini bloqueou o pedido ({feedback['blockReason']})."
        )
    candidates = payload.get("candidates") if isinstance(payload, dict) else None
    if not candidates:
        raise GeminiError("A API Gemini não devolveu resposta.")
    cand = candidates[0] or {}
    finish = str(cand.get("finishReason") or "")
    content = cand.get("content") or {}
    parts = content.get("parts") if isinstance(content, dict) else None
    text = "".join(
        str(part.get("text") or "")
        for part in (parts or [])
        if isinstance(part, dict)
    ).strip()
    if not text:
        raise GeminiError(
            "A API Gemini devolveu uma resposta vazia "
            f"(finishReason={finish or '?'})."
        )
    return text


def _reparar_strings_json(texto: str) -> str:
    """Escapa controlos e aspas internas dentro das strings de um JSON.

    O GLM devolve às vezes um motivo com uma quebra de linha literal ou com
    uma citação entre aspas sem escape. Dentro de uma string, uma aspa só é
    de fecho se o que vem a seguir for `,`, `}`, `]`, `:` (só quando a
    string é uma chave) ou o fim; uma vírgula seguida de texto solto também
    é uma aspa interna.
    """
    saida: list[str] = []
    em_string = False
    em_chave = False
    i = 0
    n = len(texto)
    while i < n:
        ch = texto[i]
        if not em_string:
            saida.append(ch)
            if ch == '"':
                em_string = True
                # Uma string aberta a seguir a `{` ou `,` é uma chave; a
                # seguir a `:` é um valor (onde `:` pode ser texto).
                k = len(saida) - 2
                while k >= 0 and saida[k] in " \t\r\n":
                    k -= 1
                em_chave = k >= 0 and saida[k] in "{,"
            i += 1
            continue
        if ch == "\\":
            saida.append(ch)
            if i + 1 < n:
                saida.append(texto[i + 1])
                i += 2
            else:
                i += 1
            continue
        if ch == '"':
            j = i + 1
            while j < n and texto[j] in " \t\r\n":
                j += 1
            prox = texto[j] if j < n else ""
            fecha = False
            if not prox or prox in "}]" or (prox == ":" and em_chave):
                fecha = True
            elif prox == ",":
                k = j + 1
                while k < n and texto[k] in " \t\r\n":
                    k += 1
                depois = texto[k] if k < n else ""
                fecha = (not depois) or depois in '"{[-0123456789tfn'
            saida.append('"' if fecha else '\\"')
            if fecha:
                em_string = False
            i += 1
            continue
        if ch == "\n":
            saida.append("\\n")
        elif ch == "\r":
            saida.append("\\r")
        elif ch == "\t":
            saida.append("\\t")
        elif ord(ch) < 0x20:
            saida.append(f"\\u{ord(ch):04x}")
        else:
            saida.append(ch)
        i += 1
    return "".join(saida)


def _reparar_json(texto: str) -> Optional[dict]:
    """Recupera um JSON completo com arranjos simples dos modelos.

    Cobre aspas tipográficas usadas como delimitadores, vírgulas antes de
    `}`/`]`, quebras de linha/tabs dentro de strings e aspas internas sem
    escape (um motivo cita o texto). Uma resposta cortada a meio não é
    fechada à força: fica inválida e o lote é repetido, para não parecer
    completo com falas por rever.
    """
    bruto = str(texto or "").strip()
    if bruto.startswith("```"):
        bruto = re.sub(r"^```(?:json)?\s*", "", bruto)
        bruto = re.sub(r"\s*```$", "", bruto)
    inicio = bruto.find("{")
    fim = bruto.rfind("}")
    if inicio < 0 or fim <= inicio:
        return None
    base = bruto[inicio:fim + 1]
    base = base.replace("“", '"').replace("”", '"')
    base = re.sub(r",\s*([}\]])", r"\1", base)
    reparado = _reparar_strings_json(base)
    try:
        data = json.loads(reparado)
    except json.JSONDecodeError:
        return None
    return data if isinstance(data, dict) else None


def _parse_json_text(text: str) -> dict:
    raw = str(text or "").strip()
    if raw.startswith("```"):
        raw = re.sub(r"^```(?:json)?\s*", "", raw)
        raw = re.sub(r"\s*```$", "", raw)
    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        start, end = raw.find("{"), raw.rfind("}")
        if start >= 0 and end > start:
            try:
                data = json.loads(raw[start:end + 1])
            except json.JSONDecodeError:
                data = None
        else:
            data = None
        if data is None:
            data = _reparar_json(raw)
        if data is None:
            raise GeminiError(
                "A resposta da API Gemini não é JSON válido: " + raw[:200],
                retryable=True,
            )
    if not isinstance(data, dict):
        raise GeminiError(
            "A resposta da API Gemini não é um objeto JSON.",
            retryable=True,
        )
    return data


def _post_generate(
    prompt: str,
    *,
    api_key: str,
    model: str,
    temperature: float,
    timeout: int,
    schema: Optional[dict],
    api_url: str,
) -> dict:
    """Um pedido generateContent a um modelo. Levanta GeminiError em falha."""
    key = str(api_key or "").strip()
    if not key:
        raise GeminiError(
            "Falta a chave da API Gemini. Define a variável de ambiente "
            f"{GEMINI_API_KEY_ENV} ou preenche «Chave da API Gemini» em "
            "Definições → Auditoria Gemini."
        )
    model_name = str(model or "").strip() or GEMINI_MODEL_DEFAULT
    url = f"{api_url.rstrip('/')}/models/{model_name}:generateContent"
    generation: dict = {
        "temperature": float(temperature),
        "responseMimeType": "application/json",
    }
    if schema:
        # JSON Schema em minúsculas: o campo certo para isso é
        # `responseJsonSchema` (o antigo `responseSchema` usa tipos OpenAPI
        # em maiúsculas e está marcado como deprecated).
        generation["responseJsonSchema"] = schema
    body = {
        "contents": [{"role": "user", "parts": [{"text": prompt}]}],
        "generationConfig": generation,
    }
    try:
        resp = requests.post(
            url,
            headers={
                "x-goog-api-key": key,
                "Content-Type": "application/json",
            },
            json=body,
            timeout=timeout,
        )
    except requests.RequestException as exc:
        raise GeminiError(
            f"Não foi possível contactar a API Gemini: {exc}"
        ) from exc
    if resp.status_code != 200:
        raise GeminiError(
            f"A API Gemini respondeu HTTP {resp.status_code}: "
            f"{_error_detail(resp)}",
            status_code=resp.status_code,
        )
    try:
        payload = resp.json()
    except ValueError as exc:
        raise GeminiError(
            "A API Gemini devolveu uma resposta que não é JSON."
        ) from exc
    return _parse_json_text(_extract_text(payload))


def gemini_generate_json_with_model(
    prompt: str,
    *,
    api_key: str,
    model: str = GEMINI_MODEL_DEFAULT,
    temperature: float = 0.0,
    timeout: int = GEMINI_TIMEOUT,
    schema: Optional[dict] = None,
    api_url: str = GEMINI_API_URL,
    fallback_models: Optional[Sequence[str]] = None,
) -> Tuple[dict, str]:
    """Pede uma resposta JSON e devolve ``(dados, modelo_usado)``.

    Se o modelo pedido devolver HTTP 404/429/500/502/503/504, tenta por ordem
    os modelos de ``fallback_models`` (por omissão `GEMINI_FALLBACK_MODELS`) e
    devolve o nome do que respondeu. Um erro do pedido ou da chave (400/401/
    403) sobe logo, sem tentar outros modelos. ``fallback_models=()`` desliga o
    fallback.
    """
    key = str(api_key or "").strip()
    if not key:
        raise GeminiError(
            "Falta a chave da API Gemini. Define a variável de ambiente "
            f"{GEMINI_API_KEY_ENV} ou preenche «Chave da API Gemini» em "
            "Definições → Auditoria Gemini."
        )
    models: List[str] = [str(model or "").strip() or GEMINI_MODEL_DEFAULT]
    alternatives = GEMINI_FALLBACK_MODELS if fallback_models is None else fallback_models
    for alternative in alternatives:
        name = str(alternative or "").strip()
        if name and name not in models:
            models.append(name)

    last_error: Optional[GeminiError] = None
    tried: List[str] = []
    for name in models:
        tried.append(name)
        try:
            data = _post_generate(
                prompt, api_key=key, model=name, temperature=temperature,
                timeout=timeout, schema=schema, api_url=api_url,
            )
            return data, name
        except GeminiError as exc:
            last_error = exc
            if exc.status_code not in _FALLBACK_STATUS:
                raise
            logger.info(
                "Modelo Gemini %s indisponível (HTTP %s); a tentar o seguinte.",
                name, exc.status_code,
            )
    status = getattr(last_error, "status_code", None)
    raise GeminiError(
        "Nenhum modelo Gemini respondeu (tentados: " + ", ".join(tried)
        + f"). Último erro: {last_error}",
        status_code=status,
    )


def gemini_generate_json(
    prompt: str,
    *,
    api_key: str,
    model: str = GEMINI_MODEL_DEFAULT,
    temperature: float = 0.0,
    timeout: int = GEMINI_TIMEOUT,
    schema: Optional[dict] = None,
    api_url: str = GEMINI_API_URL,
    fallback_models: Optional[Sequence[str]] = None,
) -> dict:
    """Pede uma resposta JSON à API Gemini (generateContent).

    A chave vai no header ``x-goog-api-key`` (nunca no URL, para não aparecer
    em logs). Faz fallback para outros modelos quando o pedido está sobrecarregado
    ou o modelo foi retirado (ver `gemini_generate_json_with_model`). Qualquer
    falha levanta ``GeminiError`` com uma mensagem legível.
    """
    data, _used = gemini_generate_json_with_model(
        prompt, api_key=api_key, model=model, temperature=temperature,
        timeout=timeout, schema=schema, api_url=api_url,
        fallback_models=fallback_models,
    )
    return data


# ─── Seleção de falas e prompt ──────────────────────────────────────────────

def _is_speech(seg: dict) -> bool:
    kind = str(seg.get("type") or "").strip().lower()
    if kind:
        return kind == "dialogue"
    text = str(seg.get("text") or "").strip()
    return text[:1] in "—–\"“"


def _display_name(cid: str, characters: dict) -> str:
    data = characters.get(cid)
    if isinstance(data, dict):
        return str(data.get("name") or cid)
    return str(data) if data else cid


def _clip(text: Any, limit: int = 90) -> str:
    clean = " ".join(str(text or "").split())
    return clean if len(clean) <= limit else clean[: limit - 1] + "…"


def candidate_indexes(
    segments: Sequence[dict],
    characters: dict,
    scope: str = "narrador",
    max_segmentos: int = 300,
    priority: Optional[Sequence[int]] = None,
    exclude: Optional[Sequence[int]] = None,
) -> List[int]:
    """Falas a avaliar: no narrador (``scope="narrador"``) ou todas.

    O limite é aplicado com amostragem uniforme pelo livro, como no revisor
    antigo, para o princípio e o fim não ficarem com tratamento diferente.
    `priority` são os segmentos apontados pela auditoria da análise: entram
    sempre, antes da amostra dos restantes (a ordem final é a do livro).
    `exclude` são segmentos que não devem ser revistos (ex.: uma ênfase que
    a auditoria propõe passar a narração).
    """
    excluded: set = set()
    for idx in exclude or []:
        try:
            excluded.add(int(idx))
        except (TypeError, ValueError):
            continue
    all_scopes = str(scope or "narrador").strip().lower() in ("todos", "todas", "all")
    out: List[int] = []
    for idx, seg in enumerate(segments):
        if idx in excluded or not isinstance(seg, dict) or not _is_speech(seg):
            continue
        if not str(seg.get("text") or "").strip():
            continue
        cid = str(seg.get("character_id") or "narrator")
        if not all_scopes and cid not in ("", "narrator"):
            continue
        out.append(idx)
    limit = max(1, int(max_segmentos or 0))
    if len(out) > limit:
        chosen: List[int] = []
        if priority:
            allowed = set(out)
            for idx in priority:
                try:
                    idx = int(idx)
                except (TypeError, ValueError):
                    continue
                if idx in allowed and idx not in chosen:
                    chosen.append(idx)
                if len(chosen) >= limit:
                    break
        taken = set(chosen)
        rest = [idx for idx in out if idx not in taken]
        room = limit - len(chosen)
        if room > 0 and rest:
            step = len(rest) / room
            chosen += [rest[int(i * step)] for i in range(room)]
        out = sorted(chosen)
    return out


def _resolve_speaker(speaker: str, index: _CharacterIndex, characters: dict) -> Optional[str]:
    raw = str(speaker or "").strip()
    if not raw:
        return None
    if _norm(raw) in _NARRATOR_WORDS:
        return "narrator"
    cid = index.resolve(raw)
    if cid and cid in characters:
        return cid
    slug = _slug(raw)
    if slug in characters:
        return slug
    return None


def _format_cast(characters: dict, aliases: Optional[dict] = None) -> str:
    lines: List[str] = []
    for cid, data in characters.items():
        if cid == "narrator":
            continue
        if not isinstance(data, dict):
            data = {"name": str(data)}
        name = str(data.get("name") or cid)
        desc = " ".join(str(data.get("description") or "").split())
        gender = _character_gender(cid, data) or "?"
        gender_label = {"m": "masculino", "f": "feminino"}.get(gender, gender)
        alias_list = []
        if isinstance(aliases, dict) and aliases.get(cid):
            alias_list = [str(a) for a in aliases.get(cid) or [] if str(a).strip()]
        extra = f"; descrição: {desc[:160]}" if desc else ""
        al = f"; alcunhas: {', '.join(alias_list[:6])}" if alias_list else ""
        lines.append(f"- {name} (id: {cid}; género: {gender_label}{extra}{al})")
    if not lines:
        return "- (sem personagens; só o narrador)"
    return "\n".join(lines)


def _render_window(
    segments: Sequence[dict],
    characters: dict,
    lo: int,
    hi: int,
    marked: Dict[int, int],
) -> str:
    lines: List[str] = []
    for i in range(lo, hi + 1):
        seg = segments[i]
        if not isinstance(seg, dict):
            continue
        if seg.get("is_scene_break") or seg.get("is_chapter_break"):
            lines.append("--- (quebra de cena/capítulo) ---")
            continue
        text = _clip(seg.get("text"), MAX_SEGMENT_CHARS)
        if not text:
            continue
        kind = str(seg.get("type") or "").strip().lower()
        cid = str(seg.get("character_id") or "narrator")
        name = _display_name(cid, characters)
        if i in marked:
            tag = f"[[{marked[i]}]] FALA A AVALIAR (falante atual: {name}): «{text}»"
        elif kind == "dialogue_tag":
            tag = f"Tag (voz narrativa): «{text}»"
        elif _is_speech(seg):
            tag = f"Fala de {name}: «{text}»"
        else:
            tag = f"Narração: «{text}»"
        lines.append(tag)
    return "\n".join(lines)


def build_audit_prompt(
    segments: Sequence[dict],
    characters: dict,
    batch: Sequence[int],
    *,
    scope: str,
    lo: int,
    hi: int,
    checklist: Sequence[str] = GEMINI_CHECKLIST,
    aliases: Optional[dict] = None,
) -> str:
    """Prompt de um lote: elenco + checklist + janela da cena + resposta JSON."""
    marked = {idx: n for n, idx in enumerate(batch, start=1)}
    castle = _format_cast(characters, aliases)
    rules = "\n".join(f"{n}. {rule}" for n, rule in enumerate(checklist, start=1))
    window = _render_window(segments, characters, lo, hi, marked)
    scope_hint = (
        "Revê as falas marcadas e corrige qualquer voz mal atribuída, "
        "incluindo falas que já tenham outra personagem."
        if str(scope).lower() in ("todos", "todas", "all")
        else "Revê as falas marcadas que ainda estão no narrador e atribui-lhes "
             "a personagem certa."
    )
    return f"""És um auditor de atribuição de vozes de um audiolivro em português europeu.
O objetivo é a narração ficar consistente: cada fala tem de ter a voz certa,
do princípio ao fim do livro.

{scope_hint}

ELENCO (nome exato | id | género | descrição):
{castle}

CHECKLIST DE AUDITORIA — verifica cada ponto antes de propor uma mudança:
{rules}

JANELA DA CENA (segmentos {lo + 1} a {hi + 1} de {len(segments)}; as falas a
avaliar aparecem marcadas com [[n]] e com o falante atual entre parênteses):
{window}

FALAS A AVALIAR NESTE LOTE ({len(batch)}):
""" + "\n".join(
        f"[[{n}]] «{_clip(segments[idx].get('text'), 240)}» "
        f"(falante atual: {_display_name(str(segments[idx].get('character_id') or 'narrator'), characters)})"
        for n, idx in enumerate(batch, start=1)
    ) + f"""

Responde APENAS com JSON válido neste formato:
{{"correcoes": [{{"id": <número>, "falante": "<nome exato do elenco ou narrator>", "confianca": "alta|media", "motivo": "<frase curta>"}}]}}

Regras da resposta:
- Inclui apenas as falas que DEVEM mudar. Se uma fala já está bem atribuída, não a incluas.
- Usa o nome exato de uma personagem do elenco; para narração usa "narrator".
- Só propõe "narrator" (falas de personagem que são, afinal, narração) com confiança alta e indicando no motivo a pista: tag pura, narração ou pensamento.
- Se nenhuma fala deve mudar, devolve {{"correcoes": []}}.
- Responde só com o JSON, sem texto à volta."""


# ─── Auditoria ──────────────────────────────────────────────────────────────

# Erros temporários que valem uma nova tentativa do mesmo lote (o fallback
# entre modelos já tentou todos antes de chegar aqui). 404 não entra: é um
# modelo retirado e repetir não resolve.
_RETRY_STATUS = (429, 500, 502, 503, 504)

# Títulos/labels por motor (o Gemini é o motor principal; `multi` é a ordem
# Gemini → Cloudflare → OpenRouter de core.cloud_audit).
_ENGINE_TITLES = {
    "gemini": "GEMINI", "cloudflare": "CLOUDFLARE",
    "openrouter": "OPENROUTER", "multi": "IA",
}
_ENGINE_LABELS = {
    "gemini": "Gemini", "cloudflare": "Cloudflare",
    "openrouter": "OpenRouter", "multi": "IA",
}


def _is_retryable(exc: BaseException) -> bool:
    """Verdadeiro para 429/5xx, rede/timeout ou resposta inválida/cortada."""
    if not isinstance(exc, GeminiError):
        return False
    if getattr(exc, "retryable", False):
        return True
    status = getattr(exc, "status_code", None)
    if status in _RETRY_STATUS:
        return True
    return status is None and isinstance(
        exc.__cause__, requests.RequestException
    )


def audit_with_gemini(
    segments: Sequence[dict],
    characters: dict,
    aliases: Optional[dict] = None,
    *,
    scope: str = "narrador",
    api_key: Optional[str] = None,
    model: Optional[str] = None,
    max_segmentos: int = 300,
    priority_indexes: Optional[Sequence[int]] = None,
    exclude_indexes: Optional[Sequence[int]] = None,
    lote: int = DEFAULT_BATCH,
    janela: int = DEFAULT_WINDOW,
    timeout: int = GEMINI_TIMEOUT,
    checklist: Sequence[str] = GEMINI_CHECKLIST,
    lote_pausa: float = GEMINI_LOTE_PAUSA,
    lote_tentativas: int = GEMINI_LOTE_TENTATIVAS,
    lote_espera: float = GEMINI_LOTE_ESPERA,
    engine: str = "gemini",
    log_fn: Optional[Callable[[str], None]] = None,
    ask_fn: Optional[Callable[[str], object]] = None,
) -> GeminiAuditResult:
    """Revê a atribuição de falas com a API Gemini (ou motor injetado) e devolve as propostas.

    ``ask_fn`` (opcional) recebe o prompt e devolve o dicionário JSON, ou o
    par ``(dicionário, modelo)`` (é o ponto de injeção usado pelos testes e
    pelo motor alternativo de `core.cloud_audit`). Sem ``ask_fn``, a chave
    tem de existir (``api_key`` ou GEMINI_API_KEY) — caso contrário levanta
    ``GeminiError``. Entre lotes há uma pausa de ``lote_pausa`` segundos
    (só nas chamadas reais) e um lote com 429/5xx/timeout é repetido até
    ``lote_tentativas`` vezes, com espera crescente (``lote_espera`` s, 2×,
    4×…). ``engine`` só muda o título do relatório/log (``gemini``,
    ``cloudflare``, ``openrouter`` ou ``multi``). Falhas a meio são
    acumuladas em ``errors`` (fail-soft); se a primeira chamada falhar, o
    erro sobe para não parecer «0 propostas».
    """
    log = log_fn or logger.info
    segments = [s if isinstance(s, dict) else {} for s in segments]
    characters = characters if isinstance(characters, dict) else {}
    scope_norm = "todos" if str(scope or "narrador").strip().lower() in (
        "todos", "todas", "all"
    ) else "narrador"

    cfg = load_gemini_settings()
    key = str(api_key if api_key is not None else cfg["api_key"]).strip()
    model_name = str(model or cfg["model"]).strip() or GEMINI_MODEL_DEFAULT
    result = GeminiAuditResult(
        checklist=list(checklist), scope=scope_norm, model=model_name,
        engine=engine,
    )

    if ask_fn is None and not key:
        raise GeminiError(
            "Falta a chave da API Gemini. Define a variável de ambiente "
            f"{GEMINI_API_KEY_ENV} ou preenche «Chave da API Gemini» em "
            "Definições → Auditoria Gemini."
        )

    candidates = candidate_indexes(
        segments, characters, scope_norm, max_segmentos,
        priority=priority_indexes, exclude=exclude_indexes,
    )
    result.candidates = len(candidates)
    if not candidates:
        return result

    index = _CharacterIndex(characters, aliases)
    batch_size = max(1, int(lote or DEFAULT_BATCH))
    half = max(0, int(janela if janela is not None else DEFAULT_WINDOW))
    batches = [candidates[i:i + batch_size] for i in range(0, len(candidates), batch_size)]
    result.batches = len(batches)
    log(
        f"   🔎 Auditoria {_ENGINE_LABELS.get(engine, 'IA')} ({model_name}): "
        f"{len(candidates)} fala(s) a rever em {len(batches)} lote(s)"
        + (" (todas as falas)" if scope_norm == "todos" else " (só as do narrador)")
        + "."
    )

    def _ask(prompt: str) -> Tuple[dict, str]:
        if ask_fn is not None:
            result_obj = ask_fn(prompt)
            used = model_name
            if isinstance(result_obj, tuple) and len(result_obj) == 2:
                result_obj, used = result_obj
                used = str(used or model_name)
            if not isinstance(result_obj, dict):
                raise GeminiError("Resposta do modelo não é um objeto JSON.")
            return result_obj, used
        return gemini_generate_json_with_model(
            prompt, api_key=key, model=model_name, timeout=timeout,
            schema=RESPONSE_SCHEMA,
        )

    tentativas = max(1, int(lote_tentativas))
    for batch_num, batch in enumerate(batches, start=1):
        # A janela encolhe se o prompt passar do limite de caracteres.
        prompt = ""
        for width in (half, max(2, half // 2), 2, 0):
            lo = max(0, min(batch) - width)
            hi = min(len(segments) - 1, max(batch) + width)
            prompt = build_audit_prompt(
                segments, characters, batch, scope=scope_norm, lo=lo, hi=hi,
                checklist=checklist, aliases=aliases,
            )
            if len(prompt) <= MAX_PROMPT_CHARS:
                break
        if (batch_num > 1 and lote_pausa > 0
                and (ask_fn is None or getattr(ask_fn, "real", False))):
            # Espaça os pedidos: no plano gratuito há limite por minuto.
            time.sleep(float(lote_pausa))
        data = None
        used_model = model_name
        attempt = 0
        while True:
            try:
                data, used_model = _ask(prompt)
                break
            except Exception as exc:
                msg = str(exc) or exc.__class__.__name__
                if _is_retryable(exc) and attempt + 1 < tentativas:
                    attempt += 1
                    wait = max(0.0, float(lote_espera)) * (2 ** (attempt - 1))
                    log(
                        f"   ⏳ Lote {batch_num}/{len(batches)}: "
                        f"{_clip(msg, 160)} — nova tentativa em {wait:.0f}s "
                        f"({attempt + 1}/{tentativas})."
                    )
                    if wait > 0:
                        time.sleep(wait)
                    continue
                if result.calls_ok == 0:
                    raise
                result.calls_failed += 1
                result.errors.append(f"lote {batch_num}/{len(batches)}: {msg}")
                log(f"   ⚠️ Lote {batch_num}/{len(batches)} falhou: {msg}")
                break
        if data is None:
            continue
        result.calls_ok += 1
        if used_model and used_model != result.model:
            log(f"   ℹ️ A usar {used_model} (em vez de {result.model}).")
            result.model = used_model
            # Os lotes seguintes já pedem o modelo que respondeu, para não
            # repetirem o 503/404 em cada pedido.
            model_name = used_model

        local_to_idx = {n: idx for n, idx in enumerate(batch, start=1)}
        items = data.get("correcoes")
        if not isinstance(items, list):
            continue
        for item in items:
            if not isinstance(item, dict):
                continue
            try:
                local_id = int(item.get("id"))
            except (TypeError, ValueError):
                continue
            idx = local_to_idx.get(local_id)
            if idx is None:
                continue
            confidence = str(item.get("confianca") or "").strip().lower()
            if confidence not in _ACCEPTED_CONFIDENCE:
                continue
            cid = _resolve_speaker(item.get("falante", ""), index, characters)
            if cid is None or cid not in characters:
                continue
            current = str(segments[idx].get("character_id") or "narrator")
            if cid == current:
                continue
            if cid == "narrator":
                if scope_norm == "narrador":
                    continue
                # Passar uma fala de personagem a narração é a mudança mais
                # arriscada: exige confiança alta e uma pista no motivo.
                if confidence != "alta" or not _NARRATOR_EVIDENCE_RX.search(
                    str(item.get("motivo") or "")
                ):
                    continue
            # Uma proposta por segmento: fica a de maior confiança.
            if idx in result.corrections:
                prev = next((d for d in result.details if d["id"] == idx), None)
                if prev and prev.get("confianca") == "alta":
                    continue
            result.corrections[idx] = cid
            detail = {
                "id": idx,
                "de": current,
                "para": cid,
                "confianca": "alta" if confidence == "alta" else "media",
                "motivo": _clip(item.get("motivo"), 140),
                "texto": _clip(segments[idx].get("text"), 160),
            }
            result.details = [d for d in result.details if d["id"] != idx]
            result.details.append(detail)
        if batch_num % 5 == 0 or batch_num == len(batches):
            log(f"   📦 Lotes Gemini: {batch_num}/{len(batches)}.")

    result.details.sort(key=lambda d: d["id"])
    return result


# ─── Apresentação ───────────────────────────────────────────────────────────

def format_gemini_result(
    result: GeminiAuditResult, top: int = 12, characters: Optional[dict] = None,
) -> str:
    """Texto do relatório Gemini para a janela de log / terminal.

    Com ``characters``, mostra os nomes das personagens em vez dos IDs.
    """
    def _name(cid: str) -> str:
        return _display_name(cid, characters) if characters else cid

    scope_label = (
        "todas as falas" if result.scope == "todos"
        else "falas no narrador"
    )
    title = _ENGINE_TITLES.get(
        str(getattr(result, "engine", "gemini") or "gemini"), "IA"
    )
    lines = [
        f"🔎 AUDITORIA {title} — " + _plural(result.candidates, "fala", "falas")
        + f" ({scope_label}) · {result.batches} lote(s) · "
        + f"{result.calls_ok} chamada(s) OK"
        + (f" · {result.calls_failed} falha(s)" if result.calls_failed else "")
        + (f" · modelo {result.model}" if result.model else ""),
    ]
    if result.errors:
        for err in result.errors[:5]:
            lines.append(f"   ⚠️ {err}")
        if len(result.errors) > 5:
            lines.append(f"   … e mais {len(result.errors) - 5} falha(s).")
    if not result.corrections:
        if result.calls_ok and not result.calls_failed:
            lines.append("   ✅ Nenhuma voz mal atribuída encontrada.")
        elif result.calls_ok:
            lines.append(
                "   ⚠️ Nenhuma proposta nos lotes que responderam; há lotes "
                "falhados — corre outra vez para rever o resto."
            )
        else:
            fonte = "da API Gemini" if title == "GEMINI" else "do motor de IA"
            lines.append(f"   ⚠️ Não foi possível obter resposta {fonte}.")
        return "\n".join(lines)

    lines.append(
        f"   ✏️ Correções propostas: {len(result.corrections)}"
        " (aplicar depois de confirmar; backup .json.bak)"
    )
    for n, detail in enumerate(result.details[:max(1, int(top))], start=1):
        lines.append(
            f"   {n}. [{detail['id']}] «{_clip(detail['texto'], 90)}» — "
            f"{_name(detail['de'])} → {_name(detail['para'])} "
            f"({detail['confianca']}; {detail['motivo'] or 'sem motivo'})"
        )
    if len(result.details) > top:
        lines.append(f"   … e mais {len(result.details) - top}.")
    if result.checklist:
        lines.append(
            f"   🧾 Checklist de auditoria: {len(result.checklist)} critérios "
            "verificados pelo modelo."
        )
    return "\n".join(lines)


def format_gemini_preview(result: GeminiAuditResult, characters: dict,
                          limit: int = 12) -> str:
    """Pré-visualização para aplicar: nome da personagem e motivo."""
    lines = [f"🛠️ Correções propostas: {len(result.corrections)} (pré-visualização)"]
    for n, detail in enumerate(result.details[:max(1, int(limit))], start=1):
        name = _display_name(detail["para"], characters)
        before = _display_name(detail["de"], characters)
        lines.append(
            f"   {n}. [{detail['id']}] {before} → {name}: "
            f"«{_clip(detail['texto'], 90)}» "
            f"({detail['confianca']}; {detail['motivo'] or 'sem motivo'})"
        )
    if len(result.details) > limit:
        lines.append(f"   … e mais {len(result.details) - limit}")
    return "\n".join(lines)


def apply_gemini_corrections(
    analysis_path: str,
    segments: Sequence[dict],
    characters: dict,
    corrections: Dict[int, str],
    *,
    aliases: Optional[dict] = None,
    note: str = "",
    book_file: str = "",
    history_model: str = "Gemini (correção Gemini)",
) -> Tuple[List[dict], Optional[str], str]:
    """Aplica as correções a uma análise guardada (com backup .json.bak).

    Ponto único usado pela GUI e pelo CLI: copia os segmentos, troca só o
    ``character_id`` das falas indicadas, grava com ``update_analysis_segments``
    (que preserva o resto da análise e cria o backup) e regista a passagem no
    histórico. Devolve ``(segmentos_revistos, book_hash, resumo)``; o
    ``book_hash`` é None quando não foi possível gravar (nada foi alterado).
    """
    revised = [dict(seg) if isinstance(seg, dict) else seg for seg in segments]
    for idx, cid in (corrections or {}).items():
        try:
            pos = int(idx)
        except (TypeError, ValueError):
            continue
        if 0 <= pos < len(revised) and isinstance(revised[pos], dict):
            revised[pos]["character_id"] = cid

    from core.analysis_cache import update_analysis_segments

    book_hash = update_analysis_segments(
        str(analysis_path), revised, characters, note=note,
    )
    if book_hash is None:
        return revised, None, ""

    summary = ""
    try:
        from core.analysis_audit import summarize_and_record

        summary = summarize_and_record(
            characters, revised, aliases or {},
            book_file=book_file,
            analysis_path=str(analysis_path),
            book_hash=book_hash,
            model=history_model,
        ) or ""
    except Exception as exc:
        logger.warning("Resumo de auditoria após correção Gemini falhou: %s", exc)
    return revised, book_hash, summary


def _plural(count: int, one: str, many: str) -> str:
    return f"{count} {one if count == 1 else many}"
