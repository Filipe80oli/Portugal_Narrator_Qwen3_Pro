# core/pauses.py
# ─── Pausas explícitas entre segmentos ───────────────────────────────────────
#
# A app já não depende de WAVs de pausa "plantados" no cache: cada segmento
# leva o seu `pause_ms` e as quebras (capítulo/cena) são segmentos vazios
# próprios. O valor vem do tipo de fronteira — troca de falante, tag de
# diálogo, mudança de parágrafo, mudança de cena, fim de capítulo, título —
# e pode ser ajustado nas definições.
#
# Regras:
#   * `apply_pauses()` preenche `pause_ms`/`pause_kind` em todos os segmentos.
#   * Segmentos com `pause_manual: true` mantêm o valor que já têm.
#   * Segmentos de quebra (`is_chapter_break` / `is_scene_break`) recebem o
#     valor da categoria correspondente e são sempre respeitados.

from __future__ import annotations

import re

# Chaves estáveis: aparecem no JSON da análise e no user_settings.json.
PAUSE_KEYS = ("turn", "tag", "paragraph", "line", "scene", "title", "chapter")

PAUSE_LABELS = {
    "turn": "Troca de falante (diálogo)",
    "tag": "Depois de tag de diálogo (\"disse ele\")",
    "paragraph": "Mudança de parágrafo (narração ↔ fala)",
    "line": "Continuação da mesma voz",
    "scene": "Mudança de cena",
    "title": "Título de capítulo",
    "chapter": "Fim de capítulo",
}

PAUSE_MIN_MS = 0
PAUSE_MAX_MS = 15000

_TITLE_RE = re.compile(
    r'^\s*(cap[ií]tulo\s+[ivx\d]+|parte\s+[ivx\d]+|livro\s+[ivx\d]+)\b',
    re.IGNORECASE,
)


def pause_config(user_settings: dict | None = None) -> dict[str, int]:
    """Defaults de `config.settings` sobrepostos pelo que o utilizador guardou."""
    from config import settings

    cfg = {k: int(settings.PAUSE_DEFAULTS.get(k, 0)) for k in PAUSE_KEYS}
    overrides = (user_settings or {}).get("pauses") or {}
    if isinstance(overrides, dict):
        for key in PAUSE_KEYS:
            if key not in overrides:
                continue
            try:
                value = int(float(overrides[key]))
            except (TypeError, ValueError):
                continue
            cfg[key] = max(PAUSE_MIN_MS, min(PAUSE_MAX_MS, value))
    return cfg


def is_break(seg) -> bool:
    return bool(isinstance(seg, dict)
                and (seg.get("is_chapter_break") or seg.get("is_scene_break")))


def _speaker(seg) -> str:
    return str((seg or {}).get("character_id", "narrator") or "narrator").strip().lower()


def _seg_type(seg) -> str:
    return str((seg or {}).get("type", "narration") or "narration").strip().lower()


def is_title(seg) -> bool:
    if _seg_type(seg) == "title":
        return True
    text = str((seg or {}).get("text", "")).strip()
    if not text:
        return False
    if _TITLE_RE.match(text):
        return True
    # Cabeçalho em maiúsculas ("PRÓLOGO", "PARTE UM"): só em narração, curto,
    # sem pontuação final e com pelo menos 4 letras — evita apanhar falas
    # curtas como "SIM" ou "CLARO".
    if _seg_type(seg) != "narration":
        return False
    if len(text) > 60 or text[-1] in ".!?…,;:":
        return False
    letters = [c for c in text if c.isalpha()]
    return len(letters) >= 4 and all(c.isupper() for c in letters)


def classify_pause(seg: dict, nxt: dict | None) -> str:
    """Categoria da pausa que vem DEPOIS de `seg` (antes de `nxt`)."""
    # Uma quebra pode declarar a categoria exata (ex.: "title" para a pausa
    # que fecha o cabeçalho do capítulo antes de começar o texto).
    break_kind = seg.get("break_kind")
    if break_kind in PAUSE_KEYS:
        return break_kind
    if seg.get("is_chapter_break"):
        return "chapter"
    if seg.get("is_scene_break"):
        return "scene"
    if nxt is None:
        return "paragraph"
    # A quebra seguinte já traz a sua própria pausa longa: não duplicar.
    if is_break(nxt):
        return "line"
    if is_title(seg):
        return "title"
    if _seg_type(seg) == "dialogue_tag":
        return "tag"
    # A tag que se segue à fala é o resto da mesma frase ("— Vou — disse ele."):
    # pausa curta, senão o áudio corta a frase ao meio.
    if _seg_type(nxt) == "dialogue_tag":
        return "line"

    cur_type, next_type = _seg_type(seg), _seg_type(nxt)
    if cur_type == "dialogue" and next_type == "dialogue" and _speaker(seg) != _speaker(nxt):
        return "turn"
    if cur_type != next_type:
        return "paragraph"
    if _speaker(seg) != _speaker(nxt):
        return "paragraph"
    return "line"


def apply_pauses(segments: list, user_settings: dict | None = None,
                 cfg: dict | None = None, force: bool = False,
                 ignore_types=None) -> list:
    """
    Preenche `pause_ms` e `pause_kind` em todos os segmentos.

    `user_settings` é o dicionário das definições (com a chave `pauses`);
    alternativamente passa-se `cfg` já resolvido por `pause_config()`.
    `force=False` preserva segmentos marcados com `pause_manual` (edição
    manual no JSON). `ignore_types` (ex.: `("dialogue_tag",)`) trata esses
    segmentos como inexistentes para a pausa: não recebem pausa própria e o
    segmento anterior calcula a pausa contra o próximo segmento audível.
    Devolve a própria lista, para poder encadear.
    """
    cfg = cfg or pause_config(user_settings)
    if not isinstance(segments, list):
        return segments
    ignorados = {
        str(tipo or "").strip().lower() for tipo in (ignore_types or ())
    }

    def _ignorado(seg) -> bool:
        return bool(
            ignorados and isinstance(seg, dict)
            and str(seg.get("type") or "").strip().lower() in ignorados
        )

    for i, seg in enumerate(segments):
        if not isinstance(seg, dict):
            continue
        if _ignorado(seg):
            if not force and seg.get("pause_manual"):
                continue
            # Segmento não audível: não leva pausa própria.
            seg["pause_ms"] = 0
            seg["pause_kind"] = "line"
            continue
        if seg.get("is_chapter_break") or seg.get("is_scene_break"):
            kind = seg.get("break_kind") if seg.get("break_kind") in PAUSE_KEYS else (
                "chapter" if seg.get("is_chapter_break") else "scene")
        else:
            j = i + 1
            while j < len(segments) and _ignorado(segments[j]):
                j += 1
            nxt = segments[j] if j < len(segments) else None
            kind = classify_pause(seg, nxt)

        if not force and seg.get("pause_manual"):
            seg["pause_kind"] = kind
            continue
        seg["pause_ms"] = int(cfg.get(kind, 0))
        seg["pause_kind"] = kind

    if segments:
        # O último segmento audível não precisa de cauda longa: o exportador
        # fecha o ficheiro (saltando etiquetas ignoradas no fim, se existirem).
        last = segments[-1]
        if ignorados:
            last = None
            for seg in reversed(segments):
                if isinstance(seg, dict) and not _ignorado(seg):
                    last = seg
                    break
        if isinstance(last, dict) and not last.get("pause_manual") and not is_break(last):
            last["pause_ms"] = 0
    return segments


def pause_seconds(seg: dict) -> float:
    try:
        return max(0.0, min(PAUSE_MAX_MS, int(seg.get("pause_ms") or 0))) / 1000.0
    except (TypeError, ValueError):
        return 0.0
