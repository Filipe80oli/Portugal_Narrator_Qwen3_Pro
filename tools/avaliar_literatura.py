#!/usr/bin/env python3
# tools/avaliar_literatura.py
# ─── Harness do benchmark literário ─────────────────────────────────────────
# Mede discurso direto, discurso indireto, emoção e decisões do modo Cinema
# (sons e música) contra evaluation/literary_gold/literary_gold.json.
#
# Modos:
#   analyses     lê as análises guardadas em analyses/ (sem Ollama nem áudio);
#   predictions  pontua previsões offline (sem livros, análises ou modelo).
#
# O harness não escreve em analyses/, não altera o pipeline e não toca no
# conjunto de ouro da atribuição (573 casos).
#
# Formato canónico de previsão por caso (--mode predictions):
#   {
#     "lit-contando-dir-0279": {"type": "dialogue"},
#     "lit-contando-ind-0075": {"type": "narration", "character_id": "narrator"},
#     "lit-contando-emo-0358": {"emotion": "sad"},
#     "lit-contando-snd-0147": {"sounds": ["scream"]},
#     "lit-contando-mus-0358": {"music": "sad"},
#     "lit-contando-mus-0073": {"music": "silence"}
#   }
# music="silence" é uma paragem explícita; null/omissão é sem cue.
# Campos em falta assumem omissão/nenhum: sounds=[] e music=null. Também se
# aceita {"predictions": {...}} ou uma lista com "id". O ficheiro pode ser o
# JSON produzido por este harness (reconstrói a partir de `details`).
#
# Uso:
#   python tools/avaliar_literatura.py --mode analyses \
#       --json evaluation/literary_gold/reports/baseline_cached_analyses.json \
#       --md evaluation/literary_gold/reports/baseline_cached_analyses.md
#   python tools/avaliar_literatura.py --mode predictions --predictions prev.json

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config.settings import CINEMA_MUSIC_SILENCE_CUES  # noqa: E402
from core.ollama_analyzer import sanitize_segments_with_indices  # noqa: E402

DEFAULT_GOLD = ROOT / "evaluation/literary_gold/literary_gold.json"
NARRATOR = "narrator"

DIMENSION_ORDER = (
    "direct_speech",
    "indirect_speech",
    "emotion",
    "cinema_sound",
    "cinema_music",
)
DIMENSION_LABELS = {
    "direct_speech": "Discurso direto",
    "indirect_speech": "Discurso indireto",
    "emotion": "Emoção",
    "cinema_sound": "Cinema — sons",
    "cinema_music": "Cinema — música",
}
EMOTION_ORDER = (
    "neutral", "calm", "tense", "joyful", "sad", "angry", "fearful", "whisper",
)
_SILENCE_CUES = frozenset(
    str(v).strip().lower().replace("-", "_").replace(" ", "_")
    for v in CINEMA_MUSIC_SILENCE_CUES
)


def _abs(path: str | Path) -> Path:
    p = Path(path)
    return p if p.is_absolute() else ROOT / p


def _sha1(text: str) -> str:
    return hashlib.sha1(str(text or "").encode("utf-8")).hexdigest()


def load_gold(path: str | Path = DEFAULT_GOLD) -> dict[str, Any]:
    path = _abs(path)
    if not path.is_file():
        raise SystemExit(
            f"Conjunto de ouro literário não encontrado: {path}\n"
            "Corre primeiro: python evaluation/literary_gold/build_literary_gold.py"
        )
    data = json.loads(path.read_text(encoding="utf-8"))
    if data.get("schema_version") != 1:
        raise SystemExit(f"Schema desconhecido em {path}")
    if not data.get("cases"):
        raise SystemExit(f"Conjunto de ouro vazio: {path}")
    return data


def _is_music_silence(name: Any) -> bool:
    key = str(name or "").strip().lower().replace("-", "_").replace(" ", "_")
    return key in _SILENCE_CUES


def align_sound_events(
    raw_events: Any,
    raw_segments: Sequence[Any],
    kept_indices: Sequence[int],
) -> list[Any] | None:
    """Alinha sound_events aos segmentos sanitizados.

    - len(events) == len(raw_segments): mapear por kept_indices;
    - len(events) == len(sanitized): usar tal qual;
    - caso contrário: previsão de Cinema indisponível (None).
    """
    if not isinstance(raw_events, list) or not raw_events:
        return None
    if len(raw_events) == len(raw_segments):
        if any(i < 0 or i >= len(raw_events) for i in kept_indices):
            return None
        return [raw_events[i] for i in kept_indices]
    if len(raw_events) == len(kept_indices):
        return list(raw_events)
    return None


def _event_sounds(event: Any) -> list[str]:
    if not isinstance(event, dict):
        return []
    raw_items = event.get("sounds")
    if not isinstance(raw_items, list):
        raw_items = event.get("sfx") if isinstance(event.get("sfx"), list) else []
    result: set[str] = set()
    for item in raw_items:
        if isinstance(item, dict):
            name = item.get("sound") or item.get("name") or item.get("sfx") or ""
        elif isinstance(item, str):
            name = item
        else:
            name = ""
        key = str(name).strip().lower()
        if key:
            result.add(key)
    return sorted(result)


def _event_music_name(event: Any) -> str | None:
    if not isinstance(event, dict):
        return None
    music = event.get("music")
    if isinstance(music, dict):
        name = (
            music.get("music")
            or music.get("sound")
            or music.get("style")
            or music.get("name")
            or ""
        )
    else:
        name = music if isinstance(music, str) else ""
    key = str(name).strip().lower()
    if not key:
        return None
    if _is_music_silence(key):
        return "silence"
    return key


def collect_predictions_from_analyses(gold: dict[str, Any]) -> dict[str, Any]:
    """Extrai previsões das análises guardadas, sem Ollama e sem áudio."""
    predictions: dict[str, Any] = {}
    missing_reasons: dict[str, str] = {}
    book_errors: list[str] = []
    audio_meta: dict[str, dict[str, Any]] = {}

    books = gold.get("books") or {}
    cases_by_book: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for case in gold.get("cases") or []:
        cases_by_book[str(case.get("book"))].append(case)

    for book, meta in books.items():
        book_cases = cases_by_book.get(book, [])
        if not book_cases:
            continue
        analysis_path = _abs(str(meta.get("analysis") or ""))
        if not analysis_path.is_file():
            message = f"{book}: análise em falta: {analysis_path}"
            book_errors.append(message)
            for case in book_cases:
                missing_reasons[str(case["id"])] = "análise em falta"
            continue
        try:
            analysis = json.loads(analysis_path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            message = f"{book}: não foi possível ler a análise: {exc}"
            book_errors.append(message)
            for case in book_cases:
                missing_reasons[str(case["id"])] = "análise ilegível"
            continue

        raw_segments = analysis.get("segments") or []
        sanitized, kept = sanitize_segments_with_indices(raw_segments)
        raw_events = analysis.get("sound_events")
        aligned = (
            align_sound_events(raw_events, raw_segments, kept)
            if isinstance(raw_events, list)
            else None
        )
        cinema_cases = [
            case for case in book_cases
            if case.get("dimension") in ("cinema_sound", "cinema_music")
        ]
        audio_meta[book] = {
            "title": meta.get("title") or book,
            "analysis": str(meta.get("analysis") or ""),
            "ollama_model": analysis.get("ollama_model"),
            "analysis_created_at": analysis.get("created_at"),
            "raw_segments": len(raw_segments),
            "sanitized_segments": len(sanitized),
            "sound_events": (
                len(raw_events) if isinstance(raw_events, list) else None
            ),
            "sound_events_aligned": (
                None if not isinstance(raw_events, list)
                else aligned is not None
            ),
        }
        if cinema_cases and isinstance(raw_events, list) and aligned is None:
            book_errors.append(
                f"{book}: sound_events com {len(raw_events)} eventos para "
                f"{len(raw_segments)} segmentos brutos / {len(sanitized)} "
                "sanitizados; previsões de Cinema indisponíveis."
            )

        for case in book_cases:
            case_id = str(case.get("id"))
            dim = str(case.get("dimension") or "")
            idx = case.get("segment_index")
            if (
                isinstance(idx, bool)
                or not isinstance(idx, int)
                or not 0 <= idx < len(sanitized)
            ):
                predictions[case_id] = None
                missing_reasons[case_id] = "segmento fora do intervalo"
                continue
            segment = sanitized[idx]
            text = str(segment.get("text") or "")
            expected_sha = str(case.get("text_sha1") or "")
            if expected_sha and _sha1(text) != expected_sha:
                predictions[case_id] = None
                missing_reasons[case_id] = "o texto do segmento mudou (sha1 diferente)"
                continue

            prediction: dict[str, Any] = {
                "type": str(segment.get("type") or "narration").strip().lower(),
                "character_id": (
                    str(segment.get("character_id") or NARRATOR).strip()
                    or NARRATOR
                ),
                "emotion": (
                    str(segment.get("emotion") or "neutral").strip().lower()
                ),
            }
            if dim == "cinema_sound":
                if aligned is None or idx >= len(aligned):
                    predictions[case_id] = None
                    missing_reasons[case_id] = "sound_events sem alinhamento"
                    continue
                prediction["sounds"] = _event_sounds(aligned[idx])
                prediction["music"] = None
            elif dim == "cinema_music":
                if aligned is None or idx >= len(aligned):
                    predictions[case_id] = None
                    missing_reasons[case_id] = "sound_events sem alinhamento"
                    continue
                prediction["sounds"] = []
                prediction["music"] = _event_music_name(aligned[idx])
            else:
                prediction["sounds"] = []
                prediction["music"] = None
            predictions[case_id] = prediction

    return {
        "predictions": predictions,
        "missing_reasons": missing_reasons,
        "book_errors": book_errors,
        "audio_meta": audio_meta,
    }


def _prediction_from_report_row(row: dict[str, Any]) -> dict[str, Any] | None:
    keys = (
        "predicted_type", "predicted_character_id", "predicted_emotion",
        "predicted_sounds", "predicted_music",
    )
    if not any(key in row for key in keys):
        return None
    return {
        "type": row.get("predicted_type"),
        "character_id": row.get("predicted_character_id"),
        "emotion": row.get("predicted_emotion"),
        "sounds": row.get("predicted_sounds") or [],
        "music": row.get("predicted_music"),
    }


def load_predictions(path: str | Path) -> Any:
    data = json.loads(_abs(path).read_text(encoding="utf-8"))
    if isinstance(data, dict) and "predictions" in data:
        data = data["predictions"]
    if isinstance(data, dict) and isinstance(data.get("details"), list):
        result: dict[str, Any] = {}
        for row in data["details"]:
            if not isinstance(row, dict):
                continue
            if row.get("evaluated") is False or row.get("prediction_error"):
                continue
            cid = row.get("id") or row.get("case_id")
            pred = _prediction_from_report_row(row)
            if cid and pred is not None:
                result[str(cid)] = pred
        return result
    if isinstance(data, list):
        result = {}
        for item in data:
            if not isinstance(item, dict):
                continue
            cid = item.get("id") or item.get("case_id")
            if cid:
                result[str(cid)] = item
        return result
    return data


def _clean_optional_text(value: Any, field: str) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str):
        raise ValueError(f"{field} tem de ser texto")
    text = value.strip()
    return text or None


def _normalize_sounds_value(value: Any) -> list[str]:
    if not isinstance(value, list):
        raise ValueError("sounds tem de ser lista")
    result: set[str] = set()
    for item in value:
        if isinstance(item, str):
            name = item
        elif isinstance(item, dict):
            name = item.get("sound", item.get("name", item.get("sfx")))
            if name is not None and not isinstance(name, str):
                raise ValueError("nome do som tem de ser texto")
        else:
            raise ValueError("cada som tem de ser texto ou objeto")
        key = str(name or "").strip().lower()
        if key:
            result.add(key)
    return sorted(result)


def _normalize_music_cue(value: Any) -> str | None:
    """None = sem cue; "silence" = paragem explícita; estilo = cena."""
    if value is None:
        return None
    if isinstance(value, dict):
        found = False
        candidate = None
        for key in ("music", "sound", "style", "name"):
            if key in value:
                candidate = value.get(key)
                found = True
                break
        if not found:
            raise ValueError("music (objeto) sem estilo")
        if candidate is None:
            return None
        if not isinstance(candidate, str):
            raise ValueError("estilo de música tem de ser texto")
        value = candidate
    elif not isinstance(value, str):
        raise ValueError("music tem de ser texto, objeto ou null")
    key = value.strip().lower()
    if not key:
        return None
    if _is_music_silence(key):
        return "silence"
    return key


def _first_present(raw: dict[str, Any], keys: tuple[str, ...]) -> Any:
    for key in keys:
        if key in raw and raw[key] is not None:
            return raw[key]
    return None


def _normalize_prediction(raw: Any) -> dict[str, Any]:
    """Normaliza uma previsão; ValueError se um campo tiver tipo inválido.

    ``music`` distingue três estados: None (sem cue), "silence" (paragem
    explícita) e um estilo (cena com música).
    """
    if not isinstance(raw, dict):
        raise ValueError("formato inválido (esperado objeto)")

    pred_type = _first_present(raw, ("type", "predicted_type"))
    if pred_type is None:
        direct_flag = None
        for key in ("is_direct", "direct"):
            if key in raw and raw[key] is not None:
                direct_flag = raw[key]
                break
        if direct_flag is not None:
            if not isinstance(direct_flag, bool):
                raise ValueError("is_direct tem de ser booleano")
            pred_type = "dialogue" if direct_flag else "narration"
    pred_type = _clean_optional_text(pred_type, "type")

    character = _first_present(raw, (
        "character_id", "voice", "predicted_character_id", "speaker",
        "character",
    ))
    character = _clean_optional_text(character, "character_id")
    emotion = _first_present(raw, ("emotion", "emotion_id", "predicted_emotion"))
    emotion = _clean_optional_text(emotion, "emotion")

    if "sounds" in raw:
        sounds = _normalize_sounds_value(raw["sounds"])
    elif "predicted_sounds" in raw:
        sounds = _normalize_sounds_value(raw["predicted_sounds"])
    elif "has_sound" in raw:
        if not isinstance(raw["has_sound"], bool):
            raise ValueError("has_sound tem de ser booleano")
        sounds = ["__sound__"] if raw["has_sound"] else []
    else:
        sounds = []

    if "music" in raw:
        music = _normalize_music_cue(raw["music"])
    elif "predicted_music" in raw:
        music = _normalize_music_cue(raw["predicted_music"])
    elif "music_style" in raw:
        music = _normalize_music_cue(raw["music_style"])
    elif "has_music" in raw:
        if not isinstance(raw["has_music"], bool):
            raise ValueError("has_music tem de ser booleano")
        music = "__music__" if raw["has_music"] else None
    else:
        music = None

    return {
        "type": pred_type.lower() if pred_type is not None else None,
        "character_id": character,
        "emotion": emotion.lower() if emotion is not None else None,
        "sounds": sounds,
        "music": music,
    }


def _lookup_prediction(
    case: dict[str, Any], predictions: Any
) -> tuple[bool, Any]:
    """Procura apenas por case_id; não há fallback ambíguo por (livro, índice)."""
    if not isinstance(predictions, dict):
        return False, None
    case_id = str(case.get("id"))
    if case_id in predictions:
        return True, predictions[case_id]
    return False, None


def _expected_value(case: dict[str, Any]) -> str:
    dim = case.get("dimension")
    if dim == "direct_speech":
        return "dialogue" if case.get("expected_direct") else "not_dialogue"
    if dim == "indirect_speech":
        return f"{case.get('expected_type')}/{case.get('expected_voice')}"
    if dim == "emotion":
        accepted = case.get("accepted_emotions") or [case.get("expected_emotion")]
        return "|".join(str(x) for x in accepted if x)
    if dim == "cinema_sound":
        accepted = [str(x) for x in (case.get("accepted_sounds") or [])]
        return ("sounds:" + ",".join(accepted)) if case.get("expected_sound") else "no_sound"
    if dim == "cinema_music":
        decision = case.get("expected_music_decision")
        if decision == "scene":
            accepted = [str(x) for x in (case.get("accepted_music") or [])]
            return "scene:" + ",".join(accepted)
        return str(decision)
    return ""


def _stats(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    evaluated = [r for r in rows if r.get("evaluated")]
    correct = sum(1 for r in evaluated if r.get("correct"))
    base_rows = [r for r in evaluated if r.get("baseline_correct") is not None]
    base_correct = sum(1 for r in base_rows if r.get("baseline_correct"))
    accuracy = correct / len(evaluated) if evaluated else None
    baseline_accuracy = base_correct / len(base_rows) if base_rows else None
    delta = (
        accuracy - baseline_accuracy
        if accuracy is not None and baseline_accuracy is not None
        else None
    )
    return {
        "total": len(rows),
        "evaluated": len(evaluated),
        "missing": len(rows) - len(evaluated),
        "correct": correct,
        "accuracy": accuracy,
        "baseline_correct": base_correct if base_rows else 0,
        "baseline_evaluated": len(base_rows),
        "baseline_accuracy": baseline_accuracy,
        "delta": delta,
    }


def _group_stats(
    rows: Sequence[dict[str, Any]],
    key: Any,
    order: Sequence[Any] | None = None,
) -> dict[str, dict[str, Any]]:
    grouped: dict[Any, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        value = key(row)
        if value is None:
            continue
        grouped[value].append(row)
    keys: list[Any]
    if order:
        keys = [name for name in order if name in grouped]
        keys.extend(sorted(name for name in grouped if name not in keys))
    else:
        keys = sorted(grouped, key=lambda x: str(x))
    return {str(name): _stats(grouped[name]) for name in keys}


def _compute_baseline(
    rows: Sequence[dict[str, Any]],
) -> dict[str, dict[str, Any]]:
    """Deriva as regras triviais do ouro completo (não só dos avaliados).

    Assim, uma previsão em falta não muda a regra nem a linha de base dos
    restantes casos.
    """
    by_dim: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_dim[str(row.get("dimension"))].append(row)
    rules: dict[str, dict[str, Any]] = {}

    direct_rows = by_dim.get("direct_speech", [])
    if direct_rows:
        true_n = sum(1 for r in direct_rows if r.get("expected_direct"))
        false_n = len(direct_rows) - true_n
        default_true = true_n > false_n
        for row in direct_rows:
            row["baseline_correct"] = (
                bool(row.get("expected_direct")) == default_true
            )
        rules["direct_speech"] = {
            "default_is_direct": default_true,
            "description": (
                f"classe maioritária do conjunto anotado "
                f"({'direto' if default_true else 'não direto'}; "
                f"direto={true_n}, não direto={false_n})"
            ),
        }

    indirect_rows = by_dim.get("indirect_speech", [])
    if indirect_rows:
        pairs = Counter(
            (r.get("expected_type"), r.get("expected_voice"))
            for r in indirect_rows
        )
        default_pair = sorted(
            pairs.items(), key=lambda kv: (-kv[1], str(kv[0]))
        )[0][0]
        for row in indirect_rows:
            row["baseline_correct"] = (
                (row.get("expected_type"), row.get("expected_voice"))
                == default_pair
            )
        rules["indirect_speech"] = {
            "default_type": default_pair[0],
            "default_voice": default_pair[1],
            "description": (
                "par tipo/voz mais frequente no conjunto anotado "
                f"({default_pair[0]}/{default_pair[1]})"
            ),
        }

    emotion_rows = by_dim.get("emotion", [])
    if emotion_rows:
        for row in emotion_rows:
            row["baseline_correct"] = "neutral" in (
                row.get("accepted_emotions") or []
            )
        rules["emotion"] = {
            "default_emotion": "neutral",
            "description": "prever sempre neutral",
        }

    sound_rows = by_dim.get("cinema_sound", [])
    if sound_rows:
        for row in sound_rows:
            row["baseline_correct"] = not bool(row.get("expected_sound"))
        rules["cinema_sound"] = {
            "default_sound": False,
            "description": "prever sempre sem som",
        }

    music_rows = by_dim.get("cinema_music", [])
    if music_rows:
        # O baseline prevê None (sem cue). Só acerta em ambience_only; um
        # silêncio explícito exige music="silence".
        for row in music_rows:
            row["baseline_correct"] = (
                row.get("expected_music_decision") == "ambience_only"
            )
        rules["cinema_music"] = {
            "default_music": None,
            "description": (
                "prever sempre sem cue de música (None); só acerta em "
                "ambience_only, não em silence (cue explícito) nem em scene"
            ),
        }

    return rules


def _dimension_extra(dim: str, rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    evaluated = [r for r in rows if r.get("evaluated")]
    extra: dict[str, Any] = {}
    if dim == "direct_speech":
        pos = [r for r in evaluated if r.get("expected_direct")]
        neg = [r for r in evaluated if not r.get("expected_direct")]
        extra.update({
            "expected_true_total": len(pos),
            "expected_true_correct": sum(1 for r in pos if r.get("correct")),
            "expected_true_accuracy": (
                sum(1 for r in pos if r.get("correct")) / len(pos) if pos else None
            ),
            "expected_false_total": len(neg),
            "expected_false_correct": sum(1 for r in neg if r.get("correct")),
            "expected_false_accuracy": (
                sum(1 for r in neg if r.get("correct")) / len(neg) if neg else None
            ),
        })
    elif dim == "indirect_speech":
        type_correct = sum(1 for r in evaluated if r.get("type_correct"))
        voice_correct = sum(1 for r in evaluated if r.get("voice_correct"))
        extra.update({
            "type_correct": type_correct,
            "type_accuracy": type_correct / len(evaluated) if evaluated else None,
            "voice_correct": voice_correct,
            "voice_accuracy": voice_correct / len(evaluated) if evaluated else None,
        })
    elif dim == "emotion":
        extra["by_expected_emotion"] = _group_stats(
            rows, lambda r: r.get("expected_emotion"), EMOTION_ORDER
        )
    elif dim == "cinema_sound":
        pos = [r for r in evaluated if r.get("expected_sound")]
        neg = [r for r in evaluated if not r.get("expected_sound")]
        extra.update({
            "sound_present_total": len(pos),
            "sound_present_correct": sum(1 for r in pos if r.get("correct")),
            "sound_present_accuracy": (
                sum(1 for r in pos if r.get("correct")) / len(pos) if pos else None
            ),
            "sound_absent_total": len(neg),
            "sound_absent_correct": sum(1 for r in neg if r.get("correct")),
            "sound_absent_accuracy": (
                sum(1 for r in neg if r.get("correct")) / len(neg) if neg else None
            ),
        })
    elif dim == "cinema_music":
        scene = [r for r in evaluated if r.get("expected_music_decision") == "scene"]
        ambience = [r for r in evaluated if r.get("expected_music_decision") == "ambience_only"]
        silence = [r for r in evaluated if r.get("expected_music_decision") == "silence"]
        extra.update({
            "scene_total": len(scene),
            "scene_correct": sum(1 for r in scene if r.get("correct")),
            "scene_accuracy": (
                sum(1 for r in scene if r.get("correct")) / len(scene) if scene else None
            ),
            "ambience_only_total": len(ambience),
            "ambience_only_correct": sum(1 for r in ambience if r.get("correct")),
            "ambience_only_accuracy": (
                sum(1 for r in ambience if r.get("correct")) / len(ambience)
                if ambience else None
            ),
            "silence_total": len(silence),
            "silence_correct": sum(1 for r in silence if r.get("correct")),
            "silence_accuracy": (
                sum(1 for r in silence if r.get("correct")) / len(silence)
                if silence else None
            ),
        })
    return extra


def score_literary(
    gold: dict[str, Any],
    predictions: Any,
    *,
    title: str = "Benchmark literário",
    mode: str = "predictions",
    missing_reasons: dict[str, str] | None = None,
    audio_meta: dict[str, dict[str, Any]] | None = None,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Pontua previsões contra o ouro literário, sem Ollama nem áudio."""
    cases = list(gold.get("cases") or [])
    book_order = list((gold.get("books") or {}).keys())
    reasons = missing_reasons or {}
    rows: list[dict[str, Any]] = []

    for case in cases:
        case_id = str(case.get("id"))
        dim = str(case.get("dimension"))
        present, raw_pred = _lookup_prediction(case, predictions)
        expected_value = _expected_value(case)
        row: dict[str, Any] = {
            "id": case_id,
            "book": case.get("book"),
            "dimension": dim,
            "dimension_label": DIMENSION_LABELS.get(dim, dim),
            "segment_index": case.get("segment_index"),
            "category": case.get("category"),
            "text": " ".join(str(case.get("text") or "").split())[:240],
            "expected": expected_value,
            "expected_value": expected_value,
            "predicted": None,
            "predicted_value": "—",
            "evaluated": False,
            "correct": False,
            "baseline_correct": None,
            "missing_reason": None,
            "prediction_error": None,
            "evidence": case.get("evidence"),
            "predicted_type": None,
            "predicted_character_id": None,
            "predicted_emotion": None,
            "predicted_sounds": [],
            "predicted_music": None,
        }
        # Campos específicos da dimensão, úteis nos testes e no relatório.
        for key in (
            "expected_direct", "accepted_types", "expected_type",
            "expected_voice", "expected_emotion", "accepted_emotions",
            "expected_sound", "accepted_sounds",
            "expected_music_decision", "accepted_music",
        ):
            if key in case:
                row[key] = case.get(key)

        if not present:
            row["missing_reason"] = reasons.get(case_id, "sem previsão")
            rows.append(row)
            continue
        if raw_pred is None:
            row["missing_reason"] = reasons.get(case_id, "previsão nula")
            rows.append(row)
            continue

        row["evaluated"] = True
        try:
            pred = _normalize_prediction(raw_pred)
        except ValueError as exc:
            row["prediction_error"] = str(exc)
            rows.append(row)
            continue

        row.update({
            "predicted_type": pred["type"],
            "predicted_character_id": pred["character_id"],
            "predicted_emotion": pred["emotion"],
            "predicted_sounds": list(pred["sounds"]),
            "predicted_music": pred["music"],
        })

        if dim == "direct_speech":
            predicted_is_direct = (
                pred["type"] == "dialogue" if pred["type"] is not None else None
            )
            row["predicted_is_direct"] = predicted_is_direct
            row["predicted_value"] = pred["type"] or "—"
            row["predicted"] = pred["type"]
            row["correct"] = bool(
                predicted_is_direct is not None
                and predicted_is_direct == bool(case.get("expected_direct"))
            )
        elif dim == "indirect_speech":
            expected_type = case.get("expected_type")
            expected_voice = case.get("expected_voice")
            type_ok = pred["type"] == expected_type
            voice_ok = pred["character_id"] == expected_voice
            row["type_correct"] = type_ok
            row["voice_correct"] = voice_ok
            row["predicted_value"] = (
                f"{pred['type'] or '—'}/{pred['character_id'] or '—'}"
            )
            row["predicted"] = {
                "type": pred["type"], "character_id": pred["character_id"],
            }
            row["correct"] = bool(type_ok and voice_ok)
        elif dim == "emotion":
            accepted = [str(x) for x in (case.get("accepted_emotions") or [])]
            row["predicted_value"] = pred["emotion"] or "—"
            row["predicted"] = pred["emotion"]
            row["correct"] = pred["emotion"] in accepted
        elif dim == "cinema_sound":
            accepted = [str(x) for x in (case.get("accepted_sounds") or [])]
            predicted_sounds = list(pred["sounds"])
            matched = sorted(set(predicted_sounds) & set(accepted))
            row["matched_sounds"] = matched
            row["predicted_value"] = (
                ", ".join(predicted_sounds) if predicted_sounds else "no_sound"
            )
            row["predicted"] = predicted_sounds
            if case.get("expected_sound"):
                row["correct"] = bool(matched)
            else:
                row["correct"] = not predicted_sounds
        elif dim == "cinema_music":
            decision = case.get("expected_music_decision")
            accepted = [str(x) for x in (case.get("accepted_music") or [])]
            predicted_music = pred["music"]
            row["predicted_value"] = predicted_music or "no_music"
            row["predicted"] = predicted_music
            if decision == "scene":
                row["correct"] = (
                    predicted_music is not None
                    and predicted_music in accepted
                )
            elif decision == "ambience_only":
                row["correct"] = predicted_music is None
            elif decision == "silence":
                row["correct"] = predicted_music == "silence"
            else:
                row["correct"] = False
        rows.append(row)

    baseline_rules = _compute_baseline(rows)

    dimensions: dict[str, dict[str, Any]] = {}
    present_dims = [d for d in DIMENSION_ORDER if any(r["dimension"] == d for r in rows)]
    for dim in present_dims:
        dim_rows = [r for r in rows if r["dimension"] == dim]
        stats = _stats(dim_rows)
        stats["label"] = DIMENSION_LABELS.get(dim, dim)
        stats["baseline_rule"] = baseline_rules.get(dim)
        stats["by_book"] = _group_stats(dim_rows, lambda r: r.get("book"), book_order)
        stats["by_category"] = _group_stats(dim_rows, lambda r: r.get("category"))
        stats.update(_dimension_extra(dim, dim_rows))
        dimensions[dim] = stats

    summary = _stats(rows)
    summary["coverage"] = (
        summary["evaluated"] / summary["total"] if summary["total"] else None
    )
    summary["by_dimension"] = {
        dim: {
            key: dimensions[dim].get(key)
            for key in (
                "total", "evaluated", "missing", "correct", "accuracy",
                "baseline_correct", "baseline_accuracy", "delta",
            )
        }
        for dim in present_dims
    }
    summary["by_book"] = _group_stats(rows, lambda r: r.get("book"), book_order)

    report: dict[str, Any] = {
        "title": title,
        "mode": mode,
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "gold": {
            "schema_version": gold.get("schema_version"),
            "created_at": gold.get("created_at"),
            "counts": gold.get("counts"),
            "label_policy": gold.get("label_policy"),
        },
        "audio_sources": audio_meta or {},
        "baseline_rules": baseline_rules,
        "summary": summary,
        "dimensions": dimensions,
        "errors": [r for r in rows if r["evaluated"] and not r["correct"]],
        "missing": [r for r in rows if not r["evaluated"]],
        "book_errors": [],
        "details": rows,
    }
    if extra:
        report.update(extra)
    if not report.get("book_errors"):
        report["book_errors"] = []
    return report


def _fmt_ratio(value: float | None) -> str:
    return "—" if value is None else f"{100 * value:.1f}%"


def _fmt_delta(value: float | None) -> str:
    if value is None:
        return "—"
    sign = "+" if value >= 0 else ""
    return f"{sign}{100 * value:.1f} p.p."


def _md(text: Any, limit: int = 120) -> str:
    clean = " ".join(str(text or "").split()).replace("|", "\\|")
    if len(clean) > limit:
        clean = clean[: limit - 1] + "…"
    return clean


def _counts_table(
    lines: list[str],
    title: str,
    grouped: dict[str, dict[str, Any]],
    first_col: str,
) -> None:
    lines += [
        "",
        f"**{title}**",
        "",
        f"| {first_col} | Casos | Avaliados | Acertos | Precisão | Linha de base |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for name, stats in grouped.items():
        lines.append(
            f"| {_md(name)} | {stats['total']} | {stats['evaluated']} | "
            f"{stats['correct']} | {_fmt_ratio(stats['accuracy'])} | "
            f"{_fmt_ratio(stats['baseline_accuracy'])} |"
        )


def render_markdown(report: dict[str, Any]) -> str:
    s = report["summary"]
    gold_counts = (report.get("gold") or {}).get("counts") or {}
    lines = [
        f"# {report['title']}",
        "",
        f"- Modo: `{report['mode']}`",
        f"- Gerado: {report['generated_at']}",
        f"- Conjunto de ouro: {gold_counts.get('total', s['total'])} casos | "
        f"{gold_counts.get('books', '—')} livros",
        f"- Avaliados: {s['evaluated']}/{s['total']} | "
        f"sem previsão: {s['missing']} | erros: {len(report.get('errors', []))}",
        "- Amostra manual e diagnóstica; não é uma estimativa populacional.",
        "",
        "## Fontes das análises",
        "",
    ]
    audio = report.get("audio_sources") or {}
    if audio:
        lines += [
            "| Livro | Modelo | Segmentos brutos | Sanitizados | sound_events | Alinhamento |",
            "|---|---|---:|---:|---:|---|",
        ]
        for book, meta in audio.items():
            events = meta.get("sound_events")
            if events is None:
                alignment = "sem sound_events"
            elif meta.get("sound_events_aligned"):
                alignment = "alinhado"
            else:
                alignment = "desalinhado (Cinema indisponível)"
            lines.append(
                f"| {_md(meta.get('title') or book)} | "
                f"{_md(meta.get('ollama_model') or '—')} | "
                f"{meta.get('raw_segments', '—')} | "
                f"{meta.get('sanitized_segments', '—')} | "
                f"{events if events is not None else '—'} | {alignment} |"
            )
    else:
        lines.append("Previsões offline: sem leitura de análises ou de áudio.")

    lines += [
        "",
        "## Resumo",
        "",
        "| Dimensão | Casos | Avaliados | Acertos | Precisão | Linha de base | Delta |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for dim in DIMENSION_ORDER:
        if dim not in report.get("dimensions", {}):
            continue
        d = report["dimensions"][dim]
        lines.append(
            f"| {d.get('label', DIMENSION_LABELS.get(dim, dim))} | "
            f"{d['total']} | {d['evaluated']} | {d['correct']} | "
            f"**{_fmt_ratio(d['accuracy'])}** | "
            f"{_fmt_ratio(d['baseline_accuracy'])} | {_fmt_delta(d['delta'])} |"
        )
    lines.append(
        f"| **Total** | {s['total']} | {s['evaluated']} | {s['correct']} | "
        f"**{_fmt_ratio(s['accuracy'])}** | "
        f"{_fmt_ratio(s['baseline_accuracy'])} | {_fmt_delta(s['delta'])} |"
    )
    lines += [
        "",
        "> A linha de base trivial é calculada por dimensão sobre os casos "
        "avaliados; o total agrega essas regras. O delta é em pontos "
        "percentuais (precisão − linha de base).",
        "",
        "**Regras da linha de base**",
        "",
    ]
    for dim in DIMENSION_ORDER:
        rule = (report.get("baseline_rules") or {}).get(dim)
        if rule:
            lines.append(
                f"- **{DIMENSION_LABELS.get(dim, dim)}**: {rule['description']}."
            )

    if report.get("book_errors"):
        lines += ["", "## Erros de leitura das análises", ""]
        for error in report["book_errors"]:
            lines.append(f"- {error}")

    for dim in DIMENSION_ORDER:
        d = report.get("dimensions", {}).get(dim)
        if not d:
            continue
        lines += ["", f"## {d.get('label', DIMENSION_LABELS.get(dim, dim))}", ""]
        if dim == "direct_speech":
            lines.append(
                f"- Sensibilidade (esperadas diretas): "
                f"{d['expected_true_correct']}/{d['expected_true_total']} "
                f"({_fmt_ratio(d['expected_true_accuracy'])}); "
                f"especificidade (esperadas não diretas): "
                f"{d['expected_false_correct']}/{d['expected_false_total']} "
                f"({_fmt_ratio(d['expected_false_accuracy'])})."
            )
        elif dim == "indirect_speech":
            lines.append(
                f"- Tipo correto: {d['type_correct']}/{d['evaluated']} "
                f"({_fmt_ratio(d['type_accuracy'])}); voz correta: "
                f"{d['voice_correct']}/{d['evaluated']} "
                f"({_fmt_ratio(d['voice_accuracy'])}); tipo e voz certos: "
                f"{d['correct']}/{d['evaluated']} ({_fmt_ratio(d['accuracy'])})."
            )
        elif dim == "emotion":
            lines.append(
                f"- Precisão global: {d['correct']}/{d['evaluated']} "
                f"({_fmt_ratio(d['accuracy'])})."
            )
            by_emotion = d.get("by_expected_emotion") or {}
            if by_emotion:
                lines += [
                    "",
                    "| Emoção esperada | Casos | Avaliados | Acertos | Precisão |",
                    "|---|---:|---:|---:|---:|",
                ]
                for name, stats in by_emotion.items():
                    lines.append(
                        f"| {_md(name)} | {stats['total']} | {stats['evaluated']} | "
                        f"{stats['correct']} | {_fmt_ratio(stats['accuracy'])} |"
                    )
        elif dim == "cinema_sound":
            lines.append(
                f"- Presença (esperados com som): "
                f"{d['sound_present_correct']}/{d['sound_present_total']} "
                f"({_fmt_ratio(d['sound_present_accuracy'])}); ausência "
                f"(esperados sem som): {d['sound_absent_correct']}/"
                f"{d['sound_absent_total']} "
                f"({_fmt_ratio(d['sound_absent_accuracy'])})."
            )
        elif dim == "cinema_music":
            lines.append(
                f"- Cena com música: {d['scene_correct']}/{d['scene_total']} "
                f"({_fmt_ratio(d['scene_accuracy'])}); só ambiente: "
                f"{d['ambience_only_correct']}/{d['ambience_only_total']} "
                f"({_fmt_ratio(d['ambience_only_accuracy'])}); silêncio "
                f"explícito (music=\"silence\"): {d['silence_correct']}/"
                f"{d['silence_total']} ({_fmt_ratio(d['silence_accuracy'])}); "
                f"total: {d['correct']}/{d['evaluated']} "
                f"({_fmt_ratio(d['accuracy'])})."
            )

        _counts_table(lines, "Por livro", d.get("by_book") or {}, "Livro")
        if dim != "emotion":
            _counts_table(lines, "Por categoria", d.get("by_category") or {}, "Categoria")

    errors = report.get("errors") or []
    lines += ["", f"## Erros ({len(errors)})", ""]
    if errors:
        lines += [
            "| Caso | Dimensão | Livro | Categoria | Esperado | Previsto | Excerto |",
            "|---|---|---|---|---|---|---|",
        ]
        for row in errors[:80]:
            lines.append(
                f"| `{row['id']}` | "
                f"{DIMENSION_LABELS.get(row['dimension'], row['dimension'])} | "
                f"{row.get('book')} | {_md(row.get('category'), 40)} | "
                f"{_md(row.get('expected'), 70)} | "
                f"{_md(row.get('predicted_value'), 70)} | "
                f"{_md(row.get('text'), 80)} |"
            )
        if len(errors) > 80:
            lines.append(f"\n… e mais {len(errors) - 80} erros no JSON.")
    else:
        lines.append("Sem erros nos casos avaliados.")

    missing = report.get("missing") or []
    if missing:
        reason_counts = Counter(
            str(row.get("missing_reason") or "sem previsão") for row in missing
        )
        lines += ["", f"## Sem previsão ({len(missing)})", ""]
        for reason, count in sorted(reason_counts.items()):
            lines.append(f"- {reason}: {count} caso(s)")
        lines += [
            "",
            "Estes casos não entram na precisão. O motivo fica no JSON "
            "(`missing`).",
        ]

    lines += [
        "",
        "## Limitações",
        "",
        "- Amostra manual e dirigida (não aleatória): serve para comparar "
        "antes/depois e localizar erros, não para estimar a população dos "
        "livros nem dar intervalos de confiança.",
        "- A linha de base usa análises guardadas em `analyses/` (outubro e "
        "novembro de 2026; `gemma3:27b` e `gemma4:26b`), sem chamar o Ollama. "
        "Não é uma reexecução do pipeline atual nem do modelo atual.",
        "- Cinema só é pontuado onde há `sound_events` alinhados: *Contando "
        "Milagres* (alinhado por `kept`) e *A Tragédia da Rua das Flores* "
        "(1:1). *As Palavras Que Nunca TE Direi* tem 4 792 eventos para 4 782 "
        "segmentos e fica indisponível; *O Homem Do Colorado*, *O Ruído na "
        "Escada* e *Mickey7* não têm `sound_events`.",
        "- A música é avaliada ao nível do cue por segmento: `null` = sem cue, "
        "`silence` = paragem explícita e um estilo = cena com música. Não mede "
        "a linha temporal contínua, crossfades, ducking nem a mixagem final. "
        "Os sons são nomes de evento; nenhum ficheiro de áudio é ouvido.",
        "- Discurso direto reduz-se a `type == dialogue`; a atribuição de "
        "falante continua no conjunto de ouro próprio (573 casos, 561 "
        "avaliáveis), que não foi alterado nem incluído nesta pontuação.",
        "- Discurso indireto exige `narration` e a voz narrativa do manifesto; "
        "em *Mickey7* a voz narrativa é `mickey7`. Emoção usa os oito rótulos "
        "canónicos do pipeline e conjuntos de rótulos aceites.",
        "- O gold cobre 111 casos em seis livros: 26 de discurso direto, 13 de "
        "discurso indireto (1 em Mickey7), 30 de emoção, 20 de sons e 22 de "
        "música. Cada dimensão é uma amostra pequena e dirigida.",
    ]
    return "\n".join(lines) + "\n"


def _write_with_backup(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        path.with_suffix(path.suffix + ".bak").write_bytes(path.read_bytes())
    path.write_text(text, encoding="utf-8", newline="\n")


def main() -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(encoding="utf-8", errors="replace")
            except (OSError, ValueError):
                pass

    ap = argparse.ArgumentParser(
        description="Avalia o benchmark literário (direto, indireto, emoção, Cinema)."
    )
    ap.add_argument("--gold", default=str(DEFAULT_GOLD))
    ap.add_argument(
        "--mode", choices=("analyses", "predictions"), default="analyses"
    )
    ap.add_argument(
        "--predictions", help="JSON de previsões para --mode predictions"
    )
    ap.add_argument("--json", dest="json_path")
    ap.add_argument("--md", dest="md_path")
    ap.add_argument("--title")
    args = ap.parse_args()

    gold = load_gold(args.gold)
    if args.mode == "analyses":
        collected = collect_predictions_from_analyses(gold)
        report = score_literary(
            gold,
            collected["predictions"],
            title=args.title or (
                "Benchmark literário — linha de base das análises guardadas "
                "(sem Ollama)"
            ),
            mode="analyses",
            missing_reasons=collected["missing_reasons"],
            audio_meta=collected["audio_meta"],
            extra={"book_errors": collected["book_errors"]},
        )
    else:
        if not args.predictions:
            raise SystemExit("--mode predictions exige --predictions")
        predictions = load_predictions(args.predictions)
        report = score_literary(
            gold,
            predictions,
            title=args.title or "Benchmark literário — previsões offline",
            mode="predictions",
        )

    markdown = render_markdown(report)
    if args.json_path:
        path = _abs(args.json_path)
        _write_with_backup(
            path, json.dumps(report, ensure_ascii=False, indent=2) + "\n"
        )
        print(f"JSON: {path}")
    if args.md_path:
        path = _abs(args.md_path)
        _write_with_backup(path, markdown)
        print(f"Markdown: {path}")
    print(markdown)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
