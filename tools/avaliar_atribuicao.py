#!/usr/bin/env python3
# tools/avaliar_atribuicao.py
# ─── Harness de replay da atribuição de falas ───────────────────────────────
# Compara uma execução da atribuição com o conjunto de ouro auditado.
#
# Modos:
#   deterministic  replay de attribute_dialogue (tags/alternância), sem Ollama;
#   phase3         replay do pipeline real: attribute_dialogue + Fase 3 (Ollama);
#   predictions    pontua um ficheiro de previsões já gravado, sem livros/modelo.
#
# O harness nunca escreve em analyses/ e nunca altera o prompt 1–10. A
# impressão digital do prompt é verificada no início (pode ser ignorada com
# --skip-prompt-check, mas o default é falhar se o prompt mudou).
#
# Uso:
#   python tools/avaliar_atribuicao.py
#   python tools/avaliar_atribuicao.py --mode predictions --predictions previsoes.json
#   python tools/avaliar_atribuicao.py --mode phase3 --model gemma4:26b
#   python tools/avaliar_atribuicao.py --json relatorio.json --md relatorio.md

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import re
import sys
from bisect import bisect_right
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core import contextual_attribution as ca  # noqa: E402
from core.chapter_splitter import split_chapters  # noqa: E402
from core.extractor import extract_text  # noqa: E402
from core.speaker_attribution import attribute_dialogue  # noqa: E402

DEFAULT_GOLD = ROOT / "evaluation/attribution_gold/gold.json"
NARRATOR = "narrator"


def prompt_fingerprint() -> str:
    """Mesma impressão digital usada por build_gold.py."""
    sample = ca._build_prompt(
        "[[1]] — Olá.",
        {1: (0, [0])},
        ["Ana"],
        ["Bruno"],
        0,
        0,
        1,
    )
    return hashlib.sha256(sample.encode("utf-8")).hexdigest()


def _abs(path: str | Path) -> Path:
    p = Path(path)
    return p if p.is_absolute() else ROOT / p


def load_gold(path: str | Path = DEFAULT_GOLD) -> dict[str, Any]:
    path = _abs(path)
    if not path.is_file():
        raise SystemExit(
            f"Conjunto de ouro não encontrado: {path}\n"
            "Corre primeiro: python evaluation/attribution_gold/build_gold.py"
        )
    data = json.loads(path.read_text(encoding="utf-8"))
    if data.get("schema_version") != 1:
        raise SystemExit(f"Schema desconhecido em {path}")
    if not data.get("cases"):
        raise SystemExit(f"Conjunto de ouro vazio: {path}")
    return data


def _accepted(case: dict[str, Any]) -> list[str]:
    accepted = [str(x) for x in (case.get("accepted_ids") or []) if x]
    expected = str(case.get("expected_id") or "")
    if expected and expected not in accepted:
        accepted.append(expected)
    return accepted


def _paragraph_spans(text: str) -> tuple[list[str], list[tuple[int, int]]]:
    """Parágrafos e os seus intervalos no texto extraído."""
    paragraphs = ca.paragraphs_from_text(text)
    spans: list[tuple[int, int]] = []
    cursor = 0
    for paragraph in paragraphs:
        start = text.find(paragraph, cursor)
        if start < 0:
            return paragraphs, []
        spans.append((start, start + len(paragraph)))
        cursor = start + len(paragraph)
    return paragraphs, spans


def _chapter_ranges(text: str) -> list[tuple[int, str, int, int]]:
    """Capítulos do texto extraído, com offsets absolutos."""
    return [
        (int(chapter.index), str(chapter.title), int(chapter.start),
         int(chapter.end))
        for chapter in split_chapters(text)
    ]


def _relative_span(paragraph: str, needle: str) -> tuple[int, int] | None:
    """Localiza o texto do caso, tolerando pontuação/ellipse diferente."""
    if not needle:
        return None
    exact = paragraph.find(needle)
    if exact >= 0:
        return exact, exact + len(needle)
    tokens = re.findall(r"\w+", needle)
    if not tokens:
        return None
    pattern = r"\W+".join(re.escape(token) for token in tokens)
    match = re.search(pattern, paragraph, re.IGNORECASE)
    if not match:
        return None
    return match.start(), match.end()


def _chapter_at(
    offset: int, chapters: list[tuple[int, str, int, int]]
) -> tuple[int, str, int, int] | None:
    if not chapters:
        return None
    starts = [chapter[2] for chapter in chapters]
    index = max(0, bisect_right(starts, offset) - 1)
    return chapters[index]


def _case_audit_meta(
    case: dict[str, Any],
    paragraphs: list[str],
    spans: list[tuple[int, int]],
    chapters: list[tuple[int, str, int, int]],
    segments: list[dict[str, Any]],
) -> dict[str, Any]:
    """Metadados de localização e proveniência para um caso do ouro."""
    meta: dict[str, Any] = {
        "chapter_index": None,
        "chapter_title": None,
        "chapter_start": None,
        "chapter_end": None,
        "paragraph_start": None,
        "paragraph_end": None,
        "book_start": None,
        "book_end": None,
        "method": None,
        "confidence": None,
    }
    # O ouro numera os parágrafos a partir de 1; o texto extraído é 0-based.
    pi = case.get("paragraph")
    if isinstance(pi, int) and pi > 0:
        pi -= 1
    if isinstance(pi, int) and 0 <= pi < len(spans):
        start, end = spans[pi]
        meta["paragraph_start"] = start
        meta["paragraph_end"] = end
        chapter = _chapter_at(start, chapters)
        if chapter:
            meta["chapter_index"] = chapter[0]
            meta["chapter_title"] = chapter[1]
            meta["chapter_start"] = chapter[2]
            meta["chapter_end"] = chapter[3]
        needle = str(case.get("text") or "").strip()
        relative = _relative_span(paragraphs[pi], needle)
        if relative:
            rel_start, rel_end = relative
            meta["book_start"] = start + rel_start
            meta["book_end"] = start + rel_end

    si = case.get("segment_index")
    if isinstance(si, int) and 0 <= si < len(segments):
        segment = segments[si]
        method = segment.get("attribution_method")
        confidence = segment.get("attribution_confidence")
        if not method:
            baseline = str(case.get("baseline_id") or NARRATOR)
            current = str(segment.get("character_id") or NARRATOR)
            method = "mantido" if current == baseline else "desconhecido"
        meta["method"] = str(method)
        meta["confidence"] = confidence
    return meta


def _build_case_meta(
    text: str,
    cases: Sequence[dict[str, Any]],
    segments: list[dict[str, Any]],
) -> dict[str, dict[str, Any]]:
    paragraphs, spans = _paragraph_spans(text)
    chapters = _chapter_ranges(text)
    return {
        str(case.get("id")): _case_audit_meta(
            case, paragraphs, spans, chapters, segments
        )
        for case in cases
    }


def _prediction_value(value: Any) -> str | None:
    if isinstance(value, dict):
        for key in ("predicted_id", "character_id", "speaker", "falante"):
            if value.get(key) is not None:
                return str(value.get(key))
        return None
    if value is None:
        return None
    return str(value)


def _lookup_prediction(case: dict[str, Any], predictions: Any) -> str | None:
    """Aceita {case_id: id}, {book: {segment_index: id}} ou um relatório."""
    if not isinstance(predictions, dict):
        return None
    if case["id"] in predictions:
        return _prediction_value(predictions[case["id"]])
    book = predictions.get(case["book"])
    if isinstance(book, dict):
        for key in (str(case["segment_index"]), case["segment_index"]):
            if key in book:
                return _prediction_value(book[key])
    return None


def load_predictions(path: str | Path) -> Any:
    data = json.loads(_abs(path).read_text(encoding="utf-8"))
    if isinstance(data, dict) and "predictions" in data:
        return data["predictions"]
    if isinstance(data, dict) and "details" in data:
        # Relatório do próprio harness: reconstrói o mapa por case_id.
        result: dict[str, str] = {}
        for detail in data.get("details", []):
            if not isinstance(detail, dict):
                continue
            cid = detail.get("id") or detail.get("case_id")
            pred = detail.get("predicted")
            if cid and pred:
                result[str(cid)] = str(pred)
        return result
    return data


def _stats(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    evaluated = [r for r in rows if r.get("evaluated")]
    correct = sum(1 for r in evaluated if r.get("correct"))
    baseline_correct = sum(1 for r in evaluated if r.get("baseline_correct"))
    accuracy = correct / len(evaluated) if evaluated else None
    baseline_accuracy = (
        baseline_correct / len(evaluated) if evaluated else None
    )
    weights = [float(r.get("weight") or 1.0) for r in evaluated]
    weighted_total = sum(weights)
    weighted_correct = sum(
        float(r.get("weight") or 1.0)
        for r in evaluated if r.get("correct")
    )
    weighted_baseline_correct = sum(
        float(r.get("weight") or 1.0)
        for r in evaluated if r.get("baseline_correct")
    )
    weighted_accuracy = (
        weighted_correct / weighted_total if weighted_total else None
    )
    weighted_baseline_accuracy = (
        weighted_baseline_correct / weighted_total if weighted_total else None
    )
    # Aproximação simples para amostragem estratificada: o tamanho eficaz
    # corrige os pesos e evita apresentar 12 casos com peso 400 como se fossem
    # 4 800 observações independentes. O IC é indicativo, não um desenho
    # complexo completo.
    sum_w2 = sum(w * w for w in weights)
    effective_n = (weighted_total * weighted_total / sum_w2) if sum_w2 else None
    ci_low = ci_high = None
    if weighted_accuracy is not None and effective_n:
        se = (weighted_accuracy * (1.0 - weighted_accuracy) / effective_n) ** 0.5
        ci_low = max(0.0, weighted_accuracy - 1.96 * se)
        ci_high = min(1.0, weighted_accuracy + 1.96 * se)
    return {
        "total": len(rows),
        "evaluated": len(evaluated),
        "missing": sum(1 for r in rows if not r.get("evaluated")),
        "correct": correct,
        "accuracy": accuracy,
        "baseline_correct": baseline_correct,
        "baseline_accuracy": baseline_accuracy,
        "delta": (
            accuracy - baseline_accuracy
            if accuracy is not None and baseline_accuracy is not None
            else None
        ),
        "weighted_total": weighted_total,
        "weighted_correct": weighted_correct,
        "weighted_accuracy": weighted_accuracy,
        "weighted_baseline_correct": weighted_baseline_correct,
        "weighted_baseline_accuracy": weighted_baseline_accuracy,
        "weighted_delta": (
            weighted_accuracy - weighted_baseline_accuracy
            if weighted_accuracy is not None
            and weighted_baseline_accuracy is not None
            else None
        ),
        "effective_n": effective_n,
        "ci95_low": ci_low,
        "ci95_high": ci_high,
        "sample_cases": sum(
            1 for r in rows if r.get("split") == "global_sample"
        ),
    }


def score_cases(
    gold: dict[str, Any],
    predictions: Any,
    *,
    title: str = "Replay da atribuição",
    mode: str = "predictions",
    extra: dict[str, Any] | None = None,
    case_meta: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Pontua previsões contra o ouro. Não chama o modelo nem lê livros."""
    cases = list(gold.get("cases") or [])
    details: list[dict[str, Any]] = []
    excluded: list[dict[str, Any]] = []

    for case in cases:
        if not case.get("scoreable"):
            excluded.append({
                "id": case.get("id"),
                "book": case.get("book"),
                "paragraph": case.get("paragraph"),
                "category": case.get("category"),
                "expected_label": case.get("expected_label"),
                "note": case.get("note"),
            })
            continue

        accepted = _accepted(case)
        baseline = str(case.get("baseline_id") or NARRATOR)
        predicted = _lookup_prediction(case, predictions)
        evaluated = predicted is not None
        correct = bool(evaluated and predicted in accepted)
        baseline_correct = baseline in accepted
        weight = float(case.get("sample_weight") or 1.0)
        meta = (case_meta or {}).get(str(case.get("id")), {})
        details.append({
            "id": case.get("id"),
            "book": case.get("book"),
            "paragraph": case.get("paragraph"),
            "segment_index": case.get("segment_index"),
            "category": case.get("category"),
            "text": " ".join(str(case.get("text") or "").split())[:220],
            "baseline": baseline,
            "expected": case.get("expected_id"),
            "accepted": accepted,
            "predicted": predicted,
            "evaluated": evaluated,
            "correct": correct,
            "baseline_correct": baseline_correct,
            "weight": weight,
            "split": case.get("split") or "unspecified",
            "stratum": case.get("stratum") or "",
            "population_size": case.get("population_size"),
            "note": case.get("note"),
            "chapter_index": meta.get("chapter_index"),
            "chapter_title": meta.get("chapter_title"),
            "chapter_start": meta.get("chapter_start"),
            "chapter_end": meta.get("chapter_end"),
            "paragraph_start": meta.get("paragraph_start"),
            "paragraph_end": meta.get("paragraph_end"),
            "book_start": meta.get("book_start"),
            "book_end": meta.get("book_end"),
            "method": meta.get("method"),
            "confidence": meta.get("confidence"),
        })

    summary = _stats(details)

    by_book: dict[str, dict[str, Any]] = {}
    by_category: dict[str, dict[str, Any]] = {}
    by_split: dict[str, dict[str, Any]] = {}
    for key, target, getter in (
        ("book", by_book, lambda r: r["book"]),
        ("category", by_category, lambda r: r["category"]),
        ("split", by_split, lambda r: r["split"]),
    ):
        grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for row in details:
            grouped[str(getter(row))].append(row)
        for name, rows in sorted(grouped.items()):
            target[name] = _stats(rows)

    evaluated = [r for r in details if r["evaluated"]]
    overrides = [r for r in evaluated if r["baseline"] != NARRATOR]
    from_narrator = [r for r in evaluated if r["baseline"] == NARRATOR]
    narration = [r for r in evaluated if r["expected"] == NARRATOR]
    changed = [r for r in evaluated if r["predicted"] != r["baseline"]]

    override_correct = sum(1 for r in overrides if r["correct"])
    from_narrator_correct = sum(1 for r in from_narrator if r["correct"])
    narration_leaks = sum(1 for r in narration if r["predicted"] != NARRATOR)
    changed_correct = sum(1 for r in changed if r["correct"])

    scoreable_weight = sum(
        float(c.get("sample_weight") or 1.0)
        for c in cases if c.get("scoreable")
    )
    evaluated_weight = sum(r["weight"] for r in evaluated)
    sample_cases = sum(
        1 for c in cases if c.get("split") == "global_sample"
    )

    def _ratio(num: int, den: int) -> float | None:
        return num / den if den else None

    report = {
        "title": title,
        "mode": mode,
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "gold": {
            "schema_version": gold.get("schema_version"),
            "prompt_sha256": gold.get("prompt_sha256"),
            "counts": gold.get("counts"),
        },
        "summary": {
            **summary,
            "gold_total": len(cases),
            "scoreable": sum(1 for c in cases if c.get("scoreable")),
            "coverage": _ratio(
                summary["evaluated"],
                sum(1 for c in cases if c.get("scoreable")),
            ),
            "weighted_coverage": _ratio(evaluated_weight, scoreable_weight),
            "weighted_population": scoreable_weight,
            "estimator": (
                "weighted_horvitz_thompson" if sample_cases else "unweighted"
            ),
            "seed_cases": sum(
                1 for c in cases if c.get("split") == "changed_census"
            ),
            "sample_cases": sample_cases,
            "excluded": len(excluded),
            "override_total": len(overrides),
            "override_correct": override_correct,
            "override_precision": _ratio(override_correct, len(overrides)),
            "from_narrator_total": len(from_narrator),
            "from_narrator_correct": from_narrator_correct,
            "from_narrator_accuracy": _ratio(
                from_narrator_correct, len(from_narrator)
            ),
            "narration_total": len(narration),
            "narration_leak": narration_leaks,
            "narration_leak_rate": _ratio(narration_leaks, len(narration)),
            "changed_total": len(changed),
            "changed_correct": changed_correct,
            "changed_precision": _ratio(changed_correct, len(changed)),
        },
        "by_book": by_book,
        "by_category": by_category,
        "by_split": by_split,
        "excluded": excluded,
        "excluded_by_category": dict(
            sorted(Counter(e["category"] for e in excluded).items())
        ),
        "errors": [r for r in details if r["evaluated"] and not r["correct"]],
        "missing": [r for r in details if not r["evaluated"]],
        "details": details,
    }
    if extra:
        report.update(extra)
    return report


def _fmt_ratio(value: float | None) -> str:
    return "—" if value is None else f"{100 * value:.1f}%"


def _fmt_ci(low: float | None, high: float | None) -> str:
    if low is None or high is None:
        return "—"
    return f"{100 * low:.1f}–{100 * high:.1f}%"


def _fmt_conf(value: Any) -> str:
    if value is None:
        return "—"
    try:
        return f"{float(value):.2f}"
    except (TypeError, ValueError):
        return "—"


def _fmt_offset(row: dict[str, Any]) -> str:
    start, end = row.get("book_start"), row.get("book_end")
    if start is None or end is None:
        return "—"
    return f"{start}–{end}"


def _method_stats(
    details: Sequence[dict[str, Any]],
) -> list[tuple[str, int, int, float | None]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in details:
        if row.get("evaluated"):
            grouped[str(row.get("method") or "sem método")].append(row)
    result = []
    for method, rows in grouped.items():
        confidences = [
            float(row["confidence"])
            for row in rows
            if isinstance(row.get("confidence"), (int, float))
        ]
        result.append((
            method,
            len(rows),
            sum(1 for row in rows if row.get("correct")),
            sum(confidences) / len(confidences) if confidences else None,
        ))
    return sorted(result, key=lambda item: (-item[1], item[0]))


def render_markdown(report: dict[str, Any]) -> str:
    s = report["summary"]
    lines = [
        f"# {report['title']}",
        "",
        f"- Modo: `{report['mode']}`",
        f"- Gerado: {report['generated_at']}",
        f"- Casos no ouro: {s['gold_total']} | avaliáveis: {s['scoreable']} | "
        f"avaliados: {s['evaluated']} | excluídos: {s['excluded']}",
        f"- Censo de mudanças: {s.get('seed_cases', '—')} | "
        f"amostra de falas não mudadas: {s.get('sample_cases', 0)} | "
        f"estimador: `{s.get('estimator', 'unweighted')}`",
        f"- População ponderada: {s.get('weighted_population', 0):.1f} | "
        f"peso avaliado: {s.get('weighted_total', 0):.1f}",
        "",
        "## Resumo",
        "",
        "| Métrica | Valor |",
        "|---|---:|",
        f"| Acurácia global estimada (ponderada) | "
        f"**{_fmt_ratio(s.get('weighted_accuracy'))}** "
        f"(IC95 {_fmt_ci(s.get('ci95_low'), s.get('ci95_high'))}) |",
        f"| Acurácia não ponderada (casos) | {_fmt_ratio(s['accuracy'])} "
        f"({s['correct']}/{s['evaluated']}) |",
        f"| Linha de base global (ponderada) | "
        f"{_fmt_ratio(s.get('weighted_baseline_accuracy'))} |",
        f"| Delta global | {_fmt_ratio(s.get('weighted_delta'))} |",
        f"| Cobertura | {_fmt_ratio(s['coverage'])} |",
        f"| Cobertura ponderada | {_fmt_ratio(s.get('weighted_coverage'))} |",
        f"| Sobreposições (baseline ≠ narrador) | "
        f"{_fmt_ratio(s['override_precision'])} "
        f"({s['override_correct']}/{s['override_total']}) |",
        f"| A partir do narrador | "
        f"{_fmt_ratio(s['from_narrator_accuracy'])} "
        f"({s['from_narrator_correct']}/{s['from_narrator_total']}) |",
        f"| Narração apanhada como fala | {s['narration_leak']}/{s['narration_total']} "
        f"({_fmt_ratio(s['narration_leak_rate'])}) |",
        f"| Mudanças feitas | {_fmt_ratio(s['changed_precision'])} "
        f"({s['changed_correct']}/{s['changed_total']}) |",
        "",
        "> A acurácia global é uma **estimativa ponderada**: o censo cobre as "
        "mudanças da Fase 3 e a amostra cobre falas não mudadas. O IC95 é "
        "aproximado e não substitui um desenho amostral completo. Ver o README "
        "do conjunto de ouro.",
        "",
        "## Por livro",
        "",
        "| Livro | Avaliados | Amostra | Acurácia global | Baseline global |",
        "|---|---:|---:|---:|---:|",
    ]
    methods = _method_stats(report.get("details", []))
    if methods:
        lines += [
            "",
            "## Métodos de atribuição",
            "",
            "| Método | Casos | Acertos | Confiança média |",
            "|---|---:|---:|---:|",
        ]
        for method, count, correct, confidence in methods:
            lines.append(
                f"| {method} | {count} | {correct} | "
                f"{_fmt_conf(confidence)} |"
            )
        lines += [
            "",
            "> `mantido` = o falante não foi alterado; `—` = proveniência "
            "não disponível. Capítulo e offsets são calculados sobre o texto "
            "extraído e não alteram a atribuição.",
        ]

    for name, book in report.get("by_book", {}).items():
        lines.append(
            f"| {name} | {book['evaluated']} | {book.get('sample_cases', 0)} | "
            f"{_fmt_ratio(book.get('weighted_accuracy'))} | "
            f"{_fmt_ratio(book.get('weighted_baseline_accuracy'))} |"
        )
    lines += [
        "",
        "## Por categoria",
        "",
        "| Categoria | Avaliados | Amostra | Acurácia global | Baseline global |",
        "|---|---:|---:|---:|---:|",
    ]
    for name, cat in report.get("by_category", {}).items():
        lines.append(
            f"| {name} | {cat['evaluated']} | {cat.get('sample_cases', 0)} | "
            f"{_fmt_ratio(cat.get('weighted_accuracy'))} | "
            f"{_fmt_ratio(cat.get('weighted_baseline_accuracy'))} |"
        )

    if report.get("by_split"):
        lines += [
            "",
            "## Por split",
            "",
            "| Split | Casos | Amostra | Acurácia global | Baseline global |",
            "|---|---:|---:|---:|---:|",
        ]
        for name, split in report["by_split"].items():
            lines.append(
                f"| {name} | {split['evaluated']} | {split.get('sample_cases', 0)} | "
                f"{_fmt_ratio(split.get('weighted_accuracy'))} | "
                f"{_fmt_ratio(split.get('weighted_baseline_accuracy'))} |"
            )

    if report.get("errors"):
        lines += [
            "",
            "## Erros",
            "",
            "| Caso | Cap. | Par. | Off. livro | Categoria | Antes | Esperado | Previsto | Método | Conf. |",
            "|---|---:|---:|---:|---|---|---|---|---|---:|",
        ]
        for row in report["errors"][:60]:
            chapter = row.get("chapter_index")
            chapter_text = "—" if chapter is None else str(chapter)
            lines.append(
                f"| `{row['id']}` | {chapter_text} | {row['paragraph']} | "
                f"{_fmt_offset(row)} | {row['category']} | "
                f"`{row['baseline']}` | `{row['expected']}` | "
                f"`{row['predicted']}` | {row.get('method') or '—'} | "
                f"{_fmt_conf(row.get('confidence'))} |"
            )
        if len(report["errors"]) > 60:
            lines.append(f"\n… e mais {len(report['errors']) - 60} erros no JSON.")

    if report.get("missing"):
        lines += [
            "",
            f"## Sem previsão ({len(report['missing'])})",
            "",
            "Estes casos são avaliáveis, mas o replay não produziu previsão "
            "(por exemplo, segmento em falta). Não entram na acurácia.",
        ]

    if report.get("excluded_by_category"):
        lines += [
            "",
            "## Excluídos",
            "",
        ]
        for name, count in report["excluded_by_category"].items():
            lines.append(f"- {name}: {count}")

    if report.get("book_errors"):
        lines += ["", "## Erros de replay", ""]
        for error in report["book_errors"]:
            lines.append(f"- {error}")

    return "\n".join(lines) + "\n"


def _filter_gold(
    gold: dict[str, Any],
    books: Iterable[str] | None,
    limit: int | None,
) -> dict[str, Any]:
    work = copy.deepcopy(gold)
    selected = set(books or [])
    if selected:
        unknown = selected - set(work.get("books", {}))
        if unknown:
            raise SystemExit(f"Livros desconhecidos: {', '.join(sorted(unknown))}")
        work["cases"] = [c for c in work["cases"] if c.get("book") in selected]
    if limit:
        grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for case in work["cases"]:
            grouped[case["book"]].append(case)
        work["cases"] = [
            case
            for book in grouped
            for case in grouped[book][:limit]
        ]
    return work


def _load_book(book: str, meta: dict[str, Any]) -> tuple[dict[str, Any], str]:
    analysis_path = _abs(meta["analysis"])
    book_path = _abs(meta["book_file"])
    if not analysis_path.is_file():
        raise FileNotFoundError(f"Análise em falta para {book}: {analysis_path}")
    if not book_path.is_file():
        raise FileNotFoundError(f"Livro em falta para {book}: {book_path}")
    data = json.loads(analysis_path.read_text(encoding="utf-8"))
    text = extract_text(str(book_path))
    return data, text


def replay_deterministic(
    gold: dict[str, Any],
    *,
    books: Iterable[str] | None = None,
    limit: int | None = None,
    book_loader: Callable[[str, dict[str, Any]], tuple[dict[str, Any], str]] | None = None,
    allow_missing_books: bool = False,
    log_fn: Callable[[str], None] = print,
) -> dict[str, Any]:
    """Replay de attribute_dialogue, sem Fase 3 e sem Ollama."""
    work = _filter_gold(gold, books, limit)
    loader = book_loader or _load_book
    predictions: dict[str, str | None] = {}
    case_meta: dict[str, dict[str, Any]] = {}
    book_errors: list[str] = []

    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for case in work["cases"]:
        if case.get("scoreable"):
            grouped[case["book"]].append(case)

    for book, cases in grouped.items():
        meta = work["books"][book]
        try:
            data, text = loader(book, meta)
        except (FileNotFoundError, OSError) as exc:
            if not allow_missing_books:
                raise
            book_errors.append(str(exc))
            log_fn(f"  ⚠️ {book}: {exc}")
            continue

        segments = [dict(seg) for seg in data.get("segments", [])]
        characters = copy.deepcopy(data.get("characters") or {})
        aliases = copy.deepcopy(data.get("aliases") or {})
        attribute_dialogue(segments, text, characters, aliases)
        case_meta.update(_build_case_meta(text, cases, segments))

        for case in cases:
            idx = case.get("segment_index")
            if isinstance(idx, int) and 0 <= idx < len(segments):
                predictions[case["id"]] = (
                    str(segments[idx].get("character_id") or NARRATOR)
                )
            else:
                predictions[case["id"]] = None
        book_predictions = sum(
            1 for case in cases if predictions.get(case["id"]) is not None
        )
        log_fn(
            f"  {book}: {len(cases)} caso(s) | "
            f"{len(segments)} segmentos | "
            f"{book_predictions} previsões"
        )

    return score_cases(
        work,
        predictions,
        title="Replay determinístico (sem Fase 3)",
        mode="deterministic",
        extra={"book_errors": book_errors},
        case_meta=case_meta,
    )


def replay_phase3(
    gold: dict[str, Any],
    *,
    model: str = "gemma4:26b",
    ollama_url: str = "http://127.0.0.1:11434",
    radius: int = 50,
    num_ctx: int = 16384,
    timeout: int = 600,
    books: Iterable[str] | None = None,
    limit: int | None = None,
    book_loader: Callable[[str, dict[str, Any]], tuple[dict[str, Any], str]] | None = None,
    allow_missing_books: bool = False,
    log_fn: Callable[[str], None] = print,
) -> dict[str, Any]:
    """Replay do pipeline real: attribute_dialogue + attribute_with_context.

    Este modo chama o Ollama e pode demorar dezenas de minutos. Para CI e para
    avaliar previsões já gravadas, usar --mode deterministic ou predictions.
    """
    if not model:
        raise SystemExit("--mode phase3 exige --model")

    work = _filter_gold(gold, books, limit)
    loader = book_loader or _load_book
    predictions: dict[str, str | None] = {}
    case_meta: dict[str, dict[str, Any]] = {}
    book_errors: list[str] = []
    phase_stats: dict[str, Any] = {}

    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for case in work["cases"]:
        if case.get("scoreable"):
            grouped[case["book"]].append(case)

    for book, cases in grouped.items():
        meta = work["books"][book]
        try:
            data, text = loader(book, meta)
        except (FileNotFoundError, OSError) as exc:
            if not allow_missing_books:
                raise
            book_errors.append(str(exc))
            log_fn(f"  ⚠️ {book}: {exc}")
            continue

        segments = [dict(seg) for seg in data.get("segments", [])]
        characters = copy.deepcopy(data.get("characters") or {})
        aliases = copy.deepcopy(data.get("aliases") or {})
        attribute_dialogue(segments, text, characters, aliases)

        try:
            stats = ca.attribute_with_context(
                segments,
                text,
                characters,
                aliases,
                ollama_url=ollama_url,
                model_name=model,
                radius=radius,
                num_ctx=num_ctx,
                timeout=timeout,
                log_fn=log_fn,
            )
            phase_stats[book] = stats.__dict__
        except Exception as exc:  # noqa: BLE001 — reportar e manter determinístico
            book_errors.append(f"{book}: Fase 3 falhou: {exc}")
            log_fn(f"  ⚠️ {book}: Fase 3 falhou: {exc}")
        case_meta.update(_build_case_meta(text, cases, segments))

        for case in cases:
            idx = case.get("segment_index")
            if isinstance(idx, int) and 0 <= idx < len(segments):
                predictions[case["id"]] = (
                    str(segments[idx].get("character_id") or NARRATOR)
                )
            else:
                predictions[case["id"]] = None
        log_fn(f"  {book}: {len(cases)} caso(s) avaliado(s)")

    return score_cases(
        work,
        predictions,
        title="Replay do pipeline (determinístico + Fase 3)",
        mode="phase3",
        extra={"book_errors": book_errors, "phase3_stats": phase_stats},
        case_meta=case_meta,
    )


def main() -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(encoding="utf-8", errors="replace")
            except (OSError, ValueError):
                pass

    ap = argparse.ArgumentParser(description="Avalia a atribuição de falas.")
    ap.add_argument("--gold", default=str(DEFAULT_GOLD))
    ap.add_argument(
        "--mode",
        choices=("deterministic", "phase3", "predictions"),
        default="deterministic",
    )
    ap.add_argument("--predictions", help="JSON de previsões para --mode predictions")
    ap.add_argument("--books", help="lista separada por vírgulas: contando,palavras,homem")
    ap.add_argument("--limit", type=int, default=None,
                    help="máximo de casos por livro (smoke test)")
    ap.add_argument("--model", default="gemma4:26b")
    ap.add_argument("--url", default="http://127.0.0.1:11434")
    ap.add_argument("--radius", type=int, default=50)
    ap.add_argument("--num-ctx", type=int, default=16384)
    ap.add_argument("--timeout", type=int, default=600)
    ap.add_argument("--json", dest="json_path")
    ap.add_argument("--md", dest="md_path")
    ap.add_argument("--allow-missing-books", action="store_true")
    ap.add_argument("--skip-prompt-check", action="store_true")
    args = ap.parse_args()

    gold = load_gold(args.gold)
    current = prompt_fingerprint()
    if not args.skip_prompt_check and gold.get("prompt_sha256") != current:
        raise SystemExit(
            "O prompt 1–10 mudou desde que o conjunto de ouro foi gerado.\n"
            f"  ouro:   {gold.get('prompt_sha256')}\n"
            f"  atual:  {current}\n"
            "Se a mudança foi intencional, regenera o ouro ou usa "
            "--skip-prompt-check (os labels podem ter deixado de ser comparáveis)."
        )

    books = [b.strip() for b in args.books.split(",") if b.strip()] if args.books else None
    if args.mode == "predictions":
        if not args.predictions:
            raise SystemExit("--mode predictions exige --predictions")
        predictions = load_predictions(args.predictions)
        report = score_cases(
            _filter_gold(gold, books, args.limit),
            predictions,
            title="Previsões offline",
            mode="predictions",
        )
    elif args.mode == "deterministic":
        report = replay_deterministic(
            gold,
            books=books,
            limit=args.limit,
            allow_missing_books=args.allow_missing_books,
        )
    else:
        report = replay_phase3(
            gold,
            model=args.model,
            ollama_url=args.url,
            radius=args.radius,
            num_ctx=args.num_ctx,
            timeout=args.timeout,
            books=books,
            limit=args.limit,
            allow_missing_books=args.allow_missing_books,
        )

    markdown = render_markdown(report)
    if args.json_path:
        path = Path(args.json_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(report, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        print(f"JSON: {path}")
    if args.md_path:
        path = Path(args.md_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(markdown, encoding="utf-8")
        print(f"Markdown: {path}")
    print(markdown)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
