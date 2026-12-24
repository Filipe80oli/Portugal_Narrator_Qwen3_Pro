#!/usr/bin/env python3
# tools/amostrar_atribuicao.py
# ─── Amostra estratificada de falas para o conjunto de ouro ──────────────────
# Funciona com qualquer `.analysis.json` que tenha `segments`, `characters` e
# `aliases`. Não assume nomes, elenco nem número de livros.
#
# A amostra é escolhida dentro de estratos formados por:
#   scope          speech (dialogue/dialogue_tag/thought) ou narration/letter
#   tagged         tag de diálogo reconhecida no próprio segmento
#   baseline_group narrator ou personagem
#
# Cada caso leva `population_size` e `sample_weight` (N_h / n_h), para que o
# harness possa estimar a acurácia global sem tratar a amostra como se fosse
# um censo.
#
# O ficheiro produzido é uma REVISÃO: `expected_id` fica vazio e
# `annotation.status` fica "pending". Só depois de anotado manualmente é que
# deve ser copiado para `samples/<book>.json` (sem o sufixo .review.json).
#
# Uso:
#   python tools/amostrar_atribuicao.py \
#     --analysis "analyses/Livro.analysis.json" --book-id livro \
#     --out evaluation/attribution_gold/samples/livro.review.json \
#     --md evaluation/attribution_gold/samples/livro.review.md \
#     --sample-size 12 --seed 20261108
#
#   # repetir para cada livro que se queira incluir no ouro

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.speaker_attribution import (  # noqa: E402
    _norm,
    is_non_story_paragraph,
    tag_name,
)

DEFAULT_GOLD = ROOT / "evaluation/attribution_gold/gold.json"
SPEECH_TYPES = {"dialogue", "dialogue_tag", "thought"}
NARRATION_TYPES = {"narration", "letter"}


def _load_json(path: str | Path) -> dict[str, Any]:
    p = Path(path)
    if not p.is_absolute():
        p = ROOT / p
    return json.loads(p.read_text(encoding="utf-8"))


def _sha1(text: str) -> str:
    return hashlib.sha1((text or "").encode("utf-8")).hexdigest()


def _display(characters: dict[str, Any], cid: str | None) -> str:
    if not cid:
        return ""
    data = characters.get(cid)
    if isinstance(data, dict):
        return str(data.get("name") or cid)
    return str(data or cid)


def _scope(seg: dict[str, Any]) -> str | None:
    kind = str(seg.get("type") or "").strip().lower()
    if kind in SPEECH_TYPES:
        return "speech"
    if kind in NARRATION_TYPES:
        return "narration"
    return None


def _is_gold_case(book: str, idx: int, gold: dict[str, Any] | None) -> bool:
    if not gold:
        return False
    return any(
        case.get("book") == book
        and case.get("segment_index") == idx
        for case in gold.get("cases") or []
    )


def _candidate_rows(
    book: str,
    analysis: dict[str, Any],
    gold: dict[str, Any] | None,
    scope_filter: str,
) -> list[dict[str, Any]]:
    characters = analysis.get("characters") or {}
    rows: list[dict[str, Any]] = []
    for idx, seg in enumerate(analysis.get("segments") or []):
        if not isinstance(seg, dict):
            continue
        text = str(seg.get("text") or "").strip()
        if not text or len(_norm(text)) < 2:
            continue
        if is_non_story_paragraph(text):
            continue
        scope = _scope(seg)
        if not scope or (scope_filter != "all" and scope != scope_filter):
            continue
        if _is_gold_case(book, idx, gold):
            continue
        cid = str(seg.get("character_id") or "narrator")
        tagged = scope == "speech" and (
            bool(tag_name(text))
            or str(seg.get("type") or "").lower() == "dialogue_tag"
        )
        baseline_group = "narrator" if cid == "narrator" else "character"
        stratum = f"{scope}|{'tagged' if tagged else 'untagged'}|{baseline_group}"
        rows.append({
            "id": f"{book}-s{idx:05d}",
            "book": book,
            "segment_index": idx,
            "text": text,
            "text_sha1": _sha1(text),
            "baseline_id": cid,
            "baseline_label": _display(characters, cid),
            "scope": scope,
            "tagged": tagged,
            "stratum": stratum,
            "character_label": _display(characters, cid),
            "type": seg.get("type"),
            "tag": tag_name(text) or "",
            "context_before": [],
            "context_after": [],
        })
    return rows


def _context(analysis: dict[str, Any], rows: list[dict[str, Any]],
             around: int) -> None:
    segments = analysis.get("segments") or []
    for row in rows:
        idx = int(row["segment_index"])
        for label, indices in (
            ("context_before", range(max(0, idx - around), idx)),
            ("context_after", range(idx + 1, min(len(segments), idx + around + 1))),
        ):
            pieces = []
            for j in indices:
                seg = segments[j]
                if not isinstance(seg, dict):
                    continue
                text = str(seg.get("text") or "").strip()
                if not text or is_non_story_paragraph(text):
                    continue
                pieces.append({
                    "index": j,
                    "type": seg.get("type"),
                    "character_id": seg.get("character_id") or "narrator",
                    "text": " ".join(text.split())[:320],
                })
            row[label] = pieces


def _allocate(strata: dict[str, int], sample_size: int) -> dict[str, int]:
    """Alocação estratificada: 1 por estrato e o resto proporcional."""
    present = {name: n for name, n in strata.items() if n > 0}
    if not present:
        return {}
    target = min(sample_size, sum(present.values()))
    alloc = {name: 1 for name in present}
    if target <= len(alloc):
        # Amostra muito pequena: fica com os estratos maiores, de forma
        # determinística; o peso continua a corrigir a representação.
        return dict(sorted(alloc.items(), key=lambda kv: (-present[kv[0]], kv[0]))[:target])
    remaining = target - len(alloc)
    exact = {
        name: remaining * n / sum(present.values())
        for name, n in present.items()
    }
    for name in present:
        extra = int(exact[name])
        alloc[name] += extra
        remaining -= extra
    for name, _ in sorted(
        exact.items(), key=lambda kv: (-(kv[1] - int(kv[1])), kv[0])
    ):
        if remaining <= 0:
            break
        if alloc[name] < present[name]:
            alloc[name] += 1
            remaining -= 1
    return {name: min(alloc[name], present[name]) for name in present}


def build_review(
    analysis: dict[str, Any],
    *,
    book_id: str,
    sample_size: int,
    seed: int,
    gold: dict[str, Any] | None,
    scope_filter: str = "all",
    around: int = 3,
    analysis_path: str | Path | None = None,
) -> dict[str, Any]:
    rows = _candidate_rows(book_id, analysis, gold, scope_filter)
    by_stratum: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_stratum[row["stratum"]].append(row)
    alloc = _allocate({name: len(items) for name, items in by_stratum.items()},
                      sample_size)

    rng = random.Random(seed)
    selected: list[dict[str, Any]] = []
    strata: dict[str, dict[str, Any]] = {}
    for name in sorted(by_stratum):
        population = by_stratum[name]
        n = alloc.get(name, 0)
        strata[name] = {
            "population": len(population),
            "sample_size": n,
            "sample_weight": (len(population) / n) if n else None,
        }
        if not n:
            continue
        picked = rng.sample(population, n)
        for row in picked:
            row["population_size"] = len(population)
            row["sample_weight"] = len(population) / n
            row["stratum_sample_size"] = n
            row["expected_id"] = None
            row["expected_label"] = ""
            row["accepted_ids"] = []
            row["scoreable"] = None
            row["category"] = "nao_mudado"
            row["source"] = f"amostra estratificada: {book_id}"
            row["split"] = "global_sample"
            row["annotation"] = {
                "status": "pending",
                "evidence": "",
                "confidence": "",
            }
            selected.append(row)
    _context(analysis, selected, around)
    selected.sort(key=lambda r: int(r["segment_index"]))

    characters = analysis.get("characters") or {}
    return {
        "schema_version": 1,
        "kind": "attribution_sample_review",
        "book": book_id,
        "book_meta": {
            "title": analysis.get("title") or "",
            "author": analysis.get("author") or "",
            "analysis": str(analysis_path or ""),
            "book_file": analysis.get("book_file") or "",
        },
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "selection": {
            "seed": seed,
            "sample_size": sample_size,
            "scope": scope_filter,
            "context_segments": around,
            "gold_exclusion": bool(gold),
            "strata": len(strata),
            "sampled": len(selected),
            "eligible": len(rows),
        },
        "characters": {
            cid: _display(characters, cid)
            for cid in characters
            if cid != "narrator"
        },
        "strata": strata,
        "cases": selected,
    }


def render_markdown(review: dict[str, Any]) -> str:
    sel = review["selection"]
    lines = [
        f"# Revisão da amostra — {review['book']}",
        "",
        f"- Semente: {sel['seed']}",
        f"- Elegíveis: {sel['eligible']} | amostrados: {sel['sampled']}",
        f"- Estratos: {sel['strata']} | contexto: ±{sel['context_segments']} segmentos",
        "",
        "Preencher `expected_id` em cada caso. Usar `narrator` para narração.",
        "Se houver mais de uma leitura defensável, preencher `accepted_ids`.",
        "Se o caso não for anotável, marcar `scoreable: false` e explicar em",
        "`annotation.evidence`.",
        "",
        "## Casos",
        "",
        "| Caso | Seg. | Estrato | Baseline | Tag | Texto |",
        "|---|---:|---|---|---|---|",
    ]
    for case in review["cases"]:
        text = " ".join(case["text"].split())
        if len(text) > 150:
            text = text[:147] + "…"
        tag = case.get("tag") or "—"
        lines.append(
            f"| `{case['id']}` | {case['segment_index']} | "
            f"{case['stratum']} | `{case['baseline_id']}` | `{tag}` | {text} |"
        )
    lines += ["", "## Contexto", ""]
    for case in review["cases"]:
        lines += [
            f"### `{case['id']}` — seg. {case['segment_index']}",
            "",
            f"**Texto:** {case['text']}",
            "",
            f"**Tag:** `{case.get('tag') or '—'}` | "
            f"**baseline:** `{case['baseline_id']}`",
            "",
            "**Antes:**",
        ]
        for ctx in case.get("context_before") or []:
            lines.append(f"- `{ctx['index']}` ({ctx['type']}, `{ctx['character_id']}`): {ctx['text']}")
        lines.append("")
        lines.append("**Depois:**")
        for ctx in case.get("context_after") or []:
            lines.append(f"- `{ctx['index']}` ({ctx['type']}, `{ctx['character_id']}`): {ctx['text']}")
        lines.append("")
    return "\n".join(lines) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser(description="Amostra estratificada para o ouro.")
    ap.add_argument("--analysis", required=True)
    ap.add_argument("--book-id", default="")
    ap.add_argument("--out", required=True)
    ap.add_argument("--md", default="")
    ap.add_argument("--gold", default=str(DEFAULT_GOLD),
                    help="ouro existente para excluir casos já anotados")
    ap.add_argument("--no-gold", action="store_true")
    ap.add_argument("--sample-size", type=int, default=12)
    ap.add_argument("--seed", type=int, default=20261108)
    ap.add_argument("--scope", choices=("all", "speech", "narration"), default="all")
    ap.add_argument("--context", type=int, default=3)
    args = ap.parse_args()

    analysis_path = Path(args.analysis)
    if not analysis_path.is_absolute():
        analysis_path = ROOT / analysis_path
    if not analysis_path.is_file():
        raise SystemExit(f"Análise em falta: {analysis_path}")
    analysis = _load_json(analysis_path)
    book_id = args.book_id or analysis_path.name.replace(".analysis.json", "")
    gold = None
    if not args.no_gold and Path(args.gold).is_file():
        gold = _load_json(args.gold)

    review = build_review(
        analysis,
        book_id=book_id,
        sample_size=args.sample_size,
        seed=args.seed,
        gold=gold,
        scope_filter=args.scope,
        around=args.context,
        analysis_path=analysis_path,
    )
    if not review["cases"]:
        raise SystemExit("Nenhum caso elegível para amostrar.")

    out = Path(args.out)
    if not out.is_absolute():
        out = ROOT / out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(review, ensure_ascii=False, indent=2) + "\n",
                   encoding="utf-8")
    print(f"Revisão: {out}")
    print(f"  {review['selection']['sampled']} casos, "
          f"{review['selection']['strata']} estratos, "
          f"{review['selection']['eligible']} elegíveis")
    for name, info in sorted(review["strata"].items()):
        print(f"  {name}: N={info['population']} n={info['sample_size']} "
              f"peso={info['sample_weight']:.2f}")

    if args.md:
        md = Path(args.md)
        if not md.is_absolute():
            md = ROOT / md
        md.parent.mkdir(parents=True, exist_ok=True)
        md.write_text(render_markdown(review), encoding="utf-8")
        print(f"Markdown: {md}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
