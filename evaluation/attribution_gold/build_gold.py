#!/usr/bin/env python3
# evaluation/attribution_gold/build_gold.py
# ─── Conjunto de ouro da atribuição de falas ─────────────────────────────────
# Gera gold.json a partir das mudanças da Fase 3 já auditadas manualmente em
# installer/build/fase3_auditoria_3livros.md.
#
# Regras:
#   - 302 mudanças do "Contando Milagres" + 171 d'As Palavras + 10 do
#     "O Homem do Colorado" = 483 casos.
#   - 32 erros da auditoria são corrigidos para o falante certo.
#   - 3 casos de narração ficam com expected_id="narrator".
#   - 8 diálogos imaginados (par. 2657–2670) ficam fora da acurácia.
#   - 3 erros cujo falante correto não existe no elenco ficam fora da acurácia
#     como cast_gap (pai de Jasper ×2 e jovem de camiseta de luta).
#
# Não chama o Ollama. Não escreve em analyses/. Não altera o prompt 1–10;
# apenas guarda a impressão digital desse prompt para detetar alterações.

from __future__ import annotations

import hashlib
import json
import sys
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.contextual_attribution import _build_prompt  # noqa: E402
from core.speaker_attribution import _norm  # noqa: E402

OUT = Path(__file__).with_name("gold.json")
MANIFEST = Path(__file__).with_name("books.json")
SAMPLES_DIR = Path(__file__).with_name("samples")

SEGMENT_ROLES = {"speech", "pure_tag", "mixed_tag_speech", "narration"}

TAG_POLICY = {
    "version": 1,
    "description": (
        "Tag pura e narração pertencem à voz narrativa; só a parte falada "
        "de uma tag+fala pertence ao falante. O referente da tag fica em "
        "tag_speaker_id e não altera a voz."
    ),
    "pure_tag_expected": "narrative_voice",
    "mixed_tag_speech_expected": "speech_speaker",
    "narrative_voice_default": "narrator",
    "segment_roles": sorted(SEGMENT_ROLES),
}

# Fallback para quem tiver uma cópia antiga sem books.json. O manifesto é a
# fonte de verdade para acrescentar livros: qualquer .analysis.json serve.
DEFAULT_BOOKS: dict[str, dict[str, Any]] = {
    "contando": {
        "title": "Contando Milagres",
        "author": "Nicholas Sparks",
        "report": "installer/build/fase3_contando.json",
        "analysis": "analyses/Contando Milagres - Nicholas Sparks.analysis.json",
        "book_file": (
            "D:/CalibreLivros/Nicholas Sparks/Contando Milagres (25362)/"
            "Contando Milagres - Nicholas Sparks.epub"
        ),
    },
    "palavras": {
        "title": "As Palavras Que Nunca TE Direi",
        "author": "Nicholas Sparks",
        "report": "installer/build/fase3_palavras.json",
        "analysis": (
            "analyses/As Palavras Que Nunca TE Direi - Nicholas Sparks.analysis.json"
        ),
        "book_file": (
            "D:/CalibreLivros/Nicholas Sparks/As Palavras Que Nunca TE Direi (1713)/"
            "As Palavras Que Nunca TE Direi - Nicholas Sparks.epub"
        ),
    },
    "homem": {
        "title": "O Homem Do Colorado",
        "author": "Stephen King",
        "report": "installer/build/fase3_comparacao.json",
        "analysis": "analyses/O Homem Do Colorado - Stephen King.analysis.json",
        "book_file": (
            "D:/CalibreLivros/Stephen King/O Homem Do Colorado (44246)/"
            "O Homem Do Colorado - Stephen King.epub"
        ),
    },
}


def load_books() -> dict[str, dict[str, Any]]:
    if not MANIFEST.is_file():
        return DEFAULT_BOOKS
    data = json.loads(MANIFEST.read_text(encoding="utf-8"))
    if data.get("schema_version") != 1 or not isinstance(data.get("books"), dict):
        raise SystemExit(f"Manifesto inválido: {MANIFEST}")
    return data["books"]

# Nomes usados na auditoria → IDs do elenco. Não usar resolução automática para
# "pai de Jasper": o índice atual resolve-o (mal) para jovem_jasper.
LABEL_IDS: dict[str, dict[str, str]] = {
    "contando": {
        "Mitch": "mitch",
        "Jasper": "jovem_jasper",
        "Jovem Jasper": "jovem_jasper",
        "Jovem com Covinha": "jovem_covinha",
        "Kaitlyn": "kaitlyn_cooper",
        "Josh": "josh_littleton",
        "Nell Baker": "nell_baker",
        "Tanner": "tanner_hughes",
        "Casey": "casey",
        "Investigador": "investigador",
        "Charlie Donley": "donley",
        "Jovem Mulher Cabelos Loiros": "jovem_mulher_cabelos_loiros",
        "Jovem Motorista Tatuado": "jovem_motorista_tatuado",
        "narração": "narrator",
    },
    "palavras": {
        "Theresa Osborne": "theresa_osborne",
        "Garrett": "garrett",
        "Jeb Blake": "jeb_blake",
        "Brian": "brian",
        "Deanna": "deanna",
        "narração": "narrator",
    },
    "homem": {},
}


@dataclass(frozen=True)
class Correction:
    book: str
    paragraph: int
    prefix: str
    expected: str | None
    category: str
    note: str
    accepted: tuple[str, ...] = ()
    segment_index: int | None = None


# Correções explícitas por segmento, independentes dos relatórios locais
# (installer/build/*.json estão no .gitignore e podem ter outra anotação).
# Cada entrada fixa o parágrafo, o texto e o falante esperados.
SEGMENT_CORRECTIONS: tuple[Correction, ...] = (
    Correction(
        "palavras", 1797, "Não", "Garrett", "correto",
        "Segmento 2314 pertence ao par. 1797 (\u201c\u2014 Não \u2014 disse ele\u201d, "
        "Garrett). A anotação antiga apontava para o par. 1723 (Theresa).",
        segment_index=2314,
    ),
)

# 30 entradas que cobrem as 32 falas erradas da auditoria. "Faz mesmo" cobre as
# duas falas do par. 1831; "É sobre o Garrett" e "Sei que é pedir muito" cobrem
# as duas do par. 3655.
CORRECTIONS: tuple[Correction, ...] = (
    # ── Contando Milagres ────────────────────────────────────────────────
    Correction("contando", 674, "Insetos?", "Mitch", "personagem_secundaria",
               "Auditoria: Jovem com Covinha → Mitch."),
    Correction("contando", 677, "Acho que pizza provavelmente é melhor", "Mitch",
               "personagem_secundaria", "Auditoria: Jovem com Covinha → Mitch."),
    Correction("contando", 678, "Hum", "Jasper", "ambigua",
               "Auditoria aceita Jasper ou Mitch; ambos contam como acerto.",
               accepted=("Jasper", "Mitch")),
    Correction("contando", 743, "Mateus capítulo 19", None, "cast_gap",
               "O pai de Jasper não existe no elenco; erro de descoberta, "
               "excluído da acurácia de atribuição."),
    Correction("contando", 746, "Marcos capítulo 9", None, "cast_gap",
               "O pai de Jasper não existe no elenco; erro de descoberta, "
               "excluído da acurácia de atribuição."),
    Correction("contando", 800, "Ele está bem.", "Jasper", "presenca",
               "Auditoria: Jovem com Covinha → Jasper."),
    Correction("contando", 851, "Pare de criar problemas", None, "cast_gap",
               "O jovem de camiseta de luta não existe no elenco; erro de "
               "descoberta, excluído da acurácia de atribuição."),
    Correction("contando", 1417, "Eu gostaria de falar com Anne ou Clyde Littleton.",
               "Jasper", "presenca", "Auditoria: Jovem com Covinha → Jasper."),
    Correction("contando", 1663, "Não, eu não me importo", "Tanner",
               "mesmo_paragrafo",
               "Regra do mesmo parágrafo: a segunda fala continua Tanner."),
    Correction("contando", 1782, "Eu trouxe Jenga", "Tanner", "mesmo_paragrafo",
               "Regra do mesmo parágrafo: Casey/Mitch não podem dividir sem tag."),
    Correction("contando", 1782, "Caso vocês queiram jogar depois do jantar.",
               "Tanner", "mesmo_paragrafo",
               "Regra do mesmo parágrafo: a segunda fala continua Tanner."),
    Correction("contando", 1964, "Como podem não vender mapas?", "Jasper",
               "presenca", "Auditoria: Jovem Motorista Tatuado → Jasper."),
    Correction("contando", 1979, "Acho que devemos descansar os olhos", "Jasper",
               "presenca", "Auditoria: Arlo (o cão) → Jasper."),
    Correction("contando", 2135, "Avisar o quê?", "Kaitlyn", "turno",
               "Auditoria: Casey → Kaitlyn."),
    Correction("contando", 2689, "Não sei.", "Josh", "turno",
               "Auditoria: Eric → Josh."),
    Correction("contando", 2691, "Não sei", "Josh", "turno",
               "Auditoria: Eric → Josh."),
    Correction("contando", 2700, "uma mulher chamada Nell Baker", "narração",
               "narracao", "Fragmento de narração, não fala."),
    Correction("contando", 2779, "Não saia andando por aí", "Jasper",
               "presenca", "Auditoria: Arlo (o cão) → Jasper."),
    Correction("contando", 3024, "Vamos dar uma olhada nele", "Kaitlyn",
               "presenca", "Auditoria: Mitch → Kaitlyn."),
    Correction("contando", 3075, "Houve relatos de algum acidente?", "Kaitlyn",
               "presenca", "Auditoria: Investigador → Kaitlyn."),
    Correction("contando", 3459, "o xerife tinha passado por lá", "narração",
               "narracao", "Fragmento de narração, não fala."),
    Correction("contando", 3652, "Você é a médica", "Kaitlyn", "presenca",
               "Auditoria: Jovem Mulher Cabelos Loiros → Kaitlyn."),
    # ── As Palavras Que Nunca TE Direi ───────────────────────────────────
    Correction("palavras", 207, "afinal de contas estava de férias", "narração",
               "narracao", "Fragmento de narração, não fala."),
    Correction("palavras", 1269, "A comida é ótima, apesar do aspeto.", "Garrett",
               "turno", "Auditoria: Theresa Osborne → Garrett."),
    Correction("palavras", 1649, "Garrett, sei que não tenho nada a ver com isso",
               "Theresa Osborne", "turno",
               "Auditoria: Garrett → Theresa Osborne."),
    Correction("palavras", 1831, "Faz mesmo", "Garrett", "turno",
               "Auditoria: as duas falas do par. 1831 são de Garrett."),
    Correction("palavras", 1936, "Eu gosto mesmo. Gosto tanto que me assusta",
               "Garrett", "turno", "Auditoria: Theresa Osborne → Garrett."),
    Correction("palavras", 3322, "Bem, não parece. É como se só estivesses",
               "Theresa Osborne", "turno",
               "Auditoria: Garrett → Theresa Osborne."),
    Correction("palavras", 3389, "Não sabias o quê?", "Garrett", "turno",
               "Auditoria: Theresa Osborne → Garrett."),
    Correction("palavras", 3655, "É sobre o Garrett", "Jeb Blake", "turno",
               "Auditoria: Theresa Osborne → Jeb Blake."),
    Correction("palavras", 3655, "Sei que é pedir muito", "Jeb Blake", "turno",
               "Auditoria: Theresa Osborne → Jeb Blake."),
)

# Falas imaginadas por Jasper (par. 2657–2670): a auditoria não tem ground
# truth verificável. Ficam no ficheiro para documentar a cobertura, mas não
# entram na acurácia.
EXCLUDED_RANGES: dict[str, tuple[tuple[int, int], ...]] = {
    "contando": ((2657, 2670),),
}


def prompt_fingerprint() -> str:
    """Impressão digital do prompt 1–10, calculada sem chamar o modelo."""
    sample = _build_prompt(
        "[[1]] — Olá.",
        {1: (0, [0])},
        ["Ana"],
        ["Bruno"],
        0,
        0,
        1,
    )
    return hashlib.sha256(sample.encode("utf-8")).hexdigest()


def _display(characters: dict[str, Any], cid: str | None) -> str:
    if not cid:
        return ""
    data = characters.get(cid)
    if isinstance(data, dict):
        return str(data.get("name") or cid)
    return str(data or cid)


def _resolve_label(book: str, label: str | None,
                   characters: dict[str, Any]) -> str | None:
    if not label:
        return None
    if label in ("narração", "narracao", "narrator", "narrador"):
        return "narrator"
    if label in characters:
        return label
    manual = LABEL_IDS.get(book, {}).get(label)
    if manual:
        return manual
    return None


def _text_key(text: str) -> str:
    return _norm(text or "")


def _is_excluded(book: str, paragraph: int) -> bool:
    return any(lo <= paragraph <= hi for lo, hi in EXCLUDED_RANGES.get(book, ()))


def _sample_cases(
    books_meta: dict[str, Any],
    seen_ids: set[str],
) -> list[dict[str, Any]]:
    """Carrega samples/<book>.json, já anotados, e valida contra a análise.

    O formato é deliberadamente genérico: qualquer livro pode ter um ficheiro
    de amostra, desde que o manifesto indique o .analysis.json. Os labels são
    IDs do elenco desse livro, nunca nomes fixos de um elenco conhecido.
    """
    if not SAMPLES_DIR.is_dir():
        return []

    cases: list[dict[str, Any]] = []
    for path in sorted(SAMPLES_DIR.glob("*.json")):
        if ".review" in path.name:
            continue
        sample = json.loads(path.read_text(encoding="utf-8"))
        if sample.get("kind") not in (None, "attribution_sample"):
            raise SystemExit(f"Tipo de amostra inválido em {path}: {sample.get('kind')}")
        book = str(sample.get("book") or "")
        if book not in books_meta:
            raise SystemExit(
                f"Amostra {path.name} refere o livro {book!r}, que não está em "
                f"{MANIFEST.name}."
            )
        analysis_path = ROOT / books_meta[book]["analysis"]
        analysis = json.loads(analysis_path.read_text(encoding="utf-8"))
        segments = analysis.get("segments") or []
        characters = analysis.get("characters") or {}

        for raw in sample.get("cases") or []:
            idx = int(raw["segment_index"])
            if not 0 <= idx < len(segments):
                raise SystemExit(f"Segmento inválido em {path.name}: {idx}")
            seg = segments[idx]
            text = str(seg.get("text") or "")
            expected_sha = str(raw.get("text_sha1") or "")
            actual_sha = hashlib.sha1(text.encode("utf-8")).hexdigest()
            if expected_sha and expected_sha != actual_sha:
                raise SystemExit(
                    f"Texto mudou em {path.name}, caso {raw.get('id')}: "
                    "reanota ou regenera a amostra."
                )

            expected = raw.get("expected_id")
            scoreable = raw.get("scoreable")
            if scoreable is None:
                scoreable = bool(expected)
            if scoreable:
                if not expected:
                    raise SystemExit(f"Caso anotável sem expected_id: {path.name} {raw.get('id')}")
                if expected != "narrator" and expected not in characters:
                    raise SystemExit(
                        f"expected_id {expected!r} não existe em {book}: "
                        f"{path.name} {raw.get('id')}"
                    )
            else:
                expected = None

            accepted = [str(x) for x in (raw.get("accepted_ids") or []) if x]
            if expected and expected not in accepted:
                accepted.append(expected)
            for cid in accepted:
                if cid != "narrator" and cid not in characters:
                    raise SystemExit(
                        f"accepted_id {cid!r} não existe em {book}: "
                        f"{path.name} {raw.get('id')}"
                    )

            segment_role = str(raw.get("segment_role") or "")
            if segment_role and segment_role not in SEGMENT_ROLES:
                raise SystemExit(
                    f"segment_role inválido em {path.name} {raw.get('id')}: "
                    f"{segment_role!r}"
                )
            tag_speaker = raw.get("tag_speaker_id")
            if tag_speaker is not None:
                tag_speaker = str(tag_speaker)
                if tag_speaker and tag_speaker != "narrator" and tag_speaker not in characters:
                    raise SystemExit(
                        f"tag_speaker_id {tag_speaker!r} não existe em {book}: "
                        f"{path.name} {raw.get('id')}"
                    )
                if not tag_speaker:
                    tag_speaker = None
            policy = sample.get("tag_policy") or {}
            narrative_voice = str(policy.get("narrative_voice") or "narrator")
            if narrative_voice != "narrator" and narrative_voice not in characters:
                raise SystemExit(
                    f"narrative_voice {narrative_voice!r} não existe em {book}: "
                    f"{path.name}"
                )
            if segment_role == "pure_tag" and expected != narrative_voice:
                raise SystemExit(
                    f"Tag pura deve usar a voz narrativa {narrative_voice!r}, "
                    f"não {expected!r}: {path.name} {raw.get('id')}"
                )
            if segment_role == "mixed_tag_speech" and tag_speaker and expected != tag_speaker:
                raise SystemExit(
                    f"Tag+fala deve usar o falante {tag_speaker!r}, "
                    f"não {expected!r}: {path.name} {raw.get('id')}"
                )

            population = int(raw.get("population_size") or 0)
            n = int(raw.get("stratum_sample_size") or 0)
            weight = float(raw.get("sample_weight") or 0)
            if population <= 0 or n <= 0 or weight <= 0:
                raise SystemExit(
                    f"Amostra sem population_size/sample_weight: "
                    f"{path.name} {raw.get('id')}"
                )
            if abs(weight - population / n) > 1e-6:
                raise SystemExit(
                    f"Peso inconsistente em {path.name} {raw.get('id')}: "
                    f"{weight} != {population}/{n}"
                )

            case_id = str(raw.get("id") or f"{book}-s{idx:05d}")
            if case_id in seen_ids:
                raise SystemExit(f"ID de caso duplicado: {case_id}")
            seen_ids.add(case_id)
            baseline = str(seg.get("character_id") or "narrator")
            annotation = raw.get("annotation") or {}
            note = str(
                raw.get("note")
                or annotation.get("evidence")
                or "Amostra estratificada de fala não mudada; anotada manualmente."
            )
            cases.append({
                "id": case_id,
                "book": book,
                "paragraph": raw.get("paragraph"),
                "segment_index": idx,
                "text": text,
                "text_sha1": actual_sha,
                "baseline_id": baseline,
                "baseline_label": _display(characters, baseline),
                "expected_id": expected,
                "expected_label": _display(characters, expected) if expected else "",
                "accepted_ids": accepted if scoreable else [],
                "scoreable": bool(scoreable),
                "segment_role": segment_role or None,
                "tag_speaker_id": tag_speaker,
                "category": str(raw.get("category") or "nao_mudado"),
                "source": str(path.relative_to(ROOT)),
                "split": "global_sample",
                "stratum": str(raw.get("stratum") or ""),
                "population_size": population,
                "stratum_sample_size": n,
                "sample_weight": weight,
                "note": note,
            })
    return cases


def build() -> dict[str, Any]:
    books_meta: dict[str, Any] = {}
    cases: list[dict[str, Any]] = []
    applied: set[int] = set()
    seen_ids: set[str] = set()

    books = load_books()
    for book, meta in books.items():
        report_path = ROOT / meta["report"] if meta.get("report") else None
        analysis_path = ROOT / meta["analysis"]
        book_file = Path(meta["book_file"]) if meta.get("book_file") else None

        if report_path and not report_path.is_file():
            raise SystemExit(f"Relatório em falta: {report_path}")
        if not analysis_path.is_file():
            raise SystemExit(f"Análise em falta: {analysis_path}")

        report = (
            json.loads(report_path.read_text(encoding="utf-8"))
            if report_path else {}
        )
        analysis = json.loads(analysis_path.read_text(encoding="utf-8"))
        characters = analysis.get("characters") or {}
        rows = report.get("mudancas") or []

        books_meta[book] = {
            "title": meta["title"],
            "author": meta["author"],
            "report": meta.get("report") or "",
            "analysis": meta["analysis"],
            "book_file": str(book_file) if book_file else "",
            "book_file_exists": bool(book_file and book_file.is_file()),
            "report_changes": len(rows),
            "seed": bool(report_path),
        }

        for row in rows:
            paragraph = int(row["paragrafo"])
            idx = int(row["idx"])
            text = str(row.get("texto") or "")
            baseline = str(row.get("antes") or "narrator")
            after = str(row.get("depois") or "")

            case_id = f"{book}-{idx:04d}"
            if case_id in seen_ids:
                raise SystemExit(f"ID de caso duplicado: {case_id}")
            seen_ids.add(case_id)

            if _is_excluded(book, paragraph):
                cases.append({
                    "id": case_id,
                    "book": book,
                    "paragraph": paragraph,
                    "segment_index": idx,
                    "text": text,
                    "text_sha1": hashlib.sha1(text.encode("utf-8")).hexdigest(),
                    "baseline_id": baseline,
                    "baseline_label": _display(characters, baseline),
                    "expected_id": None,
                    "expected_label": None,
                    "accepted_ids": [],
                    "scoreable": False,
                    "category": "dialogo_imaginado",
                    "source": meta.get("report") or "",
                    "split": "changed_census",
                    "note": "Diálogo imaginado por Jasper; a auditoria não tem "
                            "ground truth verificável.",
                })
                continue

            matches = [
                (i, c) for i, c in enumerate(CORRECTIONS)
                if c.book == book
                and c.paragraph == paragraph
                and _text_key(text).startswith(_text_key(c.prefix))
            ]
            if len(matches) > 1:
                labels = [c.prefix for _, c in matches]
                raise SystemExit(
                    f"Mais de uma correção para {book} par. {paragraph}: {labels}"
                )

            if matches:
                index, correction = matches[0]
                applied.add(index)
                expected_label = correction.expected
                expected_id = _resolve_label(book, expected_label, characters)
                accepted_labels = list(correction.accepted or ())
                if expected_id and not accepted_labels:
                    accepted_labels = [expected_label or expected_id]
                accepted_ids = [
                    cid for label in accepted_labels
                    if (cid := _resolve_label(book, label, characters))
                ]
                # Numa correção sem label (cast_gap), expected_id fica None.
                scoreable = expected_id is not None
                category = correction.category
                note = correction.note
            else:
                # Sem correção, a auditoria manual validou a atribuição "depois".
                expected_label = _display(characters, after) or after
                expected_id = after or None
                accepted_ids = [expected_id] if expected_id else []
                scoreable = bool(expected_id)
                category = "correto"
                note = "Mudança auditada manualmente como correta."

            if expected_id and expected_label:
                # Em casos ambíguos, o label principal é o primeiro aceite.
                if expected_label not in {"narração", "narracao"}:
                    expected_label = _display(characters, expected_id) or expected_label

            cases.append({
                "id": case_id,
                "book": book,
                "paragraph": paragraph,
                "segment_index": idx,
                "text": text,
                "text_sha1": hashlib.sha1(text.encode("utf-8")).hexdigest(),
                "baseline_id": baseline,
                "baseline_label": _display(characters, baseline),
                "expected_id": expected_id,
                "expected_label": expected_label or "",
                "accepted_ids": accepted_ids,
                "scoreable": scoreable,
                "category": category,
                "source": meta.get("report") or "",
                "split": "changed_census",
                "note": note,
            })

    cases.extend(_sample_cases(books_meta, seen_ids))

    # Correções explícitas por segmento: não dependem do relatório local.
    for correction in SEGMENT_CORRECTIONS:
        book = correction.book
        idx = correction.segment_index
        if idx is None:
            raise SystemExit(f"Correção por segmento sem índice: {correction}")
        matches = [
            case for case in cases
            if case["book"] == book and case["segment_index"] == idx
        ]
        if len(matches) != 1:
            raise SystemExit(
                f"Correção por segmento {book}-{idx:04d} sem caso único "
                f"(encontrei {len(matches)})."
            )
        case = matches[0]
        analysis = json.loads(
            (ROOT / books[book]["analysis"]).read_text(encoding="utf-8")
        )
        characters = analysis.get("characters") or {}
        segments = analysis.get("segments") or []
        if not 0 <= idx < len(segments):
            raise SystemExit(f"Segmento inválido em correção {book}-{idx:04d}.")
        text = str(segments[idx].get("text") or "")
        if not _text_key(text).startswith(_text_key(correction.prefix)):
            raise SystemExit(
                f"Texto do segmento {book}-{idx:04d} não começa por "
                f"{correction.prefix!r}: {text!r}"
            )
        expected_id = _resolve_label(book, correction.expected, characters)
        accepted_labels = list(correction.accepted or ())
        if expected_id and not accepted_labels and correction.expected:
            accepted_labels = [correction.expected]
        accepted_ids = [
            cid for label in accepted_labels
            if (cid := _resolve_label(book, label, characters))
        ]
        case.update({
            "id": f"{book}-{idx:04d}",
            "paragraph": correction.paragraph,
            "text": text,
            "text_sha1": hashlib.sha1(text.encode("utf-8")).hexdigest(),
            "expected_id": expected_id,
            "expected_label": _display(characters, expected_id) if expected_id else "",
            "accepted_ids": accepted_ids,
            "scoreable": expected_id is not None,
            "category": correction.category,
            "note": correction.note,
        })

    missing = [
        f"{CORRECTIONS[i].book} par. {CORRECTIONS[i].paragraph} "
        f"({CORRECTIONS[i].prefix!r})"
        for i in range(len(CORRECTIONS)) if i not in applied
    ]
    if missing:
        raise SystemExit("Correções sem linha correspondente:\n- " + "\n- ".join(missing))

    by_category = Counter(case["category"] for case in cases)
    scoreable = sum(1 for case in cases if case["scoreable"])
    excluded = len(cases) - scoreable
    audit_errors = sum(
        case.get("split") == "changed_census"
        and case["category"] not in ("correto", "dialogo_imaginado")
        for case in cases
    )
    by_split = Counter(case.get("split") for case in cases)
    seed_total = by_split.get("changed_census", 0)
    sample_total = by_split.get("global_sample", 0)
    # A população de um estrato conta uma vez, não uma vez por caso sorteado.
    sample_strata: dict[tuple[str, str], int] = {}
    for case in cases:
        if case.get("split") != "global_sample" or not case.get("scoreable"):
            continue
        key = (str(case.get("book")), str(case.get("stratum")))
        sample_strata[key] = int(case.get("population_size") or 0)
    sample_population = sum(sample_strata.values())

    return {
        "schema_version": 1,
        "description": (
            "Conjunto de ouro genérico: censo das mudanças da Fase 3 já "
            "auditadas (seed) mais amostras estratificadas de falas não "
            "mudadas, anotadas por livro. Os pesos permitem estimar a "
            "acurácia global sem tratar a amostra como censo."
        ),
        "tag_policy": TAG_POLICY,
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "prompt_sha256": prompt_fingerprint(),
        "counts": {
            "total": len(cases),
            "scoreable": scoreable,
            "excluded": excluded,
            "audit_errors": audit_errors,
            "seed_cases": seed_total,
            "sample_cases": sample_total,
            "sample_population": sample_population,
            "by_split": dict(sorted(by_split.items())),
            "by_category": dict(sorted(by_category.items())),
        },
        "books": books_meta,
        "cases": cases,
    }


def main() -> int:
    gold = build()
    OUT.write_text(
        json.dumps(gold, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    counts = gold["counts"]
    print(f"Escrito {OUT}")
    print(
        f"  casos: {counts['total']} | avaliáveis: {counts['scoreable']} | "
        f"excluídos: {counts['excluded']} | censo: {counts['seed_cases']} | "
        f"amostra: {counts['sample_cases']} | erros auditados: "
        f"{counts['audit_errors']}"
    )
    print(f"  prompt_sha256: {gold['prompt_sha256']}")
    for category, count in counts["by_category"].items():
        print(f"  {category}: {count}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
