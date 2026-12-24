#!/usr/bin/env python3
# tools/analisar_excerto.py
# ─── Análise de um excerto de qualquer livro, para calibração ────────────────
# Extrai o texto de um EPUB, limita-o aos primeiros N blocos de capítulo e corre
# as fases 1 e 2 do Ollama (descoberta + segmentação), seguidas do
# pós-processamento e da atribuição determinística. NÃO corre a Fase 3 nem a
# revisão automática: o objetivo é obter uma análise base para amostrar a
# atribuição, não substituir uma análise completa da app.
#
# A análise é guardada em `analyses/<nome>.analysis.json` pelo mesmo
# `save_analysis` da app e inclui `analysis_scope` para deixar claro que é um
# excerto. O manifesto do ouro pode apontar para ela como qualquer outra.
#
# Uso:
#   python tools/analisar_excerto.py --book "D:/.../Livro.epub" \
#     --book-id livro --title "Livro" --author "Autor" --chapters 2

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.analysis_cache import save_analysis  # noqa: E402
from core.chapter_splitter import DEFAULT_CHAPTER_MAX_CHARS, split_chapters  # noqa: E402
from core.extractor import extract_text  # noqa: E402
from core.ollama_analyzer import (  # noqa: E402
    analyze_block,
    discover_characters,
    sanitize_segments,
    split_into_blocks,
    warmup_ollama,
)
from core.post_processor import post_process_analysis_universal  # noqa: E402
from core.speaker_attribution import attribute_dialogue  # noqa: E402

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler()],
)
logger = logging.getLogger("analisar_excerto")

SETTINGS = {
    "max_block_size": 6000,
    "phase1_chunk_size": 12000,
    "ollama_num_ctx": 16384,
    "ollama_timeout_small": 300,
    "ollama_timeout_medium": 600,
    "ollama_timeout_large": 900,
    "ollama_batch_size": 1,
    "auto_revise": False,
    "context_attribution": False,
}


async def run(args: argparse.Namespace) -> int:
    book = Path(args.book)
    if not book.is_file():
        raise SystemExit(f"Livro não encontrado: {book}")
    if not args.title or not args.author:
        raise SystemExit("--title e --author são obrigatórios para o manifesto.")

    logger.info("A extrair texto de %s", book)
    full_text = extract_text(str(book))
    if not full_text.strip():
        raise SystemExit("Texto extraído vazio.")

    chapters = split_chapters(full_text, max_chars=DEFAULT_CHAPTER_MAX_CHARS)
    if not chapters:
        raise SystemExit("Não foi possível dividir o texto em capítulos.")
    used = chapters[: max(1, args.chapters)]
    excerpt = "\n\n".join(ch.text for ch in used)
    blocks = split_into_blocks(excerpt, max_chars=SETTINGS["max_block_size"])
    logger.info(
        "Excerto: %d/%d capítulos, %d chars, %d blocos",
        len(used), len(chapters), len(excerpt), len(blocks),
    )
    if not blocks:
        raise SystemExit("Excerto sem blocos.")

    url = args.url
    warmup_ollama(url, args.model, timeout=300)
    started = time.time()
    logger.info("Fase 1 — descoberta de personagens")
    characters = await discover_characters(
        url, args.model, excerpt, max_retries=2, user_settings=SETTINGS,
    )
    logger.info("Fase 1: %d personagens (incluindo narrador)", len(characters))

    raw_segments: list[dict] = []
    previous = ""
    for i, block in enumerate(blocks, 1):
        logger.info("Fase 2 — bloco %d/%d (%d chars)", i, len(blocks), len(block))
        result = await analyze_block(
            url, args.model, block, previous, characters, {},
            user_settings=SETTINGS,
        )
        previous = block
        if not isinstance(result, dict):
            logger.warning("Bloco %d sem resultado utilizável", i)
            continue
        raw_segments.extend(result.get("segments") or [])

    logger.info("Sanitização de %d segmentos em bruto", len(raw_segments))
    segments = sanitize_segments(raw_segments)
    logger.info("Pós-processamento universal")
    characters, segments = post_process_analysis_universal(
        characters, segments, normalize=True, merge_duplicates=True,
        enhance_descriptions=True,
    )
    logger.info("Atribuição determinística")
    stats = attribute_dialogue(segments, excerpt, characters, {})
    logger.info(
        "Atribuição: %d falas, %d por tag, %d por género, %d por ordem, %d por alternância",
        stats.speech_total, stats.tagged, stats.gendered, stats.ordered, stats.alternated,
    )

    saved = save_analysis(
        str(book), excerpt, characters, segments, args.model,
        title=args.title, author=args.author,
    )
    if not saved:
        raise SystemExit("save_analysis não conseguiu guardar a análise.")

    # Metadados de âmbito: não são lidos pelo harness, mas evitam que um
    # excerto seja confundido com uma análise do livro completo.
    path = Path(saved)
    data = json.loads(path.read_text(encoding="utf-8"))
    data["analysis_scope"] = (
        f"excerto: primeiros {len(used)} de {len(chapters)} capítulos "
        f"({len(excerpt)} chars)"
    )
    data["analysis_scope_chapters"] = len(used)
    data["analysis_scope_total_chapters"] = len(chapters)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n",
                    encoding="utf-8")

    logger.info("Guardado: %s", saved)
    logger.info("Personagens: %d | segmentos: %d | %.1fs",
                len(characters), len(segments), time.time() - started)
    print(json.dumps({
        "book": args.book_id,
        "title": args.title,
        "author": args.author,
        "analysis": saved,
        "scope": data["analysis_scope"],
        "characters": len(characters),
        "segments": len(segments),
        "elapsed_seconds": round(time.time() - started, 1),
    }, ensure_ascii=False))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Análise de excerto para o ouro.")
    ap.add_argument("--book", required=True)
    ap.add_argument("--book-id", required=True)
    ap.add_argument("--title", required=True)
    ap.add_argument("--author", required=True)
    ap.add_argument("--chapters", type=int, default=2,
                    help="número de blocos de capítulo a usar (por omissão 2)")
    ap.add_argument("--model", default="gemma4:26b")
    ap.add_argument("--url", default="http://127.0.0.1:11434/api/generate")
    args = ap.parse_args()
    return asyncio.run(run(args))


if __name__ == "__main__":
    raise SystemExit(main())
