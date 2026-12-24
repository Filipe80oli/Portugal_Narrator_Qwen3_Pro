# core/chapter_splitter.py
# ─── Divisão do livro em capítulos estáveis ──────────────────────────────────
#
# É a unidade do cache incremental: cada capítulo é analisado pelo Ollama uma
# única vez e guardado em `analyses/_chapters/<hash-do-livro>/`. Retomar uma
# análise a meio só reprocessa os capítulos que faltam.
#
# Regras:
#   * Cabeçalhos reconhecidos: CAPÍTULO/PARTE/LIVRO/VOLUME/ACTO/ATO + numeral
#     (romano, árabe ou palavra), PRÓLOGO/EPÍLOGO/INTRODUÇÃO/PREFÁCIO/etc., e
#     um numeral romano isolado (edições clássicas).
#   * Um cabeçalho tem de estar no início de um parágrafo (linha em branco
#     antes): evita que uma linha do meio de texto corrido seja tomada por
#     capítulo. Numeral romano isolado exige linha em branco também depois.
#   * O texto do capítulo inclui o cabeçalho (é narrado, como antes).
#   * Capítulos maiores do que `max_chars` são cortados em partes, sempre em
#     fronteiras de parágrafo/frase — nunca a meio de uma palavra.
#   * Sem cabeçalhos, o livro é dividido em partes de `max_chars`.
#   * A divisão é determinística: o mesmo texto produz sempre os mesmos
#     capítulos, pelo que as chaves de cache continuam válidas entre execuções.

from __future__ import annotations

import re
from dataclasses import dataclass

# Um capítulo maior do que isto é dividido em partes para que o cache tenha
# granularidade útil (≈6 blocos de 8000 caracteres).
DEFAULT_CHAPTER_MAX_CHARS = 50000

_NUM = (
    r"(?:[ivxlcdm]+|\d{1,4}|"
    r"um|dois|tr[eê]s|quatro|cinco|seis|sete|oito|nove|dez|onze|doze|treze|"
    r"catorze|quatorze|quinze|dezasseis|dezessete|dezassete|dezoito|"
    r"dezanove|dezenove|vinte|trinta|primeiro|segundo|terceiro|quarto|quinto|"
    r"sexto|s[eé]timo|oitavo|nono|d[eé]cimo)"
)
_SEP = r"(?:\s*[-–—:.]\s*[^\n]{0,60})?"

_CHAPTER_RE = re.compile(
    rf"^(?:cap[ií]tulo|parte|livro|volume|acto|ato)\s+{_NUM}\b{_SEP}\.?$",
    re.IGNORECASE,
)
_SPECIAL_RE = re.compile(
    r"^(?:pr[oó]logo|ep[ií]logo|introdu[cç][aã]o|pref[aá]cio|posf[aá]cio|"
    r"nota\s+(?:final|do\s+autor)|agradecimentos)"
    r"(?:\s*[-–—:.]\s*[^\n]{0,60})?\.?$",
    re.IGNORECASE,
)

_ROMAN_RE = re.compile(r"^[IVXLCDM]{1,7}$")
_LINE_RE = re.compile(r"(?m)^([^\n]{0,120})$")
_BLANK_BEFORE_RE = re.compile(r"\r?\n[ \t]*\r?\n\Z")
_BLANK_AFTER_RE = re.compile(r"\A\r?\n[ \t]*\r?\n")


@dataclass(frozen=True)
class Chapter:
    """Fatia contínua do livro, usada como unidade de cache."""

    index: int
    title: str
    text: str
    start: int
    end: int


def _has_blank_line_before(text: str, start: int) -> bool:
    if start <= 0:
        return True
    return bool(_BLANK_BEFORE_RE.search(text[max(0, start - 12):start]))


def _has_blank_line_after(text: str, end: int) -> bool:
    if end >= len(text):
        return True
    return bool(_BLANK_AFTER_RE.match(text[end:end + 12]))


def _is_heading(line: str) -> tuple[bool, bool]:
    """(é cabeçalho, exige linha em branco depois)."""
    line = line.strip()
    if not line or len(line) > 100:
        return False, False
    if _CHAPTER_RE.match(line) or _SPECIAL_RE.match(line):
        return True, False
    # Capítulos marcados apenas pelo numeral romano (edições clássicas).
    # Exige isolamento total para não confundir com verso/lista.
    if _ROMAN_RE.match(line):
        return True, True
    return False, False


def _find_headings(text: str) -> list[tuple[int, str]]:
    """Devolve [(offset, título)] dos cabeçalhos encontrados, por ordem."""
    headings = []
    for match in _LINE_RE.finditer(text):
        start, end = match.start(1), match.end(1)
        line = match.group(1).strip()
        is_heading, needs_blank_after = _is_heading(line)
        if not is_heading:
            continue
        # Uma linha que parece cabeçalho mas vem no meio de um parágrafo
        # (texto corrido com quebras de linha) NÃO é um capítulo.
        if not _has_blank_line_before(text, start):
            continue
        if needs_blank_after and not _has_blank_line_after(text, end):
            continue
        title = re.sub(r"\s+", " ", line).strip()
        if _ROMAN_RE.match(title):
            title = f"Capítulo {title}"
        headings.append((start, title))
    return headings


def _split_ranges(text: str, start: int, end: int, max_chars: int) -> list[tuple[int, int]]:
    """Divide [start, end) em pedaços <= max_chars, em fronteiras naturais."""
    if end - start <= max_chars:
        return [(start, end)]

    pieces = []
    pos = start
    while end - pos > max_chars:
        limit = pos + max_chars
        floor = pos + max_chars // 2

        cut = text.rfind("\n\n", floor, limit)
        if cut == -1:
            sentence = -1
            for delimiter in (". ", "! ", "? ", "… ", ".\n", "!\n", "?\n"):
                found = text.rfind(delimiter, floor, limit)
                if found > sentence:
                    sentence = found + len(delimiter.rstrip("\n"))
            cut = sentence
        if cut == -1:
            cut = text.rfind(" ", floor, limit)
        if cut <= pos:
            cut = limit

        pieces.append((pos, cut))
        pos = cut

    pieces.append((pos, end))
    return pieces


def split_chapters(
    text: str, max_chars: int = DEFAULT_CHAPTER_MAX_CHARS
) -> list[Chapter]:
    """Divide `text` em capítulos (ou partes, quando não há cabeçalhos)."""
    if not text or not text.strip():
        return []

    max_chars = max(2000, int(max_chars))
    headings = _find_headings(text)
    ranges: list[tuple[int, int, str]] = []

    if headings:
        first_start = headings[0][0]
        if text[:first_start].strip():
            ranges.append((0, first_start, "Início"))
        for i, (pos, title) in enumerate(headings):
            end = headings[i + 1][0] if i + 1 < len(headings) else len(text)
            ranges.append((pos, end, title))
    else:
        ranges.append((0, len(text), "Início"))

    chapters: list[Chapter] = []
    generated_parts = not headings

    for start, end, title in ranges:
        if not text[start:end].strip():
            continue
        pieces = _split_ranges(text, start, end, max_chars)
        for part, (p_start, p_end) in enumerate(pieces):
            piece_text = text[p_start:p_end]
            if not piece_text.strip():
                continue
            if generated_parts:
                part_title = f"Parte {len(chapters) + 1}"
            elif len(pieces) > 1:
                part_title = f"{title} — parte {part + 1}"
            else:
                part_title = title
            chapters.append(
                Chapter(
                    index=len(chapters),
                    title=part_title,
                    text=piece_text,
                    start=p_start,
                    end=p_end,
                )
            )

    if not chapters:
        chapters = [Chapter(0, "Início", text, 0, len(text))]
    return chapters
