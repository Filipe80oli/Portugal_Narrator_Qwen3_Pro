# core/book_meta.py
# ─── Metadados do livro a partir do nome do ficheiro ─────────────────────────
#
# Os livros chegam quase sempre como "Contando Milagres - Nicholas Sparks.txt".
# A app mostrava esse nome inteiro como título e deixava o autor em branco.
# Aqui separa-se o título do autor com regras conservadoras: só se aceita o
# lado direito como autor quando parece mesmo um nome (poucas palavras,
# capitalizadas, sem dígitos e sem começar por uma conjunção/preposição, para
# não partir títulos como "Contando Milagres - e outras histórias").
#
# O mesmo módulo guarda o último diretório aberto em cada diálogo (livro,
# análise, capa), para o utilizador não voltar a navegar do zero.

from __future__ import annotations

import json
import logging
import os
import re
from pathlib import Path

from config.settings import PROJECT_ROOT

logger = logging.getLogger(__name__)

# Ficheiro pequeno e separado das definições: a janela de definições reescreve
# o user_settings.json inteiro, e um "último diretório" não pode ser perdido
# (nem provocar conflitos) por causa disso.
RECENT_FILE = PROJECT_ROOT / "config" / "recent_dirs.json"

_BOOK_SUFFIXES = {
    ".txt", ".pdf", ".epub", ".mobi", ".azw", ".azw3", ".docx", ".rtf", ".md",
}

# Partículas que podem aparecer a meio de um nome próprio ("João de Deus",
# "Luis van Beethoven").
_NAME_PARTICLES = {
    "de", "da", "do", "das", "dos", "e", "van", "von", "del", "della",
    "di", "le", "la", "dos", "das", "y",
}

# Um título nunca começa assim do lado direito de um separador; se começar,
# o que está à direita faz parte do título ("- e outras histórias").
_NOT_AUTHOR_START = {
    "e", "ou", "de", "da", "do", "das", "dos", "em", "para", "por", "com",
    "sem", "sobre", "entre", "que", "um", "uma", "uns", "umas", "o", "a",
    "os", "as", "vol", "volume", "livro", "parte", "capitulo", "capítulo",
    "tomo", "edicao", "edição", "colecao", "coleção",
}

_SEPARATORS = re.compile(r"\s+[-\u2013\u2014]\s+")
_TRAILING_GROUPS = re.compile(r"\s*[\(\[\{][^\)\]\}]*[\)\]\}]\s*$")


def book_stem(name: str) -> str:
    """Nome do livro sem extensão — e sem o sufixo ``.analysis.json``.

    Carregar uma análise de um livro que já não está no disco usa o nome do
    próprio JSON como fallback: ``Contando Milagres - Autor.analysis.json``
    daria um autor chamado "Autor.analysis" se o sufixo não saísse primeiro.
    """
    text = str(name or "").strip()
    if not text:
        return ""
    if text.lower().endswith(".analysis.json"):
        text = text[: -len(".analysis.json")].strip()
    path = Path(text)
    if path.suffix.lower() in _BOOK_SUFFIXES:
        path = path.with_suffix("")
    return path.name.strip()


def _stem(name: str) -> str:
    """Compatibilidade interna: o mesmo que `book_stem`."""
    return book_stem(name)


def _looks_like_author(candidate: str) -> bool:
    """Heurística conservadora: o lado direito é um nome de autor?"""
    text = candidate.strip().strip(".,;:-")
    if not text or len(text) > 60:
        return False
    if any(ch.isdigit() for ch in text):
        return False
    words = text.split()
    if not (1 <= len(words) <= 5):
        return False
    if words[0].lower() in _NOT_AUTHOR_START:
        return False
    for word in words:
        clean = word.strip(".,'’")
        if not clean:
            return False
        if clean.lower() in _NAME_PARTICLES:
            continue
        first = clean[0]
        if not (first.isupper() or first.isalpha() and first.isupper()):
            # Nome próprio começa por maiúscula; minúsculas indicam frase.
            return False
    return True


def split_title_author(name: str) -> tuple[str, str]:
    """Separa "Título - Autor" no nome de um livro.

    Devolve ``(titulo, autor)``; o autor fica vazio quando não há separador
    fiável. Aceita " - ", " – " e " — " (com espaços, para não partir títulos
    com hífen) e, como último recurso, " by ".
    """
    text = _stem(name)
    if not text:
        return "", ""

    title = text
    author = ""

    matches = list(_SEPARATORS.finditer(text))
    if matches:
        # O último separador é o que separa o autor: "Série - Livro 1 - Autor".
        last = matches[-1]
        candidate = text[last.end():].strip()
        if _looks_like_author(_TRAILING_GROUPS.sub("", candidate)):
            title = text[:last.start()].strip()
            author = _TRAILING_GROUPS.sub("", candidate).strip()
    elif " by " in text:
        left, _, right = text.rpartition(" by ")
        candidate = _TRAILING_GROUPS.sub("", right).strip()
        if left.strip() and _looks_like_author(candidate):
            title, author = left.strip(), candidate

    # Um título que fica vazio significa que o separador estava no início:
    # nesse caso não se separa nada.
    if not title:
        return text, ""
    return title, author


def _read_recent() -> dict:
    try:
        with open(RECENT_FILE, "r", encoding="utf-8") as handle:
            data = json.load(handle)
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def _write_recent(data: dict) -> None:
    try:
        RECENT_FILE.parent.mkdir(parents=True, exist_ok=True)
        tmp = RECENT_FILE.with_suffix(".json.tmp")
        with open(tmp, "w", encoding="utf-8") as handle:
            json.dump(data, handle, ensure_ascii=False, indent=2)
            handle.flush()
            os.fsync(handle.fileno())
        tmp.replace(RECENT_FILE)
    except OSError as exc:
        logger.debug("Não foi possível guardar os diretórios recentes: %s", exc)


def remember_dir(path: str | Path, kind: str = "book") -> None:
    """Guarda o diretório de um ficheiro (ou pasta) acabado de abrir."""
    if not path:
        return
    try:
        target = Path(path)
        folder = target if target.is_dir() else target.parent
        if not folder or not str(folder):
            return
        data = _read_recent()
        data[f"last_{kind}_dir"] = str(folder)
        _write_recent(data)
    except OSError as exc:
        logger.debug("Não foi possível memorizar o diretório %s: %s", path, exc)


def last_dir(kind: str = "book", fallback: str | Path = "") -> str:
    """Último diretório usado nesse diálogo, se ainda existir."""
    folder = str(_read_recent().get(f"last_{kind}_dir") or "")
    if folder and Path(folder).is_dir():
        return folder
    return str(fallback or "")
