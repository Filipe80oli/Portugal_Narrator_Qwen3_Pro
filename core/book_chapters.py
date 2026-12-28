# core/book_chapters.py
# ─── Capítulos do audiobook: títulos do livro → instantes do M4B ─────────────
#
# O leitor só mostra capítulos se o M4B os tiver. Os limites vêm do índice do
# próprio livro (toc.ncx / nav do EPUB) e os instantes da matriz temporal
# (`.cinema.json`), que já traz o start/end reais de cada segmento — incluindo
# pausas e a velocidade da narração.
#
# O texto extraído não serve para localizar os capítulos por cabeçalho: o
# `extract_text` deita fora os títulos ("Capítulo 1", "Parte II", …) de
# propósito. Por isso o início de cada capítulo é ancorado no primeiro
# parágrafo do ficheiro do spine que aponta o índice, e depois alinhado com os
# segmentos da análise (que estão por ordem) para chegar ao instante exato.
#
# Livros sem índice (TXT/PDF, EPUB com TOC vazio ou livro já movido do sítio)
# têm um segundo caminho: os títulos de secção que foram narrados como
# segmento próprio ("Capítulo 12", "Prólogo", "XIV", "Um"). Nesse caso o
# instante é o do próprio segmento — não há texto onde alinhar nada.

from __future__ import annotations

import json
import logging
import posixpath
import re
import xml.etree.ElementTree as ET
import zipfile
from bisect import bisect_left
from html.parser import HTMLParser
from pathlib import Path

from core.chapter_splitter import split_chapters
from core.extractor import epub_spine_paragraphs, extract_text

logger = logging.getLogger(__name__)

# Quanto o alinhamento pode saltar à frente à procura do texto de um segmento.
# Um salto maior do que isto é quase sempre uma frase repetida mais adiante, e
# aceitá-lo atiraria todos os segmentos seguintes para o sítio errado.
_MAX_JUMP = 3000

# Um parágrafo no início do ficheiro chega para ancorar o capítulo; os
# primeiros podem ter sido descartados na limpeza (títulos, metadados).
_ANCHOR_PARAGRAPHS = 4

# Cabeçalhos narrados como segmento próprio. `_KIND` exige número a seguir
# ("Capítulo", sozinho, é texto corrido); `_SPECIAL` são títulos sem número.
# Um segmento que seja só o número/numeral/palavra-número conta como título
# de capítulo, mas só em Title Case ("Um", "XIV", "12") — "um" minúsculo é
# artigo, não cabeçalho.
_ORDINAL = (
    r"(?:[ivxlcdm]{1,7}|\d{1,4}|"
    r"um|dois|tr[eê]s|quatro|cinco|seis|sete|oito|nove|dez|onze|doze|treze|"
    r"catorze|quatorze|quinze|dezasseis|dezessete|dezassete|dezoito|"
    r"dezanove|dezenove|vinte|trinta|primeiro|segundo|terceiro|quarto|quinto|"
    r"sexto|s[eé]timo|oitavo|nono|d[eé]cimo)"
)
_KIND_RE = re.compile(
    rf"^(?P<kind>cap[ií]tulo|cap\.|parte|livro|volume|acto|ato|sec[cç][aã]o)"
    rf"\s+(?P<num>{_ORDINAL})(?P<tail>.*)$",
    re.IGNORECASE,
)
_SPECIAL_WORDS = {
    "prólogo", "prologo", "epílogo", "epilogo", "introdução", "introducao",
    "prefácio", "prefacio", "posfácio", "posfacio", "interlúdio",
    "interludio", "coda", "agradecimentos", "apêndice", "apendice",
    "nota do autor", "nota final", "nota do tradutor",
}
_BARE_ORDINAL_RE = re.compile(rf"^{_ORDINAL}$", re.IGNORECASE)
_ROMAN_ONLY_RE = re.compile(r"^[IVXLCDM]{1,7}$")
_DIGITS_ONLY_RE = re.compile(r"^\d{1,4}$")
_SENTENCE_END = ".?!…;:,"

# Um título de secção tem de ser curto e não pode ser uma frase.
_MAX_HEADING_CHARS = 80
_MAX_HEADING_WORDS = 12

# Ritmo médio de narração a 1.0x, medido no livro de referência (568 860
# caracteres → 32 994 s de áudio, pausas incluídas). Serve só para a
# pré-visualização: a timeline real mede cada segmento antes de exportar.
_CHARS_PER_SECOND = 17.0

# Nome do ficheiro de títulos corrigidos, ao lado da análise.
_TITLES_SUFFIX = ".chapters.json"


def _local(tag: str) -> str:
    """Nome da etiqueta sem o namespace."""
    return tag.rsplit("}", 1)[-1]


def _attr(tag_text: str, name: str) -> str:
    match = re.search(rf'{name}\s*=\s*["\']([^"\']*)["\']', tag_text, re.I)
    return match.group(1) if match else ""


def _container_opf(z: zipfile.ZipFile) -> str:
    try:
        data = z.read("META-INF/container.xml").decode("utf-8", errors="ignore")
    except KeyError:
        return ""
    return _attr(data, "full-path")


def _ncx_entries(data: bytes) -> list[tuple[str, str]]:
    """(título, href) dos navPoints do toc.ncx, por ordem do ficheiro."""
    try:
        root = ET.fromstring(data)
    except ET.ParseError as exc:
        logger.debug("toc.ncx ilegível: %s", exc)
        return []
    entries: list[tuple[str, str]] = []
    for node in root.iter():
        if _local(node.tag) != "navPoint":
            continue
        label = ""
        src = ""
        for child in node.iter():
            name = _local(child.tag)
            if name == "text" and not label:
                label = (child.text or "").strip()
            elif name == "content" and not src:
                src = child.get("src") or ""
        if label and src:
            entries.append((label, src))
    return entries


class _NavParser(HTMLParser):
    """Lê os links do `<nav epub:type="toc">` dos EPUB 3."""

    def __init__(self) -> None:
        super().__init__()
        self._nav_depth = 0
        self._in_toc = False
        self._in_link = False
        self._href = ""
        self._text: list[str] = []
        self.entries: list[tuple[str, str]] = []

    def handle_starttag(self, tag, attrs):
        values = {name.lower(): (value or "") for name, value in attrs}
        if tag == "nav" and not self._in_toc:
            kind = values.get("epub:type", "").lower()
            if "toc" in kind:
                self._in_toc = True
                self._nav_depth = 1
            return
        if not self._in_toc:
            return
        if tag == "nav":
            self._nav_depth += 1
        elif tag == "a":
            self._in_link = True
            self._href = values.get("href", "")
            self._text = []

    def handle_data(self, data):
        if self._in_toc and self._in_link:
            self._text.append(data)

    def handle_endtag(self, tag):
        if not self._in_toc:
            return
        if tag == "a" and self._in_link:
            label = " ".join("".join(self._text).split())
            if label and self._href:
                self.entries.append((label, self._href))
            self._in_link = False
        elif tag == "nav":
            self._nav_depth -= 1
            if self._nav_depth <= 0:
                self._in_toc = False


def _toc_entries(book_file: str) -> list[tuple[str, str]]:
    """(título, caminho dentro do zip) do índice do EPUB, por ordem."""
    try:
        with zipfile.ZipFile(book_file) as z:
            all_names = set(z.namelist())
            opf_path = _container_opf(z)
            if not opf_path or opf_path not in all_names:
                opf_path = next((n for n in all_names if n.endswith(".opf")), "")
            if not opf_path:
                return []
            opf = z.read(opf_path).decode("utf-8", errors="ignore")
            opf_dir = posixpath.dirname(opf_path)

            manifest = {}
            for item in re.finditer(r"<item\b[^>]*>", opf, re.I):
                tag = item.group(0)
                item_id = _attr(tag, "id")
                href = _attr(tag, "href")
                if item_id and href:
                    manifest[item_id] = {
                        "href": href,
                        "type": _attr(tag, "media-type").lower(),
                        "props": _attr(tag, "properties").lower(),
                    }
            raw: list[tuple[str, str]] = []
            ncx = next((m for m in manifest.values()
                        if m["type"] == "application/x-dtbncx+xml"), None)
            if ncx is None:
                toc_id = _attr(re.search(r"<spine\b[^>]*>", opf, re.I).group(0),
                               "toc") if re.search(r"<spine\b[^>]*>", opf, re.I) else ""
                ncx = manifest.get(toc_id)
            if ncx and not ncx["href"].startswith("http"):
                ncx_path = posixpath.normpath(posixpath.join(opf_dir, ncx["href"]))
                if ncx_path in all_names:
                    raw = _ncx_entries(z.read(ncx_path))

            if not raw:
                nav = next((m for m in manifest.values()
                            if "nav" in m["props"].split()), None)
                if nav and not nav["href"].startswith("http"):
                    nav_path = posixpath.normpath(
                        posixpath.join(opf_dir, nav["href"])
                    )
                    if nav_path in all_names:
                        parser = _NavParser()
                        parser.feed(z.read(nav_path).decode("utf-8", errors="ignore"))
                        raw = parser.entries

            entries: list[tuple[str, str]] = []
            seen: set[str] = set()
            for label, src in raw:
                href = src.split("#", 1)[0].strip()
                if not href or href.startswith(("http:", "https:", "mailto:")):
                    continue
                path = posixpath.normpath(posixpath.join(opf_dir, href))
                if path in seen:
                    continue
                seen.add(path)
                entries.append((label, path))
            return entries
    except (OSError, zipfile.BadZipFile) as exc:
        logger.warning("Índice do EPUB indisponível: %s", exc)
        return []


def _epub_marks(book_file: str, text: str) -> list[tuple[str, int]]:
    """(título, posição no texto extraído) para cada entrada do índice."""
    entries = _toc_entries(book_file)
    if len(entries) < 2:
        return []
    spine = dict(epub_spine_paragraphs(book_file))
    marks: list[tuple[str, int]] = []
    cursor = 0
    for title, href in entries:
        paragraphs = spine.get(href) or []
        offset = None
        for paragraph in paragraphs[:_ANCHOR_PARAGRAPHS]:
            position = text.find(paragraph, cursor)
            if position >= 0:
                offset = position
                break
        if offset is None or (marks and offset <= marks[-1][1]):
            continue
        marks.append((title.strip(), offset))
        cursor = offset
    return marks


def _book_marks(book_file: str) -> tuple[str, list[tuple[str, int]]]:
    """Texto do livro e inícios de capítulo, numa só extração."""
    text = extract_text(book_file)
    if Path(book_file).suffix.lower() == ".epub":
        marks = _epub_marks(book_file, text)
        if marks:
            return text, marks
    # TXT/PDF (ou EPUB sem índice utilizável): só os cabeçalhos que
    # sobreviveram à extração. Os títulos "Início — parte N" são sintéticos,
    # criados quando o livro não tem cabeçalhos nenhuns.
    marks = [(chapter.title, chapter.start)
             for chapter in split_chapters(text)
             if not chapter.title.startswith("Início")]
    return text, marks


def section_title(text) -> str:
    """Título de secção se `text` for só um cabeçalho; senão, string vazia.

    Reconhece "Capítulo 12", "PARTE II — A volta", "Prólogo", "Agradecimentos"
    e, isolados, numerais ("XIV", "12") e números por extenso em Title Case
    ("Um", "Dois"). Frases com pontuação final, falas e parágrafos longos não
    passam: um capítulo inventado a meio de uma cena é pior do que não ter
    capítulos.
    """
    raw = " ".join(str(text or "").split())
    if not raw or len(raw) > _MAX_HEADING_CHARS:
        return ""
    if len(raw.split()) > _MAX_HEADING_WORDS:
        return ""

    body = raw[:-1].rstrip() if raw.endswith(".") else raw
    if not body or body[-1] in _SENTENCE_END:
        return ""
    if body.lstrip().startswith(("—", "–", "-", "«", "\"", "'")):
        return ""

    if body.casefold() in _SPECIAL_WORDS:
        return body
    match = _KIND_RE.match(body)
    if match:
        # "Capítulo 7 — O regresso" é um título; "Capítulo 3, disse ele" é
        # prosa que começa por uma referência. A diferença está no resto: só
        # passa se vier depois de um separador e começar por maiúscula.
        tail = match.group("tail").strip()
        if not tail:
            return body
        if tail[0] not in "—–-:":
            return ""
        rest = tail.lstrip("—–-: ").strip()
        if not rest:
            return body
        if not (rest[0].isupper() or rest[0].isdigit()):
            return ""
        return body
    if _DIGITS_ONLY_RE.fullmatch(body) or _ROMAN_ONLY_RE.fullmatch(body):
        if _BARE_ORDINAL_RE.fullmatch(body):
            return f"Capítulo {body}"
        return ""
    if _BARE_ORDINAL_RE.fullmatch(body) and body.istitle():
        return body
    return ""


def _segment_headings(segments: list) -> list[tuple[int, str]]:
    """(índice do segmento, título) dos cabeçalhos narrados, por ordem."""
    marks: list[tuple[int, str]] = []
    for index, segment in enumerate(segments):
        if not isinstance(segment, dict):
            continue
        kind = str(segment.get("type") or "").lower()
        if kind and kind not in ("narration", "title", "chapter", "heading"):
            continue
        title = section_title(segment.get("text"))
        if title:
            marks.append((index, title))
    return marks


def _finish(entries: list[tuple[str, float]], total: float) -> list[dict]:
    """Ordena e fecha os capítulos: `[{title, start, end}, …]`."""
    chapters: list[dict] = []
    for title, start in entries:
        value = max(0.0, min(float(start), total))
        if chapters and value <= chapters[-1]["start"] + 0.5:
            continue
        chapters.append({"title": title or f"Capítulo {len(chapters) + 1}",
                         "start": value, "end": total})

    if len(chapters) < 2:
        return []
    if chapters[0]["start"] > 1.0:
        chapters.insert(0, {"title": "Abertura", "start": 0.0, "end": 0.0})
    for current, following in zip(chapters, chapters[1:]):
        current["end"] = following["start"]
    chapters[-1]["end"] = total
    return [chapter for chapter in chapters
            if chapter["end"] - chapter["start"] > 0.5][:500]


def _segment_positions(text: str, segments: list) -> list[int]:
    """Posição de cada segmento no texto do livro (não decrescente)."""
    lowered = text.casefold()
    limit = len(lowered)
    cursor = 0
    positions: list[int] = []
    for segment in segments:
        if not isinstance(segment, dict):
            positions.append(cursor)
            continue
        piece = str(segment.get("text") or "").strip().casefold()
        if not piece:
            positions.append(cursor)
            continue
        found = lowered.find(piece, cursor, min(limit, cursor + _MAX_JUMP))
        if found < 0:
            positions.append(cursor)
        else:
            positions.append(found)
            cursor = found + len(piece)
    return positions


def chapter_marks(timeline: dict | None, segments: list | None,
                  book_file: str = "") -> list[dict]:
    """Capítulos do audiobook: `[{"title", "start", "end"}, …]`.

    Tenta o índice do livro (EPUB); se não der pelo menos dois capítulos,
    usa os cabeçalhos de secção narrados como segmento próprio — o que também
    funciona para TXT/PDF e para um livro que já não está no sítio.

    Devolve uma lista vazia quando não há informação suficiente (timeline sem
    segmentos, livro sem índice nem cabeçalhos) — o M4B sai na mesma, só sem
    capítulos.
    """
    if not timeline or not segments:
        return []

    windows = []
    for segment in timeline.get("segments") or []:
        if not isinstance(segment, dict):
            continue
        try:
            index = int(segment.get("index"))
            start = float(segment.get("start"))
        except (TypeError, ValueError):
            continue
        windows.append((index, start))
    if not windows:
        return []
    windows.sort()

    total = float(timeline.get("total_seconds") or 0.0)
    if total <= 0:
        total = max(start for _, start in windows)

    indices = [index for index, _ in windows]
    starts = [start for _, start in windows]

    chapters: list[dict] = []
    if book_file and Path(book_file).is_file():
        try:
            text, marks = _book_marks(book_file)
        except Exception as exc:                                 # noqa: BLE001
            logger.warning("Capítulos indisponíveis para %s: %s", book_file, exc)
            text, marks = "", []
        if len(marks) >= 2:
            positions = _segment_positions(text, segments)
            entries: list[tuple[str, float]] = []
            for title, offset in marks:
                position = bisect_left(positions, offset)
                slot = bisect_left(indices, position)
                if slot < len(indices):
                    entries.append((title, starts[slot]))
            chapters = _finish(entries, total)

    if len(chapters) < 2:
        # Livro sem índice utilizável: o próprio áudio diz onde começa cada
        # secção — o cabeçalho foi narrado como segmento.
        entries = [(title, starts[bisect_left(indices, index)])
                   for index, title in _segment_headings(segments)
                   if bisect_left(indices, index) < len(indices)]
        chapters = _finish(entries, total)

    return chapters


def format_hms(seconds: float) -> str:
    """Segundos → `h:mm:ss` (ou `m:ss`), para listas de capítulos."""
    try:
        value = int(round(float(seconds or 0.0)))
    except (TypeError, ValueError):
        value = 0
    hours, rest = divmod(max(0, value), 3600)
    minutes, secs = divmod(rest, 60)
    if hours:
        return f"{hours}:{minutes:02d}:{secs:02d}"
    return f"{minutes}:{secs:02d}"


def estimate_chapter_marks(segments: list | None, book_file: str = "",
                           speed: float = 1.0) -> list[dict]:
    """Capítulos previstos **antes** de gerar: títulos reais, tempos estimados.

    Os limites vêm do mesmo sítio que na exportação (índice do livro ou
    cabeçalhos narrados), mas o instante de cada um é estimado a partir do
    texto dos segmentos anteriores — não há áudio para medir. Os segmentos
    `dialogue_tag` não são lidos no áudio e por isso não somam duração. À
    velocidade média (`_CHARS_PER_SECOND`) a estimativa chega para o
    utilizador confirmar a divisão; o M4B usa sempre os tempos medidos na
    timeline.
    """
    if not segments:
        return []
    try:
        speed = float(speed) if float(speed) > 0 else 1.0
    except (TypeError, ValueError):
        speed = 1.0

    rate = _CHARS_PER_SECOND * speed
    starts: list[float] = []
    total = 0.0
    for segment in segments:
        starts.append(total)
        if isinstance(segment, dict):
            kind = str(segment.get("type") or "").strip().lower()
            if kind == "dialogue_tag":
                continue
            text = str(segment.get("text") or "")
        else:
            text = ""
        total += max(1.0, len(text) / rate)

    entries: list[tuple[str, float]] = []
    if book_file and Path(book_file).is_file():
        try:
            text, marks = _book_marks(book_file)
        except Exception as exc:                                 # noqa: BLE001
            logger.warning("Capítulos estimados sem índice (%s): %s",
                           book_file, exc)
            text, marks = "", []
        if len(marks) >= 2:
            positions = _segment_positions(text, segments)
            for title, offset in marks:
                slot = bisect_left(positions, offset)
                if slot < len(starts):
                    entries.append((title, starts[slot]))

    if len(entries) < 2:
        entries = [(title, starts[index])
                   for index, title in _segment_headings(segments)
                   if index < len(starts)]

    return _finish(entries, total)


def apply_titles(chapters: list | None, titles: list | None) -> list[dict]:
    """Substitui os títulos pelos corrigidos pelo utilizador.

    Os títulos entram por posição: o ficheiro de correções guarda só a lista
    de nomes, para os tempos continuarem a ser os medidos na timeline. Se a
    contagem não bater certo (o livro mudou), a lista é ignorada por inteiro
    em vez de trocar nomes de sítio.
    """
    chapters = list(chapters or [])
    cleaned = [" ".join(str(title or "").split()) for title in (titles or [])]
    if not chapters or len(cleaned) != len(chapters) or any(not t for t in cleaned):
        return chapters
    return [{**chapter, "title": title}
            for chapter, title in zip(chapters, cleaned)]


def titles_path_for(analysis_path: str | Path) -> Path | None:
    """Ficheiro de títulos corrigidos que acompanha uma análise."""
    path = Path(str(analysis_path or ""))
    if not str(path):
        return None
    name = path.name
    if name.endswith(".analysis.json"):
        name = name[: -len(".analysis.json")]
    else:
        name = path.stem
    if not name:
        return None
    return path.with_name(name + _TITLES_SUFFIX)


def read_chapter_titles(path: str | Path | None) -> list[str]:
    """Lista de títulos guardada em `path` (vazia se não houver/ilegível)."""
    if not path:
        return []
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        logger.debug("Títulos de capítulos ilegíveis em %s: %s", path, exc)
        return []
    if isinstance(data, dict):
        data = data.get("titles")
    if not isinstance(data, list):
        return []
    return [" ".join(str(title).split()) for title in data
            if str(title or "").strip()]


def write_chapter_titles(path: str | Path | None, titles: list | None) -> bool:
    """Guarda os títulos corrigidos; devolve False se não for possível."""
    if not path:
        return False
    cleaned = [" ".join(str(title or "").split()) for title in (titles or [])]
    if not cleaned or any(not title for title in cleaned):
        return False
    target = Path(path)
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(
            json.dumps({"titles": cleaned}, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        return True
    except OSError as exc:
        logger.warning("Não foi possível guardar títulos em %s: %s", target, exc)
        return False
