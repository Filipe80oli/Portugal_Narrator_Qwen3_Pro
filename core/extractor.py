# core/extractor.py
# ─── Extracção de texto de epub e txt ────────────────────────────────────────
# v2.2 — Correcções:
#   • inline tags (em, strong, span, a...) não quebram parágrafos
#   • parágrafos com texto partido a meio resolvidos
#   • leitura por spine OPF para ordem correcta dos capítulos

import re
import logging
from pathlib import Path

logger = logging.getLogger(__name__)


def _epub_parts(file_path: str) -> list[tuple[str, str]]:
    """
    Texto bruto de cada ficheiro do spine do EPUB, na ordem de leitura.
    Cada <p> ou bloco equivalente vira um parágrafo separado por \\n\\n.
    Tags inline (em, strong, span, a...) não quebram o parágrafo.
    """
    import zipfile
    from html.parser import HTMLParser

    class EpubParser(HTMLParser):
        def __init__(self):
            super().__init__()
            self.paragraphs = []
            self.current    = []
            self.in_para    = False

            # Tags que delimitam parágrafos (bloco)
            self.para_tags = {
                'p', 'blockquote', 'li',
                'h1', 'h2', 'h3', 'h4', 'h5', 'h6',
            }

            # Tags inline — NÃO quebram o parágrafo, só continuam o texto
            self.inline_tags = {
                'em', 'strong', 'i', 'b', 'u', 'span', 'a',
                'cite', 'abbr', 'acronym', 'sup', 'sub',
                'small', 'big', 'mark', 'q', 'dfn', 'code',
                'kbd', 'var', 'samp', 'time', 'bdi', 'bdo',
            }

            # Tags a ignorar completamente (conteúdo e filhos)
            self.skip_tags  = {
                'style', 'script', 'head', 'meta',
                'link', 'nav', 'aside', 'figure', 'figcaption',
            }
            self.skip_depth = 0

        def handle_starttag(self, tag, attrs):
            tag = tag.lower()
            if tag in self.skip_tags:
                self.skip_depth += 1
            elif self.skip_depth > 0:
                pass  # dentro de tag ignorada
            elif tag in self.inline_tags:
                pass  # inline: não faz nada, texto continua no parágrafo actual
            elif tag == 'br':
                # Quebra de linha dentro de parágrafo → espaço
                if self.in_para:
                    self.current.append(' ')
            elif tag in self.para_tags:
                # Fechar parágrafo anterior se ainda estava aberto
                if self.in_para and self.current:
                    self._close_paragraph()
                self.in_para = True
                self.current = []
            elif tag == 'div':
                # div pode ser bloco ou wrapper — fechar parágrafo anterior
                if self.in_para and self.current:
                    self._close_paragraph()

        def handle_endtag(self, tag):
            tag = tag.lower()
            if tag in self.skip_tags:
                self.skip_depth = max(0, self.skip_depth - 1)
            elif self.skip_depth > 0:
                pass
            elif tag in self.inline_tags:
                pass  # inline: não faz nada
            elif tag in self.para_tags:
                if self.in_para:
                    self._close_paragraph()
            elif tag == 'div':
                if self.in_para and self.current:
                    self._close_paragraph()

        def handle_data(self, data):
            if self.skip_depth == 0 and self.in_para:
                self.current.append(data)

        def handle_entityref(self, name):
            # Entidades HTML comuns
            entities = {
                'amp': '&', 'lt': '<', 'gt': '>',
                'quot': '"', 'apos': "'",
                'nbsp': ' ', 'mdash': '—', 'ndash': '–',
                'lsquo': '\u2018', 'rsquo': '\u2019',
                'ldquo': '\u201c', 'rdquo': '\u201d',
                'laquo': '«', 'raquo': '»',
                'hellip': '…', 'bull': '•',
            }
            if self.skip_depth == 0 and self.in_para:
                self.current.append(entities.get(name, ''))

        def handle_charref(self, name):
            if self.skip_depth == 0 and self.in_para:
                try:
                    if name.startswith('x'):
                        char = chr(int(name[1:], 16))
                    else:
                        char = chr(int(name))
                    self.current.append(char)
                except (ValueError, OverflowError):
                    pass

        def _close_paragraph(self):
            text = ''.join(self.current).strip()
            # Limpar tabs e espaços múltiplos dentro da frase
            text = re.sub(r'[\t\r]+', ' ', text)
            text = re.sub(r'  +', ' ', text)
            if text and len(text) > 2:
                self.paragraphs.append(text)
            self.in_para = False
            self.current = []

        def get_text(self):
            # Fechar parágrafo pendente
            if self.in_para and self.current:
                self._close_paragraph()
            return '\n\n'.join(self.paragraphs)

    try:
        with zipfile.ZipFile(file_path) as z:
            all_names = z.namelist()

            # ── Ler ordem correcta via OPF/spine ─────────────────────────────
            opf_names   = [n for n in all_names if n.endswith('.opf')]
            spine_order = []

            if opf_names:
                opf_content = z.read(opf_names[0]).decode('utf-8', errors='ignore')

                # Extrair IDs do spine (ordem de leitura)
                spine_ids  = re.findall(r'<itemref\s+idref=["\']([^"\']+)["\']',
                                        opf_content)

                # Mapear ID → href
                id_to_href = dict(re.findall(
                    r'<item\s[^>]*\bid=["\']([^"\']+)["\'][^>]*\bhref=["\']([^"\']+)["\']',
                    opf_content
                ))
                # Também tentar href antes de id
                id_to_href.update(dict(
                    (b, a) for a, b in re.findall(
                        r'<item\s[^>]*\bhref=["\']([^"\']+)["\'][^>]*\bid=["\']([^"\']+)["\']',
                        opf_content
                    )
                ))

                base_dir = str(Path(opf_names[0]).parent)
                for sid in spine_ids:
                    href = id_to_href.get(sid, '')
                    if href:
                        if base_dir and base_dir != '.':
                            full = f"{base_dir}/{href}"
                        else:
                            full = href
                        # Normalizar separadores
                        full = re.sub(r'/{2,}', '/', full)
                        spine_order.append(full)

            # ── Fallback: ordenar por nome ────────────────────────────────────
            if not spine_order:
                spine_order = sorted([
                    n for n in all_names
                    if (n.endswith('.xhtml') or n.endswith('.html'))
                    and not any(skip in n.lower() for skip in [
                        'toc', 'nav', 'cover', 'copyright',
                        'title', 'colophon', 'dedication', 'halftitle',
                    ])
                ])

            # ── Extrair texto de cada ficheiro ────────────────────────────────
            parts = []
            for name in spine_order:
                # Resolver nome se não existir exactamente
                if name not in all_names:
                    candidates = [n for n in all_names
                                  if n.endswith(Path(name).name)]
                    if candidates:
                        name = candidates[0]
                    else:
                        continue

                try:
                    content = z.read(name).decode('utf-8', errors='ignore')
                    parser  = EpubParser()
                    parser.feed(content)
                    part    = parser.get_text()
                    if part.strip():
                        parts.append((name, part))
                except Exception as e:
                    logger.warning(f"Erro ao ler {name}: {e}")

            return parts

    except Exception as e:
        logger.error(f"Erro ao ler epub {file_path}: {e}")
        raise


def _clean_epub_text(text: str) -> str:
    """Limpeza de parágrafos do EPUB (títulos, lixo de metadados)."""

    # ── Limpeza final ─────────────────────────────────────────────────
    paragraphs = text.split('\n\n')
    cleaned    = []
    for p in paragraphs:
        p = p.strip()
        if not p:
            continue

        # Ignorar títulos de capítulo/parte
        if re.match(
            r'^(Capítulo|Livro|Parte|Chapter|Book|Part|'
            r'I|II|III|IV|V|VI|VII|VIII|IX|X|XI|XII|XIII|'
            r'XIV|XV|XVI|XVII|XVIII|XIX|XX)'
            r'\s*[\dIVXLCM]*\.?\s*$',
            p, re.IGNORECASE
        ):
            continue

        # Ignorar linhas só com número
        if re.match(r'^\d+\.?\s*$', p):
            continue

        # Ignorar metadata Standard Ebooks / Gutenberg
        if any(x in p for x in [
            'standardebooks.org', 'Standard Ebooks',
            'Creative Commons', 'Projeto Gutenberg',
            'domínio público', 'direitos de autor',
            'epub:type', 'publicationtype',
            'transcriber', 'proofreader',
        ]):
            continue

        cleaned.append(p)

    result = '\n\n'.join(cleaned)
    logger.info(
        f"epub extraído: {len(cleaned)} parágrafos, "
        f"{len(result)} chars"
    )
    return result


def _extract_epub(file_path: str) -> str:
    """Extrai texto do epub preservando estrutura de parágrafos."""
    return _clean_epub_text(
        "\n\n".join(part for _name, part in _epub_parts(file_path))
    )


def epub_spine_paragraphs(file_path: str) -> list[tuple[str, list[str]]]:
    """Parágrafos de cada ficheiro do spine, com o nome do ficheiro.

    Serve para mapear o índice do EPUB (toc.ncx/nav) para o texto
    extraído: o primeiro parágrafo que sobrevive à limpeza marca o
    início do capítulo.
    """
    return [
        (name, [p.strip() for p in part.split("\n\n") if p.strip()])
        for name, part in _epub_parts(file_path)
    ]


def _extract_txt(file_path: str) -> str:
    """
    Lê ficheiro de texto simples com detecção automática de encoding.
    Normaliza quebras de linha e garante parágrafos com \\n\\n.
    """
    # cp1252 antes de latin-1: o latin-1 aceita qualquer byte, por isso
    # ficheiros cp1252 com “…”, “—” ou “ç” ficavam com caracteres de controlo.
    for encoding in ('utf-8-sig', 'utf-8', 'cp1252', 'latin-1'):
        try:
            text = Path(file_path).read_text(encoding=encoding)
            # Normalizar quebras de linha
            text = text.replace('\r\n', '\n').replace('\r', '\n')
            # Limpar tabs
            text = re.sub(r'\t', ' ', text)
            # Limpar espaços múltiplos
            text = re.sub(r' {2,}', ' ', text)
            # Normalizar parágrafos: 3+ newlines → 2
            text = re.sub(r'\n{3,}', '\n\n', text)
            logger.info(
                f"txt extraído: {len(text.split(chr(10)*2))} parágrafos, "
                f"{len(text)} chars"
            )
            return text
        except UnicodeDecodeError:
            continue

    raise ValueError(
        f"Não foi possível ler {file_path} "
        f"com nenhum encoding conhecido (utf-8, latin-1, cp1252)."
    )


def _extract_pdf(file_path: str) -> str:
    """
    Extrai texto de PDF com PyMuPDF, reconstruindo parágrafos.

    A UI já oferecia *.pdf no seletor de ficheiros e o PyMuPDF estava nas
    requirements, mas extract_text() rejeitava o formato — o utilizador
    escolhia um PDF e recebia um erro. Aqui junta-se cada página num bloco
    e recompõem-se parágrafos a partir das quebras de linha do PDF:
    linha terminada em pontuação final + linha seguinte começada por
    maiúscula inicia novo parágrafo; caso contrário, a linha é continuação
    (hifenização de fim de linha incluída).
    """
    try:
        import pymupdf  # PyMuPDF >= 1.24
    except ImportError:  # versões antigas expõem-se como 'fitz'
        import fitz as pymupdf

    paragraphs = []
    with pymupdf.open(file_path) as doc:
        for page in doc:
            raw = page.get_text("text")
            if not raw:
                continue
            current = []
            for line in raw.splitlines():
                line = line.strip()
                if not line:
                    if current:
                        paragraphs.append(" ".join(current))
                        current = []
                    continue
                if current and current[-1].endswith("-"):
                    current[-1] = current[-1][:-1] + line
                elif current and not re.search(r'[.!?…:;"\'»]\s*$', current[-1]):
                    current.append(line)
                elif current and line[:1].islower():
                    current.append(line)
                else:
                    if current:
                        paragraphs.append(" ".join(current))
                    current = [line]
            if current:
                paragraphs.append(" ".join(current))

    cleaned = []
    for p in paragraphs:
        p = re.sub(r'[\t\r]+', ' ', p)
        p = re.sub(r' {2,}', ' ', p).strip()
        if len(p) > 2:
            cleaned.append(p)

    result = "\n\n".join(cleaned)
    logger.info(f"pdf extraído: {len(cleaned)} parágrafos, {len(result)} chars")
    return result


def extract_text(file_path: str) -> str:
    """
    Ponto de entrada principal.
    Extrai texto de epub, txt ou pdf.
    Retorna texto com parágrafos separados por \\n\\n.
    """
    path   = Path(file_path)
    suffix = path.suffix.lower()

    if suffix == '.epub':
        return _extract_epub(file_path)
    elif suffix == '.txt':
        return _extract_txt(file_path)
    elif suffix == '.pdf':
        return _extract_pdf(file_path)
    else:
        raise ValueError(f"Formato não suportado: {suffix}")