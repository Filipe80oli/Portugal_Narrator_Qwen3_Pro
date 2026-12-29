# core/direct_speech.py
# ─── Parser gramatical de discurso directo (PT-PT) ─────────────────────────
#
# O modelo de linguagem é bom a separar texto, mas não é uma gramática: corta
# tags a meio («Dave disse a Vince» chega como «disse a Vince»), transforma
# narração em fala e confunde sujeito com destinatário. Este módulo relê o
# texto original e impõe a estrutura sintáctica antes de o modelo opinar.
#
# Princípios:
#   1. A pontuação é uma convenção, não uma prova. Um travessão pode abrir uma
#      fala, uma tag ou um parêntese narrativo; a decisão é gramatical.
#   2. O sujeito do verbo dicendi é quem fala. O objecto indirecto («disse a
#      Vince») e o vocativo («Garrett, ...») nunca são o falante.
#   3. Uma tag pura é lida pela voz narrativa; uma tag+discurso pertence a
#      quem fala na parte falada.
#   4. Na dúvida, não se inventa: devolve-se None e a Fase 3 (ou o utilizador)
#      decide. Uma atribuição errada é pior do que uma ausência.
#
# O parser não substitui os segmentos: reconcilia os segmentos existentes por
# texto normalizado. Assim preserva os índices, as pausas e todo o trabalho
# manual já feito sobre a análise.

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

from core.speaker_attribution import (
    _CharacterIndex,
    _DICENDI,
    _character_gender,
    _is_scene_heading,
    _is_scene_shift,
    _norm,
    _set_attribution,
    _slug,
)

# Formas que não estão na lista principal de verbos dicendi, mas aparecem em
# tags portuguesas. As perífrases «quis saber» / «quer saber» também contam.
_EXTRA_VERBS = (
    "perguntando", "dizendo", "respondendo", "murmurando", "gritando",
    "exclamando", "replicando", "continuando", "insistindo", "explicando",
    "pedindo", "implorando", "sussurrando", "cochichando", "concordando",
    "observando", "comentando", "anunciando", "declarando", "afirmando",
    "negando", "confessando", "admitindo", "reconhecendo", "prometendo",
    "jurando", "garantindo", "avisando", "alertando", "exigindo",
    "ordenando", "pedindo", "segredando", "retrucando", "redarguindo",
    "decidiu", "decidiu", "interrompeu", "interrompia", "encorajou",
    "explicou", "explicava", "acrescentou", "confirmou", "concordou",
    "protestou", "reclamou", "sugeriu", "informou", "lembrou",
    "quis saber", "quer saber", "queria saber", "querendo saber",
)
_SPEECH_VERBS = tuple(dict.fromkeys(tuple(_DICENDI) + _EXTRA_VERBS))
_VERB_ALT = "|".join(sorted((re.escape(v) for v in _SPEECH_VERBS),
                            key=len, reverse=True))
_VERB_RX = re.compile(
    rf"\b(?:{_VERB_ALT})(?:-(?:lhe|lhes|me|te|nos|vos))?\b",
    re.IGNORECASE,
)

_NAME_TOKEN = r"[A-ZÁÂÃÀÉÊÍÓÔÕÚÇ][\wÀ-ÿ'’-]*"
_NAME = rf"{_NAME_TOKEN}(?:\s+{_NAME_TOKEN}){{0,2}}"

# Papéis/descrições que funcionam como sujeito ou objecto de uma tag.
_ROLE_NOUNS = (
    "jovem", "rapaz", "rapariga", "moça", "moço", "menina", "menino",
    "garota", "garoto", "mulher", "homem", "adolescente", "criança",
    "senhor", "senhora", "doutor", "doutora", "sr", "sra", "dr", "dra",
    "outro", "outra", "velho", "velha", "altão", "baixinho", "mais baixo",
    "mais alto",
    "mais velho", "mais novo", "investigador", "professor", "professora",
)
_ROLE_ALT = "|".join(sorted((re.escape(v) for v in _ROLE_NOUNS),
                            key=len, reverse=True))
_FAMILY_NOUNS = (
    "mãe", "pai", "irmã", "irmão", "irmãs", "irmãos", "tia", "tio",
    "avó", "avô", "prima", "primo", "filha", "filho", "esposa", "esposo",
    "marido", "mulher", "noiva", "noivo",
)
_FAMILY_ALT = "|".join(sorted((re.escape(v) for v in _FAMILY_NOUNS),
                              key=len, reverse=True))
# Palavras que aparecem com maiúscula no início de uma frase e que o regex
# de nomes confundiria com o sujeito de uma tag («Primeira fala do Tanner»).
_NON_NAME_WORDS = {
    "primeira", "primeiro", "segunda", "segundo", "terceira", "terceiro",
    "ultima", "ultimo", "outra", "outro", "resposta", "pergunta", "fala",
    "voz", "silencio", "depois", "entao", "agora", "ainda", "tambem",
}
_ROLE_RX = re.compile(rf"\b(?:{_ROLE_ALT})\b", re.IGNORECASE)
_ROLE_DETAIL_RX = re.compile(
    rf"\b(?:o|a|os|as)\s+({_ROLE_ALT})"
    rf"(?:\s+(?:de|do|da|dos|das|com)\s+([\wÀ-ÿ]+(?:\s+[\wÀ-ÿ]+)?))?",
    re.IGNORECASE,
)
_PRONOUN_RX = re.compile(r"\b(ele|ela|eles|elas)\b", re.IGNORECASE)
_ADVERB_RX = re.compile(
    r"^(?:novamente|por fim|então|depois|agora|ainda|já|baixinho|devagar|"
    r"em voz alta|em voz baixa|por último|também|só|apenas)\b",
    re.IGNORECASE,
)
_ARTICLE = r"(?:o|a|os|as)"
_OBJECT_PREP = r"(?:a|ao|à|para|com|de|do|da|dos|das|em|no|na)"

_DIALOGUE_MARKERS = "—–«»\"“”'"
# Inferências de ordem/presença: não podem substituir uma atribuição
# existente que o modelo já tinha acertado (ver reconcile_segments).
_WEAK_GRAMMAR_ROLES = frozenset({
    "alternation", "alternation_recent", "backward_alternation",
    "single_local",
})
_QUOTE_RX = re.compile(
    r"«([^»]{1,1200})»|“([^”]{1,1200})”|\"([^\"\n]{1,1200})\"",
    re.DOTALL,
)
_DASH_RX = re.compile(r"[—–]")
_WORD_RX = re.compile(r"[a-z0-9à-ÿ]{3,}")


# ─── Normalização local ────────────────────────────────────────────────────
def _clean(text: str) -> str:
    return (text or "").strip(" \t\r\n,;:—-–'\"“”«»")


# Verbos de acção mais frequentes na narração. A terminação sozinha não é uma
# etiqueta gramatical, mas serve para não transformar rótulos sem verbo
# («Resposta da Casey.») em narração quando o modelo já os leu como fala.
_ACTION_RX = re.compile(
    r"\b\w{3,}(?:ou|eu|iu|ava|avam|era|eram|aram|ado|ada|ando|endo|indo)\b",
    re.IGNORECASE,
)


def _looks_like_narration(text: str) -> bool:
    """Heurística conservadora: acção narrada, não um rótulo de fala."""
    t = (text or "").strip()
    if not t or any(mark in t for mark in _DIALOGUE_MARKERS):
        return False
    return bool(_ACTION_RX.search(t))


def _tag_has_trailing_speech(segment_text: str, unit: DiscourseUnit) -> bool:
    """True para «disse ele —, e o resto da fala» (tag + fala no mesmo corte)."""
    tag_text = (unit.text or "").strip()
    text = (segment_text or "").strip()
    if not tag_text or not text.startswith(tag_text):
        return False
    rest = text[len(tag_text):].strip(" \t\r\n-–—,.;:")
    return len(rest.split()) >= 2 and any(ch.isalpha() for ch in rest)


def _tag_prefix_starts_speech(segment_text: str, unit: DiscourseUnit) -> bool:
    """O segmento começa pela tag, mas o candidato é a fala que vem depois."""
    if not unit.tag or not unit.tag.raw:
        return False
    tag = unit.tag.raw.strip()
    text = (segment_text or "").strip()
    if not tag or not text.lower().startswith(tag.lower()):
        return False
    rest = text[len(tag):].strip(" \t\r\n-–—,.;:")
    return len(rest.split()) >= 2 and any(ch.isalpha() for ch in rest)


def _is_narration_label(segment_text: str, full_text: str) -> bool:
    """Rótulo de cartaz/legenda, não fala de personagem.

    «... o cartaz pendurado na porta de “aberto” para “fechado”» é narração.
    A busca de contexto impede tratar qualquer «fechado» solto como rótulo.
    """
    t = (segment_text or "").strip()
    if not t or len(t.split()) > 3 or any(ch in t for ch in "?!.,;:"):
        return False
    if t[:1].isupper():
        return False
    low = (full_text or "").lower()
    needle = t.lower()
    start = low.find(needle)
    if start < 0:
        return False
    context = low[max(0, start - 180):start]
    return bool(re.search(
        r"\b(?:cartaz|letreiro|placa|legenda|inscri[çc][aã]o|"
        r"dizia(?:\s+simplesmente)?|escrito)\b",
        context,
    ))


def _is_first_person(text: str) -> bool:
    """Marcas fortes de narração/diálogo em primeira pessoa."""
    return bool(re.search(
        r"\b(?:eu|me|mim|comigo|meu|minha|meus|minhas|nós|nosso|nossa|"
        r"nossos|nossas)\b",
        text or "",
        re.IGNORECASE,
    ))


def _looks_like_speech(text: str) -> bool:
    """Sinais mínimos de que um trecho é fala, não descrição."""
    t = (text or "").strip()
    if not t:
        return False
    if t[:1] in "—–«\"“'":
        return True
    if re.search(r"[?!]", t):
        return True
    if re.search(
        r"\b(?:eu|me|mim|comigo|meu|minha|meus|minhas|nós|nosso|nossa|"
        r"nossos|nossas|tu|te|ti|contigo|teu|tua|teus|tuas|você|vocês|"
        r"vos|vosso|vossa)\b",
        t,
        re.IGNORECASE,
    ):
        return True
    # Respostas curtas típicas de diálogo (sem verbo).
    if len(t.split()) <= 4 and re.match(
        r"^(?:não|sim|claro|talvez|nunca|jamais|agora|depois|aqui|ali|"
        r"olá|adeus|obrigado|obrigada|por favor|desculpa|desculpe)\b",
        t,
        re.IGNORECASE,
    ):
        return True
    return False


# ─── Modelo de tag ─────────────────────────────────────────────────────────
@dataclass
class TagInfo:
    """Referência gramatical extraída de uma tag.

    `subject_kind` é "name", "role", "pronoun" ou "none". `object` é o
    destinatário explícito («disse a Vince»), que nunca é o falante.
    """
    subject: Optional[str] = None
    subject_kind: str = "none"
    gender: Optional[str] = None
    object: Optional[str] = None
    verb: str = ""
    start: int = 0
    end: int = 0
    confidence: float = 0.0
    raw: str = ""


@dataclass
class DiscourseUnit:
    paragraph: int
    start: int
    end: int
    text: str
    kind: str  # speech | tag | narration
    marker: str = ""
    tag: Optional[TagInfo] = None
    tag_before: Optional[TagInfo] = None
    tag_after: Optional[TagInfo] = None
    speaker: Optional[str] = None
    confidence: float = 0.0
    # Para diagnóstico/estatística.
    role: str = ""

    @property
    def norm(self) -> str:
        return _norm(self.text)


@dataclass
class GrammarStats:
    paragraphs: int = 0
    speech_units: int = 0
    tag_units: int = 0
    narration_units: int = 0
    retyped_speech: int = 0
    retyped_tag: int = 0
    retyped_narration: int = 0
    assigned: int = 0
    protected: int = 0
    unresolved: int = 0


# ─── Sujeito e objecto de uma tag ──────────────────────────────────────────
def _subject_after(clause: str, pos: int) -> Tuple[
    Optional[str], str, Optional[str], int, int, Optional[str]
]:
    """Lê o sujeito posposto ao verbo.

    Devolve (texto, tipo, género, início, fim, objecto). Um nome próprio
    precedido de «a» é objecto indirecto, não sujeito: «Dave disse a Vince».
    """
    tail = clause[pos:]
    offset = pos
    tail = tail.lstrip(" \t,;:")
    offset += len(clause[pos:]) - len(tail)

    # Clíticos já consumidos pelo regex do verbo; aqui só restam advérbios.
    for _ in range(2):
        m = _ADVERB_RX.match(tail)
        if not m:
            break
        tail = tail[m.end():].lstrip()
        offset += m.end()
        # m.end() inclui espaços iniciais no pós-processamento; recalcular
        # apenas para a posição aproximada do diagnóstico.

    # «disse a Vince»: objecto indirecto.
    m = re.match(rf"{_OBJECT_PREP}\s+({_NAME})\b", tail)
    if m:
        name = _clean(m.group(1))
        return None, "none", None, offset, offset + m.end(), name

    # «disse a minha mãe», «perguntou o meu irmão»: possessivo + parente.
    m = re.match(
        rf"(?:o|a|os|as)\s+(?:meu|minha|meus|minhas|teu|tua|teus|tuas|"
        rf"seu|sua|seus|suas|nosso|nossa|nossos|nossas)\s+({_FAMILY_ALT})\b",
        tail, re.IGNORECASE,
    )
    if m:
        role = m.group(1).lower()
        return role, "role", None, offset, offset + m.end(), None

    # «disse o pai», «disse a moça de cabelos escuros».
    m = _ROLE_DETAIL_RX.match(tail)
    if m:
        role = m.group(1).lower()
        detail = (m.group(2) or "").strip().lower()
        value = f"{role} de {detail}" if detail else role
        return value, "role", None, offset, offset + m.end(), None

    # «disse o Dave»: artigo + nome próprio; «disse a Maria» é ambíguo em
    # português, mas na convenção narrativa «disse a Maria» costuma ser
    # objecto indirecto. Só aceitamos artigo masculino como sujeito.
    m = re.match(rf"(?:o|os)\s+({_NAME})\b", tail)
    if m:
        name = _clean(m.group(1))
        return name, "name", None, offset, offset + m.end(), None
    m = re.match(rf"a\s+({_NAME})\b", tail)
    if m:
        # «disse a Maria» → destinatário. O caso «disse a moça» já foi
        # apanhado como role acima.
        return None, "none", None, offset, offset + m.end(), _clean(m.group(1))

    m = _PRONOUN_RX.match(tail)
    if m:
        pronoun = m.group(1).lower()
        gender = "f" if pronoun in ("ela", "elas") else "m"
        return pronoun, "pronoun", gender, offset, offset + m.end(), None

    # Nome próprio sem artigo. A primeira palavra depois do verbo é o sujeito.
    m = re.match(rf"({_NAME})\b", tail)
    if m:
        name = _clean(m.group(1))
        return name, "name", None, offset, offset + m.end(), None

    return None, "none", None, offset, offset, None


def _subject_before(clause: str, pos: int) -> Tuple[
    Optional[str], str, Optional[str], int, int
]:
    """Lê o sujeito anteposto: «Dave disse», «Kaitlyn perguntou»."""
    tail = clause[:pos].rstrip(" \t,;:")
    # Remover adjuntos intercalados no fim («Kaitlyn, por fim, perguntou»).
    for _ in range(2):
        new_tail = re.sub(
            r"(?:,\s*)?(?:por fim|então|depois|agora|ainda|já|também|"
            r"só|apenas)\s*$",
            "",
            tail,
            flags=re.IGNORECASE,
        ).rstrip(" \t,;:")
        if new_tail == tail:
            break
        tail = new_tail
    if not tail:
        return None, "none", None, 0, 0

    m = re.search(rf"({_NAME})\s*$", tail)
    if m:
        name = _clean(m.group(1))
        if _norm(name).split()[0] in _NON_NAME_WORDS:
            return None, "none", None, pos, pos
        # «... da Maria» é complemento, não sujeito. Só aceitamos o nome
        # quando está no fim do segmento antes do verbo e não precedido por
        # preposição.
        prefix = tail[:m.start(1)].rstrip()
        if not re.search(rf"{_OBJECT_PREP}\s*$", prefix, re.IGNORECASE):
            return name, "name", None, m.start(1), m.end(1)

    m = re.search(rf"(?:{_ARTICLE}\s+)?({_ROLE_ALT})\s*$", tail, re.IGNORECASE)
    if m:
        role = m.group(1).lower()
        return role, "role", None, m.start(0), m.end(0)

    return None, "none", None, pos, pos


def parse_tag(clause: str) -> Optional[TagInfo]:
    """Extrai a referência gramatical de uma tag, se houver."""
    text = _clean(clause)
    if not text or _QUOTE_RX.search(text):
        return None
    verb_match = _VERB_RX.search(text)
    if not verb_match:
        return None

    before = _subject_before(text, verb_match.start())
    after = _subject_after(text, verb_match.end())
    b_subject, b_kind, b_gender, _bs, _be = before
    a_subject, a_kind, a_gender, _as, _ae, a_object = after

    subject = b_subject or a_subject
    kind = b_kind if b_subject else a_kind
    gender = b_gender if b_subject else a_gender

    # Se o sujeito posposto é pronome e o anteposto também existe, o
    # anteposto é o sujeito; se o posposto é um nome e o anteposto é um
    # pronome, também é o anteposto (ex.: «Ele disse Dave» é raro; a leitura
    # conservadora fica com o sujeito explícito antes do verbo).
    if b_subject and a_subject and b_kind not in ("pronoun",):
        subject, kind, gender = b_subject, b_kind, b_gender
    if not subject:
        kind, gender = "none", None

    raw = text
    confidence = 0.0
    if subject:
        confidence = 0.9 if len(text) <= 160 else 0.65
    elif a_object:
        confidence = 0.35
    else:
        confidence = 0.25

    return TagInfo(
        subject=subject,
        subject_kind=kind,
        gender=gender,
        object=a_object,
        verb=verb_match.group(0),
        start=verb_match.start(),
        end=verb_match.end(),
        confidence=confidence,
        raw=raw,
    )


# ─── Unidades de discurso num parágrafo ────────────────────────────────────
def _dash_chunks(paragraph: str) -> List[Tuple[str, int, int]]:
    """Divide pelos travessões fora de aspas, preservando posições.

    Devolve os pedaços de texto (incluindo vazios) na ordem. O índice par é
    narração/tag e o ímpar é fala na convenção clássica.
    """
    quote_depth = 0
    dashes: List[int] = []
    for i, ch in enumerate(paragraph):
        if ch in "«“\"":
            quote_depth += 1
        elif ch in "»”\"" and quote_depth:
            quote_depth -= 1
        elif ch in "—–" and quote_depth == 0:
            dashes.append(i)

    if not dashes:
        return [(paragraph, 0, len(paragraph))]

    chunks: List[Tuple[str, int, int]] = []
    start = 0
    for pos in dashes:
        chunks.append((paragraph[start:pos], start, pos))
        start = pos + 1
    chunks.append((paragraph[start:], start, len(paragraph)))
    return chunks


def _tag_for_clause(clause: str) -> Optional[TagInfo]:
    if not clause.strip() or any(mark in clause for mark in _DIALOGUE_MARKERS):
        return None
    # A tag pode estar seguida de narração no mesmo pedaço do travessão
    # («Dave disse a Vince… A Linda Lisa era um barco.»). Só a primeira frase
    # pode provar a tag; o resto é contexto e não pode fornecer o sujeito.
    sentences = re.split(r"(?<=[.!?…])\s+", clause.strip())
    probe = sentences[0] if sentences else clause
    if len(sentences) > 1 and len(_clean(probe).split()) > 18:
        return None
    # «A garota não respondeu» é narração; a negação não pertence ao sujeito
    # de uma tag dicendi.
    if re.search(r"\b(?:não|nunca|jamais)\b", probe, re.IGNORECASE):
        return None
    tag = parse_tag(probe)
    if not tag:
        return None
    if tag.subject:
        return tag
    # Sem sujeito, é preciso uma prova forte. «Fala»/«grito»/«conta» também
    # são substantivos; «Primeira fala do Tanner» não é uma tag. Só aceitamos
    # um verbo inequívoco no início de uma cláusula curta.
    verb = _norm(tag.verb.replace("-", " ")).split()[0] if tag.verb else ""
    ambiguous = {
        "fala", "falo", "falam", "falava", "falavam", "falaram", "falei",
        "grito", "gritam", "gritava", "gritavam", "gritaram", "conta",
        "contam", "contava", "contavam", "contaram", "comecou", "comeca",
        "comecam", "comecaram", "tornou", "torna", "tornam", "tornaram",
        "leu", "le", "leem", "leram",
    }
    if verb in ambiguous or tag.start > 2:
        return None
    if len(_clean(clause).split()) > 14:
        return None
    return tag



_TAG_COMPLEMENT_RX = re.compile(
    r"\b(?:que|se|mas|porque|quando|enquanto|pois)\b", re.IGNORECASE
)


def is_isolated_speech_tag(text: str) -> bool:
    """True para uma etiqueta isolada que o modelo pode ter tipado como fala.

    Conservador: começa por verbo dicendi em minúscula (convenção da tag
    depois do travessão), tem sujeito reconhecido pelo parser, é curta e não
    tem discurso relatado nem marcas de fala. «Disse Carlos.» com maiúscula
    não é convertido: pode ser uma fala curta legítima.
    """
    t = _clean(text)
    if not t or not t[0].islower() or len(t.split()) > 10:
        return False
    if any(mark in t for mark in "—–«»\"“”"):
        return False
    if _TAG_COMPLEMENT_RX.search(t):
        return False
    tag = parse_tag(t)
    if not tag or not tag.subject or tag.confidence < 0.6:
        return False
    return tag.start <= 2


def _is_pure_tag_in_speech_slot(piece: str, tag: Optional[TagInfo]) -> bool:
    """Um pedaço ímpar (posição de fala) só é tag se for uma etiqueta pura.

    «— A minha professora diz que ...» (discurso relatado) e «— A Marta
    contou-me. Disse que ...» (várias frases) são falas. Uma tag pura em
    posição ímpar é uma etiqueta («— disse ele — Fala»), sem outra frase nem
    discurso relatado a seguir. Possessivos («disse a minha mãe») e tags
    longas continuam a ser tags.
    """
    if not tag:
        return False
    text = (piece or "").strip()
    if not text:
        return False
    # Várias frases: ponto/interrogação/exclamação seguido de mais texto.
    if re.search(r"[.!?…]\s+\S", text):
        return False
    verb = re.escape(tag.verb or "")
    if verb and re.search(rf"\b{verb}\s+(?:que|se)\b", text, re.IGNORECASE):
        return False
    return True


def _quote_units(paragraph: str, pi: int) -> List[DiscourseUnit]:
    units: List[DiscourseUnit] = []
    for match in _QUOTE_RX.finditer(paragraph):
        content = next((g for g in match.groups() if g is not None), "")
        if not content.strip():
            continue
        before = paragraph[max(0, match.start() - 100):match.start()]
        after = paragraph[match.end():match.end() + 100]
        tag = _tag_for_clause(before[-100:]) or _tag_for_clause(after[:100])
        body = _clean(content)
        if not body:
            continue
        # Aspas de uma palavra («génio») são citação/ironia, não fala.
        speech = bool(tag) or _looks_like_speech(body) or (
            len(body.split()) >= 5 and re.search(r"[.,!?;:]", body)
        )
        if not speech:
            continue
        units.append(DiscourseUnit(
            paragraph=pi,
            start=match.start(),
            end=match.end(),
            text=body if body == content.strip() else content.strip(),
            kind="speech",
            marker="quote",
            tag=tag,
            tag_after=tag,
        ))
    return units


def parse_paragraph(
    paragraph: str,
    pi: int,
) -> List[DiscourseUnit]:
    """Decompõe um parágrafo em unidades de fala/tag/narração."""
    text = paragraph or ""
    if not text.strip():
        return []

    dash_chunks = _dash_chunks(text)
    if len(dash_chunks) > 1:
        before_first = text[:dash_chunks[0][2]].strip()
        first_dash = _DASH_RX.search(text)
        starts_with_dash = bool(first_dash and first_dash.start() == 0)
        # Um travessão parentético no meio de uma frase não abre diálogo:
        # «Ele adorava – sempre gostara de crianças –, e Molly...». Só conta
        # como intro uma tag imediatamente antes do travessão, uma pausa
        # forte ou o início do parágrafo.
        tail_tag = _tag_for_clause(before_first[-100:])
        qualifies = (
            starts_with_dash
            or not before_first
            or bool(re.search(r"[:.!?…]\s*$", before_first))
            or bool(tail_tag and tail_tag.subject)
        )
        if not qualifies:
            # Travessão parentético: o parágrafo é narração, não lixo.
            quotes = _quote_units(text, pi)
            if quotes:
                return quotes
            return [DiscourseUnit(
                paragraph=pi, start=0, end=len(text), text=text.strip(),
                kind="narration", marker="dash",
            )]

        units: List[DiscourseUnit] = []
        for ci, (chunk, start, end) in enumerate(dash_chunks):
            piece = chunk.strip()
            if not piece:
                continue
            tag = _tag_for_clause(chunk)
            # A convenção alterna fala ímpar e tag/narração par. A gramática
            # tem prioridade: um pedaço com verbo dicendi e sujeito é tag,
            # mesmo no índice ímpar (ex.: «— disse ele — Fala»). Um verbo
            # dicendi sem sujeito dentro de uma fala clara («Foi você quem
            # contou...») não é tag; é a própria fala.
            is_odd = ci % 2 == 1
            tag_ok = bool(tag) and (
                tag.confidence >= 0.6 or not _looks_like_speech(piece)
            )
            # Na posição de fala (ímpar) só aceitamos uma etiqueta curta e
            # pura. Discurso relatado («A minha professora diz que...») ou
            # várias frases («A Marta contou-me. Disse que...») são falas.
            if tag_ok and is_odd and not _is_pure_tag_in_speech_slot(piece, tag):
                tag_ok = False
            if tag_ok:
                units.append(DiscourseUnit(
                    paragraph=pi, start=start, end=end, text=piece,
                    kind="tag", marker="dash", tag=tag,
                ))
                continue
            previous_is_tag = bool(units and units[-1].kind == "tag")
            if is_odd or (previous_is_tag and _looks_like_speech(piece)):
                if _looks_like_speech(piece) or is_odd:
                    units.append(DiscourseUnit(
                        paragraph=pi, start=start, end=end, text=piece,
                        kind="speech", marker="dash",
                    ))
                    continue
            units.append(DiscourseUnit(
                paragraph=pi, start=start, end=end, text=piece,
                kind="narration", marker="dash",
            ))

        # Associar tags adjacentes às falas. A tag depois da fala é a prova
        # forte; a tag antes serve de lead-in/continuação.
        for i, unit in enumerate(units):
            if unit.kind != "speech":
                continue
            if i > 0 and units[i - 1].kind == "tag":
                unit.tag_before = units[i - 1].tag
            if i + 1 < len(units) and units[i + 1].kind == "tag":
                unit.tag_after = units[i + 1].tag
            unit.tag = unit.tag_after or unit.tag_before
        return units

    quotes = _quote_units(text, pi)
    if quotes:
        # Texto fora das aspas é narração; as tags próximas já foram ligadas
        # em `_quote_units`.
        units = []
        cursor = 0
        for quote in quotes:
            if quote.start > cursor:
                gap = text[cursor:quote.start]
                if gap.strip():
                    tag = _tag_for_clause(gap)
                    units.append(DiscourseUnit(
                        paragraph=pi, start=cursor, end=quote.start,
                        text=gap.strip(),
                        kind="tag" if tag else "narration",
                        marker="quote", tag=tag,
                    ))
            units.append(quote)
            cursor = quote.end
        if cursor < len(text) and text[cursor:].strip():
            gap = text[cursor:]
            tag = _tag_for_clause(gap)
            units.append(DiscourseUnit(
                paragraph=pi, start=cursor, end=len(text), text=gap.strip(),
                kind="tag" if tag else "narration", marker="quote", tag=tag,
            ))
        return units

    tag = _tag_for_clause(text)
    if tag and len(_clean(text).split()) <= 40:
        return [DiscourseUnit(
            paragraph=pi, start=0, end=len(text), text=text.strip(),
            kind="tag", tag=tag,
        )]
    return [DiscourseUnit(
        paragraph=pi, start=0, end=len(text), text=text.strip(),
        kind="narration",
    )]


# ─── Resolução de sujeitos ─────────────────────────────────────────────────
def _gender_of(cid: str, characters: Dict[str, Any]) -> Optional[str]:
    data = characters.get(cid)
    if not isinstance(data, dict):
        return None
    return _character_gender(cid, data)


def _resolve_role(
    role: str,
    index: _CharacterIndex,
    characters: Dict[str, Any],
) -> Optional[str]:
    cid = index.resolve(role)
    if cid and cid != "narrator":
        return cid

    # «o altão», «o mais alto» → personagem cujo nome/descrição diz alto.
    key = _norm(role)
    tokens = [t for t in key.split() if t not in {
        "o", "a", "os", "as", "mais", "de", "do", "da", "dos", "das",
    }]
    if not tokens:
        return None
    for token in tokens:
        if token in {"alto", "alta", "altao", "alta", "alto"}:
            hits = {
                cid for cid, data in characters.items()
                if cid != "narrator"
                and isinstance(data, dict)
                and re.search(r"\b(?:alto|alta|altão|altao)\b",
                               f"{data.get('name', '')} {data.get('description', '')}",
                               re.IGNORECASE)
            }
            if len(hits) == 1:
                return hits.pop()
        if token in {"baixo", "baixa", "baixinho", "baixinha"}:
            hits = {
                cid for cid, data in characters.items()
                if cid != "narrator"
                and isinstance(data, dict)
                and re.search(r"\b(?:baixo|baixa|baixinho|baixinha)\b",
                               f"{data.get('name', '')} {data.get('description', '')}",
                               re.IGNORECASE)
            }
            if len(hits) == 1:
                return hits.pop()
        if token in {"tatuagem", "tatuado", "tatuada", "aranha"}:
            hits = {
                cid for cid, data in characters.items()
                if cid != "narrator"
                and isinstance(data, dict)
                and re.search(r"tatuag|tatuad|aranha",
                               f"{data.get('name', '')} {data.get('description', '')}",
                               re.IGNORECASE)
            }
            if len(hits) == 1:
                return hits.pop()
    return None


def _resolve_tag_subject(
    tag: TagInfo,
    index: _CharacterIndex,
    characters: Dict[str, Any],
    local_ids: Set[str],
    recent: Sequence[str],
) -> Optional[str]:
    if not tag:
        return None
    if tag.subject and tag.subject_kind == "name":
        cid = index.resolve(tag.subject)
        if cid and cid != "narrator":
            return cid
        # Um nome próprio fora do elenco é melhor do que uma voz inventada?
        # Não: a Fase 3 pode resolver por contexto. Não criar aqui.
        return None
    if tag.subject and tag.subject_kind == "role":
        return _resolve_role(tag.subject, index, characters)
    if not tag.subject and tag.object:
        # «disse a Marta»: o parser não conhece o elenco e guarda «Marta» como
        # objecto indirecto («disse a Vince»). Se o nome for de uma personagem
        # feminina, em PT-PT o «a» é sujeito; um destinatário masculino
        # continua a ser objecto. Com sujeito antes do verbo («Ana disse a
        # Marta»), o bloco anterior já devolveu a Ana.
        cid = index.resolve(tag.object)
        if cid and cid != "narrator" and _gender_of(cid, characters) == "f":
            return cid
    if tag.gender:
        # Nomes mencionados na própria tag («disse ele a Garrett») são o
        # interlocutor, não o falante.
        spoken_to = {
            index.resolve(match.group(1))
            for match in re.finditer(rf"\b({_NAME})\b", tag.raw or "")
        }

        def _fits(cid: str) -> bool:
            return (cid != "narrator" and cid not in spoken_to
                    and _gender_of(cid, characters) == tag.gender)

        pool = [cid for cid in local_ids if _fits(cid)]
        if len(pool) == 1:
            return pool[0]
        # Vários candidatos do mesmo género: `recent` guarda a ordem real
        # (o último falante fica no fim). Com um ou dois candidatos, o mais
        # recente ganha; com mais, a pista é fraca e não se adivinha.
        pool = [cid for cid in recent if _fits(cid)]
        if 0 < len(pool) <= 2:
            return pool[-1]
        # Numa cena com um único participante, «disse ele/ela» não é
        # ambíguo mesmo que a ficha de voz não declare o género: só há uma
        # pessoa presente a quem o pronome possa referir-se.
        local = [cid for cid in local_ids if cid != "narrator"]
        if len(local) == 1:
            return local[0]
    return None


def _remember_recent(recent: List[str], cid: str) -> None:
    """Move `cid` para o fim de `recent` e guarda os seis últimos falantes."""
    if cid in recent:
        recent.remove(cid)
    recent.append(cid)
    del recent[:-6]


# ─── Atribuição de falantes ────────────────────────────────────────────────
def _mentioned_ids(
    text: str,
    index: _CharacterIndex,
    characters: Dict[str, Any],
) -> Set[str]:
    """Nomes/papéis do elenco mencionados numa unidade não-falada."""
    found: Set[str] = set()
    for match in re.finditer(rf"\b({_NAME})\b", text):
        cid = index.resolve(match.group(1))
        if cid and cid != "narrator" and cid in characters:
            found.add(cid)
    for match in _ROLE_DETAIL_RX.finditer(text):
        role = match.group(1).lower()
        cid = _resolve_role(role, index, characters)
        if cid and cid != "narrator":
            found.add(cid)
    return found


def _pending_from_narration(
    units: Sequence[DiscourseUnit],
    index: _CharacterIndex,
    characters: Dict[str, Any],
) -> Optional[str]:
    """Quem a narração imediatamente anterior prepara para falar.

    Dois padrões seguros: «Glen ... admitiu» (verbo dicendi concreto) e
    «... voltou ao assunto:» (dois-pontos com um nome imediatamente antes).
    """
    narration = " ".join(
        unit.text for unit in units if unit.kind == "narration"
    ).strip()
    if not narration:
        return None
    tail = narration[-240:]

    # Discurso anunciado por dois-pontos: o nome mais próximo do fim é o
    # sujeito do próximo turno.
    if re.search(r"[:：]\s*$", tail):
        names = []
        for match in re.finditer(rf"\b({_NAME})\b", tail):
            cid = index.resolve(match.group(1))
            if cid and cid != "narrator" and cid in characters:
                names.append((match.start(), cid))
        if names:
            return names[-1][1]

    # Verbo de fala na última oração; escolher o nome mais próximo antes dele.
    verbs = list(_VERB_RX.finditer(tail))
    if not verbs:
        return None
    verb = verbs[-1]
    before = tail[max(0, verb.start() - 180):verb.start()]
    names = []
    for match in re.finditer(rf"\b({_NAME})\b", before):
        cid = index.resolve(match.group(1))
        if cid and cid != "narrator" and cid in characters:
            names.append((match.start(), cid))
    if len({cid for _, cid in names}) == 1:
        return names[-1][1]
    if names:
        # Vários nomes: o mais próximo do verbo é o sujeito provável.
        return names[-1][1]
    return None


def assign_speakers(
    units_by_paragraph: Dict[int, List[DiscourseUnit]],
    characters: Dict[str, Any],
    aliases: Optional[Dict[str, Sequence[str]]] = None,
    active_ids: Optional[Iterable[str]] = None,
) -> None:
    """Resolve falantes com estado de cena, tag, género e ordem do diálogo.

    A função é deliberadamente conservadora. Só atribui quando a prova
    gramatical ou a estrutura local a tornam inequívoca; o resto fica None.
    """
    index = _CharacterIndex(characters, aliases)
    active = {
        cid for cid in (active_ids or characters.keys())
        if cid and cid != "narrator" and cid in characters
    }
    recent: List[str] = []
    # Presença local não é o elenco inteiro do capítulo: é o que foi
    # mencionado nos últimos parágrafos. Sem esta janela, um nome visto
    # cinquenta páginas antes podia ganhar uma fala sem qualquer prova.
    scene_mentions: Dict[int, Set[str]] = {}
    scene_speakers: List[str] = []
    scene_history: Dict[int, List[str]] = {}
    last_paragraph_speech: Optional[str] = None
    last_paragraph_was_question = False
    pending_speaker: Optional[str] = None

    for pi in sorted(units_by_paragraph):
        units = units_by_paragraph[pi]
        if not units:
            continue
        # Cena nova: título, elipse temporal explícita ou mudança de cenário.
        first_text = units[0].text
        if _is_scene_heading(first_text) or _is_scene_shift(first_text):
            recent.clear()
            scene_mentions.clear()
            scene_speakers.clear()
            last_paragraph_speech = None
            last_paragraph_was_question = False
            pending_speaker = None

        # Nomes/papéis mencionados na narração e nas tags. A fala citada não
        # define presença por si: um nome dentro de uma fala pode ser o
        # interlocutor ou o assunto.
        mentioned_here: Set[str] = set()
        for unit in units:
            if unit.kind != "speech":
                mentioned_here |= _mentioned_ids(unit.text, index, characters)
            if unit.tag:
                if unit.tag.subject_kind == "name":
                    cid = index.resolve(unit.tag.subject)
                    if cid and cid != "narrator":
                        mentioned_here.add(cid)
                elif unit.tag.subject_kind == "role":
                    cid = _resolve_role(unit.tag.subject, index, characters)
                    if cid and cid != "narrator":
                        mentioned_here.add(cid)
                if unit.tag.object:
                    cid = index.resolve(unit.tag.object)
                    if cid and cid != "narrator":
                        mentioned_here.add(cid)
        scene_mentions[pi] = mentioned_here

        local_ids: Set[str] = set()
        for p in range(max(0, pi - 4), pi + 1):
            local_ids |= scene_mentions.get(p, set())
        # `recent` serve para resolver pronomes («disse ele»), não para
        # inventar presença: um falante de há quatro parágrafos não é
        # automaticamente um dos dois interlocutores desta cena.

        # Primeiro, resolver tags explícitas. Isso também revela quem fala
        # nos parágrafos seguintes sem tag.
        for unit in units:
            if unit.kind != "tag" or not unit.tag:
                continue
            cid = _resolve_tag_subject(
                unit.tag, index, characters, local_ids, recent
            )
            if cid:
                unit.speaker = cid
                _remember_recent(recent, cid)
                if cid not in scene_speakers:
                    scene_speakers.append(cid)

        previous_speech_in_paragraph: Optional[str] = None
        current_paragraph_speakers: List[str] = []
        for i, unit in enumerate(units):
            if unit.kind != "speech":
                if unit.kind == "tag" and unit.speaker:
                    # A tag entre duas falas pode ser a continuação do mesmo
                    # falante; não fecha o turno por si.
                    previous_speech_in_paragraph = unit.speaker
                continue

            cid: Optional[str] = None
            proof = ""

            # 0) A narração anterior nomeou quem ia falar.
            if pending_speaker and not any(
                (unit.tag_after, unit.tag_before, unit.tag)
            ):
                cid = pending_speaker
                proof = "narration_lead"
                pending_speaker = None

            # 1) Tag explícita depois da fala («— Fala — disse X»).
            for tag in (unit.tag_after, unit.tag_before, unit.tag):
                if not tag:
                    continue
                cid = _resolve_tag_subject(tag, index, characters, local_ids, recent)
                if cid:
                    proof = "tag"
                    break
                # Tag sem sujeito mas com pronome: o género pode resolver.
                if tag.gender:
                    candidates = [
                        c for c in local_ids
                        if c != "narrator"
                        and _gender_of(c, characters) == tag.gender
                    ]
                    if len(candidates) == 1:
                        cid = candidates[0]
                        proof = "tag_gender"
                        break

            # 2) Tag anterior no mesmo parágrafo, sem sujeito: continuação.
            if not cid and previous_speech_in_paragraph and unit.tag_before:
                cid = previous_speech_in_paragraph
                proof = "continuation"

            # 3) Um único participante local: a fala é dele, desde que não
            # seja uma citação/legenda e não esteja apenas a repetir o turno
            # anterior numa pergunta (aí o interlocutor é outro).
            if not cid:
                # Quem já falou neste parágrafo está presente, mesmo que a
                # narração/janela local não o tenha nomeado (ex.: «— Marta?
                # — O velho franziu o rosto. — Ela anda...»).
                participants = set(local_ids) | set(current_paragraph_speakers)
                candidates = [
                    c for c in participants if c in active and c != "narrator"
                ]
                previous = (
                    previous_speech_in_paragraph
                    or last_paragraph_speech
                    or (recent[-1] if recent else None)
                )
                current_question = "?" in unit.text
                if (
                    len(candidates) == 1
                    and unit.marker != "quote"
                    and not (
                        candidates[0] == previous
                        and (last_paragraph_was_question or current_question)
                    )
                ):
                    cid = candidates[0]
                    proof = "single_local"

            # 4) Alternância local: dois participantes presentes, um turno
            # anterior e uma pergunta. A pergunta é a prova mais forte de
            # que o turno mudou; uma frase curta isolada não chega.
            if not cid:
                previous = (
                    previous_speech_in_paragraph
                    or last_paragraph_speech
                    or (recent[-1] if recent else None)
                )
                participants = set(local_ids) | set(current_paragraph_speakers)
                people = [
                    c for c in participants
                    if c in active and c != "narrator"
                ]
                current_question = "?" in unit.text
                if len(people) == 2 and previous in people:
                    other = next(c for c in people if c != previous)
                    if last_paragraph_was_question or current_question:
                        cid = other
                        proof = "alternation"
                elif current_question and previous:
                    # Há cenas em que a narração não repete o nome do outro
                    # interlocutor; os dois últimos falantes ainda são prova
                    # suficiente para uma pergunta directa.
                    others = [
                        c for c in dict.fromkeys(reversed(recent))
                        if c in active and c != "narrator" and c != previous
                    ]
                    if len(others) == 1:
                        cid = others[0]
                        proof = "alternation_recent"

            # 5) Vocativo explícito na fala: o interlocutor é o outro nome
            # local. Não usar o próprio vocativo como falante.
            if not cid:
                vocatives = {
                    index.resolve(m.group(1))
                    for m in re.finditer(
                        rf"\b({_NAME})\b", unit.text
                    )
                    if re.search(r",\s*$|^\s*,", unit.text[
                        max(0, m.start() - 2):m.end() + 2
                    ])
                }
                vocatives.discard(None)
                if vocatives and len(local_ids - vocatives) == 1:
                    cid = next(iter(local_ids - vocatives))
                    proof = "vocative"

            if cid:
                unit.speaker = cid
                unit.confidence = max(unit.confidence, 0.75)
                unit.role = proof
                _remember_recent(recent, cid)
                if cid not in scene_speakers:
                    scene_speakers.append(cid)
                if cid not in current_paragraph_speakers:
                    current_paragraph_speakers.append(cid)
                previous_speech_in_paragraph = cid
            else:
                unit.confidence = 0.0
                previous_speech_in_paragraph = None

        if current_paragraph_speakers:
            last_paragraph_speech = current_paragraph_speakers[-1]
        # Um parágrafo só de narração pode anunciar o falante seguinte.
        if not any(unit.kind == "speech" for unit in units):
            pending_speaker = _pending_from_narration(
                units, index, characters
            )
        else:
            # A fala deste parágrafo fecha o anúncio; não o passar adiante.
            pending_speaker = None
        # A pergunta que fecha o parágrafo prepara a alternância do próximo.
        last_paragraph_was_question = any(
            unit.kind == "speech" and "?" in unit.text
            for unit in units
        )
        scene_history[pi] = [
            cid for cid in scene_speakers if cid in active
        ]

    # ── Alternância para trás ─────────────────────────────────────────────
    # Numa conversa sem tags, a fala final pode estar ancorada (por exemplo,
    # «ela perguntou» antes dela) e os turnos anteriores não. Só andamos para
    # trás em parágrafos consecutivos que tenham exactamente uma fala e
    # nenhuma tag; qualquer tag, fala já resolvida ou parágrafo misto fecha o
    # bloco. Isto recupera o turno de Kaitlyn sem inventar falantes numa cena
    # com mais de duas pessoas.
    for anchor_pi in sorted(units_by_paragraph, reverse=True):
        anchor_units = units_by_paragraph[anchor_pi]
        known = [
            unit for unit in anchor_units
            if unit.kind == "speech" and unit.speaker
        ]
        if not known:
            continue
        anchor = known[-1].speaker
        others = [
            cid for cid in scene_history.get(anchor_pi, ())
            if cid != anchor
        ]
        if len(others) != 1:
            continue
        other = others[0]
        expected = other
        for pj in range(anchor_pi - 1, max(-1, anchor_pi - 5), -1):
            previous = units_by_paragraph.get(pj)
            if not previous:
                break
            if any(unit.kind == "tag" for unit in previous):
                break
            speech = [unit for unit in previous if unit.kind == "speech"]
            if len(speech) != 1 or speech[0].speaker:
                break
            speech[0].speaker = expected
            speech[0].role = "backward_alternation"
            speech[0].confidence = max(speech[0].confidence, 0.7)
            expected = anchor if expected == other else other


# ─── API principal ─────────────────────────────────────────────────────────
def parse_text(
    text: str,
    characters: Dict[str, Any],
    aliases: Optional[Dict[str, Sequence[str]]] = None,
    active_ids: Optional[Iterable[str]] = None,
) -> Dict[int, List[DiscourseUnit]]:
    """Devolve {índice_do_parágrafo: unidades} para o livro inteiro."""
    paragraphs = paragraphs_from_text(text)
    by_paragraph: Dict[int, List[DiscourseUnit]] = {}
    for pi, paragraph in enumerate(paragraphs):
        units = parse_paragraph(paragraph, pi)
        if units:
            by_paragraph[pi] = units
    assign_speakers(by_paragraph, characters, aliases, active_ids=active_ids)
    return by_paragraph


def paragraphs_from_text(text: str) -> List[str]:
    if not text:
        return []
    return [p for p in re.split(r"\n\s*\n", text) if p.strip()]


def _infer_narrative_voice(
    segments: Sequence[Dict[str, Any]],
    characters: Dict[str, Any],
) -> str:
    """Voz que lê narração/tags: narrador ou protagonista em 1.ª pessoa."""
    from collections import Counter

    narration = [
        seg for seg in segments
        if str(seg.get("type") or "").lower() in ("narration", "dialogue_tag", "thought")
        and seg.get("text")
    ]
    first_person = [
        seg for seg in narration
        if _is_first_person(str(seg.get("text") or ""))
    ]
    if len(first_person) < 12:
        return "narrator"
    counts = Counter(
        str(seg.get("character_id") or "narrator") for seg in first_person
        if str(seg.get("character_id") or "") not in ("", "narrator")
    )
    if not counts:
        return "narrator"
    cid, count = counts.most_common(1)[0]
    if cid in characters and count >= max(8, len(first_person) // 2):
        return cid
    return "narrator"


def _unit_candidates(
    segment_text: str,
    units: List[DiscourseUnit],
    norms: List[str],
    used: Set[int],
    cursor: int,
    exact_index: Dict[str, List[int]],
    token_index: Dict[str, List[int]],
) -> List[Tuple[int, DiscourseUnit]]:
    """Encontra unidades compatíveis sem varrer o livro inteiro."""
    ns = _norm(segment_text)
    if len(ns) < 2:
        return []
    indices: Set[int] = set(exact_index.get(ns, ()))
    if not indices:
        # Um segmento cortado pode não ser exacto. Os primeiros tokens
        # significativos localizam a unidade; a confirmação continua a ser
        # feita por contenção de texto completo abaixo.
        for token in _WORD_RX.findall(ns)[:4]:
            indices.update(token_index.get(token, ()))
    if not indices:
        return []
    candidates: List[Tuple[int, DiscourseUnit]] = []
    for idx in list(indices)[:4000]:
        if idx in used:
            continue
        unit = units[idx]
        un = norms[idx]
        if not un:
            continue
        if un == ns or ns in un:
            candidates.append((idx, unit))
        elif un in ns and len(un) >= len(ns) * 0.6:
            # O segmento pode conter uma unidade inteira, mas uma unidade
            # minúscula («Não.») não explica um parágrafo longo.
            candidates.append((idx, unit))
    if not candidates:
        return []
    # A correspondência exacta é a mais segura. Se o segmento for um
    # fragmento, preferir a unidade mais curta que o contém (uma fala curta
    # não deve ser absorvida pela narração inteira do parágrafo). Só depois
    # entra a ordem do livro, para desempatar falas repetidas.
    def _rank(item: Tuple[int, DiscourseUnit]) -> Tuple[int, int, int, int]:
        idx, unit = item
        un = norms[idx]
        exact = 0 if un == ns else 1
        # O kind desempata: fala/tag antes de narração quando os textos são
        # compatíveis, porque a narração de contexto é sempre mais longa.
        kind_rank = 0 if unit.kind in ("speech", "tag") else 1
        return exact, len(un), kind_rank, abs(idx - cursor)

    candidates.sort(key=_rank)
    return candidates


def reconcile_segments(
    segments: List[Dict[str, Any]],
    text: str,
    characters: Dict[str, Any],
    aliases: Optional[Dict[str, Sequence[str]]] = None,
) -> GrammarStats:
    """Corrige tipos e falantes dos segmentos existentes com o parser.

    Não cria, remove nem reordena segmentos. Só actua quando encontra uma
    unidade gramatical compatível, para não estragar análises antigas.
    """
    stats = GrammarStats()
    if not segments or not text:
        return stats

    active_ids = {
        str(seg.get("character_id"))
        for seg in segments
        if seg.get("character_id") and seg.get("character_id") != "narrator"
    }
    by_paragraph = parse_text(text, characters, aliases, active_ids=active_ids)
    all_units = [
        unit for pi in sorted(by_paragraph) for unit in by_paragraph[pi]
    ]
    if not all_units:
        return stats

    # Índices de apoio: o replay tem de ser linear o suficiente para correr
    # sobre romances inteiros. Sem isto, cada segmento comparava com todas as
    # unidades do livro (O(n²)).
    norms = [unit.norm for unit in all_units]
    exact_index: Dict[str, List[int]] = {}
    token_index: Dict[str, List[int]] = {}
    for idx, un in enumerate(norms):
        exact_index.setdefault(un, []).append(idx)
        for token in set(_WORD_RX.findall(un)[:12]):
            token_index.setdefault(token, []).append(idx)

    stats.paragraphs = len(by_paragraph)
    for unit in all_units:
        if unit.kind == "speech":
            stats.speech_units += 1
        elif unit.kind == "tag":
            stats.tag_units += 1
        else:
            stats.narration_units += 1

    narrative_voice = _infer_narrative_voice(segments, characters)
    from core.post_processor import is_indirect_speech_text
    used: Set[int] = set()
    cursor = 0
    last_speech_cid: Optional[str] = None

    for seg in segments:
        seg_text = str(seg.get("text") or "").strip()
        if not seg_text:
            continue
        old_type = str(seg.get("type") or "").lower()
        if old_type in ("dialogue", "dialogue_tag") and _is_narration_label(
            seg_text, text
        ):
            seg["type"] = "narration"
            if str(seg.get("character_id") or "narrator") != "narrator":
                seg["character_id"] = "narrator"
                _set_attribution(seg, "filtro_narracao", 0.9)
                stats.protected += 1
            continue
        candidates = _unit_candidates(
            seg_text, all_units, norms, used, cursor, exact_index, token_index
        )
        if not candidates:
            continue
        idx, unit = candidates[0]
        used.add(idx)
        cursor = idx

        # Discurso indireto já classificado como narração pelo pós-processador
        # não pode ser rebaixado a tag/fala pelo parser. Usa a classificação
        # com guardas: uma fala direta marcada como narração («... disse que
        # vocês...») continua a poder ser corrigida para dialogue. Consome o
        # candidato para manter o alinhamento dos segmentos seguintes.
        if old_type == "narration" and unit.kind != "speech":
            old_cid = str(seg.get("character_id") or "narrator")
            allow_first = (narrative_voice != "narrator"
                           and old_cid == narrative_voice)
            if is_indirect_speech_text(seg_text, allow_first_person=allow_first):
                if old_cid != narrative_voice:
                    if not (_is_first_person(seg_text) and old_cid != "narrator"):
                        seg["character_id"] = narrative_voice
                        _set_attribution(seg, "narracao", 1.0)
                        stats.protected += 1
                continue

        if unit.kind == "speech":
            # Uma parte de fala não deve continuar tipada como narração/tag.
            old_type = str(seg.get("type") or "").lower()
            old_cid = str(seg.get("character_id") or "narrator")
            if old_type not in ("thought", "letter", "title"):
                if old_type != "dialogue":
                    seg["type"] = "dialogue"
                    stats.retyped_speech += 1
            # «disse ele —, e o resto da fala»: o candidato pode ser a fala
            # posterior à tag; herda a voz da fala anterior do parágrafo.
            if _tag_prefix_starts_speech(seg_text, unit):
                cid = unit.speaker or last_speech_cid
                if cid and cid != "narrator":
                    seg["type"] = "dialogue"
                    seg["character_id"] = cid
                    _set_attribution(seg, "tag", 0.85)
                    last_speech_cid = cid
                    stats.assigned += 1
                    continue
            if unit.speaker:
                old_cid = str(seg.get("character_id") or "narrator")
                # A alternância e o «único participante local» são inferências
                # de ordem/presença, não provas gramaticais. Não apagam uma
                # atribuição existente que o modelo já tinha acertado nem
                # inventam falante para uma fala que o modelo deixou em
                # «narrator» (a Fase 3 decide).
                weak = unit.role in _WEAK_GRAMMAR_ROLES
                if old_cid != unit.speaker and not weak:
                    seg["character_id"] = unit.speaker
                    _set_attribution(
                        seg, unit.role or "gramatica",
                        unit.confidence or 0.6,
                    )
                    stats.assigned += 1
            else:
                stats.unresolved += 1
            cid = str(seg.get("character_id") or "narrator")
            if cid and cid != "narrator":
                last_speech_cid = cid
            continue

        if unit.kind == "tag":
            # Tag pura: voz narrativa, nunca a personagem nomeada pela tag.
            old_type = str(seg.get("type") or "").lower()
            if old_type not in ("thought", "letter", "title"):
                # «disse ele —, e o resto da fala» não é uma tag pura: o
                # segmento inclui a fala que vem depois do travessão. A tag
                # pertence ao falante anterior; a fala herda essa voz.
                if _tag_has_trailing_speech(seg_text, unit):
                    cid = unit.speaker or last_speech_cid
                    if cid and cid != "narrator":
                        seg["type"] = "dialogue"
                        seg["character_id"] = cid
                        last_speech_cid = cid
                        stats.assigned += 1
                        continue
                if old_type != "dialogue_tag":
                    seg["type"] = "dialogue_tag"
                    stats.retyped_tag += 1
                if str(seg.get("character_id") or "narrator") != narrative_voice:
                    seg["character_id"] = narrative_voice
                    _set_attribution(seg, "tag_pura", 1.0)
                    stats.protected += 1
            continue

        # Narração: em terceira pessoa a voz é o narrador. Em 1.ª pessoa
        # (Mickey7), a voz narrativa do livro é a personagem que conta.
        old_type = str(seg.get("type") or "").lower()
        if old_type in ("thought", "letter", "title"):
            continue
        if old_type not in ("narration",):
            # Não rebaixar um rótulo curto sem verbo de acção («Resposta da
            # Casey.») só porque não há tag. Nesse caso, preservar o tipo que
            # o modelo já tinha; a Fase 3 pode confirmar. Fragmentos mínimos
            # em minúsculas («fechado», «uma mulher chamada...») são a
            # excepção: pertencem claramente à narração que os contém.
            short_fragment = len(seg_text.split()) <= 2
            if not (_looks_like_narration(seg_text) or short_fragment):
                continue
            seg["type"] = "narration"
            stats.retyped_narration += 1
        old_cid = str(seg.get("character_id") or "narrator")
        if old_cid != narrative_voice:
            # Em 1.ª pessoa, a voz narrativa pode ser uma personagem e a
            # análise já pode tê-la identificado. Não a rebaixar para
            # «narrator» só porque o livro não é Mickey7.
            if _is_first_person(seg_text) and old_cid != "narrator":
                continue
            # Se o narrador é uma personagem (livro homodiegético), toda a
            # narração usa a voz dessa personagem — mesmo os trechos sem
            # «eu» explícito. Caso contrário, a narração é do narrador.
            seg["character_id"] = narrative_voice
            _set_attribution(seg, "narracao", 1.0)
            stats.protected += 1

    return stats
