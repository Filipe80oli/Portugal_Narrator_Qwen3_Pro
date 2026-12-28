# core/contextual_attribution.py
# ─── Fase 2 e Fase 3 da atribuição de falas ────────────────────────────────
# A Fase 1 (core/ollama_analyzer.discover_characters) só descobre o elenco.
# A Fase 2 (aqui) decide QUEM TEM DISCURSO DIRETO no livro: personagens com
# segmentos de fala já atribuídos e personagens nomeadas em tags de diálogo
# ("— disse Casey"). É essa a lista que a Fase 3 apresenta ao modelo.
# A Fase 3 (aqui) relê o livro com uma JANELA LOCAL em vez do livro todo: para
# o parágrafo 1000 só vê os parágrafos 950–1050. Cada janela leva as falas a
# atribuir marcadas com [[n]] no próprio texto e o modelo responde apenas com
# o falante de cada marca. O resultado é validado contra o elenco: um nome
# inventado nunca é aceite.
#
# O que se ganha face à revisão antiga (core/analysis_reviser): o modelo deixa
# de ver 800 caracteres soltos, sem quem falou antes nem o que aconteceu a
# seguir, e passa a ter a cena à volta. É a diferença entre "«Não» — quem
# disse?" e ver a discussão inteira.

from __future__ import annotations

import json
import logging
import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple


from core.llm_backend import llm_post
from core.speaker_attribution import (
    _DICENDI_SET,
    _NAME_TOKEN,
    _CharacterIndex,
    _chunks,
    _norm,
    _slug,
    _character_gender,
    _is_scene_heading,
    _is_scene_shift,
    _set_attribution,
    tag_gender,
    tag_name,
)

logger = logging.getLogger(__name__)

# ±50 parágrafos: o parágrafo 1000 vê 950–1050, como pedido.
DEFAULT_CONTEXT_PARAGRAPHS = 50
# Tecto de caracteres por janela (cabe em num_ctx=16384 com folga).
MAX_WINDOW_CHARS = 14000
# Falas por pedido: respostas curtas e JSON sempre completo.
MAX_TURNS_PER_JOB = 40

# Verbos de saída: «Vince saiu.» no parágrafo seguinte identifica quem acabou
# de falar. Só acções de saída/fecho de turno — «Dave assentiu» pode ser um
# ouvinte a reagir e não serve como prova.
_EXIT_VERBS = (
    "saiu", "sai", "saíram", "sairam", "saem", "foi-se", "foram-se",
    "retirou-se", "retiraram-se", "afastou-se", "afastaram-se",
    "levantou-se", "levantaram-se", "despediu-se", "despediram-se",
)
_EXIT_RX = re.compile(
    rf"\b({_NAME_TOKEN}(?:\s+{_NAME_TOKEN}){{0,2}})\s+"
    rf"(?:se\s+)?(?:{'|'.join(_EXIT_VERBS)})\b"
)
# Perguntas: «Brian perguntou...» / «... perguntou Brian». O «perguntou-se»
# reflexivo («wonder»/«perguntar a si mesmo») não é uma pergunta a outra
# personagem e não serve para identificar o interlocutor.
_ASK_VERBS = r"(?:perguntou|perguntava|indagou|questionou|quis saber|quer saber)"
_ASK_BEFORE_RX = re.compile(
    rf"\b({_NAME_TOKEN}(?:\s+{_NAME_TOKEN}){{0,2}})\s+"
    rf"{_ASK_VERBS}(?!\s*-\s*se\b)\b"
)
_ASK_AFTER_RX = re.compile(
    rf"\b{_ASK_VERBS}\s+"
    rf"({_NAME_TOKEN}(?:\s+{_NAME_TOKEN}){{0,2}})\b"
)
# Marcas de fala (1.ª/2.ª pessoa, pergunta, exclamação). Servem só para
# autorizar um override do modelo sem tag nem acção posterior: sem nenhuma,
# o texto é narração e o falante actual fica.
_SPEECH_RX = re.compile(
    r"[?!]|\b(?:eu|me|mim|comigo|meu|minha|meus|minhas|nós|nosso|nossa|"
    r"nossos|nossas|tu|te|ti|contigo|teu|tua|teus|tuas|você|vocês|vos)\b",
    re.IGNORECASE,
)

# Marcas de 2.ª pessoa: pronomes/clíticos e formas verbais que só existem no
# discurso dirigido a alguém. Uma réplica assim, quando o modelo herda o
# falante anterior, pertence ao OUTRO presente na cena — não a quem ouve.
_SECOND_PERSON_RX = re.compile(
    r"\b(?:tu|te|ti|contigo|teu|tua|teus|tuas|voc[êe]s?|vos|vosso|vossa|"
    r"est[áa]s|estavas|estivesses|estiveres|és|eras|foste|ser[áa]s|serias|"
    r"tens|tinhas|tivesses|terias|queres|querias|quisesses|podes|podias|"
    r"pudesses|fazes|fazias|fizesses|vais|ias|fosses|ir[áa]s|dirias|"
    r"dizes|dizias|dissesses|sabes|sabias|soubesses|v[êe]s|vias|visses|"
    r"davas|desses|falas|falavas|falasses|olhas|olhavas|olhasses|"
    r"precisas|precisavas|consegues|conseguias|achas|achavas|pensas|"
    r"pensavas|devias|deverias|gostas|gostavas|quiseres|souberes|"
    r"fizeres|puderes|vires)\b",
    re.IGNORECASE,
)

_UNKNOWN_SPEAKERS = {
    "narrator", "narrador", "narração", "narracao", "desconhecido",
    "desconhecida", "unknown", "indefinido", "nenhum", "ninguem", "",
}


@dataclass
class ContextStats:
    paragraphs: int = 0
    turns: int = 0
    jobs: int = 0
    failed: int = 0
    assigned: int = 0
    overridden: int = 0
    kept: int = 0
    # Turnos em que a tag do parágrafo contrariou o modelo e ganhou.
    tag_arbitrated: int = 0
    # Turnos em que a acção do parágrafo seguinte («Vince saiu») decidiu.
    next_arbitrated: int = 0
    # Turnos de narração que ficaram com a voz que já tinham.
    narration_skipped: int = 0
    # Turnos em que a 2.ª pessoa da fala trocou o falante anterior pelo outro
    # nome presente na cena (o interlocutor não é quem fala).
    second_person_arbitrated: int = 0
    # Turnos em que o modelo repetiu o perguntador e a resposta foi para o
    # outro nome em cena («Brian perguntou... / — Li-a...»).
    answer_arbitrated: int = 0
    # Turnos mantidos no falante do parágrafo porque o modelo o tentou
    # dividir sem uma tag que nomeasse outra personagem.
    same_paragraph_kept: int = 0
    # Falas rearbitradas pela passagem final de evidência textual (tags de
    # papel/género, voz explícita na narração e alternância de par ancorado).
    evidence_arbitrated: int = 0

    @property
    def changed(self) -> bool:
        return bool(self.assigned or self.overridden)


def paragraphs_from_text(text: str) -> List[str]:
    """Divide o livro em parágrafos, como `attribute_dialogue` faz."""
    if not text:
        return []
    return [p for p in re.split(r"\n\s*\n", text) if _norm(p)]


# ─── Fase 2 — personagens com discurso direto ──────────────────────────────

def characters_with_direct_speech(
    segments: List[Dict[str, Any]],
    characters: Dict[str, Any],
    text: str,
    aliases: Optional[Dict[str, Sequence[str]]] = None,
) -> List[str]:
    """Nomes das personagens que efetivamente falam no livro.

    Duas fontes, ambas conservadoras:
      1. segmentos de diálogo que já têm um `character_id` do elenco;
      2. tags de diálogo no texto original, resolvidas contra o elenco
         ("— respondeu a moça de cabelos escuros" → personagem já conhecida).

    Nunca inventa: uma tag que não casa com o elenco fica de fora.
    """
    index = _CharacterIndex(characters, aliases)
    ids: Set[str] = set()

    for seg in segments or []:
        cid = str(seg.get("character_id") or "")
        if not cid or cid == "narrator" or cid not in characters:
            continue
        if str(seg.get("type") or "").lower() in ("", "dialogue"):
            ids.add(cid)

    for paragraph in paragraphs_from_text(text):
        chunks = _chunks(paragraph)
        for ci in range(0, len(chunks), 2):
            name = tag_name(chunks[ci])
            if not name:
                continue
            cid = index.resolve(name)
            if cid and cid != "narrator" and cid in characters:
                ids.add(cid)

    names: List[str] = []
    for cid, data in characters.items():
        if cid == "narrator" or cid not in ids:
            continue
        names.append(_display_name(cid, data))
    return names


def _display_name(cid: str, data: Any) -> str:
    if isinstance(data, dict):
        return str(data.get("name") or cid)
    return str(data)


# ─── Fase 3 — atribuição com janela local ──────────────────────────────────

def _map_speech(
    paragraphs: List[str],
    segments: List[Dict[str, Any]],
) -> Dict[int, Dict[int, List[int]]]:
    """Liga cada fala do texto ao(s) segmento(s) que a reproduzem.

    Devolve `{parágrafo: {índice_do_pedaço: [índices de segmento]}}`. A
    procura é por texto normalizado, consumindo as ocorrências por ordem —
    a mesma técnica de `attribute_dialogue`, que sobrevive a falas repetidas
    ("— Sim.") sem saltar capítulos.
    """
    lookup: Dict[str, List[int]] = {}
    for si, seg in enumerate(segments):
        ns = _norm(str(seg.get("text", "")))
        if len(ns) >= 2:
            lookup.setdefault(ns, []).append(si)

    used: Set[int] = set()
    last = [-1]
    mapping: Dict[int, Dict[int, List[int]]] = {}

    for pi, paragraph in enumerate(paragraphs):
        chunks = _chunks(paragraph)
        per_paragraph: Dict[int, List[int]] = {}
        for ci in range(1, len(chunks), 2):
            ns = _norm(chunks[ci])
            if len(ns) < 2:
                continue
            candidates = lookup.get(ns) or []
            pick = next(
                (si for si in candidates
                 if si not in used and si > last[0]),
                None,
            )
            if pick is None:
                pick = next((si for si in candidates if si not in used), None)
            if pick is None:
                continue
            used.add(pick)
            last[0] = pick
            per_paragraph[ci] = [pick]
        if per_paragraph:
            mapping[pi] = per_paragraph
    return mapping


def _current_speaker(segments: List[Dict[str, Any]], si: int) -> str:
    return str(segments[si].get("character_id") or "narrator")


def _previous_speaker(
    segments: List[Dict[str, Any]],
    before: int,
) -> Optional[str]:
    """Último falante não-narrador antes do segmento `before`."""
    for si in range(min(before, len(segments)) - 1, -1, -1):
        cid = _current_speaker(segments, si)
        if cid and cid != "narrator":
            return cid
    return None


def _unique_local_other(
    paragraphs: Sequence[str],
    pi: int,
    index: _CharacterIndex,
    exclude: str | Set[str],
    radius: int = 6,
) -> Optional[str]:
    """Único nome do elenco na narração anterior a `pi`, além de `exclude`.

    Só a narração antes da fala conta: quem responde tem de estar em cena,
    não ser apenas mencionado no diálogo alheio. Um terceiro nome na janela
    torna a inferência ambígua e devolve None.
    """
    # Nomes próprios capitalizados: o índice guarda o nome completo
    # («Theresa Osborne»), mas a narração usa só o primeiro nome.
    # Só narração ANTES da fala (o parágrafo desta é diálogo e fica de
    # fora): quem responde tem de estar em cena, não ser apenas mencionado
    # no diálogo alheio. Sem isto, o cão Arlo («preocupado com o Arlo»)
    # passava por falante no par. 3024 do «Contando Milagres».
    excluded = {exclude} if isinstance(exclude, str) else set(exclude)
    local = " ".join(
        paragraph
        for paragraph in paragraphs[max(0, pi - radius): pi + 1]
        if paragraph.lstrip()[:1] not in "–—«\"'"
    )
    found: Set[str] = set()
    for match in _VOCATIVE_RX.finditer(local):
        cid = index.resolve(match.group(1))
        if cid and cid not in excluded and cid != "narrator":
            found.add(cid)
    return next(iter(found)) if len(found) == 1 else None


def _needs_attribution(
    speech: Dict[int, List[int]],
    segments: List[Dict[str, Any]],
    dominant: Optional[str],
) -> bool:
    """Vale a pena gastar uma janela neste parágrafo?

    Sim quando há falas no narrador (o erro típico) ou quando o parágrafo
    tem duas ou mais falas e todas foram para o falante dominante — o caso em
    que o protagonista absorve o diálogo todo.
    """
    cids = [_current_speaker(segments, si)
            for sis in speech.values() for si in sis]
    if any(c == "narrator" for c in cids):
        return True
    return bool(dominant) and len(cids) >= 2 and all(c == dominant for c in cids)


def _apply_allowed(
    seg_ids: List[int],
    segments: List[Dict[str, Any]],
    dominant: Optional[str],
    turns_in_paragraph: int,
    corroborated: bool = False,
    speech_like: bool = False,
) -> bool:
    """Aceita a resposta do modelo para este turno?

    Só sobre o narrador (erro assumido) ou sobre o falante dominante num
    parágrafo com várias réplicas. Uma atribuição de outra personagem fica
    intacta — é sinal mais forte do que a inferência do modelo. Trocar o
    dominante exige corroboração textual: tag, saída no parágrafo seguinte, ou
    uma fala com marcas de discurso. Sem isso, o modelo trocava narração por
    uma personagem (o «É 12h15…» do par. 834).
    """
    cids = [_current_speaker(segments, si) for si in seg_ids]
    if all(c == "narrator" for c in cids):
        return True
    if not (
        bool(dominant)
        and turns_in_paragraph >= 2
        and all(c == dominant for c in cids)
    ):
        return False
    return corroborated or speech_like


@dataclass
class _TurnMark:
    paragraph: int
    segments: List[int]
    tag_cid: Optional[str] = None
    next_cid: Optional[str] = None
    tag_gender: Optional[str] = None
    speech_like: bool = False
    is_dialogue: bool = True
    second_person: bool = False
    # Nomes usados como vocativo dentro da fala («Tu falaste,
    # John?»): são interlocutores, nunca o falante.
    vocatives: Set[str] = field(default_factory=set)


def _next_action_speaker(
    paragraphs: List[str],
    pi: int,
    index: _CharacterIndex,
) -> Optional[str]:
    """Quem fecha o turno no início do parágrafo seguinte.

    «— … vou-me embora. / Vince saiu.» — a primeira frase do parágrafo
    seguinte nomeia quem acabou de falar. Só verbos de saída contam: uma
    reacção de ouvinte («Dave assentiu») não prova quem falou.
    """
    if pi + 1 >= len(paragraphs):
        return None
    first = re.split(
        r"(?<=[.!?])\s+", paragraphs[pi + 1].strip(), maxsplit=1
    )[0]
    found: Set[str] = set()
    for match in _EXIT_RX.finditer(first):
        cid = index.resolve(match.group(1))
        if cid and cid != "narrator":
            found.add(cid)
    return found.pop() if len(found) == 1 else None


def _last_sentence(paragraph: str) -> str:
    """Última frase do parágrafo (a que introduz a fala seguinte)."""
    parts = re.split(r"(?<=[.!?])\s+", str(paragraph or "").strip())
    return parts[-1] if parts else ""


def _asker_in_paragraph(paragraph: str, index: _CharacterIndex) -> Optional[str]:
    """Quem pergunta no parágrafo, se houver um único nome explícito."""
    found: Set[str] = set()
    for rx in (_ASK_BEFORE_RX, _ASK_AFTER_RX):
        for match in rx.finditer(paragraph or ""):
            cid = index.resolve(match.group(1))
            if cid and cid != "narrator":
                found.add(cid)
    return next(iter(found)) if len(found) == 1 else None


def _answer_to_asker(
    paragraphs: Sequence[str],
    pi: int,
    answer_text: str,
    candidate: str,
    index: _CharacterIndex,
) -> Optional[str]:
    """Outro nome em cena quando o modelo atribui a resposta ao perguntador.

    «Brian perguntou... / — Li-a...»: o modelo herda Brian, mas quem responde
    é o interlocutor. Só aceita quando o parágrafo anterior fecha com uma
    pergunta nomeada e resta um único outro nome na narração local; nomes
    citados dentro da própria fala em 3.ª pessoa («A Deanna tinha-a...»)
    ficam de fora, porque não podem ser o falante.
    """
    if not candidate or pi <= 0 or pi >= len(paragraphs):
        return None
    asker = _asker_in_paragraph(_last_sentence(paragraphs[pi - 1]), index)
    if not asker or asker != candidate:
        return None
    excluded = {asker} | _mentioned_ids(answer_text, index)
    return _unique_local_other(paragraphs, pi, index, exclude=excluded)


def _looks_like_speech(text: str) -> bool:
    return bool(_SPEECH_RX.search(text or ""))


_VOCATIVE_RX = re.compile(r"\b([A-ZÁÂÃÀÉÊÍÓÔÕÚÇ][\wÀ-ÿ'’-]+)\b")


def _vocative_ids(text: str, index: _CharacterIndex) -> Set[str]:
    """Nomes usados como vocativo dentro da própria fala.

    «— Tu falaste, John?» — o John é o interlocutor, não quem fala. Só conta
    quando o nome está encostado a uma vírgula (antes ou depois), que é a
    marca do vocativo; «Sou o John» não entra.
    """
    ids: Set[str] = set()
    for match in _VOCATIVE_RX.finditer(text or ""):
        before = text[max(0, match.start() - 2):match.start()]
        after = text[match.end():match.end() + 2]
        if "," not in before and "," not in after:
            continue
        cid = index.resolve(match.group(1))
        if cid and cid != "narrator":
            ids.add(cid)
    return ids


def _mentioned_ids(text: str, index: _CharacterIndex) -> Set[str]:
    """Nomes do elenco citados no texto (para excluir quem não pode falar)."""
    ids: Set[str] = set()
    for match in _VOCATIVE_RX.finditer(text or ""):
        cid = index.resolve(match.group(1))
        if cid and cid != "narrator":
            ids.add(cid)
    return ids


# Papéis que uma tag pode usar sem nome próprio: «disse o menino», «perguntou
# o rapaz». Só são aceites quando a descrição/nome do elenco identifica UMA
# personagem; com dois meninos ou duas mulheres, continua ambíguo.
_ROLE_TAG_WORDS = frozenset({
    "menino", "menina", "rapaz", "rapariga", "moca", "moco", "garoto",
    "garota", "adolescente", "jovem", "mulher", "homem",
})

# Elipse temporal dentro do parágrafo (não só no início): «... naquele dia»
# separa a cena atual de uma memória e impede que os interlocutores anteriores
# contaminem a alternância.
_SCENE_TIME_RX = re.compile(
    r"(?i)\b(?:naquele dia|naquela [ée]poca|na inf[âa]ncia|"
    r"quando (?:era|era pequeno|era jovem)|anos antes|muito tempo antes|"
    r"lembrava|recordava|recordou|relembrava)\b"
)

# Voz explícita na narração: «A voz era de Josh», «quem respondeu foi X».
_VOICE_LEAD_RX = re.compile(
    r"(?i)\b(?:a voz era de|era a voz de|quem (?:respondeu|falou|disse) foi|"
    r"ouviu a voz de)\s+([A-ZÁÂÃÀÉÊÍÓÔÕÚÇ][\wÀ-ÿ'’-]+)"
)


def _role_speaker(name: str, characters: Dict[str, Any]) -> Optional[str]:
    """Personagem única descrita por um papel («o menino» → Mitch)."""
    key = _norm(name)
    if key not in _ROLE_TAG_WORDS:
        return None
    found: Set[str] = set()
    for cid, data in characters.items():
        if cid == "narrator":
            continue
        if not isinstance(data, dict):
            data = {"name": str(data)}
        label = _norm(
            f"{data.get('name', '')} {data.get('description', '')}"
        )
        if re.search(rf"\b{re.escape(key)}\b", label):
            found.add(cid)
    return next(iter(found)) if len(found) == 1 else None


def _tag_role_for_turn(
    paragraph: str,
    ci: int,
    index: _CharacterIndex,
) -> Optional[str]:
    """Papel único numa tag sem nome («disse o menino»), se o elenco o fixar."""
    chunks = _chunks(paragraph)
    for pos in (ci + 1, ci - 1):
        if pos < 0 or pos >= len(chunks) or pos % 2 != 0:
            continue
        name = tag_name(chunks[pos])
        if not name:
            continue
        if index.resolve(name):
            return None
        role = _role_speaker(name, index.characters)
        if role:
            return role
    return None


def _local_named_ids(
    paragraphs: Sequence[str],
    pi: int,
    index: _CharacterIndex,
    radius: int = 10,
) -> Set[str]:
    """Nomes do elenco na narração em volta, sem usar as falas como prova."""
    found: Set[str] = set()
    for p in range(max(0, pi - radius), min(len(paragraphs), pi + radius + 1)):
        for ci, chunk in enumerate(_chunks(paragraphs[p])):
            if ci % 2:
                continue
            for match in _VOCATIVE_RX.finditer(chunk):
                cid = index.resolve(match.group(1))
                if cid and cid != "narrator":
                    found.add(cid)
    return found


def _voice_lead(
    paragraphs: Sequence[str],
    pi: int,
    index: _CharacterIndex,
) -> Optional[str]:
    """Nome de uma fórmula explícita de voz na narração imediatamente antes."""
    texts: List[str] = []
    if pi > 0 and paragraphs[pi - 1].lstrip()[:1] not in "–—«\"'":
        texts.append(paragraphs[pi - 1])
    before: List[str] = []
    for ci, chunk in enumerate(_chunks(paragraphs[pi])):
        if ci % 2:
            break
        before.append(chunk)
    texts.append(" ".join(before))
    found: Set[str] = set()
    for text in texts:
        for match in _VOICE_LEAD_RX.finditer(text):
            cid = index.resolve(match.group(1))
            if cid and cid != "narrator":
                found.add(cid)
    return next(iter(found)) if len(found) == 1 else None


def _scene_start(paragraphs: Sequence[str], pi: int, radius: int = 16) -> int:
    """Início da cena local, parando numa elipse/capítulo explícito."""
    lo = max(0, pi - radius)
    for p in range(pi, lo - 1, -1):
        if (
            _is_scene_heading(paragraphs[p])
            or _is_scene_shift(paragraphs[p])
            or _SCENE_TIME_RX.search(paragraphs[p])
        ):
            return p
    return lo


def _scene_pair(
    paragraphs: Sequence[str],
    pi: int,
    index: _CharacterIndex,
    gender_of: Dict[str, Optional[str]],
    radius: int = 16,
) -> Tuple[Optional[List[str]], List[Tuple[int, str]], int, int]:
    """Dois interlocutores sustentados por tags na cena, e as suas âncoras.

    Só devolve par quando exactamente duas personagens aparecem em tags da
    cena (nome, papel único ou género com um único candidato local). Um
    terceiro nome na janela torna a alternância insegura e devolve None.
    """
    lo = _scene_start(paragraphs, pi, radius)
    hi = min(len(paragraphs) - 1, pi + radius)
    local = _local_named_ids(paragraphs, pi, index, radius=max(10, radius - 4))
    anchors: List[Tuple[int, str]] = []
    ids: Set[str] = set()
    for p in range(lo, hi + 1):
        for ci, chunk in enumerate(_chunks(paragraphs[p])):
            if ci % 2:
                continue
            name = tag_name(chunk)
            if name:
                cid = index.resolve(name) or _role_speaker(name, index.characters)
                if cid and cid != "narrator":
                    anchors.append((p, cid))
                    ids.add(cid)
                continue
            gender = tag_gender(chunk)
            if not gender:
                continue
            candidates = {c for c in local if gender_of.get(c) == gender}
            if len(candidates) == 1:
                cid = next(iter(candidates))
                anchors.append((p, cid))
                ids.add(cid)
    return (list(ids) if len(ids) == 2 else None), anchors, lo, hi


def _scene_alternate(
    pi: int,
    pair: Sequence[str],
    anchors: Sequence[Tuple[int, str]],
    speech: Dict[int, Dict[int, List[int]]],
    lo: int,
    hi: int,
) -> Optional[str]:
    """Alterna a partir da tag-âncora mais próxima, contando parágrafos de fala."""
    slots = [p for p in range(lo, hi + 1) if p in speech]
    if pi not in slots:
        return None
    before = [a for a in anchors if a[0] <= pi]
    after = [a for a in anchors if a[0] > pi]
    if not before and not after:
        return None
    anchor = before[-1] if before else after[0]
    if anchor[0] == pi:
        return None
    offset = slots.index(pi) - slots.index(anchor[0])
    other = pair[1] if anchor[1] == pair[0] else pair[0]
    return anchor[1] if offset % 2 == 0 else other


def _apply_evidence_rules(
    paragraphs: Sequence[str],
    speech: Dict[int, Dict[int, List[int]]],
    segments: List[Dict[str, Any]],
    index: _CharacterIndex,
    gender_of: Dict[str, Optional[str]],
) -> int:
    """Passagem final: corrige falas com prova textual, sem depender do modelo.

    Ordem de força: papel único na tag → voz explícita na narração → género
    com um único candidato/par → alternância entre dois interlocutores
    ancorados. A alternância só actua sobre o que continua no narrador; as
    restantes regras exigem uma prova positiva e nunca inventam um nome.
    """
    changed = 0
    for pi, turns in speech.items():
        chunks = _chunks(paragraphs[pi])
        for ci, seg_ids in turns.items():
            if not seg_ids or not _is_dialogue_chunk(paragraphs[pi], ci, chunks):
                continue
            current_cids = [_current_speaker(segments, si) for si in seg_ids]
            if len(set(current_cids)) != 1:
                continue
            current = current_cids[0]
            text = " ".join(
                str(segments[si].get("text") or "") for si in seg_ids
            )
            tag_cid = _tag_speaker_for_turn(paragraphs[pi], ci, index)
            role_cid = _tag_role_for_turn(paragraphs[pi], ci, index) if not tag_cid else None
            gender = _turn_tag_gender(paragraphs, pi, ci, chunks)
            pair, anchors, lo, hi = _scene_pair(
                paragraphs, pi, index, gender_of
            )
            candidate: Optional[str] = None
            method, confidence = "evidencia", 0.7
            if role_cid:
                candidate, method, confidence = role_cid, "papel", 0.85
            elif current == "narrator":
                candidate = _voice_lead(paragraphs, pi, index)
                if candidate:
                    method, confidence = "voz", 0.8
            if not candidate and gender:
                local_gender = {
                    cid for cid in _local_named_ids(paragraphs, pi, index)
                    if gender_of.get(cid) == gender
                }
                if len(local_gender) == 1 and (
                    current == "narrator"
                    or gender_of.get(current) != gender
                ):
                    candidate = next(iter(local_gender))
                    method, confidence = "tag_genero", 0.75
                elif pair:
                    same = [cid for cid in pair if gender_of.get(cid) == gender]
                    if len(same) == 1 and (
                        current == "narrator" and len(text) <= 100
                        or current != "narrator"
                        and gender_of.get(current) != gender
                    ):
                        candidate = same[0]
                        method, confidence = "tag_genero", 0.75
            if (
                not candidate
                and current == "narrator"
                and not tag_cid
                and not role_cid
                and not gender
                and pair
                and len(pair) == 2
            ):
                first_gender = gender_of.get(pair[0])
                second_gender = gender_of.get(pair[1])
                if (
                    first_gender
                    and second_gender
                    and first_gender != second_gender
                ):
                    candidate = _scene_alternate(pi, pair, anchors, speech, lo, hi)
                    if candidate:
                        method, confidence = "alternancia", 0.65
            if not candidate or candidate == current:
                continue
            for si in seg_ids:
                segments[si]["character_id"] = candidate
                _set_attribution(segments[si], method, confidence)
            changed += 1
    return changed


def _chunk_start(paragraph: str, chunks: List[str], ci: int) -> int:
    """Posição do pedaço `ci` no parágrafo original (ou -1)."""
    pos = 0
    for k in range(ci + 1):
        piece = chunks[k]
        if not piece:
            continue
        found = paragraph.find(piece, pos)
        if found < 0:
            return -1
        pos = found + len(piece)
        if k == ci:
            return found
    return -1


def _is_dialogue_chunk(paragraph: str, ci: int, chunks: List[str]) -> bool:
    """Distingue uma fala de um parêntese de narração entre travessões.

    `_chunks` trata qualquer par de travessões como fala; foi assim que
    «— afinal de contas estava de férias —» passou por diálogo. Aqui só
    aceitamos o pedaço quando o parágrafo abre com travessão/aspas, quando o
    travessão vem depois de fim de frase/dois pontos, ou depois de um verbo
    dicendi («disse ela — ...»). Um parêntese aberto a meio de uma frase
    («Deanna — ... — passaram») não é fala.
    """
    if ci < 0 or ci >= len(chunks):
        return False
    text = chunks[ci].strip()
    if not text:
        return False

    stripped = paragraph.lstrip()
    if stripped[:1] in "–—«“\"'":
        return True

    start = _chunk_start(paragraph, chunks, ci)
    if start < 0:
        return False
    before = paragraph[:start].rstrip().rstrip("–—«“\"' \t")
    if not before:
        return True
    if before[-1] in ".!?…:":
        return True
    last = re.search(r"([A-Za-zÀ-ÿ]+)\s*$", before)
    return bool(last and last.group(1).lower() in _DICENDI_SET)


def _tag_speaker_for_turn(
    paragraph: str,
    ci: int,
    index: _CharacterIndex,
) -> Optional[str]:
    """Falante que a tag do próprio parágrafo nomeia para este turno.

    A tag logo depois da fala («— Fala — disse X») é prova directa. A tag
    logo antes («— X disse. — Fala») vale como continuação: é a mesma
    convenção que `attribute_dialogue` já usa quando não há tag própria.
    Uma tag depois de outra fala, se existir, ganha sempre (ordem das
    posições).
    """
    chunks = _chunks(paragraph)
    for pos in (ci + 1, ci - 1):
        if pos < 0 or pos >= len(chunks) or pos % 2 != 0:
            continue
        name = tag_name(chunks[pos])
        if not name:
            continue
        cid = index.resolve(name)
        if cid and cid != "narrator":
            return cid
    return None


def _turn_tag_gender(
    paragraphs: Sequence[str],
    pi: int,
    ci: int,
    chunks: Sequence[str],
) -> Optional[str]:
    """Género indicado pela tag do turno («disse ele/ela»).

    Olha para as tags imediatamente antes/depois da fala e, quando a fala
    continua um lead-in do parágrafo anterior («... ela segredou-lhe:»),
    para essa tag. Sem prova, devolve None.
    """
    for pos in (ci + 1, ci - 1):
        if 0 <= pos < len(chunks) and pos % 2 == 0:
            gender = tag_gender(chunks[pos])
            if gender:
                return gender
    if pi > 0:
        previous = _chunks(paragraphs[pi - 1])
        if previous:
            last = previous[-1].strip()
            if last.endswith(":"):
                gender = tag_gender(last)
                if gender:
                    return gender
    return None


def _render_window(
    paragraphs: List[str],
    lo: int,
    hi: int,
    targets: Set[int],
    speech: Dict[int, Dict[int, List[int]]],
    index: _CharacterIndex,
) -> Tuple[str, Dict[int, _TurnMark]]:
    """Texto da janela com as falas-alvo marcadas e o mapa das marcas.

    Só os parágrafos-alvo recebem marcas [[n]]; o resto entra como contexto
    puro. Cada marca leva a tag do parágrafo, a acção do parágrafo seguinte e
    se o texto parece fala — as três provas que arbitram o modelo.
    """
    marks: Dict[int, _TurnMark] = {}
    counter = 0
    lines: List[str] = []

    for pi in range(lo, hi + 1):
        paragraph = paragraphs[pi]
        if pi in targets and speech.get(pi):
            # Preservar o texto original: separar pelos travessões com grupo
            # de captura mantém posições e o tipo de travessão usado.
            parts = re.split(r"(\s*[\u2013\u2014]\s*)", paragraph)
            chunks = _chunks(paragraph)
            turns = sorted(speech[pi])
            tags = {
                ci: _tag_speaker_for_turn(paragraph, ci, index)
                for ci in turns
            }
            # «Vince saiu.» no parágrafo seguinte identifica quem fechou a
            # fala. Só vale quando o parágrafo não tem tags (cada tag manda
            # no seu turno) e vale para todos os turnos: um parágrafo sem
            # tags é normalmente a fala continuada de uma pessoa.
            next_cid = None
            if not any(tags.values()):
                next_cid = _next_action_speaker(paragraphs, pi, index)
            for ci in turns:
                pos = 2 * ci
                if pos >= len(parts):
                    continue
                counter += 1
                marks[counter] = _TurnMark(
                    paragraph=pi,
                    segments=speech[pi][ci],
                    tag_cid=tags[ci],
                    next_cid=next_cid,
                    tag_gender=_turn_tag_gender(paragraphs, pi, ci, chunks),
                    speech_like=_looks_like_speech(
                        chunks[ci] if ci < len(chunks) else ""
                    ),
                    is_dialogue=_is_dialogue_chunk(paragraph, ci, chunks),
                    second_person=bool(
                        _SECOND_PERSON_RX.search(
                            chunks[ci] if ci < len(chunks) else ""
                        )
                    ),
                    vocatives=_vocative_ids(
                        chunks[ci] if ci < len(chunks) else "", index
                    ),
                )
                parts[pos] = f"[[{counter}]] " + parts[pos].lstrip()
            paragraph = "".join(parts)
        lines.append(f"[{pi + 1}] {paragraph}")

    return "\n".join(lines), marks


def _build_prompt(
    window: str,
    marks: Dict[int, Tuple[int, List[int]]],
    speech_names: Sequence[str],
    other_names: Sequence[str],
    lo: int,
    hi: int,
    total: int,
) -> str:
    diretos = ", ".join(speech_names) if speech_names else "(ainda por confirmar)"
    outros = ", ".join(other_names)
    others_block = f"\nOUTRAS PERSONAGENS DO LIVRO (falam pouco ou não falam): {outros}" if outros else ""
    return f"""Vais atribuir as falas de um romance em português europeu.

PERSONAGENS COM DISCURSO DIRETO (Fase 2): {diretos}{others_block}
EXCERTO: parágrafos {lo + 1} a {hi + 1} de {total}. Cada parágrafo começa pelo número entre [ ].
As falas a atribuir estão marcadas no texto com [[1]], [[2]], ... antes da própria fala.

REGRAS:
1. Usa apenas nomes da lista acima, escritos exatamente como aparecem.
2. Quem diz a fala é quem a introduz ou conclui ("disse X", "X respondeu"), quem age na frase seguinte, ou o interlocutor da réplica anterior. Numa troca sem tags, as falas alternam entre os dois presentes.
3. Uma fala entre travessões dentro do mesmo parágrafo pertence ao mesmo falante da anterior, a menos que uma tag nomeie outra personagem.
4. Se a fala for claramente do narrador (uma citação isolada, um pensamento), usa "narrator".
5. Não inventes nomes. Em caso de dúvida genuína, usa "narrator".
6. A narração à volta da fala também diz quem fala: «A voz era de Josh», «O pai baixou o caixote e fez um gesto», «quem respondeu foi X». Usa essa pista mesmo quando está no parágrafo anterior.
7. O nome que acompanha um verbo de fala no próprio parágrafo («ordenou Josh», «disse ela», «perguntou o rapaz») é o falante dessa fala; não o troques por outra personagem presente na cena.
8. Não atribuas a fala a quem está só a ouvir, nem à versão jovem de uma personagem quando quem fala é um adulto (pai, mãe, desconhecido). Se o falante não existir na lista, responde "narrator".
9. Um nome dentro da fala («Tu falaste, John?», «John, vem cá») é o interlocutor ou o assunto, nunca o falante. Só o usa se a narração ou uma tag disser que é ele quem fala.
10. Discurso indirecto («Ele disse que...», «contou-lhe que...») não é uma tag: não atribuas a fala marcada por causa de uma frase assim.

TEXTO:
{window}

Responde APENAS com JSON válido:
{{"falas": [{{"id": 1, "falante": "Nome exato"}}, ...]}}
Inclui uma entrada para CADA marca [[n]] do texto ({len(marks)} no total)."""


def _ask_ollama(
    prompt: str,
    ollama_url: str,
    model_name: str,
    n_turns: int,
    num_ctx: int,
    timeout: int,
) -> Dict[int, str]:
    """Pede a atribuição de uma janela. Falha → dict vazio (não rebenta)."""
    schema = {
        "type": "object",
        "properties": {"falas": {"type": "array"}},
        "required": ["falas"],
    }
    try:
        resp = llm_post(
            f"{ollama_url.rstrip('/')}/api/generate",
            json={
                "model": model_name,
                "prompt": prompt,
                "format": schema,
                "stream": False,
                "think": False,
                "keep_alive": -1,
                "options": {
                    "temperature": 0.0,
                    "num_ctx": num_ctx,
                    "num_predict": max(256, n_turns * 32),
                },
            },
            timeout=timeout,
        )
        if resp.status_code != 200:
            logger.debug("Fase 3: Ollama devolveu HTTP %s", resp.status_code)
            return {}
        raw = resp.json().get("response", "").strip()
        raw = raw.replace("```json", "").replace("```", "").strip()
        data = json.loads(raw)
    except Exception as exc:  # noqa: BLE001 — fail-soft, como o resto do pipeline
        logger.debug("Fase 3: falha na janela: %s", exc)
        return {}

    results: Dict[int, str] = {}
    for item in data.get("falas", []) if isinstance(data, dict) else []:
        if not isinstance(item, dict):
            continue
        try:
            mark = int(item.get("id"))
        except (TypeError, ValueError):
            continue
        speaker = str(item.get("falante", "")).strip()
        if speaker:
            results[mark] = speaker
    return results


def _resolve_speaker(
    speaker: str,
    index: _CharacterIndex,
    characters: Dict[str, Any],
) -> Optional[str]:
    """Nome devolvido pelo modelo → id do elenco (ou None)."""
    if not speaker or _norm(speaker) in _UNKNOWN_SPEAKERS:
        return None
    cid = index.resolve(speaker)
    if cid and cid != "narrator" and cid in characters:
        return cid
    slug = _slug(speaker)
    if slug in characters and slug != "narrator":
        return slug
    return None


def attribute_with_context(
    segments: List[Dict[str, Any]],
    text: str,
    characters: Dict[str, Any],
    aliases: Optional[Dict[str, Sequence[str]]] = None,
    ollama_url: str = "http://127.0.0.1:11434",
    model_name: str = "",
    radius: int = DEFAULT_CONTEXT_PARAGRAPHS,
    num_ctx: int = 16384,
    timeout: int = 480,
    max_window_chars: int = MAX_WINDOW_CHARS,
    log_fn=None,
) -> ContextStats:
    """Fase 3: atribui falas com uma janela de ±`radius` parágrafos.

    Modifica `segments` no lugar. Só aceita falantes que existam no elenco e
    só mexe em falas no narrador ou no falante dominante de parágrafos com
    várias réplicas; o resto fica como está.
    """
    stats = ContextStats()
    if not segments or not text or not model_name:
        return stats

    log = log_fn or logger.info
    paragraphs = paragraphs_from_text(text)
    if not paragraphs:
        return stats
    stats.paragraphs = len(paragraphs)

    mapping = _map_speech(paragraphs, segments)
    if not mapping:
        log("   ℹ️ Fase 3: nenhuma fala alinhada com o texto original.")
        return stats

    counts = Counter(
        str(seg.get("character_id")) for seg in segments
        if seg.get("character_id") and seg.get("character_id") != "narrator"
    )
    dominant = counts.most_common(1)[0][0] if counts else None

    targets = [
        pi for pi in sorted(mapping)
        if _needs_attribution(mapping[pi], segments, dominant)
    ]
    if not targets:
        log("   ℹ️ Fase 3: não há falas por atribuir.")
        return stats

    index = _CharacterIndex(characters, aliases)
    gender_of = {
        cid: _character_gender(cid, data)
        for cid, data in characters.items()
        if cid != "narrator"
    }
    # Parágrafos com várias réplicas mas um único falante não-narrador: a
    # regra 3 do prompt diz que são do mesmo falante. Guarda o falante e o
    # género para o modelo não dividir o parágrafo sem uma tag nominal.
    paragraph_anchor: Dict[int, str] = {}
    paragraph_anchor_gender: Dict[int, Optional[str]] = {}
    for pi, speech in mapping.items():
        if len(speech) < 2:
            continue
        cids = [
            _current_speaker(segments, si)
            for sis in speech.values() for si in sis
        ]
        if len(cids) >= 2 and len(set(cids)) == 1:
            anchor = cids[0]
            if anchor != "narrator":
                paragraph_anchor[pi] = anchor
                paragraph_anchor_gender[pi] = gender_of.get(anchor)
    speech_names = characters_with_direct_speech(
        segments, characters, text, aliases
    )
    speech_set = set(speech_names)
    other_names = [
        name for cid, data in characters.items()
        if cid != "narrator" and (name := _display_name(cid, data)) not in speech_set
    ]

    # Somas de prefixo para saber o tamanho de uma janela em O(1).
    prefix = [0]
    for paragraph in paragraphs:
        prefix.append(prefix[-1] + len(paragraph) + 8)

    def _window_chars(lo: int, hi: int) -> int:
        return prefix[hi + 1] - prefix[lo]

    log(
        f"   🧭 Fase 3: {len(targets)} parágrafo(s) com falas por atribuir, "
        f"janela de ±{radius} parágrafos."
    )

    consumed: Set[int] = set()
    turns_by_paragraph = {pi: len(speech) for pi, speech in mapping.items()}
    jobs_done = 0
    log_every = max(10, len(targets) // 10)

    for anchor in targets:
        if anchor in consumed:
            continue

        # Agrupar as falas até MAX_TURNS_PER_JOB que caibam na mesma cena
        # (a janela de uma nunca começa depois do fim da anterior). Assim
        # poupam-se pedidos sem perder o contexto local.
        chosen: List[int] = [anchor]
        turns = turns_by_paragraph[anchor]
        # O grupo não pode afastar-se mais do que meio raio: senão a janela
        # união excedia o tecto de caracteres e o corte acabava por tirar
        # contexto justamente ao último parágrafo do grupo.
        limit = min(len(paragraphs) - 1, anchor + max(5, radius // 2))
        for pi in range(anchor + 1, limit + 1):
            if pi not in mapping or pi in consumed:
                continue
            n_turns = turns_by_paragraph[pi]
            if turns + n_turns > MAX_TURNS_PER_JOB:
                break
            if _window_chars(
                max(0, anchor - radius),
                min(len(paragraphs) - 1, pi + radius),
            ) > max_window_chars:
                break
            chosen.append(pi)
            turns += n_turns
        consumed.update(chosen)

        # Janela = grupo ± radius. Um alvo sozinho no parágrafo 1000 vê
        # 950–1050; um grupo vê o mesmo raio à volta das suas falas.
        lo = max(0, chosen[0] - radius)
        hi = min(len(paragraphs) - 1, chosen[-1] + radius)
        while hi - lo > 2 and _window_chars(lo, hi) > max_window_chars:
            if lo < chosen[0]:
                lo += 1
            elif hi > chosen[-1]:
                hi -= 1
            else:
                break

        window, marks = _render_window(
            paragraphs, lo, hi, set(chosen), mapping, index
        )
        if not marks:
            continue

        prompt = _build_prompt(
            window, marks, speech_names, other_names, lo, hi, len(paragraphs)
        )
        results = _ask_ollama(
            prompt, ollama_url, model_name, len(marks), num_ctx, timeout
        )
        stats.jobs += 1
        jobs_done += 1
        if not results:
            stats.failed += 1
            stats.kept += len(marks)
            continue

        for mark, turn in marks.items():
            stats.turns += 1
            if not turn.is_dialogue:
                # Parágrafo de narração com travessões (parênteses, citações
                # soltas): a voz fica como estava, mesmo que o modelo insista.
                stats.narration_skipped += 1
                stats.kept += 1
                continue
            model_cid = _resolve_speaker(
                results.get(mark) or "", index, characters
            )
            # Provas textuais pela ordem de força: tag no parágrafo, saída no
            # parágrafo seguinte, e só depois o modelo. Foi a falta destas
            # provas que deixou o modelo trocar «Vince retomou» e dar a fala
            # à Stephanie.
            current_cids = [
                _current_speaker(segments, si) for si in turn.segments
            ]
            current = current_cids[0] if len(set(current_cids)) == 1 else None
            next_cid = turn.next_cid
            if next_cid:
                # Uma tag com pronome manda no género: se a acção seguinte
                # nomeia a personagem do sexo oposto, é o interlocutor a
                # reagir, não o falante («disse ele... Theresa saiu»).
                if turn.tag_gender and gender_of.get(next_cid) not in (
                    None, turn.tag_gender,
                ):
                    next_cid = None
                # Fora das tags, a acção seguinte só substitui um falante
                # já atribuído quando este acabou de falar (alternância).
                # Se o falante anterior é outro, a acção é uma mudança de
                # cena («Jeb desligou... Theresa saiu do quarto»), não a
                # fala de quem entra. Excepção: quando a acção nomeia o
                # próprio falante anterior, ele está a continuar, não a
                # entrar em cena (par. 3315: Theresa fala e «Theresa
                # levantou-se» fecha a fala).
                elif (
                    current
                    and current != "narrator"
                    and next_cid != current
                ):
                    prev_si = min(turn.segments) - 1
                    prev_cid = (
                        _current_speaker(segments, prev_si)
                        if prev_si >= 0 else "narrator"
                    )
                    if prev_cid != current and prev_cid != next_cid:
                        next_cid = None
            evidence = turn.tag_cid or next_cid
            method, confidence = "modelo", 0.55
            if turn.tag_cid:
                method, confidence = "tag_nome", 0.9
            elif next_cid:
                method, confidence = "acao_seguinte", 0.75
            if turn.tag_cid and model_cid != turn.tag_cid:
                stats.tag_arbitrated += 1
            elif next_cid and model_cid != next_cid:
                stats.next_arbitrated += 1
            cid = evidence or model_cid
            # Resposta sem tag que o modelo deu ao próprio perguntador:
            # «Brian perguntou... / — Li-a...». O outro nome em cena é quem
            # responde; nomes citados na fala em 3.ª pessoa não podem ser o
            # falante («A Deanna tinha-a pendurado no frigorífico»).
            if (
                current == "narrator"
                and not evidence
                and not turn.tag_gender
                and cid
            ):
                answer_text = " ".join(
                    str(segments[si].get("text") or "")
                    for si in turn.segments
                )
                answer = _answer_to_asker(
                    paragraphs, turn.paragraph, answer_text, cid, index
                )
                if answer:
                    cid = answer
                    method, confidence = "resposta", 0.7
                    stats.answer_arbitrated += 1
            # Regra 3 do prompt: falas entre travessões no mesmo parágrafo
            # pertencem ao mesmo falante, salvo tag que nomeie outra
            # personagem. Se o parágrafo já tinha um único falante (1663,
            # 1782), o modelo não o pode dividir sem tag nominal nem acção
            # seguinte. Uma tag de género oposto ao falante do parágrafo é
            # uma pista real e fica para a regra seguinte.
            anchor = paragraph_anchor.get(turn.paragraph)
            if (
                anchor
                and current == anchor
                and cid
                and cid != anchor
                and not evidence
                and not turn.tag_cid
                and (
                    not turn.tag_gender
                    or turn.tag_gender == paragraph_anchor_gender.get(turn.paragraph)
                )
            ):
                stats.same_paragraph_kept += 1
                stats.kept += 1
                continue
            # «disse ele» / «disse ela»: o pronome dá o género do falante.
            # Sem tag com nome, a resposta do modelo do género oposto é
            # substituída pelo falante já atribuído, pelo anterior ou pelo
            # único nome desse género nos parágrafos vizinhos.
            if not evidence and cid and turn.tag_gender:
                model_gender = gender_of.get(cid)
                if model_gender and model_gender != turn.tag_gender:
                    candidate = None
                    if (
                        current
                        and current != "narrator"
                        and gender_of.get(current) == turn.tag_gender
                    ):
                        candidate = current
                    else:
                        prev_si = min(turn.segments) - 1
                        if prev_si >= 0:
                            prev_cid = _current_speaker(segments, prev_si)
                            if (
                                prev_cid != "narrator"
                                and gender_of.get(prev_cid) == turn.tag_gender
                            ):
                                candidate = prev_cid
                    if not candidate:
                        local = _norm(" ".join(
                            paragraphs[
                                max(0, turn.paragraph - 1):
                                turn.paragraph + 2
                            ]
                        ))
                        found = {
                            key_cid
                            for key, key_cid in index.keys.items()
                            if len(key) >= 3
                            and key in local
                            and gender_of.get(key_cid) == turn.tag_gender
                        }
                        if len(found) == 1:
                            candidate = next(iter(found))
                    if candidate:
                        cid = candidate
                        method, confidence = "tag_genero", 0.8
            # Réplica dirigida ao falante anterior: a acção seguinte nomeia
            # quem acabou de falar («Garrett levantou-se do sofá»), mas a 2.ª
            # pessoa mostra que esse é o interlocutor. Se há um único outro
            # nome em cena, é ele quem fala — «Tu és importante» → «...só
            # estivesses a pensar em ti» (par. 3322: Garrett fala, Theresa
            # responde). Exigir a acção seguinte exclui as falas em que o
            # modelo apenas repetiu o falante anterior (230, 1136).
            if (
                current == "narrator"
                and not turn.tag_cid
                and not turn.tag_gender
                and turn.second_person
                and turn.next_cid == cid
                and cid
            ):
                prev_cid = _previous_speaker(segments, min(turn.segments))
                if prev_cid and cid == prev_cid:
                    other = _unique_local_other(
                        paragraphs, turn.paragraph, index, exclude=cid
                    )
                    if other:
                        cid = other
                        method, confidence = "segunda_pessoa", 0.7
                        stats.second_person_arbitrated += 1
            if not cid:
                stats.kept += 1
                continue
            # Nome que só aparece como vocativo dentro da fala: é o
            # interlocutor, não o falante.
            if not evidence and cid in turn.vocatives:
                stats.kept += 1
                continue
            if not _apply_allowed(
                turn.segments, segments, dominant,
                turns_by_paragraph.get(turn.paragraph, 0),
                corroborated=bool(evidence),
                speech_like=turn.speech_like,
            ):
                stats.kept += 1
                continue
            was_narrator = all(
                _current_speaker(segments, si) == "narrator"
                for si in turn.segments
            )
            for si in turn.segments:
                segments[si]["character_id"] = cid
                _set_attribution(segments[si], method, confidence)
            if was_narrator:
                stats.assigned += 1
            else:
                stats.overridden += 1

        if jobs_done % log_every == 0:
            log(
                f"   🧭 Fase 3: {jobs_done} janela(s) — "
                f"{stats.assigned + stats.overridden} fala(s) atribuída(s)."
            )

    if stats.failed:
        log(
            f"   ⚠️ Fase 3: {stats.failed} janela(s) sem resposta válida do modelo."
        )
    if stats.narration_skipped:
        log(
            f"   🛡️ Fase 3: {stats.narration_skipped} turno(s) de narração "
            "mantidos como estavam."
        )
    stats.evidence_arbitrated = _apply_evidence_rules(
        paragraphs, mapping, segments, index, gender_of
    )
    if stats.evidence_arbitrated:
        log(
            f"   🔎 Fase 3: {stats.evidence_arbitrated} fala(s) rearbitrada(s) "
            "por evidência textual."
        )
    return stats
