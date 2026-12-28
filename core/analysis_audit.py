# core/analysis_audit.py
# ─── Auditoria de uma análise guardada (.analysis.json) ─────────────────────
#
# Lê a análise final e resume o que interessa para avaliar a atribuição de
# falas, sem abrir a app:
#   * distribuição de falas por personagem e quantas ficaram no narrador;
#   * personagens sem qualquer fala (candidatas a duplicados);
#   * termos/alcunhas partilhados por mais do que uma personagem;
#   * papéis ("a garota", "o menino") que resolvem ou ficam ambíguos;
#   * tags de género ("disse ela") em contradição com o falante;
#   * IDs de segmentos que não existem no elenco (órfãos);
#   * nomes que colidem depois de normalizados (Jovem Boné / Jovem Bone);
#   * referências por descrição no livro: quantas resolvem para o elenco e
#     quais as frases mais frequentes que ficaram por resolver;
#   * falas cuja indicação («disse o Rui») nomeia outra personagem;
#   * palavras do livro em falta nos segmentos (texto apagado);
#   * aspas de ênfase tratadas como fala e falas sem travessão nem aspas no
#     texto original (discurso indirecto marcado como fala).
#
# O relatório é construído em memória (nunca imprime), para poder ser mostrado
# na janela de log da app a partir de uma thread de fundo.
#
# Além do relatório, o módulo mantém um histórico por livro das análises
# concluídas (em `<pasta das análises>/_audit_history/<chave>.json`). O resumo
# automático do fim de cada análise compara a percentagem de falas no narrador
# com a análise anterior e mostra a evolução recente.
#
# Uso típico:
#   from core.analysis_audit import audit_analysis, latest_analysis_path
#   code, report = audit_analysis()          # análise mais recente
#   code, report = audit_analysis(path)      # ficheiro específico
#   code, report = audit_analysis(read_text=False)  # não relê o livro
#   summary = summarize_and_record(characters, segments, aliases,
#                                  book_file=..., analysis_path=...,
#                                  model=...)  # fim de uma análise

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

from config.settings import ANALYSIS_DIR
from core.speaker_attribution import (
    _RX_EPITHET,
    _RX_HAS_VERB,
    _ROLE_CLASSES,
    _ROLE_WORD_RX,
    _YOUNG_RX,
    _CharacterIndex,
    _character_gender,
    _description_terms,
    _nickname_terms,
    _ref_key,
    _slug,
    tag_gender,
)

logger = logging.getLogger(__name__)

# Histórico de auditorias por livro. Fica ao lado das análises para ser
# apagado/transportado com elas; o nome é a chave estável do livro.
AUDIT_HISTORY_DIR = Path(ANALYSIS_DIR) / "_audit_history"
AUDIT_HISTORY_MAX_RUNS = 50


# ─── Utilidades de apresentação ─────────────────────────────────────────────

def _clip(text: str, limit: int = 90) -> str:
    text = " ".join(str(text or "").split())
    return text if len(text) <= limit else text[: limit - 1] + "…"


def _name_of(cid: str, data) -> str:
    if isinstance(data, dict):
        return str(data.get("name") or cid)
    return str(data) if data else cid


def _is_speech(seg: dict) -> bool:
    kind = str(seg.get("type") or "").strip().lower()
    if kind:
        return kind == "dialogue"
    text = str(seg.get("text") or "").strip()
    return text[:1] in "—–\"“"


def _segments_of(data: dict) -> list[dict]:
    segments = data.get("segments")
    if not isinstance(segments, list):
        return []
    return [s for s in segments if isinstance(s, dict)]


# ─── Carregar a análise ─────────────────────────────────────────────────────

def latest_analysis_path() -> Path | None:
    """Devolve o .analysis.json mais recente em analyses/, ou None."""
    folder = Path(ANALYSIS_DIR)
    if not folder.is_dir():
        return None
    files = [
        p for p in folder.glob("*.analysis.json")
        if p.is_file() and not p.name.endswith(".json.tmp")
    ]
    if not files:
        return None
    return max(files, key=lambda p: p.stat().st_mtime)


def _load(path: Path) -> dict:
    with open(path, "r", encoding="utf-8") as handle:
        data = json.load(handle)
    if not isinstance(data, dict):
        raise ValueError("a análise não é um objeto JSON")
    return data


# ─── Elenco: termos, duplicados, papéis ────────────────────────────────────

def _term_owners(characters: dict, aliases: dict) -> dict[str, set[str]]:
    """Termo normalizado → personagens que o podem receber.

    Repete a construção de `_CharacterIndex` (IDs, nomes, alcunhas,
    descrições e aliases) para podermos listar os termos partilhados, que o
    índice marca como ambíguos e descarta.
    """
    owners: dict[str, set[str]] = defaultdict(set)

    def add(cid: str, terms) -> None:
        for term in terms:
            if not isinstance(term, str) or not term.strip():
                continue
            key = _ref_key(term)
            if key:
                owners[key].add(cid)

    # Nomes e IDs de todo o elenco primeiro: um detalhe de descrição («mãe
    # de Ana») não pode reclamar o nome próprio de outra personagem.
    own_names: set[str] = set()
    for cid, data in characters.items():
        if cid == "narrator":
            continue
        if not isinstance(data, dict):
            data = {"name": str(data)}
        add(cid, [
            cid,
            cid.replace("_", " "),
            data.get("name", ""),
            *_nickname_terms(data.get("name") or ""),
            *_nickname_terms(cid),
            *(aliases.get(cid, []) or []),
        ])
        own_names.add(_ref_key(cid))
        own_names.add(_ref_key(str(data.get("name") or "")))
    own_names.discard("")
    for cid, data in characters.items():
        if cid == "narrator":
            continue
        if not isinstance(data, dict):
            data = {"name": str(data)}
        mine = {_ref_key(cid), _ref_key(str(data.get("name") or ""))}
        terms = []
        for term in _description_terms(data.get("description") or ""):
            key = _ref_key(term)
            if key and key in own_names and key not in mine:
                continue
            terms.append(term)
        add(cid, terms)
    return owners


def _role_candidates(characters: dict) -> dict[str, list[str]]:
    """Papel → personagens compatíveis (mesma regra do `_CharacterIndex`)."""
    matches: dict[str, list[str]] = defaultdict(list)
    for cid, data in characters.items():
        if cid == "narrator":
            continue
        if not isinstance(data, dict):
            data = {"name": str(data)}
        label = f"{cid} {data.get('name', '')} {data.get('description', '')}"
        gender = _character_gender(cid, data)
        young = bool(_YOUNG_RX.search(label.replace("_", " ")))
        for role, (need_gender, need_age) in _ROLE_CLASSES.items():
            if need_gender and gender != need_gender:
                continue
            if need_age and not young:
                continue
            matches[role].append(cid)
    return dict(matches)


def _duplicate_names(characters: dict) -> list[tuple[str, list[str]]]:
    """Personagens cujo nome normalizado colide (Jovem Boné / Jovem Bone)."""
    groups: dict[str, list[str]] = defaultdict(list)
    for cid, data in characters.items():
        if cid == "narrator":
            continue
        groups[_ref_key(_name_of(cid, data))].append(cid)
    return [(key, ids) for key, ids in groups.items() if len(ids) > 1]


def _duplicate_ids(characters: dict) -> list[tuple[str, list[str]]]:
    groups: dict[str, list[str]] = defaultdict(list)
    for cid in characters:
        if cid == "narrator":
            continue
        groups[_slug(cid)].append(cid)
    return [(key, ids) for key, ids in groups.items() if len(ids) > 1]


# ─── Verificações sobre os segmentos ───────────────────────────────────────

def _gender_clash_records(segments: list[dict],
                          characters: dict) -> list[dict]:
    """Registos de tags 'disse ela/ele' contra o género do falante."""
    gender_of = {
        cid: _character_gender(cid, data)
        for cid, data in characters.items()
        if cid != "narrator"
    }
    records: list[dict] = []
    previous_speech: tuple[int, dict] | None = None
    for idx, seg in enumerate(segments):
        if seg.get("is_scene_break") or seg.get("is_chapter_break"):
            previous_speech = None
            continue
        if _is_speech(seg):
            previous_speech = (idx, seg)
            continue
        if (str(seg.get("type") or "").lower() == "dialogue_tag"
                and previous_speech):
            speech_idx, speech = previous_speech
            tag = str(seg.get("text") or "")
            hinted = tag_gender(tag)
            cid = str(speech.get("character_id") or "")
            known = gender_of.get(cid)
            if hinted and cid != "narrator" and known and known != hinted:
                records.append({
                    "index": speech_idx,
                    "speaker": cid,
                    "hinted": hinted,
                    "tag": tag,
                    "text": str(speech.get("text") or ""),
                })
            previous_speech = None
            continue
        previous_speech = None
    return records


def _gender_clashes(segments: list[dict], characters: dict,
                    top: int) -> tuple[int, list[str]]:
    """Tags 'disse ela/ele' que contradizem o género do falante."""
    clashes = [
        f"{rec['speaker']} ({_clip(rec['text'], 60)}) "
        f"→ «{_clip(rec['tag'], 50)}»"
        for rec in _gender_clash_records(segments, characters)
    ]
    return len(clashes), clashes[:top]


def _orphan_ids(segments: list[dict], characters: dict) -> Counter:
    known = set(characters)
    count: Counter = Counter()
    for seg in segments:
        cid = str(seg.get("character_id") or "")
        if cid and cid not in known:
            count[cid] += 1
    return count


def _speech_counts(segments: list[dict]) -> Counter:
    return Counter(
        str(seg.get("character_id") or "narrator") or "narrator"
        for seg in segments
        if _is_speech(seg)
    )


# ─── Inconsistências de atribuição nos segmentos ───────────────────────────

def _tag_speaker_records(segments: list[dict], characters: dict,
                         aliases: dict) -> list[dict]:
    """Falas cuja indicação seguinte («disse o Rui») nomeia outra personagem.

    Ex.: a fala está na Ana e a tag diz «— pediu o Rui.» — o nome na indicação
    é do Rui. A correção proposta é o falante que a indicação nomeia.
    """
    from core.speaker_attribution import tag_name
    index = _CharacterIndex(characters, aliases)
    records: list[dict] = []
    for pos, (fala, tag) in enumerate(zip(segments, segments[1:]), start=1):
        if str(fala.get("type") or "").lower() != "dialogue":
            continue
        if str(tag.get("type") or "").lower() != "dialogue_tag":
            continue
        tag_text = str(tag.get("text") or "")
        if tag_text.rstrip().endswith(":"):
            continue  # apresenta a fala seguinte, não a anterior
        name = tag_name(tag_text, characters)
        cid = index.resolve(name) if name else None
        if not cid or cid == "narrator":
            continue
        speaker = str(fala.get("character_id") or "narrator")
        if cid == speaker:
            continue
        records.append({
            "pos": pos,
            "index": pos - 1,
            "speaker": speaker,
            "target": cid,
            "text": str(fala.get("text") or ""),
            "tag": tag_text,
        })
    return records


def _tag_speaker_mismatches(segments: list[dict], characters: dict,
                            aliases: dict, top: int) -> tuple[int, list[str]]:
    """Amostra das falas cuja indicação seguinte nomeia outra personagem."""
    records = _tag_speaker_records(segments, characters, aliases)
    samples = [
        f"seg {rec['pos']}: fala de {rec['speaker']} "
        f"({_clip(rec['text'], 50)}) → «{_clip(rec['tag'], 50)}» "
        f"indica {rec['target']} (proposta: {rec['target']})"
        for rec in records
    ]
    return len(records), samples[:top]


# ─── Referências por descrição no texto do livro ───────────────────────────

def _scan_epithets(text: str, characters: dict,
                   speaking: set[str]) -> tuple[Counter, Counter]:
    index = _CharacterIndex(characters)
    resolved: Counter = Counter()
    unresolved: Counter = Counter()
    for match in _RX_EPITHET.finditer(text):
        phrase = " ".join(match.group(0).split())
        cid = index.resolve(phrase)
        if cid and cid in speaking:
            resolved[cid] += 1
        else:
            unresolved[phrase.lower()] += 1
    return resolved, unresolved


_CHAPTER_TITLE_RX = re.compile(
    r"^\s*(?:cap[íi]tulo|chapter|parte|book|volume|pr[óo]logo|ep[íi]logo)\b.*$",
    re.IGNORECASE | re.MULTILINE,
)


def _missing_text(book_text: str, segments: list[dict],
                  top: int) -> tuple[int, list[str]]:
    """Palavras do livro que não aparecem em nenhum segmento.

    Exclui títulos de capítulo (não são texto narrado). Devolve o total de
    palavras em falta e excertos do livro onde faltam, para localizar o
    parágrafo apagado (a deduplicação apagava «— Não.» repetidos).
    """
    from difflib import SequenceMatcher
    clean = _CHAPTER_TITLE_RX.sub(" ", book_text)
    book = re.findall(r"\w+", clean.lower())
    spoken_text = " ".join(str(s.get("text") or "") for s in segments)
    spoken = re.findall(r"\w+", spoken_text.lower())
    falta = Counter(book) - Counter(spoken)
    total = sum(falta.values())
    if not total:
        return 0, []
    matcher = SequenceMatcher(None, book, spoken, autojunk=True)
    samples: list[str] = []
    for op, i1, i2, _j1, _j2 in matcher.get_opcodes():
        if op != "delete":
            continue
        words = book[i1:i2]
        if not words:
            continue
        samples.append(
            f"{len(words)} palavra(s) em falta: «…{' '.join(words[:30])}…»"
        )
        if len(samples) >= top:
            break
    return total, samples


def _quote_open_before(book_text: str, at: int) -> str:
    """Aspa que abre imediatamente antes de `at` (ou "" se não houver)."""
    i = at - 1
    while i >= 0 and book_text[i] in " \t":
        i -= 1
    return book_text[i] if i >= 0 and book_text[i] in "«\"“" else ""


_QUOTE_CLOSE = {"«": "»", "\"": "\"", "“": "”"}


def _emphasis_records(segments: list[dict], book_text: str) -> list[dict]:
    """Falas entre aspas que, no livro, são aspas de ênfase a meio da frase.

    Ex.: «Chamavam-lhe o «rei do bairro» e ele gostava»: o trecho está entre
    aspas, mas não abre o parágrafo nem segue uma indicação (verbo dicendi) —
    é ênfase, não fala. Uma fala legítima entre aspas abre o parágrafo ou
    segue «»:» / um verbo de dizer.
    """
    lowered = book_text.lower()
    records: list[dict] = []
    for idx, seg in enumerate(segments):
        if str(seg.get("type") or "").lower() != "dialogue":
            continue
        text = str(seg.get("text") or "").strip().strip('—–-"“”«» ')
        if len(text) < 3:
            continue
        needle = text.lower()
        start = 0
        while True:
            at = lowered.find(needle, start)
            if at < 0:
                break
            start = at + len(needle)
            open_q = _quote_open_before(book_text, at)
            if not open_q:
                continue
            end = at + len(text)
            rest = book_text[end:].lstrip()
            if not rest.startswith(_QUOTE_CLOSE[open_q]):
                continue
            line_start = book_text.rfind("\n", 0, at) + 1
            prefix = book_text[line_start:at].rstrip()
            cut = max(prefix.rfind(ch) for ch in ".!?;:—–")
            if cut >= 0:
                prefix = prefix[cut + 1:].strip()
            # Duas ou mais palavras antes das aspas, sem verbo de dizer:
            # o trecho está a meio de uma frase, é ênfase.
            if len(prefix.split()) < 2 or _RX_HAS_VERB.search(prefix):
                continue
            excerpt = book_text[max(line_start, at - 50):end + 30]
            records.append({"index": idx, "text": text, "excerpt": excerpt})
            break
    return records


def _emphasis_quotes(segments: list[dict], book_text: str,
                     top: int) -> tuple[int, list[str]]:
    """Amostra das aspas de ênfase tratadas como fala."""
    records = _emphasis_records(segments, book_text)
    samples = [
        f"seg {rec['index'] + 1}: «{_clip(rec['text'], 50)}» está entre aspas "
        f"de ênfase no livro («…{_clip(rec['excerpt'], 90)}…»)"
        for rec in records
    ]
    return len(records), samples[:top]


_SPEECH_MARKS = "—–-«»\"“”"


def _unmarked_records(segments: list[dict], book_text: str) -> list[dict]:
    """Falas cujo texto, no livro, não tem travessão nem aspas antes.

    Sinal de discurso indirecto («Ela disse que voltaria mais tarde.») marcado
    como fala: o original não abre um parágrafo de fala, por isso o trecho é
    narração.
    """
    lowered = book_text.lower()
    records: list[dict] = []
    for idx, seg in enumerate(segments):
        if str(seg.get("type") or "").lower() != "dialogue":
            continue
        text = str(seg.get("text") or "").strip().strip('—–-"“”«» ')
        if len(text) < 8:
            continue
        at = lowered.find(text.lower())
        if at < 0:
            continue
        before = book_text[:at].rstrip()
        if before and before[-1] in _SPEECH_MARKS:
            continue
        line_start = book_text.rfind("\n", 0, at) + 1
        excerpt = book_text[max(line_start, at - 50):at + len(text) + 30]
        records.append({"index": idx, "text": text, "excerpt": excerpt})
    return records


def _unmarked_speech(segments: list[dict], book_text: str,
                     top: int) -> tuple[int, list[str]]:
    """Amostra das falas sem travessão nem aspas no livro."""
    records = _unmarked_records(segments, book_text)
    samples = [
        f"seg {rec['index'] + 1}: «{_clip(rec['text'], 60)}» não tem travessão "
        f"nem aspas no livro («…{_clip(rec['excerpt'], 90)}…»); pode ser "
        f"discurso indirecto"
        for rec in records
    ]
    return len(records), samples[:top]


# ─── Lista estruturada de problemas (usada pelo «Corrigir Falas») ──────────
#
# Cada item da lista tem:
#   segment                índice 0-based no array `segments` (None se global)
#   number                 número do segmento tal como o relatório o mostra
#                          (segment + 1; None se global)
#   problem                chave curta (ver ISSUE_LABELS)
#   label                  descrição legível do problema
#   detail                 o que foi encontrado (texto curto)
#   proposed_character_id  falante proposto, ou None
#   proposed_type          tipo proposto ("narration"), ou None
#   proposed_change        correção proposta, legível
#   confidence             "alta" (proposta firme), "media" ou "baixa"
#   priority               0 = tratar primeiro (posição em ISSUE_ORDER)
#
# O «Corrigir Falas» usa esta lista: as propostas firmes de falante
# (`tag_speaker`) são aplicadas como correção proposta e os restantes
# segmentos apontados entram primeiro na revisão, antes da amostra do livro.

ISSUE_LABELS: dict[str, str] = {
    "tag_speaker": "indicação nomeia outro falante",
    "emphasis_quote": "aspas de ênfase tratadas como fala",
    "unmarked_speech": "fala sem travessão nem aspas no livro",
    "gender_clash": "tag de género em contradição",
    "narrator_speech": "fala no narrador",
    "missing_text": "texto do livro em falta",
}
ISSUE_ORDER: tuple[str, ...] = (
    "tag_speaker", "emphasis_quote", "unmarked_speech",
    "gender_clash", "narrator_speech", "missing_text",
)


def _unique_gender_candidate(characters: dict, gender: str | None) -> str | None:
    """O único personagem do elenco com esse género (ou None)."""
    if not gender:
        return None
    found = [
        cid for cid, data in characters.items()
        if cid != "narrator" and _character_gender(cid, data) == gender
    ]
    return found[0] if len(found) == 1 else None


def _narrator_tag_gender(segments: list[dict]) -> dict[int, str]:
    """Fala no narrador → género indicado pela tag seguinte («disse ela»)."""
    hints: dict[int, str] = {}
    for pos, (fala, tag) in enumerate(zip(segments, segments[1:])):
        if not _is_speech(fala):
            continue
        if str(fala.get("character_id") or "narrator") not in ("", "narrator"):
            continue
        if str(tag.get("type") or "").lower() != "dialogue_tag":
            continue
        hinted = tag_gender(str(tag.get("text") or ""))
        if hinted:
            hints[pos] = hinted
    return hints


def collect_issues(segments: list[dict], characters: dict,
                   aliases: dict | None = None,
                   book_text: str | None = None) -> list[dict]:
    """Lista estruturada de problemas da análise, ordenada por prioridade.

    Sem `book_text` corre só as verificações dos segmentos (indicação,
    género, falas no narrador). Com o texto do livro acrescenta as aspas de
    ênfase, as falas sem marcador e o texto em falta. Não altera nada.
    """
    characters = characters if isinstance(characters, dict) else {}
    aliases = aliases if isinstance(aliases, dict) else {}
    segments = [s if isinstance(s, dict) else {} for s in (segments or [])]
    best: dict[int, dict] = {}

    def add(item: dict) -> None:
        idx = item.get("segment")
        if idx is None:
            return
        rank = ISSUE_ORDER.index(item["problem"])
        current = best.get(idx)
        if current is None or rank < ISSUE_ORDER.index(current["problem"]):
            best[idx] = item

    for rec in _tag_speaker_records(segments, characters, aliases):
        target = rec["target"]
        add({
            "segment": rec["index"],
            "problem": "tag_speaker",
            "detail": f"«{_clip(rec['tag'], 50)}» indica {target}",
            "proposed_character_id": target,
            "proposed_type": None,
            "proposed_change": f"falante: {rec['speaker']} → {target}",
            "confidence": "alta",
        })

    for rec in _gender_clash_records(segments, characters):
        target = _unique_gender_candidate(characters, rec["hinted"])
        add({
            "segment": rec["index"],
            "problem": "gender_clash",
            "detail": (f"«{_clip(rec['tag'], 50)}» pede género "
                       f"{'feminino' if rec['hinted'] == 'f' else 'masculino'}; "
                       f"o falante é {rec['speaker']}"),
            "proposed_character_id": target,
            "proposed_type": None,
            "proposed_change": (f"falante: {rec['speaker']} → {target}"
                                if target else "rever o falante"),
            "confidence": "media",
        })

    hints = _narrator_tag_gender(segments)
    for idx, seg in enumerate(segments):
        if not _is_speech(seg):
            continue
        cid = str(seg.get("character_id") or "narrator")
        if cid not in ("", "narrator"):
            continue
        hinted = hints.get(idx)
        target = _unique_gender_candidate(characters, hinted) if hinted else None
        if hinted:
            detail = ("«disse ela/ele» pede género "
                      + ("feminino" if hinted == "f" else "masculino"))
        else:
            detail = "sem indicação que nomeie alguém"
        add({
            "segment": idx,
            "problem": "narrator_speech",
            "detail": detail,
            "proposed_character_id": target,
            "proposed_type": None,
            "proposed_change": (f"falante: narrator → {target}" if target
                                else "rever o falante"),
            "confidence": "media" if target else "baixa",
        })

    if book_text:
        for rec in _emphasis_records(segments, book_text):
            add({
                "segment": rec["index"],
                "problem": "emphasis_quote",
                "detail": f"«{_clip(rec['text'], 50)}» está entre aspas de ênfase no livro",
                "proposed_character_id": "narrator",
                "proposed_type": "narration",
                "proposed_change": "passar a narração",
                "confidence": "alta",
            })
        for rec in _unmarked_records(segments, book_text):
            add({
                "segment": rec["index"],
                "problem": "unmarked_speech",
                "detail": "sem travessão nem aspas no livro; pode ser discurso indirecto",
                "proposed_character_id": "narrator",
                "proposed_type": "narration",
                "proposed_change": "passar a narração",
                "confidence": "media",
            })

    result = sorted(
        best.values(),
        key=lambda item: (ISSUE_ORDER.index(item["problem"]), item["segment"]),
    )
    for item in result:
        item["label"] = ISSUE_LABELS[item["problem"]]
        item["priority"] = ISSUE_ORDER.index(item["problem"])
        item["number"] = item["segment"] + 1

    if book_text:
        _total, samples = _missing_text(book_text, segments, 5)
        for sample in samples:
            result.append({
                "segment": None,
                "number": None,
                "problem": "missing_text",
                "label": ISSUE_LABELS["missing_text"],
                "detail": sample,
                "proposed_character_id": None,
                "proposed_type": None,
                "proposed_change": "reanalisar o bloco de onde falta texto",
                "confidence": "media",
                "priority": ISSUE_ORDER.index("missing_text"),
            })
    return result


def audit_issues(data: dict, book_text: str | None = None) -> list[dict]:
    """Lista estruturada de problemas de uma análise guardada (dict)."""
    characters = data.get("characters")
    if not isinstance(characters, dict):
        return []
    aliases = data.get("aliases") if isinstance(data.get("aliases"), dict) else {}
    return collect_issues(_segments_of(data), characters, aliases,
                          book_text=book_text)


def correction_plan(issues: list[dict]) -> dict:
    """Separa a lista da auditoria pelo uso no «Corrigir Falas».

    Devolve:
      firm      {índice: cid} — propostas de falante para aplicar já:
                `tag_speaker` (indicação que nomeia outro falante) e
                `gender_clash` com um único candidato do género;
      retype    {índice: "narration"} — propostas de tipo (aspas de ênfase,
                discurso indirecto): o segmento deixa de ser fala;
      priority  [índice, ...] — segmentos para o modelo rever primeiro;
      hints     {índice: texto} — pista da auditoria para o modelo.

    Os índices são os mesmos de `collect_issues` (0-based em `segments`).
    """
    firm: dict[int, str] = {}
    retype: dict[int, str] = {}
    priority: list[int] = []
    hints: dict[int, str] = {}
    for item in issues or []:
        idx = item.get("segment")
        if idx is None:
            continue
        idx = int(idx)
        problem = str(item.get("problem") or "")
        proposed = item.get("proposed_character_id")
        if item.get("proposed_type") == "narration":
            retype[idx] = "narration"
            continue
        if problem == "tag_speaker" or (problem == "gender_clash" and proposed):
            if proposed:
                firm[idx] = str(proposed)
            continue
        priority.append(idx)
        if problem in ("gender_clash", "narrator_speech") and proposed:
            hints[idx] = f"{item.get('detail') or ''}; proposta: {proposed}"
    return {"firm": firm, "retype": retype,
            "priority": priority, "hints": hints}


def _load_book_text(book_file: str) -> tuple[str | None, str]:
    """Relê o livro. Devolve (texto, aviso) — o aviso é "" quando correu bem."""
    path = Path(book_file or "")
    if not path.is_file():
        return None, "livro não encontrado"
    try:
        from core.extractor import extract_text
        return extract_text(str(path)), ""
    except Exception as exc:  # formato sem extrator ou livro apagado
        return None, f"não foi possível reler o livro: {exc}"


# ─── Relatório ─────────────────────────────────────────────────────────────

def _report(path: Path, data: dict, top: int, read_text: bool) -> str:
    characters = data.get("characters")
    if not isinstance(characters, dict):
        raise ValueError("a análise não tem 'characters'")
    aliases = data.get("aliases") if isinstance(data.get("aliases"), dict) else {}
    segments = _segments_of(data)
    speeches = _speech_counts(segments)
    speech_total = sum(speeches.values())
    types = Counter(str(s.get("type") or "?") for s in segments)

    lines: list[str] = []

    def emit(*parts: str, sep: str = " ") -> None:
        lines.append(sep.join(str(p) for p in parts))

    def section(title: str) -> None:
        header = f"── {title} "
        lines.append("\n" + header + "─" * max(0, 64 - len(header)))

    emit("=" * 70)
    emit("AUDITORIA DE ATRIBUIÇÃO DE FALAS")
    emit("=" * 70)
    emit(f"Ficheiro:  {path}")
    emit(f"Livro:     {data.get('book_file') or '?'}")
    emit(f"Modelo:    {data.get('ollama_model') or '?'}")
    emit(f"Criado:    {data.get('created_at') or '?'}")
    emit(f"Elenco:    {len(characters) - ('narrator' in characters)} personagens · "
         f"{len(segments)} segmentos · {speech_total} falas")
    emit("Tipos:     " + " · ".join(f"{k}={v}" for k, v in types.most_common()))

    # 1. Distribuição
    section("Falas por personagem")
    for cid, count in speeches.most_common():
        pct = (count / speech_total * 100) if speech_total else 0
        name = _name_of(cid, characters.get(cid, cid))
        emit(f"  {name:<32} {count:>6}  {pct:5.1f}%"
             + ("   ← ainda no narrador" if cid == "narrator" else ""))

    # 1b. Evolução entre análises (histórico gravado no fim de cada análise)
    history = load_audit_history(
        str(data.get("book_file") or ""), path,
        book_hash=str(data.get("book_hash") or ""),
    )
    section("Evolução do narrador (" + _plural(
        len(history), "análise registada", "análises registadas"
    ) + ")")
    if not history:
        emit("  (sem histórico; cada análise concluída passa a ser registada)")
    else:
        for run in history[-max(8, top):]:
            ts = str(run.get("ts") or "?").replace("T", " ")[:19]
            pct = float(run.get("narrator_pct") or 0.0)
            run_speeches = int(run.get("speeches") or 0)
            run_narrator = int(run.get("narrator_speeches") or 0)
            emit(f"  {ts:<19} {pct:>5.1f}%   "
                 f"{run_narrator}/{run_speeches} falas   "
                 f"{run.get('model') or '?'}")

    # 2. Personagens sem falas
    without = [
        cid for cid in characters
        if cid != "narrator" and speeches.get(cid, 0) == 0
    ]
    section(f"Personagens sem falas ({len(without)})")
    if without:
        for cid in without[:top * 2]:
            emit(f"  {cid:<28} {_name_of(cid, characters[cid])}")
        if len(without) > top * 2:
            emit(f"  … e mais {len(without) - top * 2}")
    else:
        emit("  (nenhuma)")

    # 3. Amostra de falas ainda no narrador
    narrator_speeches = [
        s for s in segments
        if str(s.get("character_id") or "") == "narrator" and _is_speech(s)
    ]
    section(f"Falas no narrador ({len(narrator_speeches)}) — amostra")
    if narrator_speeches:
        for seg in narrator_speeches[:top]:
            emit(f"  • {_clip(seg.get('text'), 110)}")
    else:
        emit("  (nenhuma)")

    # 4. Termos partilhados
    owners = _term_owners(characters, aliases)
    shared = sorted(
        (key, ids) for key, ids in owners.items()
        if len(ids) > 1 and key not in {"narrator"}
    )
    section(f"Termos partilhados por várias personagens ({len(shared)})")
    if shared:
        for key, ids in shared[:top * 2]:
            emit(f"  {key:<34} → {', '.join(sorted(ids))}")
        if len(shared) > top * 2:
            emit(f"  … e mais {len(shared) - top * 2}")
    else:
        emit("  (nenhum)")

    # 5. Papéis
    roles = _role_candidates(characters)
    section("Papéis na narração")
    for role in _ROLE_CLASSES:
        ids = roles.get(role, [])
        if not ids:
            status = "sem candidato"
        elif len(ids) == 1:
            status = f"resolve → {ids[0]}"
        else:
            status = f"AMBÍGUO → {', '.join(sorted(ids))}"
        emit(f"  {role:<12} {status}")

    # 6. Género em tags
    clashes, samples = _gender_clashes(segments, characters, top)
    section(f"Tags de género em contradição ({clashes})")
    if samples:
        for line in samples:
            emit(f"  • {line}")
    else:
        emit("  (nenhuma)")

    # 6b. Falante na indicação diferente do falante
    mismatches, mismatch_samples = _tag_speaker_mismatches(
        segments, characters, aliases, top
    )
    section(f"Indicação nomeia outro falante ({mismatches})")
    if mismatch_samples:
        for line in mismatch_samples:
            emit(f"  • {line}")
    else:
        emit("  (nenhuma)")

    # 7. IDs órfãos
    orphans = _orphan_ids(segments, characters)
    section(f"IDs de segmentos fora do elenco ({sum(orphans.values())} segmentos)")
    if orphans:
        for cid, count in orphans.most_common(top):
            emit(f"  {cid:<34} {count} segmentos")
    else:
        emit("  (nenhum)")

    # 8. Duplicados
    dup_names = _duplicate_names(characters)
    dup_ids = _duplicate_ids(characters)
    section("Possíveis duplicados")
    if not dup_names and not dup_ids:
        emit("  (nenhum nome/ID colide depois de normalizado)")
    for key, ids in dup_names:
        emit(f"  nome «{key}» → {', '.join(sorted(ids))}")
    for key, ids in dup_ids:
        emit(f"  id «{key}» → {', '.join(sorted(ids))}")

    # 9. Nomes descritivos
    descriptive = [
        (cid, _name_of(cid, characters[cid]))
        for cid in characters
        if cid != "narrator"
        and _ROLE_WORD_RX.match(_name_of(cid, characters[cid]))
    ]
    section(f"Personagens com nome descritivo ({len(descriptive)})")
    if descriptive:
        for cid, name in descriptive[:top * 2]:
            emit(f"  {cid:<28} {name}")
    else:
        emit("  (nenhuma)")

    # 10. Texto do livro
    text: str | None = None
    if read_text:
        section("Referências por descrição no livro")
        text, note = _load_book_text(str(data.get("book_file") or ""))
        if text:
            speaking = {cid for cid in characters if speeches.get(cid, 0) > 0}
            resolved, unresolved = _scan_epithets(
                text, characters, speaking
            )
            total = sum(resolved.values()) + sum(unresolved.values())
            emit(f"  {total} referências do tipo «a garota» / «o rapaz do boné»")
            if resolved:
                emit("  Resolvidas:")
                for cid, count in resolved.most_common(top):
                    emit(f"    {cid:<28} {count}")
            if unresolved:
                emit("  Não resolvidas (top):")
                for phrase, count in unresolved.most_common(top):
                    emit(f"    {count:>5}× {phrase}")
        else:
            emit(f"  ({note or 'livro indisponível'}; usa --sem-texto para omitir)")

        if text:
            # 11. Texto em falta
            missing, missing_samples = _missing_text(text, segments, top)
            section(f"Texto do livro em falta ({missing} palavras)")
            if missing_samples:
                for line in missing_samples:
                    emit(f"  • {line}")
            else:
                emit("  (nenhum)")

            # 12. Aspas de ênfase tratadas como fala
            emphasis, emphasis_samples = _emphasis_quotes(
                segments, text, top
            )
            section(f"Aspas de ênfase tratadas como fala ({emphasis})")
            if emphasis_samples:
                for line in emphasis_samples:
                    emit(f"  • {line}")
            else:
                emit("  (nenhuma)")

            # 13. Falas sem marcador no livro (discurso indirecto?)
            unmarked, unmarked_samples = _unmarked_speech(
                segments, text, top
            )
            section(f"Falas sem travessão nem aspas no livro ({unmarked})")
            if unmarked_samples:
                for line in unmarked_samples:
                    emit(f"  • {line}")
            else:
                emit("  (nenhuma)")

    # 14. Plano de correção: a lista estruturada que o «Corrigir Falas» usa
    plan_text = text if read_text else None
    try:
        plan = collect_issues(segments, characters, aliases, book_text=plan_text)
    except Exception:
        plan = []
    section(f"Plano de correção ({len(plan)} problemas, por prioridade)")
    if plan:
        shown = max(top, 12)
        for item in plan[:shown]:
            where = (f"seg {item['number']}"
                     if item.get("segment") is not None else "livro")
            emit(f"  {where:<8} {item['label']}: {item['detail']} "
                 f"→ {item['proposed_change']}")
        if len(plan) > shown:
            emit(f"  … e mais {len(plan) - shown}")
    else:
        emit("  (nenhum)")

    emit("\n" + "=" * 70)
    return "\n".join(lines)


def _plural(count: int, one: str, many: str) -> str:
    return f"{count} {one if count == 1 else many}"


def analysis_metrics(
    characters: dict,
    segments: list[dict],
    aliases: dict | None = None,
) -> dict:
    """Contagens usadas pelo resumo e pelo histórico (sem texto)."""
    characters = characters if isinstance(characters, dict) else {}
    segments = [s for s in (segments or []) if isinstance(s, dict)]
    aliases = aliases if isinstance(aliases, dict) else {}

    speeches = _speech_counts(segments)
    speech_total = sum(speeches.values())
    cast = [cid for cid in characters if cid != "narrator"]
    without = [cid for cid in cast if speeches.get(cid, 0) == 0]
    narrator = speeches.get("narrator", 0)

    owners = _term_owners(characters, aliases)
    shared = sum(1 for ids in owners.values() if len(ids) > 1)
    ambiguous = sum(
        1 for ids in _role_candidates(characters).values() if len(ids) > 1
    )
    duplicates = len(_duplicate_names(characters)) + len(_duplicate_ids(characters))
    orphans = sum(_orphan_ids(segments, characters).values())
    clashes = _gender_clashes(segments, characters, 0)[0]

    return {
        "characters": len(cast),
        "segments": len(segments),
        "speeches": speech_total,
        "narrator_speeches": narrator,
        "narrator_pct": round(narrator / speech_total * 100, 1) if speech_total else 0.0,
        "without_speech": len(without),
        "duplicates": duplicates,
        "shared_terms": shared,
        "ambiguous_roles": ambiguous,
        "orphans": orphans,
        "gender_clashes": clashes,
    }


def _format_summary(metrics: dict, history: list[dict] | None = None) -> str:
    """Texto do resumo; `history` são os registos ANTERIORES (sem este)."""
    speech_total = int(metrics.get("speeches") or 0)
    if not speech_total:
        return (
            "📋 Auditoria automática — sem falas atribuídas em "
            f"{_plural(int(metrics.get('segments') or 0), 'segmento', 'segmentos')}."
        )

    pct = float(metrics.get("narrator_pct") or 0.0)
    prior = [
        run for run in (history or [])
        if isinstance(run, dict) and int(run.get("speeches") or 0) > 0
    ]

    first = (
        "📋 Auditoria automática — "
        f"{_plural(int(metrics.get('characters') or 0), 'personagem', 'personagens')} · "
        f"{_plural(speech_total, 'fala', 'falas')} · "
        f"{pct:.1f}% no narrador"
    )
    if prior:
        delta = pct - float(prior[-1].get("narrator_pct") or 0.0)
        if abs(delta) < 0.05:
            first += " (= vs. anterior)"
        else:
            arrow = "▼" if delta < 0 else "▲"
            first += f" ({arrow} {abs(delta):.1f} pp vs. anterior)"
    else:
        first += " (primeira análise registada)"
    without = int(metrics.get("without_speech") or 0)
    first += " · " + _plural(
        without, "personagem sem falas", "personagens sem falas"
    )

    issues = []
    for key, one, many in (
        ("duplicates", "duplicado", "duplicados"),
        ("shared_terms", "termo partilhado", "termos partilhados"),
        ("ambiguous_roles", "papel ambíguo", "papéis ambíguos"),
        ("orphans", "ID órfão", "IDs órfãos"),
        ("gender_clashes", "tag de género em contradição",
         "tags de género em contradição"),
    ):
        count = int(metrics.get(key) or 0)
        if count:
            issues.append(_plural(count, one, many))

    lines = [first]
    if issues:
        lines.append("   ⚠️ " + " · ".join(issues))
    else:
        lines.append(
            "   ✅ Sem duplicados, termos ambíguos, papéis ambíguos, "
            "órfãos ou contradições de género."
        )

    evolution = [
        float(run.get("narrator_pct") or 0.0) for run in prior[-4:]
    ] + [pct]
    if len(evolution) > 1:
        lines.append(
            "   📈 Narrador: " + " → ".join(f"{value:.1f}%" for value in evolution)
        )
    return "\n".join(lines)


def summarize_analysis(
    characters: dict,
    segments: list[dict],
    aliases: dict | None = None,
    history: list[dict] | None = None,
) -> str:
    """Resumo curto da auditoria para o log automático após uma análise.

    Trabalha só com os dados em memória (não relê o livro nem o JSON), por isso
    pode ser chamado no fim de cada análise sem custo perceptível. `history`
    são os registos anteriores do mesmo livro (ver `load_audit_history`); quando
    existem, o resumo compara a percentagem de falas no narrador e mostra a
    evolução recente.
    """
    return _format_summary(analysis_metrics(characters, segments, aliases), history)


# ─── Histórico por livro ────────────────────────────────────────────────────

def _book_key(
    book_file: str,
    analysis_path: str | Path | None = None,
    book_hash: str | None = None,
) -> str:
    """Chave estável do livro: hash do CONTEÚDO, com o caminho só como fallback.

    Usar o hash do texto (o mesmo `book_hash` gravado na análise) faz o
    histórico sobreviver a mover ou renomear o ficheiro do livro. Só quando a
    análise não traz hash é que se recorre ao caminho normalizado.
    """
    content = str(book_hash or "").strip().lower()
    if content:
        if len(content) >= 8 and all(c in "0123456789abcdef" for c in content):
            return content
        return hashlib.sha1(content.encode("utf-8", "replace")).hexdigest()[:16]

    ref = str(book_file or "").strip()
    if not ref and analysis_path is not None:
        ref = str(analysis_path)
    if not ref:
        return "sem_livro"
    try:
        ref = str(Path(ref).resolve())
    except OSError:
        pass
    ref = os.path.normcase(ref)
    return hashlib.sha1(ref.encode("utf-8", "replace")).hexdigest()[:16]


def audit_history_path(
    book_file: str,
    analysis_path: str | Path | None = None,
    book_hash: str | None = None,
) -> Path:
    """Ficheiro de histórico do livro.

    Quando há uma análise, o histórico fica ao lado dela (em
    ``<pasta das análises>/_audit_history/``), para acompanhar os ficheiros de
    análise e manter os testes isolados em pastas temporárias. Sem análise,
    cai em `AUDIT_HISTORY_DIR`.
    """
    key = _book_key(book_file, analysis_path, book_hash)
    if analysis_path is not None:
        base = Path(analysis_path).resolve().parent / "_audit_history"
    else:
        base = Path(AUDIT_HISTORY_DIR)
    return base / f"{key}.json"


def _read_runs(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    try:
        with open(path, "r", encoding="utf-8") as handle:
            data = json.load(handle)
    except Exception as exc:
        logger.warning("Histórico de auditoria ilegível em %s: %s", path, exc)
        return []
    runs = data.get("runs") if isinstance(data, dict) else None
    if not isinstance(runs, list):
        return []
    return [dict(run) for run in runs if isinstance(run, dict)]


def _write_history(
    path: Path, book: str, book_hash: str, runs: list[dict]
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8") as handle:
        json.dump(
            {"book": str(book or ""), "book_hash": str(book_hash or ""),
             "runs": runs},
            handle, ensure_ascii=False, indent=2,
        )
    os.replace(tmp, path)


def load_audit_history(
    book_file: str,
    analysis_path: str | Path | None = None,
    book_hash: str | None = None,
) -> list[dict]:
    """Registos anteriores do livro, do mais antigo para o mais recente."""
    return _read_runs(audit_history_path(book_file, analysis_path, book_hash))


def record_audit_run(
    book_file: str,
    metrics: dict,
    *,
    analysis_path: str | Path | None = None,
    book_hash: str = "",
    model: str = "",
) -> dict:
    """Acrescenta uma análise ao histórico do livro e devolve o registo."""
    record = {
        "ts": datetime.now().isoformat(timespec="seconds"),
        "model": str(model or ""),
        "analysis": Path(analysis_path).name if analysis_path else "",
        "characters": int(metrics.get("characters") or 0),
        "segments": int(metrics.get("segments") or 0),
        "speeches": int(metrics.get("speeches") or 0),
        "narrator_speeches": int(metrics.get("narrator_speeches") or 0),
        "narrator_pct": float(metrics.get("narrator_pct") or 0.0),
        "without_speech": int(metrics.get("without_speech") or 0),
        "duplicates": int(metrics.get("duplicates") or 0),
        "shared_terms": int(metrics.get("shared_terms") or 0),
        "ambiguous_roles": int(metrics.get("ambiguous_roles") or 0),
        "orphans": int(metrics.get("orphans") or 0),
        "gender_clashes": int(metrics.get("gender_clashes") or 0),
    }

    path = audit_history_path(book_file, analysis_path, book_hash)
    runs = load_audit_history(book_file, analysis_path, book_hash)
    runs.append(record)
    runs = runs[-AUDIT_HISTORY_MAX_RUNS:]
    _write_history(path, book_file, str(book_hash or ""), runs)
    return record


def summarize_and_record(
    characters: dict,
    segments: list[dict],
    aliases: dict | None = None,
    *,
    book_file: str = "",
    analysis_path: str | Path | None = None,
    book_hash: str = "",
    model: str = "",
) -> str:
    """Resumo do fim de uma análise, registando-o no histórico do livro.

    Análises sem falas (modo Narrador) não entram no histórico, porque a
    evolução do narrador só faz sentido quando há atribuição de vozes. Uma
    falha a gravar o histórico nunca impede o resumo de ser devolvido.
    """
    metrics = analysis_metrics(characters, segments, aliases)
    history = load_audit_history(book_file, analysis_path, book_hash)
    if int(metrics.get("speeches") or 0) > 0 and (
        book_file or analysis_path or book_hash
    ):
        try:
            record_audit_run(
                book_file, metrics,
                analysis_path=analysis_path, book_hash=book_hash, model=model,
            )
        except Exception as exc:
            logger.warning("Não foi possível gravar o histórico de auditoria: %s", exc)
    return _format_summary(metrics, history)


# ─── Migração de históricos antigos (chave = caminho) ──────────────────────

def _analysis_file_hash(path: Path) -> str:
    """Lê `book_hash` do início de uma análise sem carregar os segmentos."""
    try:
        with open(path, "r", encoding="utf-8") as handle:
            head = handle.read(8192)
    except OSError:
        return ""
    match = re.search(r'"book_hash"\s*:\s*"([0-9a-fA-F]{8,64})"', head)
    return match.group(1).lower() if match else ""


def _legacy_book_hash(book: str, runs: list[dict], analyses: Path) -> str:
    """Descobre o hash do conteúdo a partir da análise correspondente."""
    if book:
        value = _analysis_file_hash(
            analyses / f"{Path(book).stem}.analysis.json"
        )
        if value:
            return value
    # Históricos antigos podem não guardar o caminho do livro; o nome do
    # ficheiro de análise fica em cada registo.
    for run in reversed(runs):
        name = str(run.get("analysis") or "")
        if name:
            value = _analysis_file_hash(analyses / name)
            if value:
                return value
    return ""


def _merge_runs(groups: list[list[dict]]) -> list[dict]:
    """Junta registos, remove duplicados exatos e ordena por data."""
    seen = set()
    merged = []
    for runs in groups:
        for run in runs:
            key = json.dumps(run, sort_keys=True, ensure_ascii=False)
            if key in seen:
                continue
            seen.add(key)
            merged.append(run)
    merged.sort(key=lambda run: str(run.get("ts") or ""))
    return merged[-AUDIT_HISTORY_MAX_RUNS:]


def migrate_legacy_histories(
    history_dir: str | Path | None = None,
    analysis_dir: str | Path | None = None,
) -> int:
    """Migra históricos keyed pelo caminho para a chave do hash do conteúdo.

    Percorre os ficheiros antigos em `<histórico>/` (nomes de 16 hex, sem o
    `book_hash` no conteúdo), descobre o hash através da análise do livro e
    funde os registos no ficheiro `<book_hash>.json`. É idempotente: ficheiros
    já migrados são ignorados e históricos sem análise correspondente ficam
    intactos. Devolve o número de livros migrados.
    """
    folder = Path(history_dir or AUDIT_HISTORY_DIR)
    if not folder.is_dir():
        return 0
    analyses = Path(analysis_dir or ANALYSIS_DIR)
    migrated = 0

    for legacy in sorted(folder.glob("*.json")):
        stem = legacy.stem.lower()
        if len(stem) == 32 and all(c in "0123456789abcdef" for c in stem):
            continue  # já está na chave do conteúdo
        try:
            with open(legacy, "r", encoding="utf-8") as handle:
                data = json.load(handle)
        except Exception as exc:
            logger.warning("Histórico antigo ilegível em %s: %s", legacy, exc)
            continue
        if not isinstance(data, dict):
            continue
        runs = data.get("runs")
        if not isinstance(runs, list) or not runs:
            continue
        runs = [dict(run) for run in runs if isinstance(run, dict)]

        book = str(data.get("book") or "")
        book_hash = str(data.get("book_hash") or "").strip().lower()
        if not book_hash:
            book_hash = _legacy_book_hash(book, runs, analyses)
        if not book_hash:
            continue  # sem análise para provar o conteúdo: não adivinhar

        target = folder / f"{_book_key('', None, book_hash)}.json"
        existing = _read_runs(target) if target != legacy else []
        merged = _merge_runs([runs, existing])
        try:
            _write_history(target, book, book_hash, merged)
        except Exception as exc:
            logger.warning("Não foi possível migrar %s: %s", legacy, exc)
            continue
        if target != legacy:
            try:
                legacy.unlink()
            except OSError as exc:
                logger.warning("Histórico antigo não removido %s: %s", legacy, exc)
        migrated += 1

    return migrated


def audit_analysis(
    analysis_path: str | Path | None = None,
    top: int = 12,
    read_text: bool = True,
) -> tuple[int, str]:
    """Audita uma análise e devolve ``(código, relatório)``.

    Código 0 = relatório gerado; 2 = nada para auditar / ficheiro inválido.
    Nunca lança por ficheiros em falta: o texto explica o que falhou.
    """
    path = Path(analysis_path) if analysis_path else latest_analysis_path()
    if path is None:
        return 2, (
            f"Nenhuma análise encontrada em {ANALYSIS_DIR}. "
            "Gera uma análise na app ou indica o caminho do JSON."
        )
    if not path.is_file():
        return 2, f"ERRO: ficheiro não encontrado: {path}"
    try:
        data = _load(path)
        return 0, _report(path, data, max(1, int(top)), read_text)
    except Exception as exc:
        return 2, f"ERRO ao ler {path}: {exc}"
