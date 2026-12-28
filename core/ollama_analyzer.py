# core/ollama_analyzer.py
"""
Análise do livro via Ollama (deteção de personagens, segmentação e aliases).
Versão consolidada com prompt original que funcionou com gemma3:27b.
Correções: aumento de num_predict/num_ctx, recuperação de JSON truncado,
verificação de tipo para evitar "str" object does not support item assignment.
"""
import re
import time
import json
import logging
import asyncio
import hashlib
import inspect
import marshal
import requests
from typing import Optional, List, Dict, Any, Tuple

from config.settings import OLLAMA_MAX_NUM_CTX, DEFAULT_OLLAMA_MODEL
from core.llm_backend import llm_post, list_models, LLMUnreachableError
from core.voice_profile import (
    NEUTRAL as GENDER_UNKNOWN,
    described_gender,
    fallback_voice_description,
    is_narrator_id,
    narrator_entry,
    narrator_gender,
    normalize_character_voices,
    normalize_gender_field,
    prefer_voice_description,
    standardize_voice_description,
)
from core.speaker_attribution import filter_discovery_text, make_character_id

logger = logging.getLogger(__name__)


def _prompt_fingerprint(*functions: Any) -> str:
    """Fingerprint estável do código que constrói prompts.

    O cache incremental usa-o para invalidar resultados quando uma instrução
    do prompt muda, sem obrigar a subir CACHE_VERSION à mão. Só entram as
    funções indicadas (não o ficheiro todo): mexer em código que não influencia
    os prompts não deita fora cache válida.
    """
    digest = hashlib.sha256()
    for fn in functions:
        try:
            source = inspect.getsource(fn)
        except (OSError, TypeError):
            # Ambiente congelado/sem fonte: o bytecode ainda deteta mudanças.
            source = repr(marshal.dumps(fn.__code__))
        source = source.replace("\r\n", "\n").replace("\r", "\n")
        digest.update(source.encode("utf-8"))
        digest.update(b"\x00")
    return digest.hexdigest()[:12]


def repair_truncated_json(raw: str) -> str:
    """
    Repara JSON truncado fechando as estruturas abertas na ordem correta (LIFO).
    Estratégia:
    1. Cortar na última vírgula antes do truncamento (remove o segmento incompleto).
    2. Fechar colchetes e chavetas na ordem inversa à abertura, usando uma stack.
    3. Verificar com json.loads; se falhar, fazer fallback para cortar até ao último } ou ].
    """
    if not raw.strip():
        return raw
    raw = raw.strip()

    # ── PASSO 1: Cortar o último item incompleto ───────────────────────────
    # Se o JSON está truncado a meio de um objeto de segmento, o último item
    # provavelmente está incompleto. Cortar na última vírgula que precede
    # um '{' sem fechar é mais seguro do que tentar fechar strings abertas.
    # Encontrar a posição do último '}' completo (heurística: último '}' antes
    # de qualquer conteúdo incompleto).

    # Abordagem: percorrer com stack para saber onde o JSON está completo
    stack = []
    in_string = False
    escape_next = False
    last_complete_pos = -1  # posição do último char onde a estrutura estava "completa"

    for i, ch in enumerate(raw):
        if escape_next:
            escape_next = False
            continue
        if ch == '\\' and in_string:
            escape_next = True
            continue
        if ch == '"':
            in_string = not in_string
            continue
        if in_string:
            continue
        if ch in ('{', '['):
            stack.append(ch)
        elif ch in ('}', ']'):
            if stack:
                stack.pop()
            if not stack:
                last_complete_pos = i  # estrutura raiz fechada aqui

    # Se a stack está vazia, o JSON já é válido
    if not stack:
        try:
            json.loads(raw)
            return raw
        except json.JSONDecodeError:
            pass  # Há outro problema, continuar com o repair

    # ── PASSO 2: Tentar cortar o último elemento incompleto ───────────────
    # Encontrar a última vírgula fora de strings (antes do truncamento)
    in_string = False
    escape_next = False
    last_comma_pos = -1

    for i, ch in enumerate(raw):
        if escape_next:
            escape_next = False
            continue
        if ch == '\\' and in_string:
            escape_next = True
            continue
        if ch == '"':
            in_string = not in_string
            continue
        if in_string:
            continue
        if ch == ',':
            last_comma_pos = i

    if last_comma_pos > 0:
        candidate = raw[:last_comma_pos]
        # Recalcular a stack para o candidate
        stack2 = []
        in_string2 = False
        escape_next2 = False
        for ch in candidate:
            if escape_next2:
                escape_next2 = False
                continue
            if ch == '\\' and in_string2:
                escape_next2 = True
                continue
            if ch == '"':
                in_string2 = not in_string2
                continue
            if in_string2:
                continue
            if ch in ('{', '['):
                stack2.append(ch)
            elif ch in ('}', ']'):
                if stack2:
                    stack2.pop()

        # Fechar a stack2 na ordem inversa
        closing = ''
        for opener in reversed(stack2):
            closing += '}' if opener == '{' else ']'
        repaired = candidate + closing
        try:
            json.loads(repaired)
            return repaired
        except json.JSONDecodeError:
            pass  # falhou, tentar outro método

    # ── PASSO 3: Fechar com a stack original (sem cortar) ─────────────────
    closing = ''
    for opener in reversed(stack):
        closing += '}' if opener == '{' else ']'
    repaired = raw + closing
    try:
        json.loads(repaired)
        return repaired
    except json.JSONDecodeError:
        pass

    # ── PASSO 4: Fallback — varrer de trás para a frente até parsear ──────
    for i in range(len(raw) - 1, -1, -1):
        if raw[i] in ('}', ']'):
            try:
                json.loads(raw[:i + 1])
                return raw[:i + 1]
            except json.JSONDecodeError:
                continue

    return raw

# ═══════════════════════════════════════════════════════════════════════════
# CONSTANTES
# ═══════════════════════════════════════════════════════════════════════════
TIMEOUT_SMALL = 120
TIMEOUT_MEDIUM = 300
TIMEOUT_LARGE = 600
MAX_BLOCK_SIZE = 1500  # reduzido para evitar respostas demasiado longas

# Padrão para títulos/cabeçalhos (forçar emotion: neutral)
TITLE_PATTERN = re.compile(
    r'^(sem direitos de autor|prefácio|introdução|capítulo|parte|livro|índice|nota|epílogo|apêndice|título|sumário)',
    re.IGNORECASE
)

# ═══════════════════════════════════════════════════════════════════════════
# MAPEAMENTO DE EMOÇÕES (PT/ESTRANHO → EN)
# ═══════════════════════════════════════════════════════════════════════════
EMOTION_MAP = {
    "neutral": "neutral", "neutro": "neutral", "racional": "neutral",
    "insincero": "neutral", "fantasioso": "neutral", "explicativo": "neutral",
    "informativo": "neutral", "informative": "neutral", "reflexivo": "neutral",
    "reflective": "neutral", "curioso": "neutral", "curious": "neutral",
    "inquisitivo": "neutral", "inquisitive": "neutral", "questioning": "neutral",
    "questionador": "neutral", "reservado": "neutral", "cético": "neutral",
    "skeptical": "neutral", "sério": "neutral", "serious": "neutral",
    "persuasivo": "neutral", "persuasive": "neutral", "instrutivo": "neutral",
    "instructive": "neutral", "planejador": "neutral", "detalhista": "neutral",
    "interessado": "neutral", "interested": "neutral", "amigável": "neutral",
    "informal": "neutral", "superioridade": "neutral", "firme": "neutral",
    "honesto": "neutral", "honest": "neutral", "interrogativo": "neutral",
    "perspicaz": "neutral", "prático": "neutral", "practical": "neutral",
    "compassivo": "neutral", "solidária": "neutral", "solidario": "neutral",
    "calm": "calm", "calmo": "calm", "calma": "calm", "reassurante": "calm",
    "reassuring": "calm", "confiante": "calm", "confident": "calm",
    "submissive": "calm", "submisso": "calm", "polite": "calm",
    "respeitoso": "calm", "devoto": "calm", "devout": "calm",
    "afetuoso": "calm", "affectionate": "calm", "romântico": "calm",
    "romantic": "calm", "aliviado": "calm", "relieved": "calm",
    "consolo": "calm", "comforting": "calm", "encourajador": "calm",
    "encouraging": "calm", "convencido": "calm", "cooperativo": "calm",
    "cooperative": "calm", "diretivo": "calm", "directive": "calm",
    "calm_and_directive": "calm", "sereno": "calm", "confortante": "calm",
    "segura": "calm", "seguro": "calm",
    "tense": "tense", "tenso": "tense", "tensa": "tense", "tensão": "tense",
    "preocupado": "tense", "preocupada": "tense", "ansioso": "tense",
    "ansiosa": "tense", "anxious": "tense", "ansiedade": "tense",
    "anxiety": "tense", "nervoso": "tense", "nervosa": "tense",
    "nervous": "tense", "dúvida": "tense", "doubt": "tense",
    "indeciso": "tense", "indecisive": "tense", "hesitante": "tense",
    "hesitant": "tense", "relutante": "tense", "reluctant": "tense",
    "constrangido": "tense", "defensivo": "tense", "defensive": "tense",
    "defensiva": "tense", "determinado": "tense", "determinada": "tense",
    "determined": "tense", "decidido": "tense", "urgente": "tense",
    "urgency": "tense", "urgent": "tense", "urgência": "tense",
    "cautionary": "tense", "cauteloso": "tense", "cautious": "tense",
    "carrancudo": "tense", "desconcertado": "tense", "disconcerted": "tense",
    "perplexo": "tense", "perplexed": "tense", "confuso": "tense",
    "confused": "tense", "confusão": "tense", "frustrado": "tense",
    "frustrated": "tense", "desafiador": "tense", "defiant": "tense",
    "agressivo": "tense", "aggressive": "tense", "feroz": "tense",
    "ferocious": "tense", "indignado": "tense", "indignant": "tense",
    "acusador": "tense", "accusatory": "tense", "mentiroso": "tense",
    "ativação": "tense", "sonhador": "tense", "apaixonado": "tense",
    "sedutora e calculista": "tense", "doubtful": "tense",
    "incerto": "tense", "uncertain": "tense", "incerteza": "tense",
    "insegura": "tense", "inseguro": "tense", "zangada": "tense",
    "ciumento": "tense", "ciumenta": "tense", "expectante": "tense",
    "insistente": "tense", "emphatic": "tense", "assertive": "tense",
    "joyful": "joyful", "alegre": "joyful", "feliz": "joyful", "happy": "joyful",
    "enthusiastic": "joyful", "excited": "joyful", "excitado": "joyful",
    "amused": "joyful", "divertido": "joyful", "playful": "joyful",
    "brincalhão": "joyful", "brincalhona": "joyful", "esperançoso": "joyful",
    "hopeful": "joyful", "esperançosa": "joyful", "inspirado": "joyful",
    "inspired": "joyful", "impressionado": "joyful", "impressed": "joyful",
    "surpreso": "joyful", "surprised": "joyful", "bajuladora": "joyful",
    "flattering": "joyful", "loving": "joyful", "amoroso": "joyful",
    "nostálgico": "joyful", "nostalgic": "joyful", "entusiasmado": "joyful",
    "entusiasmada": "joyful", "jovial": "joyful", "teasing": "joyful",
    "charmed": "joyful", "flattered": "joyful", "passionate": "joyful",
    "ironia": "joyful", "ironic": "joyful", "sarcástico": "joyful",
    "sad": "sad", "triste": "sad", "tristeza": "sad", "sadness": "sad",
    "desesperado": "sad", "desesperada": "sad", "desperate": "sad",
    "desespero": "sad", "angustiado": "sad", "anguished": "sad",
    "implorante": "sad", "pleading": "sad", "envergonhado": "sad",
    "ashamed": "sad", "culpado": "sad", "guilty": "sad", "culpa": "sad",
    "arrependido": "sad", "regretful": "sad", "arrependimento": "sad",
    "desapontado": "sad", "disappointed": "sad", "desapontamento": "sad",
    "cansado": "sad", "tired": "sad", "desolado": "sad", "desolate": "sad",
    "resignado": "sad", "resigned": "sad", "solidão": "sad",
    "lonely": "sad", "devastado": "sad", "aceitação": "sad",
    "angry": "angry", "zangado": "angry", "irritado": "angry",
    "irritada": "angry", "irritated": "angry", "annoyed": "angry",
    "fearful": "fearful", "assustado": "fearful", "medo": "fearful",
    "terrified": "fearful", "alarmado": "fearful", "alarmed": "fearful",
    "whisper": "whisper", "sussurro": "whisper", "sussurrando": "whisper"
}

def map_emotion(raw_emotion: str) -> str:
    """Mapeia emoções, lidando com compostas como 'incerteza e ansiedade'."""
    if not raw_emotion:
        return "neutral"
    raw = raw_emotion.lower().strip()
    if raw in EMOTION_MAP:
        return EMOTION_MAP[raw]
    for word in re.split(r'[\s,]+', raw):
        if word in EMOTION_MAP:
            return EMOTION_MAP[word]
    return "neutral"


def _narrator_gender_vote(cdata: Any) -> str:
    """Género que o modelo deu ao narrador neste bloco ('neutra' se não deu).

    Vale o campo ``gender`` e, quando ele falta, uma descrição que o afirme
    ("Voz feminina, ..."): o modelo tanto preenche um como o outro, e um
    bloco sem pista nenhuma não vota — é isso que deixa a decisão cair na
    omissão do projeto (narrador homem) em vez de num palpite.
    """
    if not isinstance(cdata, dict):
        return GENDER_UNKNOWN
    genero = normalize_gender_field(cdata.get("gender"))
    if genero != GENDER_UNKNOWN:
        return genero
    return described_gender(str(cdata.get("description") or ""))


def _voice_fallback_description(cid: str, cdata: Dict[str, Any]) -> str:
    """Descrição de voz mínima quando o modelo não deu nenhuma.

    O nome devolvido pelo modelo pode não corresponder ao ID (na análise de
    teste, `vince_thomas` vinha com name="Jovem Mulher Cabelos Loiros"), pelo
    que só é usado para inferir o género quando o slug do nome coincide com o
    ID. O nome em si nunca entra na descrição: "(Jovem Boné)" não é uma
    característica de voz.
    """
    name = str(cdata.get("name") or "").strip()
    if not name or make_character_id(name) != cid:
        name = ""
    return fallback_voice_description(name, cid, str(cdata.get("gender") or ""))


# ═══════════════════════════════════════════════════════════════════════════
# 1. GESTÃO DE MODELOS OLLAMA
# ═══════════════════════════════════════════════════════════════════════════
def get_ollama_models(base_url: str) -> List[str]:
    """Modelos do motor ativo: /api/tags no Ollama, /v1/models no Basalt."""
    try:
        return list_models(base_url, timeout=10)
    except Exception as e:
        from core import llm_backend
        logger.warning(
            f"Servidor de modelos indisponível ({llm_backend.backend_label()}): {e}"
        )
        if llm_backend.active_backend() == llm_backend.BASALT:
            return [llm_backend.fallback_model()]
        return [DEFAULT_OLLAMA_MODEL]

def warmup_ollama(ollama_url: str, model_name: str, timeout: int = 120):
    """
    Carrega o modelo em memória e mantém-no carregado indefinidamente (keep_alive=-1).
    keep_alive deve ser inteiro, não string — "-1s" causa HTTP 400 em versões recentes.
    num_predict=1 evita gerar tokens desnecessários durante o warmup.
    """
    try:
        llm_post(ollama_url, json={
            "model": model_name,
            "prompt": "ok",
            "keep_alive": -1,          # inteiro, não string "-1s"
            "stream": False,
            # Desativa o bloco de raciocínio (Qwen3.x/gemma4). Sem isto, o
            # modelo pode gastar o num_predict todo a "pensar" e devolver
            # response vazio — o JSON falhava e o bloco era repetido.
            "think": False,
            "options": {"temperature": 0, "num_predict": 1}
        }, timeout=timeout)
    except Exception as e:
        logger.warning(f"Warmup falhou (não crítico): {e}")


# ═══════════════════════════════════════════════════════════════════════════
# 2. DIVISÃO INTELIGENTE DE TEXTO
# ═══════════════════════════════════════════════════════════════════════════
def split_into_blocks(text: str, max_chars: int = MAX_BLOCK_SIZE) -> List[str]:
    paragraphs = [p.strip() for p in text.split('\n\n') if p.strip()]
    blocks = []
    current_block = ""
    
    for para in paragraphs:
        # BUG CORRIGIDO: a versão anterior excluía do split qualquer parágrafo
        # com diálogo (["«»—]), deixando-o ir inteiro para o Ollama. Um parágrafo
        # de 20-30k caracteres (comum em ebooks sem quebras) excedia num_ctx,
        # e o Ollama truncava o prompt em silêncio — texto perdido sem aviso.
        # Agora todos os parágrafos longos são divididos em fronteiras de frase;
        # as aspas/travessões mantêm-se no bloco correspondente.
        if len(para) > max_chars:
            if current_block:
                blocks.append(current_block)
                current_block = ""
            sentences = re.split(r'(?<=[.!?…])\s+', para)
            for sentence in sentences:
                # A frase longa vai ser cortada em pedaços: o texto que já
                # está em current_block é anterior a ela e tem de sair primeiro
                # (sem isto, "Primeira frase." acabava depois dos pedaços).
                if len(sentence) > max_chars and current_block:
                    blocks.append(current_block)
                    current_block = ""
                # Uma única frase maior que o bloco (ex: discurso sem pontos)
                # é cortada por palavras, para nunca exceder max_chars.
                while len(sentence) > max_chars:
                    cut = sentence.rfind(' ', 0, max_chars)
                    cut = cut if cut > max_chars // 2 else max_chars
                    blocks.append(sentence[:cut].strip())
                    sentence = sentence[cut:].strip()
                if not sentence:
                    continue
                if len(current_block) + len(sentence) > max_chars and current_block:
                    blocks.append(current_block)
                    current_block = sentence
                else:
                    current_block += (" " + sentence if current_block else sentence)
        else:
            if len(current_block) + len(para) + 2 > max_chars and current_block:
                blocks.append(current_block)
                current_block = para
            else:
                current_block += ("\n\n" + para if current_block else para)
                
    if current_block:
        blocks.append(current_block)
    return blocks


# ═══════════════════════════════════════════════════════════════════════════
# 3. SANITIZAÇÃO DE SEGMENTOS
# ═══════════════════════════════════════════════════════════════════════════
def order_segments_by_source(segments: List[Dict[str, Any]],
                             source_text: str) -> List[Dict[str, Any]]:
    """
    Repõe a ordem dos segmentos pela posição no texto de origem.

    O modelo às vezes devolve a tag antes da fala quando o bloco começa a meio
    de um diálogo (ex.: entrada "— Vou — disse ele." → tag primeiro). Isso
    inverteria o áudio final. Se TODOS os textos forem encontrados no bloco,
    ordena por posição; se algo não casar, devolve a lista intacta.
    """
    if not isinstance(segments, list) or len(segments) < 2 or not source_text:
        return segments
    texts = [str(s.get("text", "")).strip() if isinstance(s, dict) else ""
             for s in segments]
    # Quebras (texto vazio) ou textos ausentes: não arriscar a ordem.
    if not all(texts):
        return segments
    lowered = source_text.casefold()
    positions = []
    for t in texts:
        pos = lowered.find(t.casefold())
        if pos < 0:
            return segments
        positions.append(pos)
    if all(positions[i] <= positions[i + 1] for i in range(len(positions) - 1)):
        return segments
    return [s for _, s in sorted(enumerate(segments),
                                 key=lambda pair: (positions[pair[0]], pair[0]))]


def sanitize_segments_with_indices(
    raw_segments: List[Any],
) -> Tuple[List[Dict[str, Any]], List[int]]:
    """Como ``sanitize_segments``, mas devolve também os índices de origem.

    ``kept[i]`` é a posição, na lista achatada de entrada, do segmento
    ``resultado[i]``. Serve para alinhar listas paralelas (``sound_events``)
    quando ``sanitize_segments`` descarta segmentos. Listas aninhadas são
    achatadas, como em ``sanitize_segments``.
    """
    result = []
    kept: List[int] = []

    def _keep(seg: Dict[str, Any], index: int) -> None:
        result.append(seg)
        kept.append(index)

    # ── DETEÇÃO DE LIXO ESTRUTURAL ──────────────────────────────────────────
    # BUG CORRIGIDO: a lista antiga (JUNK_KEYWORDS) continha palavras comuns
    # como "narrator", "text", "pace", "emotion" e procurava-as como SUBSTRING
    # dentro do texto literário do segmento. Isto descartava silenciosamente
    # qualquer frase que contivesse essas substrings por coincidência
    # (ex: "narrador", "contexto", "pretexto", ou qualquer ocorrência de
    # "narrator"/"character_id" mencionada no próprio livro).
    # A nova verificação só marca como lixo fragmentos que estruturalmente
    # parecem ser JSON mal-formado que vazou para o campo "text" (chaves,
    # colchetes, ou pares "chave": valor típicos de JSON), não texto em prosa.
    _json_leak_pattern = re.compile(
        r'"(?:character_id|pause_ms|emotion|pace|text|segments|characters)"\s*:'
    )

    def _is_junk(text: str) -> bool:
        # Só conteúdo estritamente de pontuação/símbolos
        if re.match(r'^[\s\.\,\;\:\!\?\-{}\[\]"\'()]+$', text):
            return True
        # Fragmento de JSON que vazou para o texto (ex: '..."character_id": "narrator"...')
        if _json_leak_pattern.search(text):
            return True
        # Chaves/colchetes nus sem conteúdo literário à volta (não basta conter "{" — tem de ser
        # maioritariamente estrutura JSON)
        symbol_chars = sum(1 for c in text if c in '{}[]":')
        if len(text) > 0 and symbol_chars / len(text) > 0.3:
            return True
        # Caracteres CJK / árabe (idiomas não esperados nesta pipeline PT-PT)
        if re.search(r'[\u4e00-\u9fff\u3040-\u309f\u30a0-\u30ff\u0600-\u06ff]', text):
            return True
        return False

    flat: List[Any] = []

    def _flatten(items) -> None:
        for entry in items or []:
            if isinstance(entry, list):
                _flatten(entry)
            else:
                flat.append(entry)

    _flatten(raw_segments)

    for index, item in enumerate(flat):
        if isinstance(item, dict):
            item = {k.strip(): v for k, v in item.items()}
            text = str(item.get("text", "")).strip()

            # Pausas de capítulo têm texto vazio por definição. Sem este caso,
            # sanitize_segments() (chamado ao carregar uma análise guardada)
            # apagava-as todas, e os capítulos perdiam a pausa de 3s/1,5s.
            if item.get("is_chapter_break") or item.get("is_scene_break"):
                is_chapter = bool(item.get("is_chapter_break"))
                default_pause = 3000 if is_chapter else 1400
                try:
                    pause = int(item.get("pause_ms", default_pause) or default_pause)
                except (TypeError, ValueError):
                    pause = default_pause
                seg = {
                    "text": "",
                    "character_id": "narrator",
                    "emotion": "neutral",
                    "pace": 1.0,
                    "pause_ms": pause,
                }
                if item.get("pause_manual"):
                    seg["pause_manual"] = True
                if item.get("break_kind"):
                    seg["break_kind"] = str(item["break_kind"])
                seg["is_chapter_break" if is_chapter else "is_scene_break"] = True
                _keep(seg, index)
                continue

            if not text or len(text) < 3:
                continue

            if _is_junk(text):
                continue

            character_id = item.get("character_id", "narrator")
            if isinstance(character_id, list):
                character_id = character_id[0] if character_id else "narrator"
            character_id = str(character_id).strip().lower().replace(" ", "_") or "narrator"

            emotion = item.get("emotion", "neutral")
            if isinstance(emotion, list):
                emotion = emotion[0] if emotion else "neutral"
            emotion = str(emotion).strip().lower() or "neutral"
            emotion = map_emotion(emotion)

            if TITLE_PATTERN.match(text):
                emotion = "neutral"

            seg_type = str(item.get("type", "narration") or "narration").strip().lower()
            if seg_type not in ("narration", "dialogue", "dialogue_tag",
                                "thought", "letter", "title"):
                seg_type = "narration"

            pace = item.get("pace", 1.0)
            if isinstance(pace, list):
                pace = pace[0] if pace else 1.0
            try:
                pace = float(pace)
                pace = max(0.5, min(2.0, pace))
            except (ValueError, TypeError):
                pace = 1.0

            # A pausa NÃO é mais decidida aqui: core.pauses.apply_pauses()
            # calcula-a a partir do tipo de fronteira e das definições do
            # utilizador. Só uma edição manual explícita fica cravada.
            seg = {
                "text": text,
                "character_id": character_id,
                "emotion": emotion,
                "type": seg_type,
                "pace": pace,
                "pause_ms": 0,
            }
            # Texto reposto por um bloco que falhou na análise: a marca de
            # revisão tem de sobreviver à sanitização para chegar ao JSON.
            if item.get("needs_review"):
                seg["needs_review"] = True
                if item.get("review_reason"):
                    seg["review_reason"] = str(item["review_reason"])
            if item.get("pause_manual"):
                try:
                    seg["pause_ms"] = max(0, min(15000, int(item.get("pause_ms", 0) or 0)))
                    seg["pause_manual"] = True
                except (TypeError, ValueError):
                    seg["pause_ms"] = 0
            if item.get("pause_kind"):
                seg["pause_kind"] = str(item["pause_kind"])
            _keep(seg, index)

        elif isinstance(item, str):
            text = item.strip()
            if text and len(text) >= 3 and not _is_junk(text):
                _keep({
                    "text": text, "character_id": "narrator",
                    "emotion": "neutral", "type": "narration",
                    "pace": 1.0, "pause_ms": 0,
                }, index)

    n_in = len(flat)
    n_out = len(result)
    if n_in > 0 and n_out < n_in:
        dropped = n_in - n_out
        ratio = dropped / n_in
        if ratio > 0.2:
            logger.warning(
                f"sanitize_segments: {dropped}/{n_in} segmentos descartados ({ratio:.0%}). "
                f"Se esta percentagem parecer alta, verificar _is_junk()."
            )
        else:
            logger.debug(f"sanitize_segments: {dropped}/{n_in} segmentos descartados ({ratio:.0%}).")

    return result, kept


def sanitize_segments(raw_segments: List[Any]) -> List[Dict[str, Any]]:
    """Lista de segmentos limpa (ver ``sanitize_segments_with_indices``)."""
    return sanitize_segments_with_indices(raw_segments)[0]


# ═══════════════════════════════════════════════════════════════════════════
# 4. FASE 1 — DESCOBERTA DE PERSONAGENS (varredura do livro completo)
# ═══════════════════════════════════════════════════════════════════════════
async def discover_characters(
    ollama_url: str,
    model_name: str,
    full_text: str,
    max_retries: int = 2,
    user_settings: Optional[Dict[str, Any]] = None,
    progress_callback=None
) -> Dict[str, Any]:
    """
    Fase 1 do pipeline de dois passos.

    Varre o texto completo do livro em blocos grandes (até 12 000 chars)
    e pede ao modelo APENAS que identifique:
      - Quais personagens existem
      - Quais têm discurso direto genuíno (falas, diálogos, cartas)
      - Descrição de voz para cada uma

    NÃO faz segmentação — isso fica para analyze_block (Fase 2).
    Deste modo o modelo não está a fazer duas tarefas complexas ao mesmo tempo,
    e o elenco descoberto é passado completo a cada bloco de segmentação.

    Devolve um dict de personagens no mesmo formato que analyze_block usa,
    com "narrator" já incluído.
    """
    timeout = user_settings.get("ollama_timeout_large", TIMEOUT_LARGE) if user_settings else TIMEOUT_LARGE
    # Mesmo contexto da Fase 2: mudar num_ctx obriga o Ollama a recarregar
    # o modelo (~2 min num 27B).
    num_ctx = int((user_settings or {}).get("ollama_num_ctx", 0) or 16384)

    # Dividir o texto em blocos com sobreposição, para não perder personagens
    # que aparecem no limite entre blocos. O tamanho é por modelo (perfil em
    # `phase1_chunk_size`): excertos mais pequenos dão mais foco e nomeiam
    # melhor quem fala; maiores dão mais contexto por chamada.
    try:
        chunk_size = int((user_settings or {}).get("phase1_chunk_size", 12000))
    except (TypeError, ValueError):
        chunk_size = 12000
    chunk_size = max(4000, min(24000, chunk_size))
    overlap = min(500, chunk_size // 10)
    chunks = []
    start = 0
    while start < len(full_text):
        end = min(start + chunk_size, len(full_text))
        chunks.append(full_text[start:end])
        if end == len(full_text):
            break
        start = end - overlap

    logger.info(f"🔎 Fase 1 — Descoberta de personagens em {len(chunks)} blocos...")
    start_phase1 = time.time()
    logger.info(f"🔎 Fase 1 — Início: {time.strftime('%H:%M:%S')}")

    generic_terms_seen: set = set()  # termos de papel/parentesco vistos mas não persistidos
    # Votos de género do narrador, um por bloco que encontre pista no texto.
    narrador_votos: Dict[str, int] = {}

    all_characters: Dict[str, Any] = {"narrator": narrator_entry()}

    json_schema = {
        "type": "object",
        "properties": {
            "characters": {"type": "object"}
        },
        "required": ["characters"]
    }

    # Padrões que indicam que o próprio modelo admite, na descrição, que a
    # personagem NÃO tem discurso direto — apesar da instrução do prompt
    # pedir explicitamente para excluir personagens apenas mencionadas.
    # Isto é uma rede de segurança independente da obediência do modelo à
    # instrução, e é uma verificação a nível de língua (não específica de
    # nenhum livro), pelo que mantém o sistema universal.
    _no_direct_speech_pattern = re.compile(
        r'sem\s+di[aá]logo\s+direto|sem\s+discurso\s+direto|sem\s+fala\s+direta|'
        r'apenas\s+mencionad[oa]|mencionad[oa]\s+mas\s+sem|n[ãa]o\s+tem\s+fala|'
        r'sem\s+falas?\s+(?:atribu[ií]das|registadas)',
        re.IGNORECASE
    )

    # ═══════════════════════════════════════════════════════════════════════
    # TERMOS GENÉRICOS DE PAPEL/PARENTESCO (nível de LÍNGUA, não de livro)
    # ═══════════════════════════════════════════════════════════════════════
    # BUG CORRIGIDO (causa raiz de "pai"/"mae_clyde" a absorver falas de
    # dezenas de pessoas diferentes ao longo do livro todo):
    #
    # A Fase 1 varre o livro em ~165 blocos sequenciais. Quando um bloco não
    # revela o nome próprio de quem fala (ex: "disse o pai"), o modelo cria
    # um ID genérico como "pai". Até aqui está correto — mas esse ID entra
    # na lista "PERSONAGENS JÁ CONHECIDAS" passada a TODOS os blocos da Fase 2
    # (incluindo blocos centenas de milhares de caracteres à frente, sobre
    # famílias e personagens completamente diferentes). Como o prompt da
    # Fase 2 diz "usa estes IDs sempre que possível", QUALQUER figura paternal
    # não identificada no resto do livro — o pai de outra personagem, um juiz,
    # um reverendo — acaba a ser rotulada com o MESMO "pai", fundindo pessoas
    # sem relação nenhuma entre si sob uma única identidade.
    #
    # Um nome próprio (ex: "clyde_griffiths") refere-se sempre à mesma pessoa
    # em qualquer ponto do livro — persistir esse ID entre blocos é seguro e
    # é precisamente o que resolve a fragmentação de personagens. Mas um
    # termo de PAPEL/PARENTESCO genérico ("pai", "mãe", "guia", "guarda") não
    # tem essa propriedade: o mesmo termo aplica-se legitimamente a pessoas
    # diferentes em pontos diferentes de um romance longo com várias famílias.
    #
    # Solução: candidatos cujo nome é um substantivo comum de papel/parentesco
    # (lista de língua portuguesa, não de nenhum livro específico) NÃO entram
    # na lista persistente reutilizada entre blocos — ficam de fora do "elenco
    # fixo" da Fase 2, para que cada bloco possa tratá-los localmente em vez
    # de os fundir globalmente. Isto evita a conflação, ao custo de tais falas
    # (quando o livro nunca revela o nome próprio) caírem no narrador em vez
    # de ficarem com uma etiqueta de papel persistente — um resultado mais
    # seguro do que atribuir falas de estranhos à mesma "pessoa" fictícia.
    GENERIC_ROLE_TERMS_PT = {
        "pai", "mae", "mãe", "tio", "tia", "avo", "avó", "avô",
        "marido", "esposa", "mulher", "homem", "senhor", "senhora",
        "menina", "menino", "moça", "moço", "rapaz", "rapariga",
        "dona", "guia", "guarda", "vizinho", "vizinha",
        "medico", "médico", "médica", "enfermeira", "enfermeiro",
        "juiz", "advogado", "procurador", "policia", "polícia",
        "soldado", "capitao", "capitão", "padre", "reverendo",
        "professor", "professora", "estranho", "estranha",
        "velho", "velha", "jovem", "criada", "empregado", "empregada",
        "cocheiro", "carteiro", "caixa", "vendedor", "vendedora",
        "meritissimo", "meritíssimo", "testemunha", "vagabundo",
    }

    _relational_compound_pattern = re.compile(
        r'^(mãe|mae|pai|irm[ãa]o?|tio|tia|av[oó]|filho|filha|esposa|marido|'
        r'sobrinho|sobrinha|primo|prima|cunhad[oa]|sogr[oa]|nor[ao])\s+d[eo]\s+\w+',
        re.IGNORECASE
    )
    # Preposição possessiva/relacional em qualquer parte do nome
    _possessive_preposition_pattern = re.compile(r'\bd[eoa]s?\b', re.IGNORECASE)
    _role_word_pattern = re.compile(
        r'\b(' + '|'.join(re.escape(t) for t in sorted(GENERIC_ROLE_TERMS_PT, key=len, reverse=True)) + r')\b',
        re.IGNORECASE
    )

    def _is_generic_role_term(cdata: Dict[str, Any], cid: str) -> bool:
        """Verifica se o candidato é um termo de papel/parentesco genérico
        (não um nome próprio), usando o campo 'name' (mais fiável que o id,
        que já vem normalizado com underscores).

        Cobre três padrões:
        1. Termo isolado exato (ex: "pai", "a mãe", "o guia").
        2. Descritor relacional composto na ordem "papel + de/do + X"
           (ex: "Mãe de Clyde") — originou o bug "mae_clyde".
        3. BUG CORRIGIDO (2ª ronda): descritor relacional na ordem INVERSA,
           "X + de/do/da + papel" (ex: "Mulher do Pai", "Marido da Mulher
           do Quarto 529") — o padrão 2 só cobria uma direção gramatical;
           esta variante continuou a causar exatamente a mesma conflação
           de personagens sem relação entre si (ex: "mulher_do_pai" corrigido
           pela revisão para 19 personagens diferentes: Roberta Howard,
           Gilbert Griffiths, Simeon Dinsmore, etc.).
           Heurística: a MERA co-ocorrência de uma preposição possessiva
           (de/do/da/dos/das) com uma palavra de papel/parentesco em
           qualquer ordem é o sinal estrutural de que se trata de uma
           referência relacional, não de um nome próprio autónomo — mesmo
           sem enumerar cada ordem/frase possível.
        """
        name = str(cdata.get("name", cid)).strip().lower()
        name_stripped = re.sub(r'^(o|a|um|uma|seu|sua|meu|minha)\s+', '', name)
        if name_stripped in GENERIC_ROLE_TERMS_PT or cid in GENERIC_ROLE_TERMS_PT:
            return True
        if _relational_compound_pattern.match(name_stripped):
            return True
        # Padrão 3: preposição possessiva + palavra de papel, em qualquer ordem
        if _possessive_preposition_pattern.search(name_stripped) and _role_word_pattern.search(name_stripped):
            return True
        return False

    for i, chunk in enumerate(chunks):
        if progress_callback:
            progress_callback(i / len(chunks), f"Fase 1: bloco {i+1}/{len(chunks)}")

        # Créditos/front matter não são texto do romance. Sem este filtro, o
        # modelo transforma a ficha técnica em personagens (ex.: a homenagem
        # ao fundador da editora aparece nos agradecimentos de cada edição).
        chunk = filter_discovery_text(chunk)
        if len(chunk.strip()) < 40:
            continue

        # O narrador fica FORA da lista de "já identificadas": ele não é uma
        # personagem a descobrir, e a lista manda não repetir o que lá está —
        # incluí-lo calava a única coisa que dele interessa (o género, regra 10).
        known_so_far = "\n".join(
            f"- {cid}: {c.get('name', cid)}"
            for cid, c in all_characters.items()
            if isinstance(c, dict) and cid != "narrator"
        ) or "(nenhuma ainda)"

        prompt = f"""/no_think
Lê este excerto de um livro e lista APENAS as personagens que têm DISCURSO DIRETO (falas, diálogos, cartas transcritas).

PERSONAGENS JÁ IDENTIFICADAS (não as repitas, só adiciona novas):
{known_so_far}

REGRAS:
1. Inclui APENAS personagens com fala própria (aspas « » " " ou travessão —). NÃO incluas personagens apenas mencionadas.
2. Usa IDs em minúsculas com underscores (ex: "joao_silva", "pai", "jovem_empregado").
3. A "description" DEVE descrever a VOZ: género, idade aproximada e tom. É curta (uma frase).
4. TODAS as personagens falam português de Portugal (PT-PT). Só usas "português do Brasil" se a personagem for explicitamente brasileira no texto.
5. NUNCA escrevas "sotaque não especificado", "sotaque neutro" nem "tom não especificado": se não souberes, omite essa parte da descrição.
6. A "description" NUNCA leva o nome da personagem, nem entre parênteses ("(Jovem Boné)" não é uma característica de voz).
7. Usa SEMPRE o ID "narrator" para o narrador (nunca o listas como personagem "narrador"/"narradora", nem lhe dês falas).
8. NÃO faças segmentação. Devolve APENAS o JSON de personagens.
9. Inclui também "gender": "feminino" se a personagem é uma mulher, "masculino" se é um homem, ou "desconhecido" se o excerto não o disser. Decide pelo que o texto diz dela (pronomes, "disse ela", "a jovem", "a mãe"), não pelo som do nome. É o género que decide o timbre da voz: uma descrição "Voz neutra" (sem expressão) não chega — Monica é "feminino" e Tanner é "masculino".
10. NARRADOR — GÉNERO: quem conta a história decide a voz da narração. Se este excerto der pista sobre quem conta (narração na 1.ª pessoa com concordância — «estava cansado»/«estava cansada»; o narrador a apresentar-se; o livro a descrevê-lo), inclui o narrador no JSON com "gender": "masculino" ou "feminino", mesmo que já o tenhas dito noutro bloco. Sem pista nenhuma, NÃO escrevas "gender" no narrador: o projeto assume narrador homem, e um palpite aqui troca a voz do livro inteiro.

TEXTO:
{chunk}

Responde APENAS com JSON válido:
{{"characters": {{"<id>": {{"name": "<Nome>", "type": "personagem", "gender": "feminino", "description": "Voz ..."}}}}}}"""

        for attempt in range(max_retries + 1):
            try:
                def _req(p=prompt):
                    return llm_post(ollama_url, json={
                        "model": model_name,
                        "prompt": p,
                        "format": json_schema,
                        "stream": False,
            # Desativa o bloco de raciocínio (Qwen3.x/gemma4). Sem isto, o
            # modelo pode gastar o num_predict todo a "pensar" e devolver
            # response vazio — o JSON falhava e o bloco era repetido.
            "think": False,
                        "keep_alive": -1,
                        "options": {
                            "temperature": 0.1,
                            "top_k": 20,
                            "num_ctx": num_ctx,
                            "num_predict": 4096,
                        }
                    }, timeout=timeout)

                r = await asyncio.to_thread(_req)
                r.raise_for_status()
                raw = r.json().get("response", "").strip()
                raw = raw.replace("```json", "").replace("```", "").strip()
                m = re.search(r'(\{.*\})', raw, re.DOTALL)
                if m:
                    raw = m.group(1)

                data = json.loads(raw)
                chars = data.get("characters", {})
                if not isinstance(chars, dict):
                    break

                for cid, cdata in chars.items():
                    # ASCII: "jovem_boné" → "jovem_bone". Sem isto, um ID com
                    # acento não casava com o mesmo nome sem acento usado pelos
                    # aliases/tags, criando duas vozes para a mesma pessoa.
                    cid = make_character_id(str(cid).strip().lower().replace(" ", "_"))
                    if not cid:
                        continue
                    # O modelo devolve quase sempre "narrator" (é o ID que a
                    # regra 7 pede), mas também já respondeu "narrador" ou
                    # "narradora" — que, sem isto, entraria como personagem
                    # nova e perdia o voto do género.
                    if is_narrator_id(cid):
                        # O narrador não é uma personagem com fala: do que ele
                        # devolve só se aproveita o género (regra 10), que
                        # decide a voz da narração. Conta-se por bloco e ganha
                        # a maioria (`narrator_gender`).
                        voto = _narrator_gender_vote(cdata)
                        if voto != GENDER_UNKNOWN:
                            narrador_votos[voto] = narrador_votos.get(voto, 0) + 1
                        continue
                    if not isinstance(cdata, dict) or not cdata:
                        continue

                    # BUG CORRIGIDO: apesar do prompt instruir explicitamente
                    # "NÃO incluas personagens apenas mencionadas", o modelo
                    # por vezes inclui-as na mesma, confessando isso na própria
                    # descrição (ex: "(mencionado mas sem diálogo direto)").
                    # Rejeitar estes casos aqui, de forma programática.
                    desc_check = str(cdata.get("description", ""))  # <-- FORÇAR STRING
                    if _no_direct_speech_pattern.search(desc_check):
                        logger.debug(f"  Bloco {i+1}: candidato '{cid}' rejeitado (descrição admite ausência de discurso direto).")
                        continue

                    # BUG CORRIGIDO (causa raiz pai/mae_clyde): termos genéricos
                    # de papel/parentesco não entram na lista persistente —
                    # ver explicação completa acima de GENERIC_ROLE_TERMS_PT.
                    if _is_generic_role_term(cdata, cid):
                        generic_terms_seen.add(cid)
                        continue

                    # Descrições normalizadas já na origem: sotaque PT-PT (ou
                    # do Brasil, se a personagem for brasileira), sem frases
                    # ocas ("sotaque não especificado") e sem o nome entre
                    # parênteses.
                    name_hint = str(cdata.get("name") or all_characters.get(cid, {}).get("name") or "")
                    # O género dito pelo modelo passa a campo do elenco e entra
                    # na descrição (o motor lê a descrição, não o JSON). Sem
                    # isto, "Voz neutra" — tom sem expressão — gerava sempre
                    # voz masculina, mesmo para uma personagem feminina.
                    stored_gender = normalize_gender_field(cdata.get("gender"))
                    if stored_gender != GENDER_UNKNOWN:
                        cdata["gender"] = stored_gender
                    else:
                        cdata.pop("gender", None)
                    new_desc = standardize_voice_description(
                        str(cdata.get("description", "")),  # <-- FORÇAR STRING
                        name=name_hint, cid=cid, gender=stored_gender,
                    )
                    cdata["description"] = new_desc

                    # Manter a descrição mais rica se a personagem já existe
                    if cid in all_characters:
                        existing_desc = str(all_characters[cid].get("description", ""))  # <-- FORÇAR STRING
                        best = prefer_voice_description(existing_desc, new_desc)
                        if best != existing_desc:
                            all_characters[cid]["description"] = best
                    else:
                        # Garantir descrição de voz mínima utilizável
                        if not new_desc or "voz" not in new_desc.lower():
                            cdata["description"] = _voice_fallback_description(cid, cdata)
                        all_characters[cid] = cdata

                logger.debug(f"  Bloco {i+1}: +{len(chars)} personagens, total={len(all_characters)-1}")
                break  # sucesso — avançar para o próximo chunk

            except (json.JSONDecodeError, KeyError):
                if attempt < max_retries:
                    continue
            except requests.exceptions.Timeout:
                if attempt < max_retries:
                    continue
                logger.warning(f"  Timeout na descoberta de personagens (bloco {i+1})")
            except requests.exceptions.ConnectionError as e:
                logger.warning(
                    f"  Sem ligação ao motor na descoberta (bloco {i+1}): {e}"
                )
                # Sem motor não se guarda um elenco parcial em cache.
                raise LLMUnreachableError("sem ligação ao motor") from e
            except Exception as e:
                logger.warning(f"  Erro na descoberta (bloco {i+1}): {e}")
                if attempt < max_retries:
                    continue
                break

    # ── O narrador ───────────────────────────────────────────────────────────
    # Decide-se aqui, antes da consolidação: quem conta a história (e mais
    # nada) decide a voz da narração. Os blocos com pista votaram; sem pista
    # nenhuma — ou com empate, que é ruído — fica a voz masculina, a omissão
    # do projeto (`core/voice_profile.narrator_gender`).
    nome_narrador = str((all_characters.get("narrator") or {}).get("name")
                        or "Narrador")
    all_characters["narrator"] = narrator_entry(nome_narrador,
                                                gender=narrator_gender(narrador_votos))
    if narrador_votos:
        logger.info(
            "🎙️ Narrador: %s (votos: %s)",
            all_characters["narrator"]["description"],
            ", ".join(f"{genero}:{quantos}"
                      for genero, quantos in sorted(narrador_votos.items())),
        )
    else:
        logger.info(
            "🎙️ Narrador: %s (o texto não diz quem conta — omissão do projeto)",
            all_characters["narrator"]["description"],
        )

    n = len(all_characters) - 1  # excluir narrator
    logger.info(f"✅ Fase 1 (bruto) concluída: {n} personagem(s) candidata(s) identificada(s).")

    # ═══════════════════════════════════════════════════════════════════════
    # CONSOLIDAÇÃO FINAL — necessária para livros longos (muitos blocos)
    # ═══════════════════════════════════════════════════════════════════════
    # Em livros grandes (400k+ chars → ~30+ blocos de descoberta processados
    # sequencialmente), o modelo pode não reconhecer que uma personagem já
    # descoberta num bloco anterior está a ser referida de forma diferente
    # num bloco muito posterior (nome incompleto, alcunha, erro de grafia),
    # criando um character_id duplicado para a mesma pessoa. Isto fragmentaria
    # a voz dessa personagem em dois IDs distintos durante toda a Fase 2.
    #
    # Correção em duas etapas, com custo O(1) independente do tamanho do livro:
    #   1. Clustering programático barato (sem chamada ao Ollama): agrupa
    #      candidatos cujo nome de um está contido no nome do outro.
    #   2. UMA única chamada final ao Ollama com a lista já pré-agrupada,
    #      para resolver ambiguidades que a heurística de substring não
    #      consegue (nomes muito diferentes para a mesma pessoa).
    all_characters = _cluster_characters_by_name(all_characters)
    all_characters = await _consolidate_characters_via_llm(
        all_characters, ollama_url, model_name,
        timeout=user_settings.get("ollama_timeout_medium", TIMEOUT_MEDIUM) if user_settings else TIMEOUT_MEDIUM,
        num_ctx=num_ctx,
    )

    n_final = len(all_characters) - 1
    logger.info(f"✅ Fase 1 (consolidada) concluída: {n_final} personagem(s) final(is).")
    end_phase1 = time.time()
    duration = end_phase1 - start_phase1
    logger.info(f"✅ Fase 1 concluída em {duration:.1f}s ({duration/60:.1f}min)")

    for cid, c in all_characters.items():
        if cid != "narrator" and isinstance(c, dict):
            logger.info(f"   - {cid}: {c.get('name', cid)}")

    if generic_terms_seen:
        logger.info(
            f"ℹ️ {len(generic_terms_seen)} termo(s) genérico(s) de papel/parentesco vistos mas "
            f"NÃO persistidos entre blocos (evita conflação de pessoas diferentes): "
            f"{sorted(generic_terms_seen)}"
        )

    # Toda a personagem sai da Fase 1 com género explícito. É a mesma
    # normalização usada ao carregar análises antigas e no pós-processamento;
    # sem pista, o masculino de recurso fica gravado em vez de None.
    normalize_character_voices(all_characters)

    return all_characters


def _cluster_characters_by_name(characters: Dict[str, Any]) -> Dict[str, Any]:
    """
    Agrupa candidatos a personagem cujo nome/ID é uma variante trivial de outro
    (ex: "clyde" e "clyde_griffiths" — um nome próprio contido no outro).
    Mantém o ID mais específico (mais longo) como canónico e funde a descrição
    mais rica. Não usa o Ollama — é uma heurística barata, sempre segura de
    correr primeiro para reduzir o trabalho da consolidação por LLM a seguir.

    BUG CORRIGIDO: candidatos como "Duncan McMillan" e "Reverendo McMillan"
    (a mesma pessoa, confirmado no texto por uma auto-apresentação: "O meu
    nome é Duncan McMillan") não eram fundidos porque só partilham o apelido
    — nenhum nome está inteiramente contido no outro (falha do teste de
    substring). Adicionado um segundo critério: se dois candidatos partilham
    a MESMA última palavra (apelido) e um deles é "título/papel + apelido"
    (ex: "Reverendo McMillan") enquanto o outro tem um primeiro nome próprio
    diferente antes do mesmo apelido (ex: "Duncan McMillan"), são a mesma
    pessoa — um título formal a referir-se a alguém já apresentado pelo nome
    próprio antes.
    """
    TITLE_WORDS_PT = {
        "reverendo", "reverenda", "senhor", "senhora", "sr", "sra", "dr", "dra",
        "doutor", "doutora", "capitao", "capitão", "sargento", "coronel",
        "general", "professor", "professora", "juiz", "juíza", "padre",
        "tenente", "major", "governador", "presidente", "xerife",
    }

    entries = [(cid, c) for cid, c in characters.items() if cid != "narrator" and isinstance(c, dict)]
    # Ordenar por comprimento do nome, mais longo primeiro, para que nomes
    # mais específicos "absorvam" nomes mais curtos contidos neles.
    entries.sort(key=lambda kv: -len(kv[1].get("name", kv[0])))

    canonical: Dict[str, Any] = {}
    rename_map: Dict[str, str] = {}

    def _last_token(name: str) -> str:
        parts = name.strip().lower().split()
        return parts[-1] if parts else ""

    def _first_token(name: str) -> str:
        parts = name.strip().lower().split()
        return parts[0] if parts else ""

    for cid, cdata in entries:
        name_norm = cdata.get("name", cid).strip().lower()
        merged_into = None
        for existing_cid, existing_data in canonical.items():
            existing_name_norm = existing_data.get("name", existing_cid).strip().lower()
            if not name_norm or not existing_name_norm:
                continue
            # Critério 1: um nome inteiramente contido no outro
            if len(name_norm) >= 3 and (name_norm in existing_name_norm or existing_name_norm in name_norm):
                merged_into = existing_cid
                break
            # Critério 2: mesmo apelido (última palavra) + um dos dois é
            # "título + apelido" — provável referência formal à mesma pessoa.
            last_a, last_b = _last_token(name_norm), _last_token(existing_name_norm)
            if last_a and last_a == last_b and len(last_a) >= 4:
                first_a, first_b = _first_token(name_norm), _first_token(existing_name_norm)
                a_is_title = first_a in TITLE_WORDS_PT
                b_is_title = first_b in TITLE_WORDS_PT
                # Um é título+apelido, o outro é nome-próprio+apelido (não título)
                if a_is_title != b_is_title:
                    merged_into = existing_cid
                    break
        if merged_into:
            rename_map[cid] = merged_into
            # Manter a descrição mais rica entre as duas (e nunca trocar uma
            # descrição real pelo preenchimento genérico só por ser mais longo)
            canon_desc = canonical[merged_into].get("description", "")
            canonical[merged_into]["description"] = prefer_voice_description(
                str(canon_desc), str(cdata.get("description", "")),
            )
            # O género do duplicado não se perde na fusão: é o que decide a
            # voz e pode ser a única entrada que o tem (ex.: uma variante do
            # nome que o Ollama descreveu com mais detalhe).
            if (normalize_gender_field(canonical[merged_into].get("gender")) == GENDER_UNKNOWN
                    and normalize_gender_field(cdata.get("gender")) != GENDER_UNKNOWN):
                canonical[merged_into]["gender"] = normalize_gender_field(cdata.get("gender"))
        else:
            canonical[cid] = cdata

    if rename_map:
        logger.info(f"   🧹 Clustering programático: {len(rename_map)} candidato(s) fundido(s) por nome semelhante.")

    # O narrador atravessa a consolidação inteiro: o género foi decidido na
    # Fase 1, somando os votos de todos os blocos, e não se volta a decidir
    # aqui — garante-se apenas que a entrada existe e continua coerente.
    narrador = characters.get("narrator")
    narrador = narrador if isinstance(narrador, dict) else {}
    canonical["narrator"] = narrator_entry(
        name=str(narrador.get("name") or "Narrador"),
        gender=narrador.get("gender", ""),
        description=str(narrador.get("description") or ""),
    )
    return canonical


async def _consolidate_characters_via_llm(
    characters: Dict[str, Any],
    ollama_url: str,
    model_name: str,
    timeout: int = 300,
    num_ctx: int = 8192,
) -> Dict[str, Any]:
    """
    Passagem final de consolidação: envia a lista já pré-agrupada ao Ollama
    e pede para identificar quaisquer pares restantes que sejam a MESMA
    personagem (nomes muito diferentes para a mesma pessoa — alcunhas,
    títulos, etc. — que o clustering por substring não apanha).

    Custo constante: uma única chamada, independentemente do tamanho do livro,
    porque só depende do número de personagens candidatas (tipicamente
    dezenas, não milhares).
    """
    candidates = {cid: c for cid, c in characters.items() if cid != "narrator" and isinstance(c, dict)}
    if len(candidates) <= 1:
        return characters  # nada a consolidar

    candidate_list = "\n".join(
        f'- "{cid}": nome="{c.get("name", cid)}", descrição="{c.get("description", "")}"'
        for cid, c in candidates.items()
    )

    prompt = f"""/no_think
Aqui está uma lista de personagens candidatas, extraídas de diferentes partes de um livro.
Algumas podem ser DUPLICADAS da mesma pessoa (ex: alcunha vs nome completo, erro de grafia, título vs nome).

LISTA:
{candidate_list}

Identifica APENAS os grupos que são claramente a MESMA pessoa. Se não tiveres a certeza, NÃO os agrupes.
Responde APENAS com JSON no formato:
{{"merges": [{{"keep": "<id_canónico_a_manter>", "remove": ["<id_duplicado_1>", "<id_duplicado_2>"]}}]}}
Se não houver duplicados, responde: {{"merges": []}}"""

    json_schema = {
        "type": "object",
        "properties": {"merges": {"type": "array"}},
        "required": ["merges"]
    }

    try:
        def _req():
            return llm_post(ollama_url, json={
                "model": model_name,
                "prompt": prompt,
                "format": json_schema,
                "stream": False,
            # Desativa o bloco de raciocínio (Qwen3.x/gemma4). Sem isto, o
            # modelo pode gastar o num_predict todo a "pensar" e devolver
            # response vazio — o JSON falhava e o bloco era repetido.
            "think": False,
                "keep_alive": -1,
                "options": {"temperature": 0.0, "num_ctx": num_ctx, "num_predict": 2048}
            }, timeout=timeout)

        r = await asyncio.to_thread(_req)
        r.raise_for_status()
        raw = r.json().get("response", "").strip()
        raw = raw.replace("```json", "").replace("```", "").strip()
        m = re.search(r'(\{.*\})', raw, re.DOTALL)
        if m:
            raw = m.group(1)
        data = json.loads(raw)
        merges = data.get("merges", [])
        if not isinstance(merges, list):
            return characters

        for merge in merges:
            if not isinstance(merge, dict):
                continue
            keep = str(merge.get("keep", "")).strip().lower().replace(" ", "_")
            remove_ids = merge.get("remove", [])
            if keep not in characters or not isinstance(remove_ids, list):
                continue
            for rid in remove_ids:
                rid = str(rid).strip().lower().replace(" ", "_")
                if rid == keep or rid not in characters:
                    continue
                old_desc = characters[rid].get("description", "")
                keep_desc = characters[keep].get("description", "")
                characters[keep]["description"] = prefer_voice_description(
                    str(keep_desc), str(old_desc),
                )
                if (normalize_gender_field(characters[keep].get("gender")) == GENDER_UNKNOWN
                        and normalize_gender_field(characters[rid].get("gender")) != GENDER_UNKNOWN):
                    characters[keep]["gender"] = normalize_gender_field(
                        characters[rid].get("gender"))
                del characters[rid]
                logger.info(f"   🔗 Consolidação LLM: '{rid}' fundido em '{keep}'.")

    except Exception as e:
        logger.warning(f"⚠️ Consolidação final de personagens falhou (não crítico, mantendo lista bruta): {e}")

    return characters



# Cobertura mínima do bloco pelos segmentos devolvidos pelo Ollama.
# O prompt pede cópia literal; abaixo de 75% das palavras de conteúdo
# (4+ letras) considera-se que se perdeu texto e repete-se o bloco.
SOURCE_COVERAGE_MIN = 0.75


def _text_words(text: str) -> set:
    """Palavras de conteúdo (4+ letras, minúsculas, sem pontuação)."""
    return {
        w for w in re.findall(r"[^\W\d_]+", str(text or "").casefold())
        if len(w) >= 4
    }


def _source_coverage(segments: List[Dict[str, Any]], source_text: str) -> float:
    """Fração das palavras do bloco que aparecem nos segmentos devolvidos.

    Blocos com menos de 12 palavras devolvem 1.0: são demasiado curtos para
    distinguir paráfrase de omissão.
    """
    source = _text_words(source_text)
    if len(source) < 12:
        return 1.0
    found: set = set()
    for seg in segments or []:
        if isinstance(seg, dict):
            found |= _text_words(seg.get("text") or "")
    return len(source & found) / len(source)


def _split_text_in_half(text: str) -> tuple[str, str]:
    """Divide o texto em duas metades, numa fronteira natural perto do meio."""
    mid = len(text) // 2
    window_start = max(1, mid - 400)
    window_end = min(len(text) - 1, mid + 400)
    for sep in ("\n\n", ". ", "! ", "? ", "… ", "; ", ", ", " "):
        idx = text.rfind(sep, window_start, window_end)
        if idx != -1:
            cut = idx + len(sep)
            left = text[:cut].strip()
            right = text[cut:].strip()
            if left and right:
                return left, right
    cut = text.rfind(" ", 0, mid)
    if cut <= 0:
        cut = mid
    return text[:cut].strip(), text[cut:].strip()


async def analyze_block(
    ollama_url: str,
    model_name: str,
    text: str,
    context: str,
    known_chars: Dict[str, Any],
    aliases: Optional[Dict[str, List[str]]] = None,
    max_retries: int = 2,
    user_settings: Optional[Dict[str, Any]] = None,
    _depth: int = 0,
    _num_ctx: Optional[int] = None,
) -> Optional[Dict[str, Any]]:
    """
    Envia um bloco ao Ollama e retorna uma lista de segmentos finos,
    onde cada segmento é uma unidade indivisível de fala/narração.
    """
    # ─── DEFINIR text_length LOGO NO INÍCIO ────────────────────────────────
    text_length = len(text)

    # ─── CONSTRUIR known_list e alias_text ──────────────────────────────────
    known_list = "\n".join([
        f"- {cid}: {c.get('name', cid)}"
        for cid, c in known_chars.items()
        if isinstance(c, dict) and c
    ]) if known_chars else "(nenhuma ainda)"

    alias_text = ""
    if aliases:
        alias_lines = []
        for cid, terms in aliases.items():
            if cid in known_chars:
                alias_lines.append(f"- {cid}: {', '.join(terms)}")
        if alias_lines:
            alias_text = "\nALIASES CONHECIDOS (usa estes para mapear termos genéricos):\n" + "\n".join(alias_lines) + "\n"

    context_block = f"CONTEXTO:\n{context[:500]}...\n\n" if context else ""

    # ─── DEFINIR TIMEOUTS COM BASE NAS DEFINIÇÕES DO UTILIZADOR ────────────
    small = user_settings.get("ollama_timeout_small", TIMEOUT_SMALL) if user_settings else TIMEOUT_SMALL
    medium = user_settings.get("ollama_timeout_medium", TIMEOUT_MEDIUM) if user_settings else TIMEOUT_MEDIUM
    large = user_settings.get("ollama_timeout_large", TIMEOUT_LARGE) if user_settings else TIMEOUT_LARGE

    # ─── PARÂMETROS DINÂMICOS ────────────────────────────────────────────────
    # BUG CORRIGIDO: a estimativa antiga era
    #     estimated_prompt_tokens = 1500 + chars/4
    #     estimated_response_tokens = max(4096, chars * 2)
    # ou seja, para um bloco de 8000 caracteres pedia 16000 tokens de output
    # (≈ 5x o necessário) e forçava num_ctx=16384 em todos os blocos. Isso
    # enchia a VRAM com KV cache (qwen3:32b ≈ 256 KiB/token → 4 GB só de KV
    # a 16k) e fazia o Ollama fazer offload para CPU. O output de segmentação
    # repete o texto dentro do JSON + campos, logo ≈1.3x os tokens do input.
    # Estimativa conservadora em caracteres/token (PT com acentos ~2.5-3).
    estimated_prompt_tokens = 1200 + int(text_length / 2.5)
    estimated_response_tokens = max(1536, int(estimated_prompt_tokens * 1.3) + 512)
    needed_ctx = estimated_prompt_tokens + estimated_response_tokens

    num_ctx = OLLAMA_MAX_NUM_CTX
    for p in (8192, 12288, 16384, 24576, 32768):
        if needed_ctx <= p:
            num_ctx = p
            break

    user_num_predict = user_settings.get("ollama_num_predict", 0) if user_settings else 0
    user_num_ctx     = user_settings.get("ollama_num_ctx",     0) if user_settings else 0
    if user_num_ctx and user_num_ctx > 0:
        num_ctx = min(int(user_num_ctx), OLLAMA_MAX_NUM_CTX)
    # As metades de um bloco dividido por timeout usam o mesmo num_ctx do
    # bloco original: mudar de contexto obriga o Ollama a recarregar o modelo.
    if _num_ctx is not None:
        num_ctx = int(_num_ctx)

    # O output nunca pode ocupar o contexto todo: se num_predict + prompt
    # exceder num_ctx, o Ollama corta a geração a meio e o JSON vem truncado
    # (o código tenta reparar, mas perde segmentos). Deixar 256 tokens de folga.
    max_output_tokens = max(1024, num_ctx - estimated_prompt_tokens - 256)
    requested_output = user_num_predict if user_num_predict and user_num_predict > 0 \
        else estimated_response_tokens
    num_predict = max(1024, min(int(requested_output), max_output_tokens))

    temperature = (user_settings.get("ollama_temperature", 0.1)
                   if user_settings else 0.1)

    if num_ctx <= 8192:
        timeout = small
    elif num_ctx <= 16384:
        timeout = medium
    else:
        timeout = large

    logger.debug(
        f"analyze_block: {text_length} chars → "
        f"num_ctx={num_ctx}, num_predict={num_predict}, timeout={timeout}s"
    )

    async def _try_halves() -> Optional[Dict[str, Any]]:
        """Em falha final, divide o bloco em duas metades (só no bloco original).

        As metades usam o MESMO num_ctx do bloco original: mudar de contexto
        obriga o Ollama a recarregar o modelo e pode passar parte para a CPU.
        """
        if _depth != 0 or len(text) < 600:
            return None
        left, right = _split_text_in_half(text)
        if not left or not right:
            return None
        logger.warning(
            f"Bloco de {text_length} chars falhou; a dividir em "
            f"{len(left)} + {len(right)} chars (num_ctx={num_ctx} fixo)."
        )
        left_result = await analyze_block(
            ollama_url, model_name, left, context, known_chars,
            aliases, max_retries=0, user_settings=user_settings,
            _depth=1, _num_ctx=num_ctx,
        )
        right_result = await analyze_block(
            ollama_url, model_name, right, left[-500:], known_chars,
            aliases, max_retries=0, user_settings=user_settings,
            _depth=1, _num_ctx=num_ctx,
        )
        half_segments = []
        half_failed = False
        half_error = ""
        half_unreachable = False
        for half in (left_result, right_result):
            if isinstance(half, dict):
                half_segments.extend(half.get("segments", []) or [])
                if half.get("_failed"):
                    half_failed = True
                if half.get("_error") and not half_error:
                    half_error = str(half["_error"])
                if half.get("_unreachable"):
                    half_unreachable = True
            else:
                half_failed = True
        out = {"segments": half_segments, "_had_retry": True,
               "_failed": half_failed}
        if half_error:
            out["_error"] = half_error
        if half_unreachable:
            out["_unreachable"] = True
        return out

    # ═══════════════════════════════════════════════════════════════════════════
    # NOVO PROMPT — Segmentação fina ao nível do discurso
    # ═══════════════════════════════════════════════════════════════════════════
    prompt = f'''{context_block}/no_think
Analisa este trecho em PT-PT. Divide-o em SEGMENTOS INDIVIDUAIS de acordo com a voz que está a falar.

REGRAS DE SEGMENTAÇÃO:

1. **Narração**: texto descritivo, ações, cenários, pensamentos do narrador (sem aspas/travessão) → `type: "narration"`
2. **Diálogo**: fala direta (entre aspas " ", « », ou travessão —) → `type: "dialogue"`
3. **Tag de diálogo**: palavras como "disse ele", "respondeu Maria", "gritou", "perguntou ela" → `type: "dialogue_tag"`
4. **Pensamento**: pensamentos internos (geralmente sem aspas, mas com verbos como "pensou", "refletiu") → `type: "thought"`
5. **Carta/nota**: texto com formatação especial ou citação longa → `type: "letter"`

CRITÉRIOS DE QUEBRA:
- **SEMPRE** que muda o falante, cria um novo segmento.
- **SEMPRE** que a emoção ou o tipo muda, cria um novo segmento.
- **NUNCA** combines narração com diálogo no mesmo segmento.
- **NUNCA** combines um diálogo com a sua tag no mesmo segmento.
- **NUNCA** combines duas falas de personagens diferentes no mesmo segmento.

MARCAÇÃO DE CENAS:
- Quando o texto passa para uma cena nova (outro local, outro momento, elipse ou mudança clara de assunto), acrescenta `"scene_break": true` ao PRIMEIRO segmento dessa cena.
- Marca só mudanças reais de cena; não marques cada parágrafo.
- Nos restantes segmentos omite o campo (ou usa `false`).

REGRAS ESPECIAIS PARA NARRATIVA EM PRIMEIRA PESSOA:
- Se o capítulo/trecho é narrado por uma personagem (ex: "LÍVIA", "PAULO"), TODOS os pensamentos, ações e sentimentos dessa personagem são da responsabilidade dela, NÃO do narrador omnisciente.
- Ou seja, se o texto diz "Meu coração acelerou" e o capítulo é da Lívia, o speaker é "livia", não "narrator".
- O "narrator" só deve ser usado para:
  1. Texto descritivo em terceira pessoa.
  2. Tags de diálogo que não pertencem a ninguém em específico.
  3. Textos introdutórios (capa, ficha técnica).

ATRIBUIÇÃO DE DIÁLOGOS:
- Se uma fala é precedida por travessão (—) ou aspas, o falante é a personagem que está a falar, NUNCA a personagem que está a narrar o capítulo, a menos que o contexto indique que é ela própria.
- Exemplo: no capítulo da Lívia, se Luana diz "— Liv, vem cá!", o falante é LUANA, não Lívia.
- Para identificar o falante, procura por verbos dicendi (disse, perguntou, gritou) e nomes próprios no mesmo parágrafo.
- Se não houver pista, usa a personagem que apareceu mencionada imediatamente antes.

DISCURSO DIRETO vs. DISCURSO INDIRETO (MUITO IMPORTANTE — erro comum a evitar):
- DIRETO: a fala é reproduzida literalmente, entre aspas/travessão. O `speaker` é a personagem que fala. → `type: "dialogue"`.
- INDIRETO: o narrador RELATA o que foi dito ou pensado, sem aspas/travessão, tipicamente com um verbo dicendi (disse, respondeu, perguntou, pensou, sugeriu, admitiu, concordou, negou) seguido de "que" ou "se".
  Exemplo: "Maria disse que viria mais tarde." ou "Ele perguntou se ela tinha visto o correio."
  - Isto é SEMPRE `type: "narration"` e o `speaker` é "narrator" — NUNCA a personagem mencionada (Maria/Ele), mesmo que o nome dela apareça na própria frase. A personagem não está a falar no segmento; é o narrador que descreve o que ela disse.
  - Exceção: se este trecho está dentro de um capítulo narrado em 1ª pessoa por essa mesma personagem (ver REGRAS ESPECIAIS acima), o speaker é ela própria, não "narrator".
- INDIRETO LIVRE: pensamento relatado sem verbo declarativo explícito e sem aspas (ex: "Não podia ser verdade. Ele tinha a certeza absoluta."). → `type: "thought"`, com `speaker` = a personagem cujo pensamento é esse, se for claro pelo contexto; caso contrário "narrator".
- Regra prática para decidir "narrator" vs. personagem num trecho sem aspas/travessão: só atribui a uma personagem específica se for pensamento/sentimento dela (thought) ou narração em 1ª pessoa dela; relato de FALA de terceiros (verbo dicendi + que/se) é sempre "narrator".

EXEMPLO:
Entrada: "João entrou na sala. Estava cansado. — Finalmente chegaste! — disse Maria. Ela contou-lhe que tinha estado à espera desde cedo."
Saída:
[
  {{"speaker": "narrador", "type": "narration", "emotion": "neutral", "text": "João entrou na sala. Estava cansado."}},
  {{"speaker": "maria", "type": "dialogue", "emotion": "joyful", "text": "Finalmente chegaste!"}},
  {{"speaker": "narrador", "type": "dialogue_tag", "emotion": "neutral", "text": "disse Maria."}},
  {{"speaker": "narrador", "type": "narration", "emotion": "neutral", "text": "Ela contou-lhe que tinha estado à espera desde cedo."}}
]

PERSONAGENS JÁ CONHECIDAS (usa estes IDs sempre que possível):
{known_list}

{alias_text}

TEXTO A ANALISAR:
""" {text} """

Responde APENAS com JSON válido, com a estrutura:
{{"segments": [{{"speaker": "id", "type": "tipo", "emotion": "emoção", "text": "...", "scene_break": false}}, ...]}}

Emoções permitidas: neutral, calm, tense, joyful, sad, angry, fearful, whisper.
'''

    # ─── SCHEMA JSON ──────────────────────────────────────────────────────────
    json_schema = {
        "type": "object",
        "properties": {
            "segments": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "speaker": {"type": "string"},
                        "type": {
                            "type": "string",
                            "enum": [
                                "narration", "dialogue", "dialogue_tag",
                                "thought", "letter",
                            ],
                        },
                        "emotion": {
                            "type": "string",
                            "enum": [
                                "neutral", "calm", "tense", "joyful",
                                "sad", "angry", "fearful", "whisper",
                            ],
                        },
                        "text": {"type": "string"},
                        "scene_break": {"type": "boolean"},
                    },
                    "required": ["speaker", "type", "emotion", "text"],
                },
            }
        },
        "required": ["segments"]
    }

    # ─── LOOP DE TENTATIVAS ──────────────────────────────────────────────────
    had_retry = False
    best_coverage = -1.0
    best_segments = None
    for attempt in range(max_retries + 1):
        try:
            def _make_request():
                return llm_post(ollama_url, json={
                    "model": model_name,
                    "prompt": prompt,
                    "format": json_schema,
                    "stream": False,
            # Desativa o bloco de raciocínio (Qwen3.x/gemma4). Sem isto, o
            # modelo pode gastar o num_predict todo a "pensar" e devolver
            # response vazio — o JSON falhava e o bloco era repetido.
            "think": False,
                    "keep_alive": -1,
                    "options": {
                        "temperature": temperature,
                        "top_k": 20,
                        # 1.0: o modelo tem de copiar o texto literal; com
                        # repeat_penalty > 1 abreviava e omitia frases.
                        "repeat_penalty": 1.0,
                        "num_predict": num_predict,
                        "num_ctx": num_ctx,
                        "mirostat": 0
                    }
                }, timeout=timeout)

            r = await asyncio.to_thread(_make_request)
            r.raise_for_status()
            payload = r.json()
            raw = payload.get('response', '').strip()
            truncated_by_length = payload.get("done_reason") == "length"

            # Limpeza
            raw = raw.replace('```json', '').replace('```', '').strip()
            match = re.search(r'(\{.*\})', raw, re.DOTALL)
            if match:
                raw = match.group(1)
            else:
                raw = re.sub(r'[^\{\}\[\]":,0-9a-zA-Z_\-\. ]', '', raw)

            # Verificar truncamento
            open_braces = raw.count('{')
            close_braces = raw.count('}')
            open_brackets = raw.count('[')
            close_brackets = raw.count(']')

            is_truncated = truncated_by_length
            if truncated_by_length:
                had_retry = True
                logger.warning(
                    "Resposta cortada pelo limite de tokens (done_reason=length); "
                    f"tamanho={len(raw)} chars"
                )
            if open_braces > close_braces or open_brackets > close_brackets:
                is_truncated = True
                had_retry = True
                logger.warning(
                    f"JSON truncado: {open_braces}x'{{' vs {close_braces}x'}}', "
                    f"{open_brackets}x'[' vs {close_brackets}x']' — "
                    f"tamanho={len(raw)} chars"
                )

            if is_truncated:
                raw = repair_truncated_json(raw)
                logger.debug(f"JSON reparado: {raw[:200]}...")

            try:
                result = json.loads(raw)

                # ── NORMALIZAR A RESPOSTA ──────────────────────────────────────
                # A resposta deve ter "segments" como lista de objetos
                if "segments" not in result or not isinstance(result["segments"], list):
                    had_retry = True
                    if attempt < max_retries:
                        logger.warning(
                            f"Resposta sem 'segments' válido; a repetir "
                            f"(tentativa {attempt + 2}/{max_retries + 1})"
                        )
                        continue
                    logger.warning(
                        "Resposta sem 'segments' válido após "
                        f"{max_retries + 1} tentativas; a devolver "
                        f"{len(best_segments or [])} segmentos parciais."
                    )
                    split = await _try_halves()
                    if split is not None:
                        return split
                    return {"segments": best_segments or [],
                            "_had_retry": True, "_failed": True,
                            "_error": "resposta sem 'segments' válido"}

                normalized_segments = []
                for seg in result["segments"]:
                    if not isinstance(seg, dict):
                        continue
                    # Extrair campos
                    speaker = seg.get("speaker", "narrator")
                    if not speaker:
                        speaker = "narrator"
                    speaker = make_character_id(str(speaker).strip().lower().replace(" ", "_"))
                    if not speaker:
                        speaker = "narrator"

                    seg_type = seg.get("type", "narration")
                    if seg_type not in ("narration", "dialogue", "dialogue_tag", "thought", "letter"):
                        seg_type = "narration"

                    emotion = map_emotion(seg.get("emotion", "neutral"))

                    # Nome próprio (não `text`): `text` é o bloco de origem,
                    # necessário para repor a ordem no fim do loop.
                    seg_text = seg.get("text", "").strip()
                    if not seg_text:
                        continue

                    # O modelo marca a primeira fala de uma cena nova com
                    # "scene_break": true; a pausa de cena passa a ser um
                    # segmento vazio explícito (como as quebras de capítulo),
                    # em vez de depender de heurísticas de texto.
                    if seg.get("scene_break") and normalized_segments \
                            and not normalized_segments[-1].get("is_chapter_break"):
                        normalized_segments.append({
                            "text": "",
                            "character_id": "narrator",
                            "emotion": "neutral",
                            "type": "narration",
                            "pace": 1.0,
                            "pause_ms": 0,
                            "is_scene_break": True,
                        })

                    normalized_segments.append({
                        "text": seg_text,
                        "character_id": speaker,
                        "emotion": emotion,
                        "type": seg_type,
                        "pace": 1.0,
                        "pause_ms": 0  # core.pauses.apply_pauses() calcula
                    })

                # O modelo pode listar a tag antes da fala quando o bloco
                # começa a meio do diálogo; repor a ordem do texto original.
                normalized_segments = order_segments_by_source(
                    normalized_segments, text)

                # Resposta sem segmentos para um bloco com texto é perda de
                # texto, mesmo quando o texto é curto (o atalho de cobertura
                # devolvia 1.0 para <12 palavras distintas e escondia isto).
                if not normalized_segments and text.strip():
                    had_retry = True
                    if attempt < max_retries:
                        logger.warning(
                            f"Bloco de {text_length} chars: resposta sem segmentos "
                            f"válidos; a repetir (tentativa {attempt + 2}/{max_retries + 1})"
                        )
                        continue
                    logger.warning(
                        f"Bloco de {text_length} chars: resposta sem segmentos "
                        f"válidos após {max_retries + 1} tentativas; a marcar como falhado."
                    )
                    split = await _try_halves()
                    if split is not None:
                        return split
                    return {"segments": best_segments or [],
                            "_had_retry": True, "_failed": True,
                            "_error": "resposta sem segmentos válidos"}

                # Texto perdido não pode passar em silêncio: se os segmentos
                # não cobrem o bloco, repetir; na última tentativa devolver a
                # melhor resposta e marcar `_had_retry` para o app avisar.
                coverage = _source_coverage(normalized_segments, text)
                if coverage > best_coverage:
                    best_coverage = coverage
                    best_segments = normalized_segments
                if coverage < SOURCE_COVERAGE_MIN:
                    had_retry = True
                    if attempt < max_retries:
                        logger.warning(
                            f"Bloco de {text_length} chars: segmentos cobrem "
                            f"{coverage * 100:.0f}% do texto; a repetir "
                            f"(tentativa {attempt + 2}/{max_retries + 1})"
                        )
                        continue
                    logger.warning(
                        f"Bloco de {text_length} chars: cobertura "
                        f"{coverage * 100:.0f}% após {max_retries + 1} "
                        f"tentativas; a devolver o resultado parcial."
                    )
                    split = await _try_halves()
                    if split is not None:
                        return split
                    result["segments"] = best_segments
                    result["_had_retry"] = True
                    result["_failed"] = True
                    result["_error"] = (
                        f"cobertura insuficiente ({coverage * 100:.0f}%)"
                    )
                    return result

                result["segments"] = normalized_segments
                result["_had_retry"] = had_retry
                return result

            except json.JSONDecodeError as e:
                logger.warning(f"JSON inválido (tentativa {attempt+1}/{max_retries+1}): {e}")
                had_retry = True
                if attempt < max_retries:
                    # num_ctx fica fixo: mudá-lo obriga o Ollama a recarregar
                    # o modelo. Só o espaço de resposta pode crescer.
                    num_predict = min(
                        num_predict * 2,
                        max(1024, num_ctx - estimated_prompt_tokens - 256),
                    )
                    logger.warning(
                        f"A aumentar num_predict para {num_predict} "
                        f"(num_ctx fixo em {num_ctx}) e a tentar novamente"
                    )
                    continue
                split = await _try_halves()
                if split is not None:
                    return split
                return {"segments": best_segments or [],
                        "_had_retry": True, "_failed": True,
                        "_error": "JSON inválido"}

        except requests.exceptions.Timeout:
            # Inclui ConnectTimeout (que também herda de ConnectionError):
            # um atraso de ligação é transitório e deve ser repetido.
            had_retry = True
            if attempt < max_retries:
                logger.warning(f"Timeout ({text_length} chars), tentativa {attempt + 1}/{max_retries + 1}")
                # O num_ctx não muda: 16384 → 32768 → 65536 obrigava o Ollama
                # a recarregar o modelo (e a passar parte dele para a CPU).
                # Aumenta-se só o tempo de espera e o espaço de resposta.
                timeout = int(timeout * 1.5) + 1
                num_predict = min(
                    num_predict * 2,
                    max(1024, num_ctx - estimated_prompt_tokens - 256),
                )
                logger.warning(
                    f"A tentar novamente: num_ctx={num_ctx} (fixo), "
                    f"num_predict={num_predict}, timeout={timeout}s"
                )
                continue
            # Timeout final: em vez de aumentar o contexto, dividir o bloco
            # em duas metades e analisá-las com o mesmo num_ctx.
            split = await _try_halves()
            if split is not None:
                return split
            return {"segments": best_segments or [],
                    "_had_retry": True, "_failed": True,
                    "_error": "timeout do motor"}

        except requests.exceptions.ConnectionError as e:
            logger.warning(
                f"Sem ligação ao motor ({text_length} chars): {e}"
            )
            # Sem motor não adianta repetir nem dividir: o app deve parar a
            # análise em vez de marcar todos os blocos para revisão.
            return {"segments": best_segments or [], "_had_retry": True,
                    "_failed": True, "_unreachable": True,
                    "_error": "sem ligação ao motor"}

        except Exception as e:
            logger.warning(f"Erro Ollama: {e}")
            had_retry = True
            if attempt < max_retries:
                continue
            status_code = getattr(
                getattr(e, "response", None), "status_code", None
            )
            if status_code in (502, 503, 504):
                return {"segments": best_segments or [], "_had_retry": True,
                        "_failed": True, "_unreachable": True,
                        "_error": f"servidor indisponível (HTTP {status_code})"}
            return {"segments": best_segments or [],
                    "_had_retry": True, "_failed": True,
                    "_error": f"erro do motor: {str(e)[:160]}"}

    return {"segments": best_segments or [], "_had_retry": True,
            "_failed": True, "_error": "falha desconhecida"}


# ═══════════════════════════════════════════════════════════════════════════
# 5. EXTRAÇÃO DE ALIASES
# ═══════════════════════════════════════════════════════════════════════════
async def extract_aliases(
    ollama_url: str,
    model_name: str,
    full_text: str,
    characters: Dict[str, dict],
    max_retries: int = 2,
    user_settings: Optional[Dict[str, Any]] = None
) -> Dict[str, List[str]]:
    """
    Extrai aliases (apelidos/termos alternativos) para cada personagem.
    Agora com timeout baseado nas definições do utilizador.
    """
    char_list = []
    for cid, c in characters.items():
        if cid == "narrator":
            continue
        # Verificar se c é dict antes de aceder
        if isinstance(c, dict):
            name = c.get("name", cid)
        else:
            name = cid
        char_list.append(f"- {cid}: {name}")

    if not char_list:
        logger.warning("Nenhuma personagem para extrair aliases.")
        return {}

    char_text = "\n".join(char_list)

    # ── DEFINIR TIMEOUT COM BASE NAS DEFINIÇÕES DO UTILIZADOR ──────────────
    timeout = user_settings.get("ollama_timeout_medium", 120) if user_settings else 120
    num_ctx = int((user_settings or {}).get("ollama_num_ctx", 0) or 8192)

    prompt = f"""Dado o texto de um livro e a lista de personagens,
identifica todos os termos/aliases que podem referir‑se a cada personagem.

PERSONAGENS:
{char_text}

REGRAS:
1. Inclui nomes próprios, títulos (Sr., Sra., etc.), graus de parentesco (pai, mãe, filho, etc.), profissões, e qualquer outra palavra que a personagem seja chamada no texto.
2. Mantém os termos em minúsculas.
3. Para cada personagem, lista apenas termos que aparecem no texto fornecido.
4. Inclui também termos como "o pai", "a mãe", "o senhor", "a senhora", se aparecerem.
5. Para personagens sem nome próprio (ex: id "vagabundo" ou "jovem_empregado"), inclui termos como "o vagabundo", "um vagabundo", "o homem", etc., se aparecerem no texto.
6. Responde APENAS com JSON válido no formato (os IDs abaixo são apenas exemplos de estrutura — usa SEMPRE os IDs reais da lista de PERSONAGENS acima):
   {{"<character_id_1>": ["nome_proprio", "alcunha"], "<character_id_2>": ["pai", "o pai"], "<character_id_3>": ["o vagabundo", "homem"]}}

TEXTO (primeiros 5000 caracteres para contexto):
{full_text[:5000]}

JSON:"""

    json_schema = {
        "type": "object",
        "additionalProperties": {
            "type": "array",
            "items": {"type": "string"}
        }
    }

    # ── LOOP DE TENTATIVAS ──────────────────────────────────────────────────
    for attempt in range(max_retries + 1):
        try:
            def _make_request():
                return llm_post(ollama_url, json={
                    "model": model_name,
                    "prompt": prompt,
                    "format": json_schema,
                    "stream": False,
            # Desativa o bloco de raciocínio (Qwen3.x/gemma4). Sem isto, o
            # modelo pode gastar o num_predict todo a "pensar" e devolver
            # response vazio — o JSON falhava e o bloco era repetido.
            "think": False,
                    "keep_alive": -1,      # mantém o modelo em memória após a resposta
                    "options": {
                        "temperature": 0.1,
                        "top_k": 10,
                        "repeat_penalty": 1.1,
                        "num_ctx": num_ctx,
                        "num_predict": 8192
                    }
                }, timeout=timeout)

            r = await asyncio.to_thread(_make_request)
            r.raise_for_status()
            raw = r.json().get('response', '').strip()
            raw = raw.replace('```json', '').replace('```', '').strip()
            raw = re.sub(r'[^{]*({.*})', r'\1', raw, flags=re.DOTALL).strip()

            try:
                result = json.loads(raw)
                if isinstance(result, dict):
                    valid_aliases = {}
                    for cid, terms in result.items():
                        if cid in characters and isinstance(terms, list):
                            cleaned = []
                            for t in terms:
                                if isinstance(t, str):
                                    t = t.strip().lower()
                                    if t and len(t) > 1:
                                        cleaned.append(t)
                            if cleaned:
                                valid_aliases[cid] = list(set(cleaned))
                    return valid_aliases
                else:
                    logger.warning(f"Resposta de aliases não é dict: {type(result)}")
                    return {}

            except json.JSONDecodeError:
                if attempt < max_retries:
                    logger.warning(f"JSON de aliases inválido, tentativa {attempt + 1}/{max_retries + 1}")
                    continue
                return {}

        except requests.exceptions.Timeout:
            if attempt < max_retries:
                logger.warning(f"Timeout na extração de aliases, tentativa {attempt + 1}/{max_retries + 1}")
                timeout = min(timeout * 1.5, 600)
                continue
            return {}

        except Exception as e:
            logger.warning(f"Erro na extração de aliases: {e}")
            if attempt < max_retries:
                continue
            return {}

    return {}


# ═══════════════════════════════════════════════════════════════════════════
# 6. MAPEADOR DE TERMOS GENÉRICOS
# ═══════════════════════════════════════════════════════════════════════════
class NameMapper:
    def __init__(self, aliases: Optional[Dict[str, List[str]]] = None):
        self.aliases = aliases or {}
        self._reverse_map: Dict[str, str] = {}
        self._build_reverse_map()

    def _build_reverse_map(self):
        self._reverse_map.clear()
        for cid, terms in self.aliases.items():
            for term in terms:
                term_lower = term.lower().strip()
                if term_lower:
                    self._reverse_map[term_lower] = cid

    def map_generic(self, term: str, context: str = "") -> str:
        term_lower = term.lower().strip()
        # 1. correspondência exata
        if term_lower in self._reverse_map:
            return self._reverse_map[term_lower]
        # 2. correspondência parcial
        for alias, cid in self._reverse_map.items():
            if term_lower in alias or alias in term_lower:
                return cid
        # 3. procurar no contexto
        if context:
            for cid, terms in self.aliases.items():
                for alias in terms:
                    if alias in context.lower():
                        return cid
            match = re.search(r'\b([A-ZÁÂÃÀÉÊÍÓÔÕÚÇ][a-záâãàéêíóôõúç]+)\b', context)
            if match:
                name = match.group(1).lower()
                for cid, terms in self.aliases.items():
                    if name in [t.lower() for t in terms] or name in cid:
                        return cid
        # 4. termos de parentesco
        if term_lower in ["pai", "mãe", "mae", "pais", "filho", "filha", "irmão", "irmã"]:
            for cid, terms in self.aliases.items():
                for alias in terms:
                    if alias in context.lower():
                        return cid
        return "narrator"

    def resolve_segment_id(self, segment: Dict[str, Any], context_segments: List[Dict[str, Any]] = None) -> str:
        cid = segment.get("character_id", "narrator")
        text = segment.get("text", "")
        if cid in self.aliases or cid == "narrator":
            return cid
        context_text = " ".join([s.get("text", "") for s in (context_segments or [])[-3:]])
        mapped = self.map_generic(cid, context_text + " " + text)
        return mapped if mapped != "narrator" else cid


# ═══════════════════════════════════════════════════════════════════════════
# 7. RESOLVER IDs GENÉRICOS NOS SEGMENTOS
# ═══════════════════════════════════════════════════════════════════════════
def resolve_generic_ids(
    segments: List[Dict[str, Any]],
    characters: Dict[str, Any],
    aliases: Dict[str, List[str]]
) -> List[Dict[str, Any]]:

    if not aliases:
        return segments

    mapper = NameMapper(aliases)
    resolved = []

    for i, seg in enumerate(segments):
        if not isinstance(seg, dict):
            continue
        new_seg = seg.copy()
        context_segments = segments[max(0, i-3):i]
        new_cid = mapper.resolve_segment_id(new_seg, context_segments)
        if new_cid in characters or new_cid == "narrator":
            new_seg["character_id"] = new_cid
        resolved.append(new_seg)

    return resolved

# ═══════════════════════════════════════════════════════════════════════════
# FINGERPRINTS DOS PROMPTS (cache incremental)
# ═══════════════════════════════════════════════════════════════════════════
# Calculados no fim do módulo, quando as funções já existem. Alterar o texto
# de um prompt (ou a lógica que o constrói) muda o fingerprint e invalida
# automaticamente apenas os resultados desse tipo de cache — sem depender de
# subir CACHE_VERSION à mão. CACHE_VERSION continua a cobrir mudanças de
# formato do cache que não sejam de prompt.
#
# Se um prompt passar a viver fora destas funções (constante ou helper),
# inclui essa origem em `_prompt_fingerprint(...)`; caso contrário editar a
# constante não invalida o cache.
ANALYZE_PROMPT_FINGERPRINT = _prompt_fingerprint(analyze_block)
DISCOVERY_PROMPT_FINGERPRINT = _prompt_fingerprint(
    discover_characters, _consolidate_characters_via_llm
)
ALIASES_PROMPT_FINGERPRINT = _prompt_fingerprint(extract_aliases)
