# cinema/sound_analyzer.py
# ─── Deteção de eventos sonoros nos segmentos (via Ollama) ────────────────────

import asyncio
import os
import re
import json
import time
import logging
from pathlib import Path

import requests

from core.llm_backend import llm_post
from config.settings import SOUND_CATEGORIES
from cinema.sound_downloader import is_downloadable
from cinema.sound_triggers import (
    action_sound_hint, actor_hint, trigger_for, trigger_offset_seconds,
    voice_variant,
)
from cinema.voice_effects import (
    collect_effect_specs, effect_label, effect_prompt_options, is_effect_blocked,
    strip_event_effects,
)

logger = logging.getLogger(__name__)

# A lista evita que o modelo invente nomes como "voice_jonah" ou
# "frustration" que depois não existem na pasta e não são sons reproduzíveis.
_AVAILABLE_MUSIC = sorted(SOUND_CATEGORIES.get("music", []))
_MUSIC_STYLES = set(_AVAILABLE_MUSIC)
_MUSIC_STYLES_LOWER = {style.casefold() for style in _MUSIC_STYLES}
_AVAILABLE_SFX = sorted({
    sound
    for category, sounds in SOUND_CATEGORIES.items() if category != "music"
    for sound in sounds
    if sound not in _MUSIC_STYLES and sound != "silence"
})
_ALLOWED_SFX = set(_AVAILABLE_SFX)


def _db_names(kind: str) -> list[str]:
    """Nomes já existentes na pasta, para o prompt os poder reutilizar."""
    try:
        from cinema.sound_db import get_db
        db = get_db()
        index = db.music_index if kind == "music" else db.effect_index
        names = {path.stem for path in index.values()}
    except Exception:
        return []
    if kind == "music":
        return sorted(names)
    return sorted(
        name for name in names
        if name.casefold() not in _MUSIC_STYLES_LOWER
        and is_downloadable(name, "sfx")
    )


def _available_sfx() -> list[str]:
    return sorted(set(_AVAILABLE_SFX) | set(_db_names("sfx")))


def _available_music() -> list[str]:
    return sorted(set(_AVAILABLE_MUSIC) | set(_db_names("music")))


# ─── Lote, checkpoint e progresso ────────────────────────────────────────────
# Um pedido por segmento custava ~3 s e 2 958 pedidos levavam ~2h30. Em lote, o
# prompt (listas de sons/estilos) e o arranque da geração são pagos uma vez por
# grupo de segmentos, e a GPU fica saturada em vez de estar parada entre
# pedidos.
# 1 = o prompt original, um segmento por pedido. Medido neste corpus
# (gemma3:27b, 12 segmentos iguais):
#   1 segmento/pedido -> 22 sons, 2 efeitos de voz, ~2,3 s/segmento
#   2/pedido          -> 18 sons, 0 efeitos, ~1,4x mais rápido
#   3/pedido          -> 11 sons
#   6-12/pedido       -> 1-4 sons (~10-20% dos cues) e ~4x mais rápido
# O lote barato perde a maior parte dos cues sonoros, por isso o padrão é 1;
# quem preferir velocidade pode optar com SOUND_BATCH_SIZE (ex.: 4).
DEFAULT_BATCH_SIZE = int(os.environ.get("SOUND_BATCH_SIZE", "1") or 1)
# Texto enviado por segmento dentro de um lote. O modo individual usa 1500
# caracteres; em lote 700 chegam para o que interessa à deteção de sons e
# mantêm o contexto bem abaixo do num_ctx habitual (16384).
_BATCH_TEXT_CHARS = 700
_CHECKPOINT_EVERY = 200
_LOG_EVERY_S = 120.0


class SoundAnalysisStopped(Exception):
    """Análise de sons interrompida pelo utilizador (o checkpoint fica válido)."""

    def __init__(self, done: int, total: int):
        super().__init__(f"análise de sons interrompida ({done}/{total})")
        self.done = done
        self.total = total


def _empty_result(text: str = "", character_id: str | None = None) -> dict:
    return {
        "sounds": [],
        "voice_effects": voice_effect_hints(text, character_id),
        "music": None,
    }


def _strip_character_effects(result: dict, character_id: str | None) -> dict:
    """Remove do resultado os efeitos de voz proibidos para a personagem.

    O narrador nunca leva efeitos de voz; os efeitos sonoros (``sounds``) e a
    música ficam. Resultados de personagens não são alterados.
    """
    if not isinstance(result, dict) or character_id is None:
        return result
    cleaned, removed = strip_event_effects(result, character_id)
    return cleaned if removed else result


def _worth_analyzing(segment: dict) -> bool:
    """Segmentos que justificam uma chamada ao modelo."""
    text = str(segment.get("text") or "")
    emotion = str(segment.get("emotion") or "neutral")
    return (len(text) > 80 or _has_voice_effect_hint(text)
            or emotion in ("tense", "angry", "fearful", "sad", "joyful"))


def _local_short_result(segment: dict) -> dict:
    """Sons locais para frases curtas que o Ollama não analisa.

    «João bateu a porta com força.» é curta demais para justificar uma chamada
    ao modelo, mas tem uma ação clara. O som e o gatilho saem das palavras de
    ação do catálogo, sem Ollama; o instante segue o mesmo cálculo do resto
    (fim da palavra + margem). Só cria efeitos sonoros, nunca efeitos de voz.
    """
    text = str(segment.get("text") or "")
    hint = action_sound_hint(text)
    if not hint:
        return _empty_result()
    sounds = _validate_sounds([{
        "sound": hint["sound"],
        "duration": 1.5,
        "volume": -8,
        "position": "during",
        "trigger": hint.get("trigger") or "",
        "description_pt": f"Som de ação sugerido pelo texto ({hint['sound']})",
    }], _available_sfx(), text)
    return {"sounds": sounds, "voice_effects": [], "music": None}


def _parse_json(raw: str) -> dict:
    raw = re.sub(r'<think>.*?</think>', '', raw or "", flags=re.DOTALL).strip()
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        matches = list(re.finditer(r'\{.*\}', raw, flags=re.DOTALL))
        if not matches:
            raise
        return json.loads(matches[-1].group())


def _request_json(ollama_url: str, model_name: str, prompt: str,
                  schema: dict, num_ctx: int | None = None,
                  timeout: int = 120) -> dict:
    options = {"temperature": 0, "top_k": 1}
    if num_ctx:
        # Evita recarregar o modelo só para analisar sons.
        options["num_ctx"] = int(num_ctx)
    r = llm_post(ollama_url, json={
        "model": model_name,
        "prompt": prompt,
        "format": schema,
        "stream": False,
        "think": False,
        "options": options,
    }, timeout=timeout)
    r.raise_for_status()
    return _parse_json(r.json().get("response", ""))


def _normalize_result(data: dict, text: str,
                      allowed_sfx: list[str] | None = None,
                      character_id: str | None = None) -> dict:
    """Valida a resposta do modelo para um segmento.

    Para o narrador (``character_id``) os efeitos de voz são descartados;
    os sons e a música ficam.
    """
    if not isinstance(data, dict):
        return _empty_result(text, character_id)
    raw_sounds = data.get("sounds") or []
    if not isinstance(raw_sounds, list):
        raw_sounds = []
    raw_effects = data.get("voice_effects") or []
    if not isinstance(raw_effects, list):
        raw_effects = []
    effects = collect_effect_specs({
        "voice_effects": raw_effects,
        "sounds": raw_sounds,
    })
    effects = [
        spec for spec in effects
        if not is_effect_blocked(spec.get("effect"), character_id)
    ]
    if not effects:
        effects = voice_effect_hints(text, character_id)
    return {
        "sounds": _validate_sounds(raw_sounds, allowed_sfx, text),
        "voice_effects": effects,
        "music": _validate_music(data.get("music")),
    }


def _write_checkpoint(path: Path, payload: dict) -> None:
    """Gravação atómica: um crash a meio nunca deixa um JSON truncado."""
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


def _load_checkpoint(path: Path | None, model_name: str,
                     total: int, indices: list[int]) -> list[dict]:
    """Devolve os resultados já guardados (prefixo de `indices`)."""
    if path is None or not path.exists():
        return []
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        logger.warning("Checkpoint de sons ilegível (%s): %s", path, exc)
        return []
    if (data.get("model") != model_name or data.get("total") != total
            or data.get("indices") != indices):
        logger.info(
            "Checkpoint de sons ignorado (modelo/segmentos diferentes): %s", path
        )
        return []
    saved = data.get("results")
    if not isinstance(saved, list) or len(saved) > len(indices):
        return []
    return [item if isinstance(item, dict) else _empty_result()
            for item in saved]


def _format_eta(seconds: float) -> str:
    seconds = max(0.0, seconds)
    minutes, secs = divmod(int(round(seconds)), 60)
    hours, minutes = divmod(minutes, 60)
    if hours:
        return f"{hours}h{minutes:02d}m"
    if minutes:
        return f"{minutes}m{secs:02d}s"
    return f"{secs}s"


# Pistas textuais para segmentos curtos e para quando o Ollama não devolve
# voice_effects. São deliberadamente específicas: "o telefone tocou" é um
# efeito sonoro, mas "ao telefone" é uma alteração à voz do falante.
_EFFECT_HINTS = (
    ("echo", re.compile(
        r"\b(eco\w{0,4}|echo\w*)\b", re.IGNORECASE)),
    ("reverb", re.compile(
        r"\b(reverb\w*|reverber\w*|caverna|gruta)\b", re.IGNORECASE)),
    ("telephone", re.compile(
        r"\b(ao telefone|pelo telefone|do outro lado da linha|"
        r"chamada telef[oó]nica|voz ao telefone|telefonema)\b",
        re.IGNORECASE)),
    ("robot", re.compile(
        r"\b(voz (?:de )?rob[oô]|voz rob[oó]tica|voz met[aá]lica|"
        r"android[ea]?|voz sint[eé]tica|"
        r"(?:sou|fala|falo|parece) (?:como )?(?:um )?rob[oô])\b",
        re.IGNORECASE)),
    ("radio", re.compile(
        r"\b(voz (?:de |no )?r[aá]dio|pelo r[aá]dio|"
        r"transmiss[aã]o de r[aá]dio|comunicador)\b", re.IGNORECASE)),
    ("megaphone", re.compile(
        r"\b(voz (?:de |no )?megafone|(?:pelo|ao|atrav[eé]s do) megafone|"
        r"altifalante|alto-falante)\b",
        re.IGNORECASE)),
    ("chorus", re.compile(
        r"\b(vozes em coro|em coro|v[aá]rias vozes|vozes sobrepostas|"
        r"vozes duplicadas)\b", re.IGNORECASE)),
    ("flanger", re.compile(
        r"\b(efeito flanger|voz flanger|voz psicad[eé]lica)\b",
        re.IGNORECASE)),
    ("tremolo", re.compile(
        r"\b(voz a tremer|voz tr[eé]mula|voz tremula|voz tr[eê]mula|"
        r"voz inst[aá]vel)\b", re.IGNORECASE)),
    ("underwater", re.compile(
        r"\b(debaixo de [aá]gua|voz submersa|voz abafada|fundo do mar)\b",
        re.IGNORECASE)),
    ("deep", re.compile(
        r"\b(voz grave|voz grossa|voz demon[ií]aca|voz de dem[oó]nio|"
        r"voz cavernosa|voz de monstro)\b", re.IGNORECASE)),
    ("chipmunk", re.compile(
        r"\b(voz aguda|voz esgani[cç]ada|voz de esquilo|"
        r"voz de h[eé]lio)\b", re.IGNORECASE)),
)


def voice_effect_hints(text: str, character_id: str | None = None) -> list[dict]:
    """Efeitos de voz sugeridos por pistas explícitas no texto.

    Para o narrador não sugere nada: o narrador nunca leva efeitos de voz.
    """
    found = []
    for effect, pattern in _EFFECT_HINTS:
        if is_effect_blocked(effect, character_id):
            continue
        if not pattern.search(text or ""):
            continue
        found.append({
            "effect": effect,
            "label_pt": effect_label(effect),
            "intensity": 0.45,
            "description_pt": f"{effect_label(effect)} sugerido pelo texto",
        })
    return found


def _has_voice_effect_hint(text: str) -> bool:
    """Há alguma pista explícita de efeito de voz neste texto?"""
    return bool(voice_effect_hints(text))


SOUND_PROMPT_TEMPLATE = """Analisa este trecho de texto narrativo e identifica TODOS os eventos sonoros implícitos ou explícitos.

SONS DISPONÍVEIS (usa APENAS estes nomes; não inventes outros):
{available_sfx}

EFEITOS DE VOZ DISPONÍVEIS (usa APENAS estes nomes; alteram a própria voz,
não são ficheiros de som):
{available_voice_effects}

ESTILOS DE MÚSICA DISPONÍVEIS (usa APENAS um destes):
{available_music}

TEXTO:
\"\"\"{text}\"\"\"

Para cada evento sonoro indica:
- "sound": nome curto do som em inglês (ex: "rain", "door_knock", "thunder", "footsteps", "crowd", "fire_crackle")
- "duration": duração estimada em segundos (0.5 a 10.0) conforme a intensidade narrativa
- "volume": -20 a 0 dB (0 = forte, -20 = suave/fundo)
- "position": "before" (antes da fala), "during" (em paralelo) ou "after" (depois)
- "trigger": a palavra (ou duas) do TEXTO em que o som começa, copiada exatamente como aparece (ex.: "disparou" para um tiro, "bateu" para uma porta, "trovejou" para um trovão). Para ambiências sem ação (chuva, café) usa "".
- Sons de VOZ (scream, crying, laughter, shouting): escolhe a variante de quem grita/ri/chora, copiando o sujeito do texto — scream_woman para uma mulher, scream_man para um homem, scream_child para uma criança. Sem indicação no texto, usa o nome genérico (scream).
- "description_pt": breve descrição em português do que se ouve

Usa também efeitos na voz quando o texto os sugere. Exemplos:
- alguém a falar ao telefone → telephone
- voz robótica, androide ou metálica → robot
- voz de rádio, broadcast ou comunicador → radio
- voz amplificada por megafone → megaphone
- voz que ecoa numa caverna → echo ou reverb
- várias vozes ao mesmo tempo → chorus
- voz psicadélica ou ondulada → flanger
- voz a tremer → tremolo
- voz debaixo de água ou abafada → underwater
- voz muito grave ou de monstro → deep
- voz aguda, de esquilo ou hélio → chipmunk

Formato:
- "voice_effects": lista de objetos com "effect" (um nome da lista acima),
  "intensity" (0.1 a 1.0) e "description_pt"

Inclui também música de fundo se o tom emocional justificar:
- "music": estilo em inglês (ex: "dramatic", "tense", "romantic", "sad", "happy", "mystery", "peaceful")
- "music_volume": -30 a -10 dB
- "music_duration": duração em segundos (5 a 30)

REGRAS IMPORTANTES:
- Usa apenas nomes da lista de sons acima. Se não houver um som adequado, NÃO inventes: omite o evento.
- Não uses sons para fala, pensamento, emoção ou movimentos sem som (ex: "voice", "speech", "thought", "frustration", "embrace").
- Não uses "silence" como efeito; o silêncio já existe nas pausas da narração.
- Música só quando o tom emocional justificar; usa um dos estilos listados.
- Sê criterioso: menos é mais. Se não houver sons relevantes, retorna listas vazias.

Responde APENAS com JSON neste formato:
{{
  "sounds": [
    {{"sound": "rain", "duration": 3.0, "volume": -8, "position": "during", "trigger": "", "description_pt": "Chuva intensa de fundo"}},
    {{"sound": "gunshot", "duration": 1.5, "volume": -3, "position": "during", "trigger": "disparou", "description_pt": "Tiro seco no momento do disparo"}}
  ],
  "voice_effects": [
    {{"effect": "telephone", "intensity": 0.5, "description_pt": "Voz ao telefone"}},
    {{"effect": "echo", "intensity": 0.45, "description_pt": "A voz ecoa na gruta"}}
  ],
  "music": {{"music": "tense", "music_volume": -20, "music_duration": 15.0}}
}}"""


async def analyze_sounds_for_segment(
    ollama_url: str, model_name: str, text: str, emotion: str,
    num_ctx: int | None = None, character_id: str | None = None,
) -> dict:
    """
    Chama o Ollama para detetar sons, efeitos de voz e música no segmento.
    Retorna dict com 'sounds', 'voice_effects' e 'music'.

    Com ``character_id`` do narrador os efeitos de voz são descartados; os
    sons e a música ficam.
    """
    available_sfx = _available_sfx()
    prompt = SOUND_PROMPT_TEMPLATE.format(
        text=text[:1500],
        available_sfx=", ".join(available_sfx),
        available_voice_effects=effect_prompt_options(),
        available_music=", ".join(_available_music()),
    )

    json_schema = {
        "type": "object",
        "properties": {
            "sounds": {"type": "array"},
            "voice_effects": {"type": "array"},
            "music": {"type": "object"}
        },
        "required": ["sounds"]
    }

    try:
        # requests.post é síncrono: sem to_thread bloqueava o event loop e
        # atrasava o botão Parar durante o pedido ao Ollama.
        data = await asyncio.to_thread(
            _request_json, ollama_url, model_name, prompt, json_schema, num_ctx
        )
        return _normalize_result(data, text, available_sfx, character_id)

    except Exception as e:
        logger.warning(f"Erro ao analisar sons: {e}")
        # Mesmo sem Ollama, pistas explícitas no texto ("a voz ecoou", "ao
        # telefone", "voz robótica") não devem perder o efeito — exceto no
        # narrador, que nunca leva efeitos de voz.
        return _empty_result(text, character_id)


SOUND_BATCH_PROMPT_TEMPLATE = """Analisa cada um dos {count} trechos de texto narrativo e identifica TODOS os eventos sonoros implícitos ou explícitos de cada trecho.

SONS DISPONÍVEIS (usa APENAS estes nomes; não inventes outros):
{available_sfx}

EFEITOS DE VOZ DISPONÍVEIS (altera a própria voz; não são ficheiros de som):
{available_voice_effects}

ESTILOS DE MÚSICA DISPONÍVEIS (usa APENAS um destes):
{available_music}

TREXOS A ANALISAR (JSON, o campo "text" é o texto do trecho):
{segments}

REGRAS (aplicam-se a cada trecho, individualmente):
- Responde com um objeto por trecho, com o mesmo "idx" que recebeste.
- "sounds": lista de objetos com "sound" (um nome da lista acima), "duration" (0.5 a 10.0 s), "volume" (-20 a 0 dB), "position" ("before", "during" ou "after"), "trigger" (a palavra do trecho em que o som começa, copiada como aparece; "" para ambiências sem ação) e "description_pt".
- Se um trecho não tiver sons relevantes, devolve "sounds": [].
- Usa apenas nomes das listas acima. Se não houver som adequado, NÃO inventes: omite.
- Não uses sons para fala, pensamento, emoção ou movimentos sem som (ex: "voice", "speech", "thought", "frustration", "embrace").
- Não uses "silence"; o silêncio já existe nas pausas da narração.
- "voice_effects": efeitos sugeridos pelo texto (telefone → telephone, voz robótica → robot, rádio → radio, megafone → megaphone, eco/caverna → echo ou reverb, várias vozes → chorus, voz a tremer → tremolo, debaixo de água → underwater, voz grave → deep, voz aguda → chipmunk). Cada um com "effect", "intensity" (0.1 a 1.0) e "description_pt".
- "music": só quando o tom emocional justificar, com "music" (estilo da lista), "music_volume" (-30 a -10 dB) e "music_duration" (5 a 30 s); caso contrário null.
- Sê criterioso: menos é mais.

Responde APENAS com JSON neste formato:
{{"results": [
  {{"idx": 0, "sounds": [{{"sound": "gunshot", "duration": 1.5, "volume": -4, "position": "during", "trigger": "disparou", "description_pt": "Tiro seco no momento do disparo"}}], "voice_effects": [], "music": null}},
  {{"idx": 1, "sounds": [], "voice_effects": [{{"effect": "telephone", "intensity": 0.5, "description_pt": "Voz ao telefone"}}], "music": null}}
]}}"""


async def analyze_sounds_chunk(
    ollama_url: str, model_name: str,
    items: list[tuple[int, str, str]], num_ctx: int | None = None,
) -> dict[int, dict]:
    """Analisa vários segmentos num só pedido.

    `items` é [(índice, texto, emoção)]. Devolve {índice: resultado} apenas
    para os trechos que o modelo devolveu; o chamador trata dos em falta.
    """
    available_sfx = _available_sfx()
    payload = [
        {"idx": idx, "emotion": emotion or "neutral",
         "text": str(text or "")[:_BATCH_TEXT_CHARS]}
        for idx, text, emotion in items
    ]
    prompt = SOUND_BATCH_PROMPT_TEMPLATE.format(
        count=len(items),
        available_sfx=", ".join(available_sfx),
        available_voice_effects=effect_prompt_options(),
        available_music=", ".join(_available_music()),
        segments=json.dumps(payload, ensure_ascii=False, indent=2),
    )
    schema = {
        "type": "object",
        "properties": {"results": {"type": "array"}},
        "required": ["results"],
    }
    data = await asyncio.to_thread(
        _request_json, ollama_url, model_name, prompt, schema, num_ctx, 300
    )

    texts = {idx: text for idx, text, _emotion in items}
    found: dict[int, dict] = {}
    for raw in (data.get("results") or []):
        if not isinstance(raw, dict):
            continue
        try:
            idx = int(raw.get("idx"))
        except (TypeError, ValueError):
            continue
        if idx not in texts:
            continue
        found[idx] = _normalize_result(raw, texts[idx], available_sfx)
    return found


async def analyze_sounds_batch(
    ollama_url: str, model_name: str,
    segments: list, progress_fn=None, num_ctx: int | None = None,
    batch_size: int = DEFAULT_BATCH_SIZE,
    checkpoint_path: str | Path | None = None,
    log_fn=None,
    should_stop=None,
    keep_checkpoint: bool = False,
) -> list[dict]:
    """
    Analisa sons para todos os segmentos narrativos (narrador + emoções).

    O narrador pode ter efeitos sonoros e música, mas nunca efeitos de voz:
    esses são removidos dos resultados dos segmentos do narrador.

    Devolve uma lista paralela a `segments`. Os segmentos são agrupados em
    lotes para saturar a GPU, o progresso é escrito no log com ETA, e cada
    `_CHECKPOINT_EVERY` resultados é gravado um checkpoint atómico. Se a
    análise for interrompida (`should_stop`), o checkpoint permite retomar sem
    repetir o trabalho já feito.
    """
    total_segments = len(segments)
    char_ids = {
        i: (str(seg.get("character_id") or "narrator")
            if isinstance(seg, dict) else "narrator")
        for i, seg in enumerate(segments)
    }
    indices = [i for i, seg in enumerate(segments) if _worth_analyzing(seg)]
    results: list[dict] = [_empty_result() for _ in range(total_segments)]
    # Frases curtas não vão ao Ollama, mas as que têm uma ação conhecida
    # recebem o som localmente (ex.: «João bateu a porta com força.»).
    worth = set(indices)
    for i, seg in enumerate(segments):
        if i not in worth and isinstance(seg, dict):
            results[i] = _local_short_result(seg)
    total = len(indices)
    if not total:
        if progress_fn:
            progress_fn(1.0, "Sem segmentos para analisar sons.")
        return results

    path = Path(checkpoint_path) if checkpoint_path else None
    saved = _load_checkpoint(path, model_name, total_segments, indices)
    for pos, item in enumerate(saved):
        idx = indices[pos]
        results[idx] = _strip_character_effects(item, char_ids.get(idx, "narrator"))
    done = len(saved)
    if saved and log_fn:
        log_fn(f"↩️ A retomar análise de sons: {done}/{total} já analisados.")

    size = max(1, int(batch_size or DEFAULT_BATCH_SIZE))
    started = time.monotonic()
    last_log = started
    unsaved = 0
    stopped = False

    def save_checkpoint(done_count: int) -> None:
        if path is None:
            return
        payload = {
            "version": 1,
            "model": model_name,
            "total": total_segments,
            "indices": indices,
            "results": [results[i] for i in indices[:done_count]],
        }
        try:
            _write_checkpoint(path, payload)
        except Exception as exc:
            logger.warning("Não foi possível gravar o checkpoint de sons: %s", exc)

    def report(force: bool = False) -> None:
        nonlocal last_log
        if progress_fn:
            fraction = done / total
            progress_fn(fraction, f"A analisar sons: {done}/{total}")
        now = time.monotonic()
        if not force and (now - last_log) < _LOG_EVERY_S:
            return
        last_log = now
        elapsed = max(0.001, now - started)
        processed = done - len(saved)
        if processed > 0:
            eta = elapsed / processed * (total - done)
            text = f"🔊 Sons: {done}/{total} ({done * 100 // total}%) • ETA {_format_eta(eta)}"
        else:
            text = f"🔊 Sons: {done}/{total}"
        if log_fn:
            log_fn(text)

    report(force=True)

    while done < total:
        if should_stop is not None and should_stop():
            stopped = True
            break

        chunk = indices[done:done + size]
        items = [
            (idx, str(segments[idx].get("text") or ""),
             str(segments[idx].get("emotion") or "neutral"))
            for idx in chunk
        ]
        if len(items) == 1:
            # Um segmento mantém o prompt original: o lote só compensa a partir
            # de dois, e a qualidade do prompt individual é a de referência.
            idx, text, emotion = items[0]
            found = {idx: await analyze_sounds_for_segment(
                ollama_url, model_name, text, emotion, num_ctx=num_ctx,
                character_id=char_ids.get(idx, "narrator"),
            )}
        else:
            try:
                found = await analyze_sounds_chunk(
                    ollama_url, model_name, items, num_ctx=num_ctx
                )
            except Exception as exc:
                logger.warning(
                    "Lote de sons falhou (segmentos %s-%s): %s",
                    chunk[0], chunk[-1], exc,
                )
                found = {}

        for idx, text, emotion in items:
            result = found.get(idx)
            if result is None:
                # O modelo pode saltar trechos ou devolver JSON inválido:
                # repete só esse segmento, em vez de o deixar sem sons.
                result = await analyze_sounds_for_segment(
                    ollama_url, model_name, text, emotion, num_ctx=num_ctx,
                    character_id=char_ids.get(idx, "narrator"),
                )
            results[idx] = _strip_character_effects(
                result, char_ids.get(idx, "narrator")
            )

        done += len(chunk)
        unsaved += len(chunk)
        if unsaved >= _CHECKPOINT_EVERY:
            save_checkpoint(done)
            unsaved = 0
        report()

    if stopped:
        save_checkpoint(done)
        if log_fn:
            log_fn(
                f"⏸️ Análise de sons interrompida em {done}/{total}. "
                "O progresso ficou guardado e será retomado no próximo arranque."
            )
        raise SoundAnalysisStopped(done, total)

    # O chamador pode querer manter o checkpoint até a análise estar gravada no
    # .analysis.json (se essa gravação falhar, não se perdem horas de trabalho).
    if path is not None:
        if keep_checkpoint:
            # Estado completo à espera de ser gravado no .analysis.json.
            save_checkpoint(done)
        elif path.exists():
            try:
                path.unlink()
            except OSError:
                pass
    report(force=True)
    if progress_fn:
        progress_fn(1.0, "Análise de sons concluída.")
    return results


# ─── Validação ────────────────────────────────────────────────────────────────

def _validate_sounds(raw: list, allowed: list[str] | None = None,
                     text: str = "") -> list:
    allowed_set = {
        str(item).strip().lower().replace(" ", "_")
        for item in (allowed if allowed is not None else _ALLOWED_SFX)
    }
    result = []
    for s in raw:
        if not isinstance(s, dict):
            continue
        name = str(s.get("sound", "")).strip().lower().replace(" ", "_")
        if name not in allowed_set:
            # O modelo às vezes inventa "voice_jonah" ou "frustration";
            # não vale a pena tentar adivinhar um ficheiro para isso.
            continue
        position = str(s.get("position", "during")).strip().lower()
        if position not in ("before", "during", "after"):
            position = "during"
        # A palavra que marca a ação decide o instante do efeito dentro da
        # frase ("disparou", "bateu", "trovejou"). O modelo copia-a do texto;
        # se inventar uma palavra que não está lá, ou não devolver nenhuma,
        # procura-se pelas palavras de ação do som.
        trigger = trigger_for(text, name, str(s.get("trigger") or ""))
        # Um grito de mulher não toca o mesmo ficheiro de um grito de homem ou
        # de criança: o sujeito da frase decide a variante ("uma mulher
        # gritou" → scream_woman). Sem quem no texto, fica o som pedido.
        if trigger:
            genero, faixa = actor_hint(text, trigger)
            name = voice_variant(name, genero, faixa)
        item = {
            "sound":          name,
            "duration":       float(s.get("duration", 2.0)),
            "volume":         int(s.get("volume", -10)),
            "position":       position,
            "description_pt": str(s.get("description_pt", "")),
        }
        if trigger:
            item["trigger"] = trigger
            # Só "during" usa o gatilho como instante: "before" acaba quando a
            # voz começa e "after" entra quando ela acaba.
            offset = (trigger_offset_seconds(text, trigger)
                      if position == "during" else None)
            if offset is not None:
                item["offset_ms"] = int(round(offset * 1000))
        result.append(item)
    return [s for s in result if s["sound"]]


def _validate_music(raw) -> dict | None:
    if not isinstance(raw, dict) or not raw.get("music"):
        return None
    return {
        "music":          str(raw.get("music", "dramatic")),
        "music_volume":   int(raw.get("music_volume", -20)),
        "music_duration": float(raw.get("music_duration", 10.0)),
    }
