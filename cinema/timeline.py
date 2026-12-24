# cinema/timeline.py
# ─── Matriz temporal do modo Cinema ──────────────────────────────────────────
#
# O Ollama devolve eventos POR SEGMENTO. Misturar música dentro de cada
# segmento fazia a música recomeçar/cortar em cada fronteira — o audiolivro
# ficava com "música que vai e vem".
#
# Aqui os eventos são convertidos numa única linha temporal absoluta:
#   * cada segmento tem start/end reais (incluindo a pausa que o segue);
#   * a música é um LEITO CONTÍNUO: cada cue continua (com loop do ficheiro)
#     até ao cue seguinte, cobrindo o livro do primeiro ao último instante; o
#     estilo só muda quando a análise o indica. "silence" é a única indicação
#     que pára a música; sem cues nenhuns usa-se CINEMA_MUSIC_DEFAULT_STYLE;
#   * mudanças de estilo/faixa fazem crossfade em vez de corte seco;
#   * os SFX ficam com start/end absolutos, incluindo before/during/after.
#
# `CINEMA_MUSIC_CONTINUOUS = False` repõe o comportamento antigo (só há música
# onde há cues e nas pontes até CINEMA_MUSIC_BRIDGE_S).
#
# O resultado é JSON-serializável e é aplicado uma única vez no exportador M4B,
# depois de todas as durações de voz serem conhecidas.

from __future__ import annotations

import json
import logging
import math
import os
import struct
from datetime import datetime
from pathlib import Path

from core.subprocess_utils import no_window_kwargs
from config.settings import (
    CINEMA_MUSIC_BRIDGE_S,
    CINEMA_MUSIC_CONTINUOUS,
    CINEMA_MUSIC_CROSSFADE_S,
    CINEMA_MUSIC_DEFAULT_STYLE,
    CINEMA_MUSIC_FADE_S,
    CINEMA_MUSIC_MIN_SPAN_S,
    CINEMA_MUSIC_SILENCE_CUES,
    CINEMA_MUSIC_VOL,
    CINEMA_SFX_AMBIENCE_FADE_IN_S,
    CINEMA_SFX_AMBIENCE_FADE_OUT_S,
    CINEMA_SFX_DEFAULT_DURATION,
    CINEMA_SFX_FADE_IN_S,
    CINEMA_SFX_FADE_OUT_S,
    TTS_PACE_MAX,
    TTS_PACE_MIN,
)
from cinema.sound_downloader import is_downloadable
from cinema.sound_triggers import (
    actor_hint, cue_offset_seconds, legacy_trigger_offset_seconds,
    trigger_for, voice_variant,
)

logger = logging.getLogger(__name__)

TIMELINE_VERSION = 2

# Ambiências contínuas: podem durar minutos e entrar/sair sem chamar a atenção.
# Impactos (trovão, porta, tiro) mantêm um fade curto para não perderem a
# energia e, ao mesmo tempo, não estalarem no altifalante.
_SUSTAINED_SFX_TOKENS = frozenset({
    "rain", "wind", "sea", "ocean", "waves", "river", "stream", "water",
    "fire", "crackle", "storm", "forest", "birds", "leaves", "snow",
    "crowd", "traffic", "market", "cafe", "subway", "night", "ticking",
    "clock", "ambience", "ambient", "engine", "machinery", "drone",
})

# Limites da duração pedida pela análise. O modelo pode devolver valores
# absurdos (0 s ou 900 s), por isso a duração é clampada antes de escalar.
_SFX_MIN_S = 0.1
_SFX_MAX_S = 30.0
# Teto do offset manual do painel: um efeito não pode ser empurrado para lá do
# fim do áudio que existe, e 60 s já cobre qualquer fala longa a 0.5x. É
# público porque os dois painéis limitam o campo de offset a este valor.
SFX_OFFSET_MAX_S = 60.0
# Teto depois de escalar pela velocidade da narração: a 0.5x um som de 30 s
# ocupa 60 s da linha temporal.
_SFX_MAX_SCALED_S = 60.0


# ─────────────────────────────────────────────────────────────────────────────
# Medição de áudio
# ─────────────────────────────────────────────────────────────────────────────
def wav_header_duration(path: str | Path) -> float:
    """Duração de um WAV lida diretamente do cabeçalho RIFF (0.0 se não for WAV).

    Ler 40 bytes do cabeçalho é ~30x mais rápido do que abrir o áudio com o
    libsndfile. O painel de sons mede um ficheiro de voz por segmento (milhares
    num livro completo) para mostrar os instantes, e a esse ritmo a diferença
    entre 0,15 ms e 5 ms decide se a janela congela ou não.
    """
    try:
        with open(path, "rb") as handle:
            header = handle.read(12)
            if len(header) < 12 or header[:4] != b"RIFF" or header[8:12] != b"WAVE":
                return 0.0
            byte_rate = 0
            data_bytes = 0
            while True:
                chunk = handle.read(8)
                if len(chunk) < 8:
                    break
                chunk_id, size = chunk[:4], struct.unpack("<I", chunk[4:8])[0]
                if chunk_id == b"fmt ":
                    fmt = handle.read(min(size, 16))
                    if len(fmt) >= 12:
                        byte_rate = struct.unpack("<I", fmt[8:12])[0]
                    if size > len(fmt):
                        handle.seek(size - len(fmt), 1)
                    if size % 2:      # os chunks são alinhados a 2 bytes
                        handle.seek(1, 1)
                    continue
                if chunk_id == b"data":
                    data_bytes = size
                    break
                if size <= 0 or size > 64 * 1024 * 1024:
                    break             # tamanho impossível: desistir e medir à parte
                # Qualquer outro chunk (LIST, fact, bext...) é saltado.
                handle.seek(size + (size % 2), 1)
    except (OSError, struct.error, ValueError):
        return 0.0
    if byte_rate <= 0 or data_bytes <= 0 or data_bytes == 0xFFFFFFFF:
        return 0.0
    return data_bytes / float(byte_rate)


def audio_duration(path: str | Path) -> float:
    """Duração em segundos de um WAV/MP3; 0.0 se não for possível medir."""
    if str(path).lower().endswith(".wav"):
        seconds = wav_header_duration(path)
        if seconds > 0:
            return seconds

    try:
        import soundfile as sf
        info = sf.info(str(path))
        if info.samplerate and info.frames:
            return max(0.0, float(info.frames) / float(info.samplerate))
    except Exception:
        pass

    try:
        import subprocess
        out = subprocess.run(
            ["ffprobe", "-v", "error", "-show_entries", "format=duration",
             "-of", "default=nw=1:nk=1", str(path)],
            capture_output=True, text=True, timeout=20,
            **no_window_kwargs(),
        )
        return max(0.0, float((out.stdout or "0").strip()))
    except Exception:
        return 0.0


# ─────────────────────────────────────────────────────────────────────────────
# Normalização dos dois formatos de eventos existentes
# ─────────────────────────────────────────────────────────────────────────────
def _sfx_items(event: dict) -> list[dict]:
    if not isinstance(event, dict):
        return []
    items = event.get("sounds")
    if items is None:
        items = event.get("sfx")
    if not isinstance(items, list):
        return []
    return [item for item in items if isinstance(item, dict)]


def _music_item(event: dict) -> dict | None:
    """Cue de música do evento, nos dois formatos que já existiram.

    As análises atuais escrevem `{"music": {"music": "sad", …}}`; versões
    antigas escreviam só o nome (`{"music": "sad"}`). Aceitar as duas evita
    que uma análise antiga fique sem música nenhuma.
    """
    if not isinstance(event, dict):
        return None
    music = event.get("music")
    if isinstance(music, str):
        name = music.strip()
        return {"music": name} if name else None
    if isinstance(music, dict):
        name = music.get("music") or music.get("sound")
        if name:
            return music
    return None


# Cues que mandam calar a música em vez de mudar de faixa.
_SILENCE_CUES = frozenset(
    str(value).strip().lower().replace("-", "_").replace(" ", "_")
    for value in CINEMA_MUSIC_SILENCE_CUES
)


def is_music_silence(name: str) -> bool:
    """True quando o cue é uma indicação explícita de silêncio (`silence`)."""
    key = str(name or "").strip().lower().replace("-", "_").replace(" ", "_")
    return key in _SILENCE_CUES


def _music_name(item: dict) -> str:
    return str(item.get("music") or item.get("sound") or "").strip()


def _music_volume(item: dict) -> float:
    try:
        return float(item.get("music_volume", item.get("volume_db", -18)))
    except (TypeError, ValueError):
        return -18.0


def _sfx_name(item: dict) -> str:
    return str(item.get("sound") or item.get("name") or "").strip()


def _sfx_duration(item: dict) -> float:
    try:
        value = float(item.get("duration", item.get("duration_s",
                                                    CINEMA_SFX_DEFAULT_DURATION)))
    except (TypeError, ValueError):
        value = CINEMA_SFX_DEFAULT_DURATION
    return max(_SFX_MIN_S, min(_SFX_MAX_S, value))


def sfx_duration_seconds(item: dict) -> float:
    """Duração pedida pelo item, já clampada como o cue final vai ficar."""
    if not isinstance(item, dict):
        return CINEMA_SFX_DEFAULT_DURATION
    return _sfx_duration(item)


def _sfx_volume(item: dict) -> float:
    try:
        return float(item.get("volume", item.get("volume_db", -10)))
    except (TypeError, ValueError):
        return -10.0


def _sfx_position(item: dict) -> str:
    position = str(item.get("position", "during")).lower()
    return position if position in ("before", "during", "after") else "during"


def sfx_offset_seconds(item: dict) -> float:
    """Offset do item em segundos de texto natural (0.0 se não houver).

    A análise escreve `offset_ms`; o painel escreve os dois campos com
    `set_sfx_offset`. Quando só um existe, é ele que manda.
    """
    if not isinstance(item, dict):
        return 0.0
    try:
        if item.get("offset_ms") is not None:
            return max(0.0, float(item["offset_ms"]) / 1000.0)
        return max(0.0, float(item.get("offset_s", 0.0) or 0.0))
    except (TypeError, ValueError):
        return 0.0


def set_sfx_offset(item: dict, seconds: float) -> dict:
    """Grava o offset em `offset_s` E `offset_ms`, sempre em sincronia.

    A timeline prefere `offset_ms` (formato da análise), pelo que gravar
    apenas `offset_s` deixaria um `offset_ms: 0` antigo a anular o valor que o
    utilizador acabou de escrever. Escrever os dois mantém a leitura correta
    aconteça ela por que campo for.
    """
    if not isinstance(item, dict):
        return item
    try:
        value = float(seconds)
    except (TypeError, ValueError):
        value = 0.0
    if not math.isfinite(value) or value < 0:
        value = 0.0
    value = round(min(value, SFX_OFFSET_MAX_S), 3)
    item["offset_s"] = value
    item["offset_ms"] = int(round(value * 1000))
    return item


def backfill_sfx_offsets(segments: list, events: list) -> int:
    """Coloca os efeitos na palavra certa em análises sem instante gravado.

    A análise antiga guardava o som e a posição, mas nenhum offset: todos os
    cues "during" caíam no início do segmento. Aqui o instante é derivado do
    texto — do gatilho gravado (``trigger``) ou, se não houver, da palavra de
    ação que o som nomeia (``cinema/sound_triggers.py``) — e escrito nos dois
    campos de offset, para o painel mostrar exatamente o que o M4B vai tocar.

    Só toca em cues sem offset nenhum ou com o offset automático do cálculo
    antigo (início do gatilho): esse é reconhecido por coincidir com
    ``legacy_trigger_offset_seconds`` e passa a usar o fim do gatilho + margem.
    Um valor escolhido no painel nunca é substituído, o que torna a função
    idempotente. Devolve quantos cues foram colocados ou corrigidos.
    """
    colocados = 0
    for index, event in enumerate(events or []):
        if not isinstance(event, dict):
            continue
        segment = segments[index] if 0 <= index < len(segments or []) else {}
        text = str(segment.get("text") or "")
        if not text:
            continue
        for item in _sfx_items(event):
            if _sfx_position(item) != "during":
                continue
            if "offset_ms" in item or "offset_s" in item:
                gatilho = trigger_for(
                    text, _sfx_name(item), str(item.get("trigger") or "")
                )
                antigo = (legacy_trigger_offset_seconds(text, gatilho)
                          if gatilho else None)
                if antigo is None or abs(sfx_offset_seconds(item) - antigo) > 0.002:
                    continue          # valor manual: nunca se substitui
            offset = cue_offset_seconds(text, item)
            if offset is None:
                continue
            set_sfx_offset(item, offset)
            colocados += 1
    return colocados


def apply_voice_variants(segments: list, events: list) -> int:
    """Troca o som de voz genérico pela variante de quem o faz.

    Uma análise antiga guardou ``scream`` para toda a gente: um homem adulto a
    gritar tocava o ficheiro genérico (que no catálogo é uma criança de quatro
    anos a gritar). Aqui o sujeito da frase decide — ``scream_woman``,
    ``scream_man``, ``scream_child`` — sem repetir a análise.

    Se o ficheiro da variante ainda não existir, ``SoundDB.find_effect`` toca o
    genérico: o efeito degrada, nunca desaparece. Devolve quantos cues mudaram.
    """
    mudados = 0
    for index, event in enumerate(events or []):
        if not isinstance(event, dict):
            continue
        segment = segments[index] if 0 <= index < len(segments or []) else {}
        text = str(segment.get("text") or "")
        if not text:
            continue
        for item in _sfx_items(event):
            nome = _sfx_name(item)
            if not nome:
                continue
            gatilho = str(item.get("trigger") or "").strip()
            if not gatilho:
                gatilho = trigger_for(text, nome)
            if not gatilho:
                # Sem a palavra da ação não há sujeito a quem atribuir a voz:
                # fica o som genérico em vez de uma variante adivinhada.
                continue
            genero, faixa = actor_hint(text, gatilho)
            variante = voice_variant(nome, genero, faixa)
            if variante and variante != nome:
                item["sound"] = variante
                mudados += 1
    return mudados


def is_sustained_sfx(name: str) -> bool:
    """True para ambiências contínuas (chuva, vento, mar, fogo...)."""
    tokens = {
        token for token in
        str(name or "").lower().replace("-", " ").replace("_", " ").split()
        if token
    }
    return bool(tokens & _SUSTAINED_SFX_TOKENS)


def _sfx_fades(name: str, duration: float) -> tuple[float, float]:
    """Fade de entrada/saída adequado ao tipo de efeito.

    Ambiências longas ganham um fade de segundos; impactos ficam com um
    anti-clique curto. Em ambos os casos o fade nunca come mais de 40% do som.
    """
    if is_sustained_sfx(name):
        fade_in, fade_out = CINEMA_SFX_AMBIENCE_FADE_IN_S, CINEMA_SFX_AMBIENCE_FADE_OUT_S
    else:
        fade_in, fade_out = CINEMA_SFX_FADE_IN_S, CINEMA_SFX_FADE_OUT_S
    limit = max(0.0, duration) * 0.4
    return round(min(fade_in, limit), 3), round(min(fade_out, limit), 3)


def segment_time_scale(segment, narration_speed: float = 1.0) -> float:
    """Fator entre o tempo natural (pace 1.0) e o tempo do áudio gerado.

    A voz é sintetizada a `pace` (ritmo pedido pela análise para aquele
    segmento) × `narration_speed` (slider "Velocidade Global"), e é o produto
    dos dois que o motor aplica — `atempo` no Qwen, o parâmetro `speed` no
    Kokoro/XTTS — sempre clampado a TTS_PACE_MIN..TTS_PACE_MAX. A esse ritmo,
    um instante `t` do texto analisado cai em `t / pace_efetivo` no áudio
    final: a 0.8x tudo o que acontece dentro do segmento passa a acontecer
    mais tarde e dura mais tempo.

    É este fator que os cues de som têm de seguir para continuarem a cair nas
    mesmas palavras quando o utilizador muda a velocidade.
    """
    try:
        pace = float((segment or {}).get("pace", 1.0))
    except (TypeError, ValueError):
        pace = 1.0
    if not math.isfinite(pace) or pace <= 0:
        pace = 1.0
    try:
        speed = float(narration_speed)
    except (TypeError, ValueError):
        speed = 1.0
    if not math.isfinite(speed) or speed <= 0:
        speed = 1.0
    effective = max(TTS_PACE_MIN, min(TTS_PACE_MAX, pace * speed))
    return 1.0 / effective


def _source_seconds(path: str, cache: dict[str, float]) -> float:
    """Duração do ficheiro do som (0.0 se não houver ou não for medível)."""
    if not path:
        return 0.0
    if path not in cache:
        cache[path] = audio_duration(path)
    return cache[path]


def scaled_sfx_duration(base: float, scale: float, name: str,
                        source_seconds: float) -> tuple[float, bool]:
    """Duração do cue (e se o ficheiro tem de ser repetido) a esta velocidade.

    A duração acompanha o ritmo da narração: a 0.8x um trovão de 2 s passa a
    ocupar 2,5 s. Nunca fica, porém, com mais silêncio do que som — o que o
    ficheiro tiver a menos é resolvido de duas formas:

    * **ambiências contínuas** (chuva, vento, mar, fogo) repetem o ficheiro
      até encher a janela (`loop=True`, o exportador usa `-stream_loop -1`);
    * **impactos** (trovão, porta, tiro) ficam limitados ao áudio que existe,
      para o fade de saída cair sobre som real em vez de sobre silêncio.

    `source_seconds` é a duração do ficheiro do som (0.0 se não houver).
    """
    duration = base * scale
    duration = max(_SFX_MIN_S, min(_SFX_MAX_SCALED_S, duration))
    source = float(source_seconds or 0.0)
    if source <= 0 or duration <= source + 0.01:
        return duration, False
    if is_sustained_sfx(name):
        return duration, True
    return round(source, 3), False


def cue_timing(window: dict, *, position: str, offset_s: float, duration: float,
               scale: float, source_seconds: float = 0.0,
               name: str = "") -> dict:
    """Onde é que um cue de som cai dentro da janela do seu segmento.

    Regra única, usada pelo exportador (via `build_cinema_timeline`) e pelo
    painel de sons: assim o instante mostrado na interface é o mesmo que o M4B
    vai ter. Devolve o instante absoluto (`start`), a duração final, se o
    ficheiro é repetido e o desvio em relação ao início da fala
    (`in_voice`, negativo quando o efeito entra antes de a voz começar).
    """
    voice_start = float(window.get("voice_start", window.get("start", 0.0)))
    voice_end = float(window.get("voice_end", voice_start))
    try:
        offset_value = max(0.0, min(float(offset_s or 0.0), SFX_OFFSET_MAX_S))
    except (TypeError, ValueError):
        offset_value = 0.0
    seconds, loop = scaled_sfx_duration(duration, scale, name, source_seconds)

    if position == "before":
        start = max(0.0, voice_start - seconds)
    elif position == "after":
        start = voice_end
    else:
        # O offset vem da análise em segundos do texto a pace 1.0; a esta
        # velocidade a mesma palavra está mais tarde (ou mais cedo).
        start = voice_start + offset_value * scale
    start = max(0.0, start)
    return {
        "start": round(start, 3),
        "duration": round(seconds, 3),
        "end": round(start + seconds, 3),
        "loop": loop,
        "in_voice": round(start - voice_start, 3),
        "scale": round(float(scale), 4),
    }


# ─────────────────────────────────────────────────────────────────────────────
# Construção da timeline
# ─────────────────────────────────────────────────────────────────────────────
def build_cinema_timeline(
    segments: list,
    sound_events: list,
    audio_entries: list[dict],
    *,
    music_bridge_s: float | None = None,
    music_crossfade_s: float | None = None,
    music_fade_s: float | None = None,
    music_min_span_s: float | None = None,
    music_continuous: bool | None = None,
    music_default_style: str | None = None,
    sfx_resolver=None,
    music_resolver=None,
    log_fn=None,
    narration_speed: float = 1.0,
) -> dict:
    """Converte eventos por segmento numa matriz temporal absoluta.

    `audio_entries` é a sequência que vai para o M4B, por ordem de reprodução:
        {"path": ..., "segment_index": i, "kind": "voice"|"pause"}
    A duração é medida a partir do ficheiro. Segmentos que falharam e não
    entraram na sequência ficam automaticamente fora da timeline.

    `narration_speed` é a velocidade global usada na geração (slider). A voz já
    chega aqui esticada — as janelas são medidas dos WAV reais — mas os cues de
    som vêm da análise em tempo natural, pelo que são multiplicados por
    `segment_time_scale` para continuarem alinhados com as palavras ditas.

    `music_continuous` (omissão: `CINEMA_MUSIC_CONTINUOUS`) enche as lacunas
    entre cues com a faixa que já estava a tocar: o leito musical cobre o livro
    todo e o estilo só muda quando a análise o indica. `silence` interrompe-o
    de propósito. Sem cues nenhuns, usa-se `music_default_style` (omissão:
    `CINEMA_MUSIC_DEFAULT_STYLE`).
    """
    log = log_fn or logger.info
    bridge = _positive_float(music_bridge_s, CINEMA_MUSIC_BRIDGE_S)
    crossfade = _positive_float(music_crossfade_s, CINEMA_MUSIC_CROSSFADE_S)
    default_fade = _positive_float(music_fade_s, CINEMA_MUSIC_FADE_S)
    min_span = _positive_float(music_min_span_s, CINEMA_MUSIC_MIN_SPAN_S)
    continuous = (CINEMA_MUSIC_CONTINUOUS if music_continuous is None
                  else bool(music_continuous))
    fallback_style = str(
        music_default_style
        if music_default_style is not None else CINEMA_MUSIC_DEFAULT_STYLE
    ).strip()

    if sfx_resolver is None or music_resolver is None:
        try:
            from cinema.sound_db import get_db
            db = get_db()
            sfx_resolver = sfx_resolver or getattr(db, "find_effect", db.find)
            music_resolver = music_resolver or getattr(db, "find_music", db.find)
        except Exception as exc:
            logger.debug("SoundDB indisponível para a timeline: %s", exc)
            sfx_resolver = sfx_resolver or (lambda _name: None)
            music_resolver = music_resolver or (lambda _name: None)

    # 1. Posições absolutas da sequência de áudio.
    playhead = 0.0
    playback = []
    for entry in audio_entries or []:
        if not isinstance(entry, dict):
            continue
        path = str(entry.get("path") or "")
        if not path:
            continue
        try:
            seg_index = int(entry.get("segment_index", -1))
        except (TypeError, ValueError):
            seg_index = -1
        duration = entry.get("duration")
        try:
            duration = float(duration)
        except (TypeError, ValueError):
            duration = audio_duration(path)
        if not math.isfinite(duration) or duration <= 0:
            continue
        start = playhead
        playhead += duration
        playback.append({
            "path": path,
            "segment_index": seg_index,
            "kind": str(entry.get("kind") or "voice"),
            "start": start,
            "end": playhead,
            "duration": duration,
        })

    total_seconds = playhead
    by_segment: dict[int, list[dict]] = {}
    for entry in playback:
        by_segment.setdefault(entry["segment_index"], []).append(entry)

    # 2. Intervalo de cada segmento na linha temporal.
    timeline_segments = []
    segment_windows = {}
    for index, seg in enumerate(segments or []):
        entries = by_segment.get(index, [])
        if not entries:
            continue
        voice = next((e for e in entries if e["kind"] == "voice"), None)
        start = entries[0]["start"]
        end = entries[-1]["end"]
        window = {
            "index": index,
            "start": round(start, 3),
            "end": round(end, 3),
            "voice_start": round(voice["start"], 3) if voice else round(start, 3),
            "voice_end": round(voice["end"], 3) if voice else round(start, 3),
            "has_voice": bool(voice),
            "text": str((seg or {}).get("text", ""))[:160],
        }
        segment_windows[index] = window
        timeline_segments.append(window)

    # 3. Música: um span por cue, leito contínuo, depois fusão/crossfade.
    music_candidates = []
    music_silences: list[float] = []
    missing_music = set()
    saw_music_cue = False
    used_default_style = False
    for index, event in enumerate(sound_events or []):
        window = segment_windows.get(index)
        item = _music_item(event)
        if window is None or item is None:
            continue
        name = _music_name(item)
        if not name:
            continue
        saw_music_cue = True
        if is_music_silence(name):
            # A análise pediu silêncio: o leito pára aqui e só recomeça no cue
            # seguinte (não é uma lacuna a preencher).
            music_silences.append(window["voice_start"])
            continue
        path = _safe_path(music_resolver(name))
        if not path:
            missing_music.add(name)
            # Sem ficheiro local não há nada para tocar: em vez de abrir um
            # buraco no leito, a faixa anterior continua até ao próximo cue
            # que exista. O cue fica registado em `missing_music`.
            continue
        music_candidates.append({
            "style": name,
            "path": path,
            "start": window["voice_start"],
            "end": max(window["end"], window["voice_start"] + 0.1),
            "volume_db": _music_volume(item),
            "_weight": max(0.1, window["end"] - window["start"]),
        })

    if continuous and total_seconds > 0:
        if music_candidates:
            music_candidates = _fill_music_gaps(
                music_candidates, music_silences, total_seconds,
            )
        elif not saw_music_cue and fallback_style:
            # O livro inteiro sem um cue de música: um leito do estilo por
            # omissão é melhor do que um livro mudo, mas nunca substitui uma
            # indicação da análise (só entra aqui, com zero cues).
            path = _safe_path(music_resolver(fallback_style))
            if path:
                music_candidates = [{
                    "style": fallback_style,
                    "path": path,
                    "start": 0.0,
                    "end": total_seconds,
                    "volume_db": CINEMA_MUSIC_VOL,
                    "_weight": max(0.1, total_seconds),
                }]
                used_default_style = True
                log(f"🎵 Sem cues de música: leito contínuo "
                    f"'{fallback_style}' em todo o livro.")
            else:
                missing_music.add(fallback_style)
                log(f"⚠️ Sem cues de música e sem ficheiro para o estilo "
                    f"por omissão ('{fallback_style}') — livro sem música.")

    music = _merge_music_spans(
        music_candidates, total_seconds, bridge, crossfade, default_fade, min_span
    )

    # 4. SFX com posições absolutas, seguindo a velocidade da narração.
    sfx = []
    missing_sfx = set()
    source_cache: dict[str, float] = {}
    all_segments = segments or []
    for index, event in enumerate(sound_events or []):
        window = segment_windows.get(index)
        if window is None:
            continue
        segment = all_segments[index] if 0 <= index < len(all_segments) else {}
        scale = segment_time_scale(segment, narration_speed)
        cue_index = 0
        for item in _sfx_items(event):
            name = _sfx_name(item)
            if not name or not is_downloadable(name, "sfx"):
                # Análises antigas ainda têm "voice_jonah", "silence", etc.
                # Não são efeitos reproduzíveis; ignorar evita poluir a
                # timeline e a lista de downloads.
                continue
            path = _safe_path(sfx_resolver(name))
            if not path:
                missing_sfx.add(name)
            position = _sfx_position(item)
            offset_s = sfx_offset_seconds(item)
            if not offset_s and "offset_ms" not in item and "offset_s" not in item:
                # Análise sem instante gravado: o gatilho no texto decide onde
                # o efeito entra, para não tocar antes de a frase começar.
                offset_s = (cue_offset_seconds(str(segment.get("text") or ""),
                                               item) or 0.0)
            timing = cue_timing(
                window,
                position=position,
                offset_s=offset_s,
                duration=_sfx_duration(item),
                scale=scale,
                source_seconds=_source_seconds(path, source_cache),
                name=name,
            )
            duration = timing["duration"]
            fade_in, fade_out = _sfx_fades(name, duration)
            sfx.append({
                "sound": name,
                "path": path,
                "start": timing["start"],
                "duration": timing["duration"],
                "end": timing["end"],
                # Desvio em relação ao início da fala: é isto que o painel
                # mostra para o utilizador ver se o efeito cai na palavra.
                "voice_offset": timing["in_voice"],
                "volume_db": _sfx_volume(item),
                "fade_in_s": fade_in,
                "fade_out_s": fade_out,
                "sustained": is_sustained_sfx(name),
                "position": position,
                "segment": index,
                "cue": cue_index,
                "time_scale": timing["scale"],
                "loop": timing["loop"],
            })
            cue_index += 1

    sfx.sort(key=lambda item: (item["start"], item["sound"]))
    tail_seconds = max(
        [item["end"] for item in sfx if math.isfinite(item["end"])] or [0.0]
    )
    timeline_seconds = max(total_seconds, tail_seconds)
    # Cobertura conta só o que tem ficheiro: um span sem áudio é silêncio na
    # mesma, e já é reportado em `missing_music`.
    played_music = [span for span in music if span.get("path")]
    music_seconds = _union_seconds(played_music)
    silence_seconds = (max(0.0, total_seconds - music_seconds)
                       if total_seconds > 0 else 0.0)

    timeline = {
        "version": TIMELINE_VERSION,
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "narration_speed": round(_positive_float(narration_speed, 1.0), 3),
        "total_seconds": round(total_seconds, 3),
        "timeline_seconds": round(timeline_seconds, 3),
        "segments": timeline_segments,
        "music": music,
        "sfx": sfx,
        "stats": {
            "segments": len(timeline_segments),
            "music_spans": len(music),
            "music_seconds": round(music_seconds, 3),
            "music_coverage": round(
                min(1.0, music_seconds / total_seconds), 4
            ) if total_seconds > 0 else 0.0,
            "music_silence_seconds": round(silence_seconds, 3),
            "music_continuous": continuous,
            "music_default_style": fallback_style if used_default_style else "",
            "sfx": len(sfx),
            "missing_music": sorted(missing_music),
            "missing_sfx": sorted(missing_sfx),
        },
    }

    if music:
        stats = timeline["stats"]
        log(f"🎵 Timeline: {len(music)} trecho(s) de música "
            f"({stats['music_seconds'] / 60:.1f} min, "
            f"{stats['music_coverage'] * 100:.0f}% do livro).")
        if stats["music_silence_seconds"] > 0.5:
            log(f"🔇 {stats['music_silence_seconds'] / 60:.1f} min sem música "
                "(indicação de silêncio ou início antes do primeiro cue).")
    if sfx:
        log(f"🔊 Timeline: {len(sfx)} efeito(s) com posição absoluta.")
    if missing_sfx or missing_music:
        log(f"⚠️ Sem ficheiro local: {len(missing_sfx)} efeito(s), "
            f"{len(missing_music)} estilo(s) de música.")
    return timeline


def _fill_music_gaps(
    spans: list[dict], barriers: list[float], total_seconds: float,
) -> list[dict]:
    """Estende cada cue até ao seguinte: o leito musical nunca pára.

    A faixa que está a tocar continua até ao próximo cue (no exportador o
    ficheiro repete com `-stream_loop`, por isso uma faixa curta enche vários
    minutos) e o estilo só muda quando a análise o indica. O primeiro cue
    recua até ao início do livro, para a música existir desde a primeira
    palavra.

    `barriers` são os instantes com indicação explícita de silêncio: cortam o
    leito ali em vez de o prolongarem. Devolve a lista ordenada.
    """
    if not spans or total_seconds <= 0:
        return spans

    ordered = sorted(spans, key=lambda span: (span["start"], span["end"]))
    stops = sorted(stop for stop in barriers if math.isfinite(stop))

    for index, span in enumerate(ordered):
        ceiling = total_seconds
        for stop in stops:
            if stop > span["start"] + 0.001:
                ceiling = min(ceiling, stop)
                break
        limit = (ordered[index + 1]["start"]
                 if index + 1 < len(ordered) else total_seconds)
        limit = min(limit, ceiling, total_seconds)
        if limit > span["start"]:
            span["end"] = min(max(span["end"], limit), ceiling)

    # Um cue de silêncio entre dois trechos não pode ser "cosido" pela ponte
    # de `_merge_music_spans` (a mesma faixa dos dois lados voltaria a tocar
    # por cima do silêncio pedido). Marca-se o trecho para não ser fundido
    # com o anterior.
    for index in range(1, len(ordered)):
        previous_end = ordered[index - 1]["end"]
        start = ordered[index]["start"]
        if any(previous_end - 0.001 <= stop <= start + 0.001 for stop in stops):
            ordered[index]["_break_before"] = True

    # Só recua ao segundo zero se nada mandou calar antes do primeiro cue.
    if not any(stop <= ordered[0]["start"] + 0.001 for stop in stops):
        ordered[0]["start"] = 0.0
    return ordered


def _union_seconds(spans: list[dict]) -> float:
    """Duração efetivamente coberta por música (sem contar overlaps)."""
    total = 0.0
    current_start = None
    current_end = None
    for span in sorted(spans, key=lambda item: item["start"]):
        start = float(span["start"])
        end = float(span["end"])
        if current_start is None:
            current_start, current_end = start, end
        elif start <= current_end:
            current_end = max(current_end, end)
        else:
            total += max(0.0, current_end - current_start)
            current_start, current_end = start, end
    if current_start is not None:
        total += max(0.0, current_end - current_start)
    return total


def _positive_float(value, fallback: float) -> float:
    try:
        value = float(value)
    except (TypeError, ValueError):
        return fallback
    return value if math.isfinite(value) and value > 0 else fallback


def _safe_path(value) -> str:
    if not value:
        return ""
    try:
        path = Path(value)
        return str(path) if path.is_file() else ""
    except (TypeError, ValueError, OSError):
        return ""


def _merge_music_spans(
    spans: list[dict], total_seconds: float, bridge: float,
    crossfade: float, fade: float, min_span: float,
) -> list[dict]:
    """Funde a mesma faixa e faz crossfade entre faixas diferentes."""
    if not spans:
        return []

    spans = sorted(spans, key=lambda span: (span["start"], span["end"]))
    merged: list[dict] = []

    for span in spans:
        span = dict(span)
        break_before = bool(span.pop("_break_before", False))
        if not merged:
            merged.append(span)
            continue

        current = merged[-1]
        gap = span["start"] - current["end"]

        # `_break_before` vem de um cue de silêncio: o leito parou ali de
        # propósito e não pode ser fundido com o trecho anterior.
        if break_before or gap > bridge:
            merged.append(span)
            continue

        same_track = (
            span["style"].casefold() == current["style"].casefold()
            and span["path"] == current["path"]
        )
        if same_track:
            current["end"] = max(current["end"], span["end"])
            current["volume_db"] = _merge_volume(
                current["volume_db"], current["_weight"],
                span["volume_db"], span["_weight"],
            )
            current["_weight"] += span["_weight"]
            continue

        # Faixa/estilo diferente: mantém a música antiga até ao novo cue e
        # sobrepõe `crossfade` segundos para a transição não ser um corte.
        # O overlap nunca pode comer mais de 90% de nenhum dos trechos — é
        # esta a duração que o exportador usa no `acrossfade`, pelo que a
        # timeline e o filtro ficam com exatamente o mesmo valor.
        current_duration = max(0.0, current["end"] - current["start"])
        span_duration = max(0.0, span["end"] - span["start"])
        overlap = min(
            crossfade, max(0.2, span["start"]),
            current_duration * 0.9, span_duration * 0.9,
        )
        overlap = max(0.02, overlap)
        span["start"] = max(0.0, span["start"] - overlap / 2)
        current["end"] = min(
            total_seconds, max(current["end"], span["start"] + overlap)
        ) if total_seconds > 0 else max(current["end"], span["start"] + overlap)
        current["_fade_out"] = overlap
        span["_fade_in"] = overlap
        merged.append(span)

    result = []
    for index, span in enumerate(merged):
        if span["end"] <= span["start"]:
            continue
        start = max(0.0, min(span["start"], total_seconds or span["start"]))
        end = max(start, min(span["end"], total_seconds or span["end"]))
        duration = end - start
        if duration < min_span:
            # Um blip de menos de 2 s só se ouve como um clique; se estiver
            # entre dois trechos, o bridge já o teria absorvido.
            continue

        prev_end = 0.0
        for previous in reversed(result):
            prev_end = previous["end"]
            break
        next_start = timeline_next_start(merged, index)
        fade_in = span.get("_fade_in") or (
            crossfade if start < prev_end else fade
        )
        fade_out = span.get("_fade_out") or (
            crossfade if next_start is not None and next_start < end else fade
        )
        fade_in = max(0.02, min(float(fade_in), duration * 0.45))
        fade_out = max(0.02, min(float(fade_out), duration * 0.45))

        result.append({
            "style": span["style"],
            "path": span["path"],
            "start": round(start, 3),
            "end": round(end, 3),
            "duration": round(duration, 3),
            "volume_db": round(float(span["volume_db"]), 2),
            "fade_in_s": round(fade_in, 3),
            "fade_out_s": round(fade_out, 3),
        })
    return result


def timeline_next_start(spans: list[dict], index: int) -> float | None:
    if index + 1 < len(spans):
        return spans[index + 1]["start"]
    return None


def _merge_volume(a_db: float, a_weight: float,
                  b_db: float, b_weight: float) -> float:
    """Média de energia (não de dB) ponderada pela duração."""
    try:
        a = 10.0 ** (float(a_db) / 20.0)
        b = 10.0 ** (float(b_db) / 20.0)
        weight = max(0.0, float(a_weight)) + max(0.0, float(b_weight))
        if weight <= 0:
            return float(a_db)
        rms = math.sqrt(
            (a * a * max(0.0, float(a_weight))
             + b * b * max(0.0, float(b_weight))) / weight
        )
        return 20.0 * math.log10(max(rms, 1e-9))
    except (TypeError, ValueError, OverflowError):
        return float(a_db)


# ─────────────────────────────────────────────────────────────────────────────
# Persistência e resumo
# ─────────────────────────────────────────────────────────────────────────────
def save_timeline(timeline: dict, path: str | Path) -> str | None:
    """Guarda a matriz em JSON de forma atómica. Devolve o caminho ou None."""
    path = Path(path)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".tmp")
        with open(tmp, "w", encoding="utf-8") as handle:
            json.dump(timeline, handle, ensure_ascii=False, indent=2)
        os.replace(tmp, path)
        return str(path)
    except (OSError, TypeError, ValueError) as exc:
        logger.warning("Timeline não guardada em %s: %s", path, exc)
        return None


def summarize_timeline(timeline: dict) -> str:
    """Resumo curto para o log/painel."""
    stats = (timeline or {}).get("stats", {})
    music_min = float(stats.get("music_seconds", 0) or 0) / 60.0
    missing = len(stats.get("missing_music", []) or []) + len(
        stats.get("missing_sfx", []) or []
    )
    coverage = stats.get("music_coverage")
    cobertura = ""
    if isinstance(coverage, (int, float)):
        cobertura = f", {float(coverage) * 100:.0f}% do livro"
    text = (
        f"🎬 Timeline: {stats.get('music_spans', 0)} trecho(s) de música "
        f"({music_min:.1f} min{cobertura}), {stats.get('sfx', 0)} efeito(s)"
    )
    if missing:
        text += f", {missing} som(ns) em falta"
    return text
