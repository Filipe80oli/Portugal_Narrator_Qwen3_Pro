# cinema/voice_effects.py
# ─── Biblioteca de efeitos aplicados à própria voz ───────────────────────────
#
# Um efeito como "telefone" ou "robô" não é um ficheiro de som para tocar em
# paralelo: é uma alteração à voz do falante. Este módulo converte os eventos
# do Ollama em filtros FFmpeg e aplica-os a uma cópia temporária do WAV do
# segmento, mantendo o cache de voz base limpo para futuras gerações.

from __future__ import annotations

import hashlib
import json
import logging
import os
import subprocess
from pathlib import Path

from core.subprocess_utils import no_window_kwargs

logger = logging.getLogger(__name__)

# Cada efeito tem um nome técnico estável (usado no JSON e nos ficheiros),
# uma etiqueta para a UI e uma descrição para o prompt do Ollama.
EFFECT_INFO = {
    "echo": {
        "label": "Eco",
        "prompt": "voz que ecoa num espaço grande, caverna, gruta ou vale",
        "aliases": (
            "eco", "ecoa", "ecoam", "ecoando", "ecoar", "ecoaram",
            "ecoava", "ecoavam", "ecoe", "ecoem", "ecos", "ecoou",
            "echoing",
        ),
    },
    "reverb": {
        "label": "Reverb",
        "prompt": "reverberação de uma sala, catedral, caverna ou pensamento",
        "aliases": (
            "reverberacao", "reverberação", "reverberation", "reverberar",
            "reverbera", "reverberam",
        ),
    },
    "telephone": {
        "label": "Telefone",
        "prompt": "voz ao telefone, do outro lado da linha, chamada telefónica",
        "aliases": (
            "telefone", "ao_telefone", "pelo_telefone", "voz_ao_telefone",
            "chamada", "chamada_telefonica", "chamada_telefónica",
            "telefonica", "telefónica", "phone", "phone_call",
            "telephone_call", "na_linha", "telefonema", "voz_telefone",
        ),
    },
    "radio": {
        "label": "Rádio",
        "prompt": "voz de rádio, transmissão, broadcast ou comunicador",
        "aliases": (
            "radio", "rádio", "voz_de_radio", "voz_de_rádio", "pelo_radio",
            "pelo_rádio", "broadcast", "transmissao", "transmissão",
            "radio_voice", "transmissao_de_radio", "transmissão_de_rádio",
            "comunicador",
        ),
    },
    "megaphone": {
        "label": "Megafone",
        "prompt": "voz amplificada por megafone, altifalante ou anúncio público",
        "aliases": (
            "megafone", "megaphone", "altifalante",            "alto_falante", "loudspeaker", "anuncio", "anúncio", "pelo_megafone",
            "voz_de_megafone", "voz_megafone",
        ),
    },
    "robot": {
        "label": "Robô",
        "prompt": "voz robótica, androide, sintética ou metálica",
        "aliases": (
            "robo", "robô", "robotico", "robótico", "robotica", "robótica",
            "robot_voice", "android", "androide", "voz_de_robo",
            "voz_de_robô", "voz_robotica", "voz_robótica", "voz_sintetica",
            "voz_sintética", "voz_robo", "voz_robô",
        ),
    },
    "chorus": {
        "label": "Coro",
        "prompt": "várias vozes em uníssono, coro, vozes sobrepostas ou duplicadas",
        "aliases": (
            "coro", "chorus", "vozes", "vozes_multiplas", "vozes_múltiplas",
            "multiplas_vozes", "múltiplas_vozes", "multi_voz", "multi_voice",
            "vozes_em_coro", "em_coro",
        ),
    },
    "flanger": {
        "label": "Flanger",
        "prompt": "efeito psicadélico, sonho, alucinação ou voz ondulada",
        "aliases": (
            "flanger", "flanging", "phaser", "phase", "psicodelico",
            "psicodélico", "voz_psicodelica", "voz_psicodélica",
        ),
    },
    "tremolo": {
        "label": "Tremolo",
        "prompt": "voz a tremer, trémula, instável ou com vibrato",
        "aliases": (
            "tremolo", "vibrato", "tremer", "tremulo", "trémulo",
            "voz_a_tremer", "voz_tremula", "voz_trémula",
        ),
    },
    "underwater": {
        "label": "Debaixo de água",
        "prompt": "voz submersa, debaixo de água, abafada ou no fundo do mar",
        "aliases": (
            "underwater", "debaixo_dagua", "debaixo_da_agua",
            "debaixo_da_água", "debaixo_de_agua", "debaixo_de_água",
            "submerso", "submersa", "abafado", "muffled",
            "voz_submersa", "voz_abafada",
        ),
    },
    "deep": {
        "label": "Voz grave",
        "prompt": "voz muito grave, grossa, demoníaca ou de monstro",
        "aliases": (
            "deep", "grave", "voz_grave", "voz_grossa", "grossa",
            "profunda", "demonio", "demónio", "demoniaco", "demoníaco",
            "demon", "pitched_down", "voz_cavernosa", "voz_demoniaca",
            "voz_demoníaca", "voz_de_monstro",
        ),
    },
    "chipmunk": {
        "label": "Voz aguda",
        "prompt": "voz aguda, esganiçada, de esquilo, hélio ou desenho animado",
        "aliases": (
            "chipmunk", "agudo", "voz_aguda", "aguda", "esquilo",
            "helium", "hélio", "helio", "high_pitch", "pitched_up",
            "voz_esganicada", "voz_esganiçada",
        ),
    },
}

VOICE_EFFECTS = tuple(EFFECT_INFO)
_VOICE_EFFECT_SET = set(VOICE_EFFECTS)
_DEFAULT_INTENSITY = 0.45
# Muda quando os filtros mudarem, para invalidar cópias antigas em cache.
_EFFECT_VERSION = "2"


def _normalize_alias(value: str) -> str:
    return str(value or "").strip().lower().replace("-", "_").replace(" ", "_")


# Os aliases também aceitam a forma escrita com espaços/hífenes: o
# normalize_effect() converte tudo para o formato com underscores.
_ALIASES = {
    _normalize_alias(alias): name
    for name, info in EFFECT_INFO.items()
    for alias in info["aliases"]
}
ALL_EFFECT_WORDS = frozenset(EFFECT_INFO) | frozenset(_ALIASES)


def normalize_effect(value) -> str:
    name = _normalize_alias(value)
    # Aceita variantes como "robot_effect" ou "voz_ao_telefone_effect".
    if name.endswith("_effect"):
        name = name[:-7]
    name = _ALIASES.get(name, name)
    return name if name in _VOICE_EFFECT_SET else ""


def is_narrator(character_id) -> bool:
    """True para o narrador (id vazio ou "narrator")."""
    return str(character_id or "").strip().lower() in ("", "narrator")


def is_effect_blocked(effect, character_id) -> bool:
    """True quando o efeito de voz não pode ser aplicado a esta personagem.

    O narrador nunca leva efeitos de voz (eco, reverb, telefone, robot...).
    Os efeitos sonoros (SFX) e a música não são efeitos de voz e ficam.
    ``character_id`` None significa "sem filtro" (chamadas antigas).
    """
    if character_id is None:
        return False
    return is_narrator(character_id) and normalize_effect(effect) in _VOICE_EFFECT_SET


def effect_label(value) -> str:
    """Etiqueta curta em português para a UI (ex.: telefone → Telefone)."""
    name = normalize_effect(value)
    if not name:
        return str(value or "").strip()
    return str(EFFECT_INFO[name]["label"])


def effect_prompt_options() -> str:
    """Lista legível para o prompt do Ollama, com nomes e descrições."""
    return "\n".join(
        f"- {name}: {info['label']} — {info['prompt']}"
        for name, info in EFFECT_INFO.items()
    )


def _intensity(value, fallback: float = _DEFAULT_INTENSITY) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return fallback
    return max(0.1, min(1.0, number))


def collect_effect_specs(event: dict, character_id: str | None = None) -> list[dict]:
    """Devolve os efeitos de voz pedidos por um evento de segmento.

    Aceita o campo novo ``voice_effects`` e, por compatibilidade, nomes de
    efeitos dentro de ``sounds`` (análises antigas ou edições manuais no
    painel). Nomes desconhecidos são ignorados.

    Com ``character_id``, os efeitos que essa personagem não pode ter são
    ignorados: o narrador nunca leva efeitos de voz.
    """
    if not isinstance(event, dict):
        return []

    specs: list[dict] = []
    seen: set[str] = set()

    def _add(raw) -> None:
        if isinstance(raw, dict):
            name = normalize_effect(
                raw.get("effect") or raw.get("name") or raw.get("sound")
            )
            level = _intensity(
                raw.get("intensity", raw.get("mix", _DEFAULT_INTENSITY))
            )
            description = str(raw.get("description_pt") or "")
        else:
            name = normalize_effect(raw)
            level = _DEFAULT_INTENSITY
            description = ""
        if not name or name in seen or is_effect_blocked(name, character_id):
            return
        seen.add(name)
        specs.append({
            "effect": name,
            "label_pt": effect_label(name),
            "intensity": round(level, 3),
            "description_pt": description,
        })

    raw_effects = event.get("voice_effects")
    if isinstance(raw_effects, dict):
        raw_effects = [raw_effects]
    if isinstance(raw_effects, list):
        for item in raw_effects:
            _add(item)

    # Compatibilidade: o Ollama antigo (ou o utilizador, ao editar o nome)
    # podia colocar "echo", "telephone" ou "robot" na lista de efeitos sonoros.
    for item in event.get("sounds") or []:
        if isinstance(item, dict):
            _add(item.get("sound") or item.get("name") or item.get("effect"))
        else:
            _add(item)

    return specs


def normalize_event(event: dict) -> dict:
    """Separa efeitos de voz dos efeitos sonoros num evento de segmento.

    Análises antigas podiam trazer ``{"sound": "echo"}`` ou
    ``{"sound": "telephone"}`` na lista de sons. Aqui esses itens passam para
    ``voice_effects`` e deixam de aparecer no painel como ficheiros em falta.
    Eventos já normalizados ficam inalterados.
    """
    if not isinstance(event, dict):
        return {"sounds": [], "voice_effects": [], "music": None}

    specs = collect_effect_specs(event)
    sounds = []
    for item in event.get("sounds") or []:
        if isinstance(item, dict):
            name = item.get("sound") or item.get("name") or item.get("effect")
        else:
            name = item
        if normalize_effect(name):
            continue
        sounds.append(item)

    normalized = dict(event)
    normalized["sounds"] = sounds
    normalized["voice_effects"] = specs
    return normalized


def strip_event_effects(event: dict, character_id=None) -> tuple[dict, int]:
    """Evento normalizado sem os efeitos de voz que a personagem não pode ter.

    O narrador nunca leva efeitos de voz: ``voice_effects`` fica vazio. Os
    efeitos sonoros (``sounds``) e a música ficam intactos. Devolve
    ``(evento, removidos)``; o evento original não é alterado.
    """
    normalized = normalize_event(event)
    if character_id is None:
        return normalized, 0
    effects = normalized.get("voice_effects") or []
    if not effects:
        return normalized, 0
    kept = [
        spec for spec in effects
        if not is_effect_blocked(
            spec.get("effect") if isinstance(spec, dict) else spec, character_id
        )
    ]
    removed = len(effects) - len(kept)
    if removed:
        normalized["voice_effects"] = kept
    return normalized, removed


def strip_events_effects(segments: list, events: list) -> tuple[list, int]:
    """Limpa os efeitos de voz proibidos de todos os eventos (listas paralelas).

    ``segments[i]`` é a personagem do evento ``i``. Sem segmento
    correspondente o evento não é filtrado (fica como está). Devolve
    ``(eventos_limpos, total_removidos)``.
    """
    cleaned: list[dict] = []
    total = 0
    segments = segments or []
    for index, event in enumerate(events or []):
        seg = segments[index] if 0 <= index < len(segments) else None
        cid = None
        if isinstance(seg, dict):
            cid = seg.get("character_id", "narrator")
        item, removed = strip_event_effects(event, cid)
        cleaned.append(item)
        total += removed
    return cleaned, total


def effect_signature(specs: list[dict]) -> str:
    payload = json.dumps(
        [
            _EFFECT_VERSION,
            sorted(
                (str(spec.get("effect")), round(float(spec.get("intensity", 0)), 3))
                for spec in specs
            ),
        ],
        ensure_ascii=False,
        separators=(",", ":"),
    )
    return hashlib.sha1(payload.encode("utf-8")).hexdigest()[:8]


def effect_path(source, specs: list[dict]) -> Path:
    """Caminho da cópia com efeito, ao lado do WAV base do segmento."""
    source = Path(source)
    names = "_".join(str(spec.get("effect")) for spec in specs)
    return source.with_name(
        f"{source.stem}_fx_{names}_{effect_signature(specs)}{source.suffix}"
    )


# ─── Filtros FFmpeg ─────────────────────────────────────────────────────────
# Cada construtor devolve uma lista de filtros sem o limitador final. O
# limitador é acrescentado uma única vez em build_filter_chain().

def _echo_filter(effect: str, intensity: float) -> str:
    decay = 0.15 + 0.45 * intensity
    if effect == "reverb":
        delays = "90|180|270"
        decays = f"{decay:.3f}|{decay * 0.62:.3f}|{decay * 0.38:.3f}"
    else:
        delays = "350|700"
        decays = f"{decay:.3f}|{decay * 0.55:.3f}"
    return f"aecho=0.8:0.9:{delays}:{decays}"


def _telephone_filters(intensity: float) -> list[str]:
    crush = 0.05 + 0.20 * intensity
    return [
        "highpass=f=300",
        "lowpass=f=3400",
        "acompressor=threshold=-18dB:ratio=4:attack=5:release=50:makeup=2",
        f"acrusher=bits=10:mix={crush:.3f}",
        f"volume={1.0 + 0.1 * intensity:.3f}",
    ]


def _radio_filters(intensity: float) -> list[str]:
    crush = 0.10 + 0.35 * intensity
    return [
        "highpass=f=500",
        "lowpass=f=3000",
        "acompressor=threshold=-20dB:ratio=6:attack=3:release=80:makeup=4",
        f"acrusher=bits=8:mix={crush:.3f}",
        f"volume={1.05 + 0.1 * intensity:.3f}",
    ]


def _megaphone_filters(intensity: float) -> list[str]:
    crush = 0.15 + 0.30 * intensity
    decay = 0.10 + 0.15 * intensity
    return [
        "highpass=f=600",
        "lowpass=f=2800",
        "acrusher=bits=8:mix={:.3f}".format(crush),
        "acompressor=threshold=-18dB:ratio=4:attack=4:release=60:makeup=4",
        f"aecho=0.8:0.7:60:{decay:.3f}",
        f"volume={1.3 + 0.3 * intensity:.3f}",
    ]


def _robot_filters(intensity: float) -> list[str]:
    # Ring modulation: mistura a voz com uma sinusóide de baixa frequência,
    # criando o timbre metálico típico de robô/androide.
    mix = 0.35 + 0.45 * intensity
    frequency = 45.0 + 25.0 * intensity
    return [
        f"aeval=val(0)*(1-{mix:.3f})+val(0)*sin(2*PI*{frequency:.2f}*t)*{mix:.3f}",
        "highpass=f=90",
        "lowpass=f=6500",
        "acompressor=threshold=-18dB:ratio=4:attack=5:release=50:makeup=2",
        f"volume={1.15 + 0.1 * intensity:.3f}",
    ]


def _chorus_filters(intensity: float) -> list[str]:
    in_gain = 0.5 + 0.2 * intensity
    out_gain = 0.7 + 0.2 * intensity
    return [
        f"chorus={in_gain:.3f}:{out_gain:.3f}:50|60:0.4|0.32:0.3|0.4:2|1.3",
    ]


def _flanger_filters(intensity: float) -> list[str]:
    depth = 1.5 + 2.5 * intensity
    regen = 0.1 + 0.5 * intensity
    speed = 0.2 + 0.8 * intensity
    return [
        f"flanger=delay=0:depth={depth:.3f}:regen={regen:.3f}:width=71:speed={speed:.3f}",
    ]


def _tremolo_filters(intensity: float) -> list[str]:
    frequency = 4.0 + 4.0 * intensity
    depth = 0.25 + 0.5 * intensity
    return [f"tremolo=f={frequency:.3f}:d={depth:.3f}"]


def _underwater_filters(intensity: float) -> list[str]:
    cutoff = int(round(900 - 500 * intensity))
    decay = 0.15 + 0.3 * intensity
    depth = 0.05 + 0.15 * intensity
    return [
        "highpass=f=80",
        f"lowpass=f={cutoff}",
        f"aecho=0.7:0.45:40:{decay:.3f}",
        f"tremolo=f=1.5:d={depth:.3f}",
        "volume=1.15",
    ]


def _deep_filters(intensity: float) -> list[str]:
    # 24 kHz é a taxa dos WAVs do projeto. asetrate baixa o pitch e atempo
    # repõe a duração original; a saída é reamostrada para 24 kHz no fim.
    factor = 0.80 + 0.10 * (1.0 - intensity)
    rate = int(round(24000 * factor))
    return [f"asetrate={rate}", f"atempo={1.0 / factor:.9f}"]


def _chipmunk_filters(intensity: float) -> list[str]:
    factor = 1.10 + 0.20 * intensity
    rate = int(round(24000 * factor))
    return [f"asetrate={rate}", f"atempo={1.0 / factor:.9f}"]


_FILTER_BUILDERS = {
    "telephone": _telephone_filters,
    "radio": _radio_filters,
    "megaphone": _megaphone_filters,
    "robot": _robot_filters,
    "chorus": _chorus_filters,
    "flanger": _flanger_filters,
    "tremolo": _tremolo_filters,
    "underwater": _underwater_filters,
    "deep": _deep_filters,
    "chipmunk": _chipmunk_filters,
}


def build_filter_chain(specs: list[dict]) -> str:
    filters: list[str] = []
    for spec in specs:
        effect = normalize_effect(spec.get("effect"))
        if not effect:
            continue
        level = _intensity(spec.get("intensity"))
        if effect in ("echo", "reverb"):
            filters.append(_echo_filter(effect, level))
        else:
            filters.extend(_FILTER_BUILDERS[effect](level))
    if not filters:
        return ""
    # Vários efeitos podem empurrar picos acima de 0 dBFS; o limitador evita
    # clipping sem alterar a duração.
    filters.append("alimiter=limit=0.95:level=false")
    return ",".join(filters)


def apply_voice_effects(source, destination, specs: list[dict],
                        log_fn=None) -> bool:
    """Aplica ``specs`` ao WAV ``source`` e escreve ``destination``.

    O ficheiro base nunca é alterado. Em caso de falha, devolve False e o
    chamador deve continuar com a voz sem efeito.
    """
    log = log_fn or logger.info
    source = Path(source)
    destination = Path(destination)
    if not specs or not source.is_file():
        return False

    filter_chain = build_filter_chain(specs)
    if not filter_chain:
        return False

    tmp = destination.with_suffix(destination.suffix + ".tmp.wav")
    try:
        destination.parent.mkdir(parents=True, exist_ok=True)
        result = subprocess.run(
            [
                "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
                "-i", str(source),
                "-af", filter_chain,
                "-ac", "1", "-ar", "24000", "-c:a", "pcm_s16le",
                str(tmp),
            ],
            capture_output=True, timeout=120,
            **no_window_kwargs(),
        )
        if result.returncode != 0:
            error = result.stderr.decode(errors="replace")[-180:]
            log(f"⚠️ Efeito de voz falhou ({source.name}): {error}")
            return False
        if not tmp.is_file() or tmp.stat().st_size < 512:
            log(f"⚠️ Efeito de voz não produziu áudio válido: {source.name}")
            return False
        os.replace(tmp, destination)
        return True
    except Exception as exc:
        log(f"⚠️ Efeito de voz falhou ({source.name}): {exc}")
        return False
    finally:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
