# cinema/mixer.py
# ─── Mixagem Cinema: voz + efeitos sonoros + música via FFmpeg ────────────────

import logging
import subprocess
from pathlib import Path

from config.settings import (
    CINEMA_VOICE_VOL, CINEMA_SFX_VOL, CINEMA_MUSIC_VOL,
    CINEMA_SFX_DEFAULT_DURATION, CINEMA_MUSIC_DEFAULT_DURATION,
    CINEMA_MUSIC_DUCKING, CINEMA_MUSIC_DUCK_THRESHOLD,
    CINEMA_MUSIC_DUCK_RATIO, CINEMA_MUSIC_DUCK_ATTACK_MS,
    CINEMA_MUSIC_DUCK_RELEASE_MS, CINEMA_MUSIC_DUCK_PAD_S,
)
from cinema.sound_db import get_db
from core.subprocess_utils import no_window_kwargs

logger = logging.getLogger(__name__)


def _resolve_effect(db, name: str):
    """Compatível com SoundDB antigo e com o novo find_effect."""
    finder = getattr(db, "find_effect", None)
    return finder(name) if finder else db.find(name)


def _resolve_music(db, name: str):
    """Prefere sounds/music; nunca devolve um efeito por fuzzy."""
    finder = getattr(db, "find_music", None)
    if finder:
        return finder(name)
    return db.find(f"music_{name}") or db.find(name)


def _probe_duration(path: str) -> float:
    """Duração em segundos via ffprobe (0.0 se falhar)."""
    try:
        out = subprocess.run(
            ["ffprobe", "-v", "error", "-show_entries", "format=duration",
             "-of", "default=nw=1:nk=1", str(path)],
            capture_output=True, text=True, timeout=30,
            **no_window_kwargs(),
        )
        return max(0.0, float((out.stdout or "0").strip()))
    except Exception:
        return 0.0


def mix_segment_with_sfx(
    voice_wav: str,
    sound_events: list,       # lista de dicts de sound_analyzer
    temp_dir: Path,
    seg_index: int,
    log_fn=None,
) -> str:
    """
    Mistura um segmento de voz com os efeitos sonoros detetados.
    Retorna o caminho do WAV mixado (ou o voice_wav original se sem sons).
    """
    log = log_fn or logger.info
    db = get_db()

    if not sound_events:
        return voice_wav

    # Filtrar sons encontrados na DB
    resolved = []
    for ev in sound_events:
        path = _resolve_effect(db, ev["sound"])
        if path:
            resolved.append({**ev, "path": str(path)})
        else:
            log(f"   ⚠️ Som não encontrado na DB: '{ev['sound']}'")

    if not resolved:
        return voice_wav

    out_path = str(temp_dir / f"seg_{seg_index:05d}_mix.wav")

    # A posição escolhida no painel (before/during/after) era lida mas ignorada
    # — os três valores produziam exatamente o mesmo mix. "after" passa a
    # atrasar o efeito até ao fim da voz com adelay.
    voice_duration = _probe_duration(voice_wav)

    # Construir comando ffmpeg com amix
    # Input 0: voz; Inputs 1..N: efeitos
    cmd = ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
           "-i", voice_wav]
    filter_parts = []
    sfx_labels   = []

    for j, ev in enumerate(resolved):
        pos      = str(ev.get("position", "during")).lower()
        duration = min(float(ev.get("duration", CINEMA_SFX_DEFAULT_DURATION)), 10.0)
        vol_db   = ev.get("volume", CINEMA_SFX_VOL)

        cmd += ["-i", ev["path"]]
        label = f"sfx{j}"
        chain = f"atrim=duration={duration},volume={vol_db}dB"
        if pos == "after" and voice_duration > 0:
            chain += f",adelay={int(voice_duration * 1000)}:all=1"
        filter_parts.append(f"[{j+1}:a]{chain}[{label}]")
        sfx_labels.append(f"[{label}]")

    # Mix final: voz + todos os SFX
    # normalize=0: o amix normaliza por omissão (divide por N), o que baixava
    # a voz ~6 dB só por existir um efeito. Os volumes em dB já são explícitos.
    n_inputs = 1 + len(sfx_labels)
    mix_inputs = "[0:a]" + "".join(sfx_labels)
    filter_parts.append(
        f"{mix_inputs}amix=inputs={n_inputs}:duration=longest:"
        f"dropout_transition=2:normalize=0[out]"
    )

    filter_complex = ";".join(filter_parts)
    cmd += ["-filter_complex", filter_complex, "-map", "[out]",
            "-c:a", "pcm_s16le", "-ar", "24000", out_path]

    result = subprocess.run(cmd, capture_output=True, **no_window_kwargs())
    if result.returncode != 0:
        err = result.stderr.decode(errors="replace")
        log(f"   ⚠️ FFmpeg SFX error: {err[-200:]}")
        return voice_wav  # fallback para voz limpa

    return out_path


def mix_music_under_segment(
    voice_wav: str,
    music_event: dict,
    temp_dir: Path,
    seg_index: int,
    log_fn=None,
) -> str:
    """
    Adiciona música de fundo sob um segmento de voz.
    Retorna o caminho do WAV resultante.
    """
    log = log_fn or logger.info
    db = get_db()

    music_key  = music_event.get("music", "")
    music_path = _resolve_music(db, music_key)

    if not music_path:
        log(f"   ⚠️ Música não encontrada na DB: '{music_key}'")
        return voice_wav

    vol_db   = music_event.get("music_volume", CINEMA_MUSIC_VOL)
    try:
        duration = max(0.1, float(
            music_event.get("music_duration", CINEMA_MUSIC_DEFAULT_DURATION)
        ))
    except (TypeError, ValueError):
        duration = CINEMA_MUSIC_DEFAULT_DURATION
    out_path = str(temp_dir / f"seg_{seg_index:05d}_music.wav")

    # BUG CORRIGIDO: aloop=size=44100 era um loop de 1,84s quando o áudio é
    # 24 kHz (44100 amostras), produzindo um "clique" repetitivo. Usar
    # -stream_loop -1 no input repete o ficheiro inteiro sem cortar amostras.
    # normalize=0 mantém o nível da voz.
    if CINEMA_MUSIC_DUCKING:
        # O compressor usa a voz como sidechain: a música baixa quando há
        # narração/diálogo e recupera nos silêncios. O apad no ramo lateral
        # evita que o sidechaincompress termine ao atingir o fim da voz (o
        # resultado ficaria com música cortada antes do fim do segmento).
        voice_duration = _probe_duration(voice_wav)
        if voice_duration > 0:
            pad_seconds = max(voice_duration, duration) + CINEMA_MUSIC_DUCK_PAD_S
            sidechain_pad = f"apad=whole_dur={pad_seconds:.3f}"
        else:
            # Sem ffprobe, o apad infinito é fechado pelo duration=first do
            # amix, que segue o comprimento da voz.
            sidechain_pad = "apad"
        filter_complex = (
            f"[1:a]volume={vol_db}dB,atrim=duration={duration}[music];"
            f"[0:a]asplit=2[voice][sc];"
            f"[sc]{sidechain_pad}[scp];"
            f"[music][scp]sidechaincompress="
            f"threshold={CINEMA_MUSIC_DUCK_THRESHOLD}:"
            f"ratio={CINEMA_MUSIC_DUCK_RATIO}:"
            f"attack={CINEMA_MUSIC_DUCK_ATTACK_MS}:"
            f"release={CINEMA_MUSIC_DUCK_RELEASE_MS}:makeup=1[ducked];"
            f"[voice][ducked]amix=inputs=2:duration=first:"
            f"dropout_transition=3:normalize=0[out]"
        )
    else:
        filter_complex = (
            f"[1:a]volume={vol_db}dB,atrim=duration={duration}[music];"
            f"[0:a][music]amix=inputs=2:duration=first:"
            f"dropout_transition=3:normalize=0[out]"
        )

    cmd = [
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
        "-i", voice_wav,
        "-stream_loop", "-1", "-i", str(music_path),
        "-filter_complex", filter_complex,
        "-map", "[out]",
        "-c:a", "pcm_s16le", "-ar", "24000",
        out_path
    ]

    result = subprocess.run(cmd, capture_output=True, **no_window_kwargs())
    if result.returncode != 0:
        err = result.stderr.decode(errors="replace")
        log(f"   ⚠️ FFmpeg Music error: {err[-200:]}")
        return voice_wav

    return out_path


def apply_cinema_mix(
    voice_wav: str,
    sound_data: dict,   # {"sounds": [...], "music": {...}|None}
    temp_dir: Path,
    seg_index: int,
    log_fn=None,
) -> str:
    """
    Pipeline completo de mixagem Cinema para um segmento:
    1. Mistura efeitos sonoros
    2. Adiciona música de fundo
    Retorna o caminho do WAV final.
    """
    current = voice_wav

    if sound_data.get("sounds"):
        current = mix_segment_with_sfx(
            current, sound_data["sounds"], temp_dir, seg_index, log_fn
        )

    if sound_data.get("music"):
        current = mix_music_under_segment(
            current, sound_data["music"], temp_dir, seg_index, log_fn
        )

    return current
