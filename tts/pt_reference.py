# tts/pt_reference.py
# ─── Referência de sotaque PT-PT ──────────────────────────────────────────────
#
# O Qwen3-TTS só tem um token de língua `portuguese` e, em modo de clonagem, o
# `instruct` é ignorado: o sotaque vem todo da âncora (ver o comentário em
# TTSEngine.clone_with_emotion). As âncoras normais são geradas por VoiceDesign
# a partir de uma descrição, por isso herdam o português do modelo — que na
# prática sai do Brasil, como o utilizador ouviu.
#
# Este módulo dá a volta: um WAV de fala PT-PT real (um só falante, 8-20 s)
# passa a ser a referência de todas as vozes. O narrador clona-o directamente e
# cada personagem recebe uma cópia deslocada em pitch (determinística, para a
# mesma personagem soar sempre igual e bater no cache).
#
# Criar a referência:
#   python tools/pt_pt_referencia.py --wav minha_gravacao.wav
#   python tools/pt_pt_referencia.py --voz-windows            (voz pt-PT instalada)
#   python tools/pt_pt_referencia.py --listar                 (mostra as opções)

from __future__ import annotations

import hashlib
import shutil
import subprocess
from pathlib import Path

from config import settings
from core.subprocess_utils import no_window_kwargs


def reference_path() -> Path | None:
    """Caminho da referência PT-PT, se estiver ativa e existir em disco."""
    if not getattr(settings, "TTS_PT_REFERENCE", False):
        return None
    raw = getattr(settings, "PT_PT_REFERENCE_WAV", None)
    if not raw:
        return None
    path = Path(raw)
    if not path.is_file() or path.stat().st_size < 4096:
        return None
    return path


def is_active() -> bool:
    return reference_path() is not None


def character_shift(cid: str, description: str = "", gender: str = "") -> float:
    """Deslocamento de pitch (semitons) para diferenciar uma personagem.

    Mesma matemática de XTTSEngine._fallback_shift: o resultado depende só do
    nome e do género, por isso é estável entre execuções (e o cache continua a
    bater). Sem a referência PT-PT, o XTTS já aplica este deslocamento; aqui é
    para o Qwen, que não tem âncoras próprias quando a referência está ativa.
    """
    from core.voice_profile import FEMININE, MASCULINE, character_gender

    seed = int(hashlib.md5(cid.encode("utf-8")).hexdigest()[:6], 16) / 0xFFFFFF
    resolved = character_gender(
        {"description": description, "gender": gender, "name": cid}, cid
    )
    if resolved == FEMININE:
        return round(4.5 + seed * 1.5, 2)
    if resolved == MASCULINE:
        return round(-1.5 - seed * 1.5, 2)
    return round((2.0 + seed) * (1 if seed >= 0.5 else -1), 2)


def shifted_copy(src: Path | str, dest: Path | str, semitones: float,
                 log_fn=None) -> bool:
    """Copia `src` para `dest` com o pitch deslocado (ffmpeg, 24 kHz PCM)."""
    log = log_fn or (lambda *_: None)
    origem, destino = Path(src), Path(dest)
    if abs(semitones) < 0.05:
        try:
            destino.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(origem, destino)
            return True
        except OSError as exc:
            log(f"   ❌ Não foi possível copiar a referência PT-PT: {exc}")
            return False
    try:
        sr = int(subprocess.run(
            ["ffprobe", "-v", "error", "-select_streams", "a:0",
             "-show_entries", "stream=sample_rate",
             "-of", "default=nw=1:nk=1", str(origem)],
            capture_output=True, text=True, timeout=30,
            **no_window_kwargs(),
        ).stdout.strip() or 24000)
    except Exception:
        sr = 24000
    factor = 2 ** (semitones / 12.0)
    destino.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
        "-i", str(origem),
        "-af", (f"asetrate={sr}*{factor:.6f},aresample={sr},"
                f"atempo={1 / factor:.6f}"),
        "-ar", str(sr), "-c:a", "pcm_s16le", str(destino),
    ]
    try:
        subprocess.run(cmd, capture_output=True, check=True, timeout=120, **no_window_kwargs())
        return destino.is_file() and destino.stat().st_size > 4096
    except Exception as exc:
        dest_dict = getattr(exc, "stderr", b"")
        detail = (dest_dict or b"").decode(errors="replace")[-160:]
        log(f"   ❌ Deslocamento da referência PT-PT falhou: {detail or exc}")
        destino.unlink(missing_ok=True)
        return False
