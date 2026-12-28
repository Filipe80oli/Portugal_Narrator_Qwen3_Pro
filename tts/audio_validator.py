# tts/audio_validator.py
# ─── Validação de qualidade de áudio gerado pelo TTS ─────────────────────────
#
# Deteta 4 falhas comuns dos modelos TTS:
#   1. Ficheiro vazio ou demasiado curto para o texto
#   2. Silêncio excessivo (modelo "alucinouu" silêncio)
#   3. Amplitude RMS fora do intervalo esperado (ruído / clipping)
#   4. Zero-Crossing Rate elevada (ruído branco, língua incompreensível)

import json
import logging
import os
from datetime import datetime
from pathlib import Path

import numpy as np
import soundfile as sf

from config.settings import (
    TTS_MIN_DURATION_RATIO,
    TTS_MAX_SILENCE_RATIO,
    TTS_MIN_RMS,
    TTS_MAX_RMS,
    TTS_MAX_ZCR,
    TTS_CHARS_PER_SECOND,
)

logger = logging.getLogger(__name__)

# Estados de qualidade usados no sidecar de cada segmento. Um WAV existir não
# prova que passou na validação: o estado fica gravado e a exportação relata
# os segmentos com aviso ou rejeitados.
QUALITY_VALIDATED = "validated"
QUALITY_WARNING = "warning"
QUALITY_REJECTED = "rejected"
_QUALITY_STATES = frozenset({
    QUALITY_VALIDATED, QUALITY_WARNING, QUALITY_REJECTED,
})

# Resultado da validação
class AudioQuality:
    __slots__ = ("ok", "reason", "rms", "zcr", "duration",
                 "silence_ratio", "expected_min_duration")

    def __init__(self, ok: bool, reason: str = "",
                 rms: float = 0.0, zcr: float = 0.0,
                 duration: float = 0.0, silence_ratio: float = 0.0,
                 expected_min: float = 0.0):
        self.ok                   = ok
        self.reason               = reason
        self.rms                  = rms
        self.zcr                  = zcr
        self.duration             = duration
        self.silence_ratio        = silence_ratio
        self.expected_min_duration = expected_min

    def __str__(self):
        if self.ok:
            return (f"OK  dur={self.duration:.2f}s  "
                    f"rms={self.rms:.4f}  zcr={self.zcr:.4f}  "
                    f"sil={self.silence_ratio:.2f}")
        return (f"FAIL [{self.reason}]  dur={self.duration:.2f}s  "
                f"rms={self.rms:.4f}  zcr={self.zcr:.4f}  "
                f"sil={self.silence_ratio:.2f}")


def validate_audio(wav_path: str, text: str) -> AudioQuality:
    path = Path(wav_path)
    
    # 1. Verificação de ficheiro vazio ou demasiado pequeno
    if not path.exists() or path.stat().st_size < 1024:
        return AudioQuality(False, "ficheiro_vazio_ou_ausente")
    
    try:
        audio, sr = sf.read(str(path), dtype='float32', always_2d=False)
    except Exception as e:
        return AudioQuality(False, f"erro_leitura:{e}")
        
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
        
    n_samples = len(audio)
    duration  = n_samples / sr
    
    # ── 1. Duração mínima (corrigida) ────────────────────────────────────────
    # Piso adaptativo: textos muito curtos (ex: "Lívia...", "Eu sei") 
    # podem ser gerados com menos de 1s. Exigimos pelo menos 0.5s.
    raw_min = len(text) / TTS_CHARS_PER_SECOND * TTS_MIN_DURATION_RATIO
    if len(text) < 30:
        expected_min = max(0.3, raw_min)
    else:
        expected_min = max(1.0, raw_min)
        
    if duration < expected_min:
        return AudioQuality(False, "duracao_insuficiente",
                            duration=duration, expected_min=expected_min)

    # ── 2. RMS global ─────────────────────────────────────────────────────────
    rms = float(np.sqrt(np.mean(audio ** 2)))
    if rms < TTS_MIN_RMS:
        return AudioQuality(False, "rms_muito_baixo_silencio", rms=rms, duration=duration)
    if rms > TTS_MAX_RMS:
        return AudioQuality(False, "rms_muito_alto_clipping", rms=rms, duration=duration)

    # ── 3. Análise por frames (20ms) ──────────────────────────────────────────
    frame_len = int(sr * 0.02)
    frames    = [audio[i:i+frame_len] for i in range(0, n_samples - frame_len, frame_len)]

    if frames:
        frame_rms     = np.array([np.sqrt(np.mean(f**2)) for f in frames])
        silence_ratio = float(np.mean(frame_rms < TTS_MIN_RMS))
        if silence_ratio > TTS_MAX_SILENCE_RATIO:
            return AudioQuality(False, "silencio_excessivo",
                                rms=rms, duration=duration,
                                silence_ratio=silence_ratio)
    else:
        silence_ratio = 0.0
        return AudioQuality(False, "audio_demasiado_curto", duration=duration)

    # ── 4. ZCR apenas nas frames activas ──────────────────────────────────────
    active_mask = frame_rms >= TTS_MIN_RMS
    if active_mask.any():
        active_frames = [frames[j] for j in range(len(frames)) if active_mask[j]]
        active_audio  = np.concatenate(active_frames)
        zcr = float(np.mean(np.abs(np.diff(np.sign(active_audio)))) / 2)

        # ── 5. NOVO: detector de ruído por variância de ZCR ──────────────────
        # Fala real tem ZCR variável (sobe nas consoantes, desce nas vogais).
        # Ruído estático tem ZCR quase constante frame a frame.
        # Coeficiente de variação (std/mean) < 0.25 em frames activas = ruído.
        zcr_per_frame = np.array([
            float(np.mean(np.abs(np.diff(np.sign(f)))) / 2)
            for f in active_frames
        ])
        if len(zcr_per_frame) >= 10:  # mínimo de frames para ser estatisticamente válido
            zcr_mean = float(np.mean(zcr_per_frame))
            zcr_std  = float(np.std(zcr_per_frame))
            zcr_cv   = zcr_std / (zcr_mean + 1e-9)  # coeficiente de variação

            if zcr_mean > TTS_MAX_ZCR:
                return AudioQuality(False, "zcr_elevado_ruido_provavel",
                                    rms=rms, zcr=zcr, duration=duration,
                                    silence_ratio=silence_ratio)

            if zcr_cv < 0.20 and zcr_mean > 0.25:
                # ZCR alto e constante = ruído, não fala
                return AudioQuality(False, "zcr_constante_ruido_estatico",
                                    rms=rms, zcr=zcr, duration=duration,
                                    silence_ratio=silence_ratio)
    else:
        zcr = 0.0

    return AudioQuality(True, rms=rms, zcr=zcr, duration=duration,
                        silence_ratio=silence_ratio)


# ─── Estados de qualidade e relatório de exportação ───────────────────────────

_REASON_LABELS = {
    "ficheiro_vazio_ou_ausente": "ficheiro vazio ou ausente",
    "duracao_insuficiente": "duração insuficiente",
    "audio_demasiado_curto": "áudio demasiado curto",
    "rms_muito_baixo_silencio": "volume muito baixo (silêncio)",
    "rms_muito_alto_clipping": "volume demasiado alto (clipping)",
    "silencio_excessivo": "silêncio excessivo",
    "zcr_elevado_ruido_provavel": "ruído provável (ZCR elevado)",
    "zcr_constante_ruido_estatico": "ruído estático provável",
}


def describe_validation_reason(reason: str) -> str:
    """Texto legível para o motivo devolvido por `validate_audio`."""
    key = str(reason or "").strip()
    if key in _REASON_LABELS:
        return _REASON_LABELS[key]
    if key.startswith("erro_leitura:"):
        return "não foi possível ler o áudio"
    return key or "falha de validação"


def classify_failed_audio(wav_path: str,
                          quality: AudioQuality | None = None,
                          ) -> tuple[str, str]:
    """Classifica um WAV que falhou `validate_audio`.

    Devolve ``(estado, motivo)``. Só uma falha ligeira de duração (pelo menos
    75% do mínimo esperado) e com o resto do áudio saudável pode seguir como
    ``warning`` (utilizável, com aviso). Silêncio, clipping, ruído, ficheiro
    ilegível ou duração muito curta são ``rejected``: não se aceita um WAV só
    porque tem mais de 1024 bytes.
    """
    reason = str(getattr(quality, "reason", "") or "falha_desconhecida")
    if reason != "duracao_insuficiente":
        return QUALITY_REJECTED, reason

    path = Path(wav_path)
    try:
        if not path.is_file() or path.stat().st_size <= 1024:
            return QUALITY_REJECTED, reason
    except OSError:
        return QUALITY_REJECTED, reason

    try:
        audio, sr = sf.read(str(path), dtype="float32", always_2d=False)
    except Exception as exc:  # noqa: BLE001
        return QUALITY_REJECTED, f"erro_leitura:{exc}"
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    if not sr or len(audio) == 0:
        return QUALITY_REJECTED, "audio_demasiado_curto"

    duration = len(audio) / float(sr)
    try:
        expected = float(getattr(quality, "expected_min_duration", 0.0) or 0.0)
    except (TypeError, ValueError):
        expected = 0.0
    if duration < 0.15 or (expected > 0 and duration < expected * 0.75):
        return QUALITY_REJECTED, reason

    rms = float(np.sqrt(np.mean(audio ** 2)))
    if rms < TTS_MIN_RMS:
        return QUALITY_REJECTED, "rms_muito_baixo_silencio"
    if rms > TTS_MAX_RMS:
        return QUALITY_REJECTED, "rms_muito_alto_clipping"

    frame_len = max(1, int(sr * 0.02))
    frames = [audio[i:i + frame_len]
              for i in range(0, len(audio) - frame_len + 1, frame_len)]
    if not frames:
        return QUALITY_REJECTED, "audio_demasiado_curto"
    frame_rms = np.array([np.sqrt(np.mean(frame ** 2)) for frame in frames])
    silence_ratio = float(np.mean(frame_rms < TTS_MIN_RMS))
    if silence_ratio > TTS_MAX_SILENCE_RATIO:
        return QUALITY_REJECTED, "silencio_excessivo"

    active = [frame for frame, value in zip(frames, frame_rms)
              if value >= TTS_MIN_RMS]
    if active:
        zcr_per_frame = np.array([
            float(np.mean(np.abs(np.diff(np.sign(frame)))) / 2)
            for frame in active
        ])
        zcr_mean = float(np.mean(zcr_per_frame))
        if zcr_mean > TTS_MAX_ZCR:
            return QUALITY_REJECTED, "zcr_elevado_ruido_provavel"
        if len(zcr_per_frame) >= 10:
            zcr_cv = float(np.std(zcr_per_frame)) / (zcr_mean + 1e-9)
            if zcr_cv < 0.20 and zcr_mean > 0.25:
                return QUALITY_REJECTED, "zcr_constante_ruido_estatico"

    # Passou todas as verificações excepto a duração mínima esperada.
    return QUALITY_WARNING, reason


def quality_status_from_meta(meta: dict) -> tuple[str | None, list[str]]:
    """Lê o estado de qualidade do sidecar do segmento.

    Sidecars antigos não têm ``quality_status``. Se guardam ``validation`` ou
    ``voice_check``, contam como aviso; sem essa informação devolve None (não
    se inventa que o áudio foi validado).
    """
    if not isinstance(meta, dict):
        return None, []
    raw = str(meta.get("quality_status") or "").strip().lower()
    status = raw if raw in _QUALITY_STATES else None
    validation = str(meta.get("validation") or "").strip()
    voice_check = str(meta.get("voice_check") or "").strip()
    if status is None and (validation or voice_check):
        status = QUALITY_WARNING

    reasons: list[str] = []
    if validation:
        reasons.append(describe_validation_reason(validation))
    if voice_check:
        reasons.append(f"voz fora do registo: {voice_check}")
    if status == QUALITY_WARNING and not reasons:
        reasons.append("aviso de qualidade")
    if status == QUALITY_REJECTED and not reasons:
        reasons.append("rejeitado na validação")
    return status, reasons


def build_quality_report(warnings: list[dict], rejected: list[dict],
                         total_segments: int) -> dict:
    """Relatório JSON dos segmentos que não passaram na validação."""
    return {
        "version": 1,
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "total_segments": int(total_segments or 0),
        "summary": {
            "warnings": len(warnings or []),
            "rejected": len(rejected or []),
        },
        "warnings": list(warnings or []),
        "rejected": list(rejected or []),
    }


def write_quality_report(report: dict, path) -> str:
    """Grava o relatório de forma atómica (tmp + fsync + replace)."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(target.name + ".tmp")
    try:
        with open(tmp, "w", encoding="utf-8") as handle:
            json.dump(report, handle, ensure_ascii=False, indent=2)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, target)
    except Exception:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
        raise
    return str(target)
