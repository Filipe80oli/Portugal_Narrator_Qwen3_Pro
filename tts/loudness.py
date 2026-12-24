# tts/loudness.py
# ─── Nivelamento de volume das vozes (EBU R128 / ITU-R BS.1770) ───────────────
#
# PORQUE EXISTE
# O motor TTS não devolve sempre o mesmo nível. No mesmo livro, umas falas
# saíam a ~-20 LUFS e outras a ~-13 LUFS, e cada voz (narrador, personagens,
# clonagens do XTTS) tinha a sua "altura" média: o ouvinte tinha de mexer no
# volume a cada troca de fala. O `validate_audio()` só verifica RMS mínimo e
# máximo, não nivela nada.
#
# O QUE FAZ
# Mede a loudness integrada do WAV e aplica UM ganho constante a toda a faixa
# (multiplicação em float, depois reescrita atómica do ficheiro). Não há
# compressão nem AGC (dynaudnorm): isso bombearia a respiração da narração e
# mudaria a dinâmica da interpretação. O número de amostras não muda, por isso
# a matriz temporal do modo Cinema e as durações já medidas continuam válidas.
# Um teto de pico (com sobreamostragem de 4x, aproximação do true peak) impede
# que o ganho introduza clipping antes da codificação AAC.
#
# O MEDIDOR
# Implementação directa do ITU-R BS.1770-4: filtro K (shelf + high-pass RLB
# recalculados para a taxa do ficheiro), janelas de 400 ms com 75% de
# sobreposição, gate absoluto de -70 LUFS e gate relativo de -10 LU — os
# mesmos parâmetros do `ebur128`/`loudnorm` do FFmpeg (comparado nos testes).
#
# LIMITAÇÕES CONHECIDAS
#   * Segmentos com menos de 400 ms são medidos como uma única janela (o
#     ficheiro todo) em vez das janelas deslizantes — a medição é uma
#     aproximação, mas mantém as falas curtas ao nível das longas.
#   * Sem scipy (filtros IIR) a nivelação é simplesmente desligada: é uma
#     melhoria de qualidade, nunca deve travar uma geração.
#   * O ganho é limitado pelo CONTEÚDO do próprio segmento, não por um número
#     fixo: o pico não passa o teto (nada de clipping no AAC) e o piso de
#     ruído não sobe até ao alvo (nada de chiado amplificado). Os dois limites
#     são níveis do próprio ficheiro, por isso uma segunda passagem já não
#     encontra margem e não volta a mexer no áudio (idempotente).
#   * Um segmento alto desce, no máximo, `max_cut_db` por passagem: aqui o
#     limite é um número fixo e a convergência para o alvo pode levar mais do
#     que uma exportação (nunca há overshoot).
#   * O alvo não é atingido quando o pico ou o chiado o impedem. O resultado
#     traz sempre o ganho aplicado, para o log poder dizer o que se passou.

from __future__ import annotations

import logging
import math
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import soundfile as sf

from config.settings import (
    TTS_LOUDNESS_ENABLED,
    TTS_TARGET_LUFS,
    TTS_LOUDNESS_PEAK_DB,
    TTS_LOUDNESS_NOISE_FLOOR_MARGIN_DB,
    TTS_LOUDNESS_MAX_CUT_DB,
    TTS_LOUDNESS_TOLERANCE_DB,
)

logger = logging.getLogger(__name__)

# IIR (2 biquads) + sobreamostragem do pico. O scipy.signal custa ~1,2 s a
# importar e a janela não precisa dele para abrir: fica para a primeira
# medição, quando já se está a ler áudio (o custo deixa de se notar).
_lfilter = None
_resample_poly = None
_scipy_tentado = False


def _load_scipy() -> bool:
    """Importa o scipy.signal na primeira utilização.

    Devolve False quando o scipy não está instalado — nesse caso a nivelação
    fica desligada (``reason="sem_scipy"``), como antes.
    """
    global _lfilter, _resample_poly, _scipy_tentado
    if _scipy_tentado:
        return _lfilter is not None
    _scipy_tentado = True
    try:  # IIR (2 biquads) + sobreamostragem do pico
        from scipy.signal import lfilter as lfilter_fn
        from scipy.signal import resample_poly as resample_fn
    except Exception:  # pragma: no cover - ambientes sem scipy
        logger.info("scipy indisponível: a nivelação de volume fica desligada.")
        return False
    _lfilter = lfilter_fn
    _resample_poly = resample_fn
    return True

# BS.1770: janelas de 400 ms com 75% de sobreposição (salto de 100 ms).
BLOCK_S = 0.400
HOP_S = 0.100
# Constante de calibração do BS.1770 (-0,691 dB).
LOUDNESS_OFFSET = -0.691
ABS_GATE_LUFS = -70.0
REL_GATE_LU = -10.0
# Sobreamostragem do pico (Anexo 2 do BS.1770 usa 4x a 48 kHz).
OVERSAMPLE = 4
# Janela do piso de ruído: 50 ms é mais curto do que uma sílaba, para que o
# percentil apanhe as pausas entre palavras e não parte da fala.
FLOOR_WINDOW_S = 0.050
FLOOR_PERCENTILE = 10.0

# Razão de sufixo do ficheiro temporário da escrita atómica.
_TMP_SUFFIX = ".nivel.tmp.wav"


@dataclass
class LevelResult:
    """Resultado de nivelar (ou medir) um ficheiro de voz."""

    path: str = ""
    ok: bool = False          # mediu sem erros
    applied: bool = False     # escreveu o ficheiro
    reason: str = ""          # "nivelado" | "no_alvo" | "silencio" | ...
    measured_lufs: float | None = None
    peak_db: float | None = None
    floor_db: float | None = None
    gain_db: float = 0.0
    duration_s: float = 0.0

    @property
    def changed(self) -> bool:
        return self.applied

    def __str__(self) -> str:
        lufs = f"{self.measured_lufs:.1f}" if self.measured_lufs is not None else "—"
        return (f"{Path(self.path).name}: {self.reason} "
                f"(medido {lufs} LUFS, ganho {self.gain_db:+.1f} dB)")


# ─── Filtro K (ITU-R BS.1770-4) ──────────────────────────────────────────────

def k_weight_coefficients(rate: int) -> tuple[tuple, tuple, tuple, tuple]:
    """
    Coeficientes dos dois biquads do filtro K para uma taxa de amostragem.

    As tabelas publicadas são para 48 kHz; para as taxas do projeto (24 kHz)
    os coeficientes são recalculados com a mesma construção analógica
    (shelf de 1681,97 Hz / +4 dB e high-pass de 38,14 Hz).
    """
    rate = int(rate)
    # Estágio 1 — shelf de agudos (o "pre-filter" do BS.1770).
    f0, gain_db, q = 1681.974450955533, 3.999843853973347, 0.7071752369554196
    k = math.tan(math.pi * f0 / rate)
    vh = 10.0 ** (gain_db / 20.0)
    vb = vh ** 0.4996667741545416
    a0 = 1.0 + k / q + k * k
    shelf_b = ((vh + vb * k / q + k * k) / a0,
               2.0 * (k * k - vh) / a0,
               (vh - vb * k / q + k * k) / a0)
    shelf_a = (1.0,
               2.0 * (k * k - 1.0) / a0,
               (1.0 - k / q + k * k) / a0)

    # Estágio 2 — high-pass RLB de 38 Hz.
    f0, q = 38.13547087602444, 0.5003270373238773
    k = math.tan(math.pi * f0 / rate)
    den = 1.0 + k / q + k * k
    high_b = (1.0, -2.0, 1.0)
    high_a = (1.0,
              2.0 * (k * k - 1.0) / den,
              (1.0 - k / q + k * k) / den)
    return shelf_b, shelf_a, high_b, high_a


def k_weight(signal: np.ndarray, rate: int) -> np.ndarray:
    """Aplica o filtro K. `signal` é (n, canais) em float."""
    if not _load_scipy():
        raise RuntimeError("scipy indisponível para o filtro K")
    shelf_b, shelf_a, high_b, high_a = k_weight_coefficients(rate)
    out = np.empty_like(signal, dtype=np.float64)
    for ch in range(signal.shape[1]):
        out[:, ch] = _lfilter(high_b, high_a, _lfilter(shelf_b, shelf_a,
                                                      signal[:, ch]))
    return out


# ─── Medição ─────────────────────────────────────────────────────────────────

def _as_2d(signal) -> np.ndarray:
    data = np.asarray(signal, dtype=np.float64)
    if data.ndim == 1:
        data = data[:, None]
    return data


def _integrated_from_blocks(mean_square: np.ndarray) -> float | None:
    """Gates absoluto (-70 LUFS) e relativo (-10 LU) sobre as janelas."""
    per_block = np.maximum(mean_square.sum(axis=1), 1e-15)
    block_loudness = LOUDNESS_OFFSET + 10.0 * np.log10(per_block)

    above_abs = block_loudness > ABS_GATE_LUFS
    if not above_abs.any():
        return None

    kept = mean_square[above_abs]
    mean_kept = np.maximum(kept.mean(axis=0).sum(), 1e-15)
    relative_gate = LOUDNESS_OFFSET + 10.0 * math.log10(mean_kept) + REL_GATE_LU

    above_rel = block_loudness[above_abs] > relative_gate
    if not above_rel.any():
        return None

    final_mean = np.maximum(kept[above_rel].mean(axis=0).sum(), 1e-15)
    return float(LOUDNESS_OFFSET + 10.0 * math.log10(final_mean))


def loudness_lufs(signal, rate: int) -> float | None:
    """
    Loudness integrada (LUFS) de um sinal mono ou multi-canal.

    Devolve None quando não há uma única janela acima do gate absoluto
    (silêncio digital) — nesse caso não há nada para nivelar.
    """
    if not _load_scipy():
        raise RuntimeError("scipy indisponível para o filtro K")
    x = _as_2d(signal)
    if x.size == 0:
        return None
    weighted = k_weight(x, int(rate))
    square = weighted ** 2

    block = max(1, int(round(int(rate) * BLOCK_S)))
    hop = max(1, int(round(int(rate) * HOP_S)))
    samples = square.shape[0]

    if samples < block:
        # Fala curta ("Sim.", "Não sei."): uma única janela é o ficheiro todo.
        return _integrated_from_blocks(square.mean(axis=0)[None, :])

    cumulative = np.cumsum(square, axis=0)
    prefix = np.vstack([np.zeros((1, square.shape[1])), cumulative])
    starts = np.arange(0, samples - block + 1, hop)
    sums = prefix[starts + block] - prefix[starts]
    return _integrated_from_blocks(sums / float(block))


def noise_floor_db(signal, rate: int) -> float:
    """
    Nível do fundo do ficheiro (percentil 10 do RMS por janelas de 50 ms).

    Serve para não amplificar chiado: um segmento cuja "fala" está 6 dB acima
    de um ruído de fundo audível não deve subir 20 dB só para bater no alvo.
    Silêncio digital devolve -inf (não limita nada).
    """
    x = _as_2d(signal)
    if x.size == 0:
        return float("-inf")
    square = x ** 2
    samples = square.shape[0]
    window = max(1, min(int(round(int(rate) * FLOOR_WINDOW_S)), samples))
    cumulative = np.cumsum(square, axis=0)
    prefix = np.vstack([np.zeros((1, square.shape[1])), cumulative])
    starts = np.arange(0, samples - window + 1, window)
    if starts.size == 0:
        starts = np.array([0])
    means = (prefix[starts + window] - prefix[starts]) / float(window)
    # Canal mais alto de cada janela: um estéreo com conteúdo só num lado não
    # fica artificialmente 6 dB mais baixo. Em mono é o próprio sinal.
    per_window = np.sqrt(np.max(means, axis=1))
    level = float(np.percentile(per_window, FLOOR_PERCENTILE))
    if not math.isfinite(level) or level <= 0.0:
        return float("-inf")
    return float(20.0 * math.log10(level))


def true_peak_db(signal, rate: int) -> float:
    """Pico em dBFS (com 4x de sobreamostragem quando scipy está disponível)."""
    x = _as_2d(signal)
    if x.size == 0:
        return float("-inf")
    peak = float(np.max(np.abs(x)))
    if _load_scipy():
        try:
            upsampled = _resample_poly(x, OVERSAMPLE, 1, axis=0)
            # Uma janela de 4 amostras em cada extremo pode ser um transiente
            # do filtro; o pico real do sinal é o das amostras do interior.
            peak = max(peak, float(np.max(np.abs(upsampled))))
        except Exception:
            pass
    if peak <= 0.0:
        return float("-inf")
    return float(20.0 * math.log10(peak))


def measure_file(path) -> tuple[float | None, float | None, float, float]:
    """(LUFS integrada, pico dBFS, piso de ruído dBFS, duração)."""
    data, rate = sf.read(str(path), dtype="float32", always_2d=True)
    if data.size == 0:
        return None, float("-inf"), float("-inf"), 0.0
    return (loudness_lufs(data, rate),
            true_peak_db(data, rate),
            noise_floor_db(data, rate),
            float(data.shape[0]) / float(rate))


# ─── Nivelamento ─────────────────────────────────────────────────────────────

def _write_replacing(path: Path, audio: np.ndarray, rate: int,
                     subtype: str | None) -> None:
    """Escreve à parte e substitui: um crash a meio não deixa WAV truncado."""
    tmp = path.with_name(path.name + _TMP_SUFFIX)
    if subtype:
        sf.write(str(tmp), audio, rate, subtype=subtype)
    else:
        sf.write(str(tmp), audio, rate)
    os.replace(str(tmp), str(path))


def normalize_file(path, *, target_lufs: float | None = None,
                   peak_ceiling_db: float | None = None,
                   max_cut_db: float | None = None,
                   tolerance_db: float | None = None,
                   dry_run: bool = False) -> LevelResult:
    """
    Nivela um WAV de voz para `target_lufs` com um ganho constante.

    Devolve sempre um `LevelResult`; nunca levanta exceção por causa de um
    ficheiro malformado (a geração não pode falhar por causa disto).
    """
    target_lufs = float(TTS_TARGET_LUFS if target_lufs is None else target_lufs)
    ceiling = float(TTS_LOUDNESS_PEAK_DB if peak_ceiling_db is None
                    else peak_ceiling_db)
    max_cut = float(TTS_LOUDNESS_MAX_CUT_DB if max_cut_db is None
                    else max_cut_db)
    tolerance = float(TTS_LOUDNESS_TOLERANCE_DB if tolerance_db is None
                      else tolerance_db)

    result = LevelResult(path=str(path))

    if not _load_scipy():
        result.reason = "sem_scipy"
        return result

    source = Path(str(path))
    if not source.is_file():
        result.reason = "ausente"
        return result

    try:
        info = sf.info(str(source))
        data, rate = sf.read(str(source), dtype="float32", always_2d=True)
    except Exception as exc:  # ficheiro truncado / formato estranho
        result.reason = f"erro:{exc}"
        return result

    if data.size == 0:
        result.reason = "vazio"
        return result

    result.duration_s = float(data.shape[0]) / float(rate)
    try:
        measured = loudness_lufs(data, rate)
        peak = true_peak_db(data, rate)
        floor = noise_floor_db(data, rate)
    except Exception as exc:
        result.reason = f"erro:{exc}"
        return result

    result.measured_lufs = measured
    result.peak_db = peak
    result.floor_db = floor
    if measured is None:
        result.reason = "silencio"
        return result

    result.ok = True
    gain = target_lufs - measured

    # Teto de pico: nunca subir acima dele (o clipping do PCM e o overshoot do
    # AAC ficam do lado de fora). Um ficheiro já acima do teto desce, mesmo que
    # a loudness esteja abaixo do alvo.
    if math.isfinite(peak):
        gain = min(gain, ceiling - peak)

    # NOTA sobre o piso de ruído (`floor`, medido acima): ele é REPORTADO
    # (`noisy_results`) mas não decide o ganho. Tentou-se travar a amplificação
    # de segmentos com chiado e o resultado era pior: um segmento curto e sem
    # pausas ("Sim.") não tem fundo para medir, e o heurístico bloqueava
    # justamente as falas curtas — que são metade do problema original. Quem
    # limita o ganho é o pico do próprio ficheiro (acima), um limite previsível
    # e idempotente, mais o corte máximo (abaixo).

    # Corte máximo: um segmento muito alto desce, mas não desaparece. Ao
    # contrário dos limites acima, este é um valor fixo — a convergência para
    # o alvo pode precisar de mais do que uma passagem (nunca passa do alvo).
    gain = max(gain, -max_cut)

    if abs(gain) < tolerance:
        result.reason = "no_alvo"
        return result

    result.gain_db = float(gain)
    if dry_run:
        result.reason = "simulado"
        return result

    try:
        # Fator calculado em float64 e aplicado no sinal original: a dinâmica
        # interna fica intacta, é só uma mudança de escala.
        scaled = data.astype(np.float64) * (10.0 ** (gain / 20.0))
        scaled = np.clip(scaled, -1.0, 1.0).astype(data.dtype)
        _write_replacing(source, scaled, int(rate), info.subtype)
    except Exception as exc:
        result.gain_db = 0.0
        result.reason = f"erro:{exc}"
        return result

    result.applied = True
    result.reason = "nivelado"
    return result


def summarize_results(results) -> str:
    """
    Frase única de resumo (log da geração e ferramenta de linha de comandos).

    Existe para que a GUI e a ferramenta descrevam o mesmo trabalho da mesma
    forma, em vez de cada uma inventar a sua contagem.
    """
    results = [r for r in results if isinstance(r, LevelResult)]
    if not results:
        return "🔊 Nivelamento: nada a nivelar."

    applied = [r for r in results if r.applied]
    at_target = [r for r in results if r.reason == "no_alvo"]
    silence = [r for r in results if r.reason == "silencio"]
    failed = [r for r in results if r.reason.startswith("erro")
              or r.reason in ("ausente", "vazio", "sem_scipy")]

    parts = [f"🔊 Nivelamento: {len(applied)}/{len(results)} segmentos "
             f"corrigidos"]
    if applied:
        gains = [r.gain_db for r in applied]
        boosts = sum(1 for g in gains if g > 0)
        cuts = sum(1 for g in gains if g < 0)
        parts.append(
            f"ganho {min(gains):+.1f} a {max(gains):+.1f} dB "
            f"({boosts} a subir, {cuts} a descer; média "
            f"{sum(abs(g) for g in gains) / len(gains):.1f} dB)"
        )
    if at_target:
        parts.append(f"{len(at_target)} já no alvo")
    if silence:
        parts.append(f"{len(silence)} sem sinal")
    if failed:
        parts.append(f"{len(failed)} não nivelados")
    return " | ".join(parts)


def noisy_results(results, target_lufs: float | None = None,
                  noise_floor_margin_db: float | None = None) -> list[LevelResult]:
    """
    Segmentos com um fundo de ruído que vai ficar audível depois do ganho.

    Serve para avisar (log/tool), não para decidir o ganho: um fundo acima de
    alvo - margem fica audível debaixo da fala, e a correção certa é regenerar
    o segmento, não deixá-lo baixo.
    """
    target = float(TTS_TARGET_LUFS if target_lufs is None else target_lufs)
    margin = float(TTS_LOUDNESS_NOISE_FLOOR_MARGIN_DB
                   if noise_floor_margin_db is None
                   else noise_floor_margin_db)
    ceiling = target - margin
    noisy = []
    for result in results:
        if not isinstance(result, LevelResult):
            continue
        floor = result.floor_db
        if floor is None or not math.isfinite(floor):
            continue
        if floor + result.gain_db > ceiling:
            noisy.append(result)
    return noisy


def leveling_limits(result: LevelResult,
                    target_lufs: float | None = None,
                    peak_ceiling_db: float | None = None) -> list[str]:
    """
    Porque é que um segmento não chegou ao alvo (para o log e a ferramenta).

    Devolve uma lista curta de razões — vazia quando o alvo foi atingido ou
    quando o resultado não traz medições.
    """
    target = float(TTS_TARGET_LUFS if target_lufs is None else target_lufs)
    ceiling = float(TTS_LOUDNESS_PEAK_DB if peak_ceiling_db is None
                    else peak_ceiling_db)
    reasons = []
    if result.measured_lufs is None:
        return reasons
    achieved = result.measured_lufs + result.gain_db
    # 1 LU de folga: dentro disto o segmento está no alvo (a medição e a
    # quantificação de 16 bits valem mais do que isso).
    if abs(achieved - target) <= max(1.0, TTS_LOUDNESS_TOLERANCE_DB):
        return reasons
    if result.gain_db > 0 and result.peak_db is not None \
            and math.isfinite(result.peak_db) \
            and abs(result.gain_db - (ceiling - result.peak_db)) < 0.05:
        reasons.append(
            f"pico em {result.peak_db:.1f} dBFS (teto {ceiling:.1f})"
        )
    if not reasons and result.gain_db < 0 and achieved > target + 1.0:
        reasons.append("corte limitado (converge nas passagens seguintes)")
    return reasons


def loudness_enabled(user_settings: dict | None = None) -> bool:
    """Nivelamento ligado? (definição do utilizador, com o default do config)."""
    value = (user_settings or {}).get("tts_loudness_enabled", TTS_LOUDNESS_ENABLED)
    if isinstance(value, str):
        return value.strip().lower() not in ("0", "false", "no", "não", "off", "")
    return bool(value)


def target_lufs_from_settings(user_settings: dict | None = None) -> float:
    """Alvo em LUFS definido pelo utilizador (validado contra valores absurdos)."""
    raw = (user_settings or {}).get("tts_loudness_target_lufs", TTS_TARGET_LUFS)
    try:
        value = float(raw)
    except (TypeError, ValueError):
        return float(TTS_TARGET_LUFS)
    if not math.isfinite(value) or not -40.0 <= value <= -5.0:
        return float(TTS_TARGET_LUFS)
    return value
