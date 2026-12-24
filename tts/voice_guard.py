# tts/voice_guard.py
# ─── A voz que saiu é a voz que foi pedida? ───────────────────────────────────
#
# O Qwen3-TTS em modo x-vector (clonagem só pelo embedding, sem transcrição da
# referência) às vezes gera OUTRO falante: numa referência masculina sai uma
# voz de mulher, e vice-versa. Medido neste projeto: 1 em cada 6 segmentos, com
# desvios de 8 a 17 semitons (ver `tools/verificar_vozes.py`).
#
# Nenhuma outra verificação vê isto: `validate_audio` só olha para duração,
# ruído e silêncio; e a chave do cache só
# guarda o texto e a voz *pedida*. O áudio errado entrava portanto em cache
# como se fosse o certo, e o livro saía com vozes a saltar entre segmentos.
#
# A verificação aqui é barata e conservadora: compara a altura (F0 mediana) do
# áudio com a da referência usada para o clonar. A tolerância de 6 semitons
# cobre a emoção, a velocidade e as vozes de criança, e fica muito abaixo do
# erro observado (8-17 semitons).

from __future__ import annotations

import logging
import math

import numpy as np

logger = logging.getLogger(__name__)

F0_MIN_HZ = 60.0
F0_MAX_HZ = 400.0
# O erro medido tem um vale entre 5 e 8 semitons; 6 é o meio desse vale.
TOLERANCIA_SEMITONS = 6.0
DURACAO_MINIMA_S = 0.5
_FREQ_ANALISE = 8000       # taxa de amostragem usada só para medir a altura
_JANELA_S = 0.04
_RMS_MINIMO = 0.02


def _ler(path) -> tuple[np.ndarray, int] | None:
    """Lê um WAV como mono float32 (None se não der para ler)."""
    try:
        import soundfile as sf

        audio, sr = sf.read(str(path), dtype="float32", always_2d=False)
    except Exception as exc:                                 # noqa: BLE001
        logger.debug("voice_guard: não foi possível ler %s: %s", path, exc)
        return None
    audio = np.asarray(audio, dtype="float32")
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    return audio, int(sr or 0)


def _reduzir(audio: np.ndarray, sr: int) -> tuple[np.ndarray, int]:
    """Baixa a taxa para ~8 kHz (basta para 60-400 Hz) e acelera a medição."""
    fator = max(1, int(sr // _FREQ_ANALISE))
    if fator > 1 and audio.size >= fator:
        n = (audio.size // fator) * fator
        audio = audio[:n].reshape(-1, fator).mean(axis=1)
        sr = sr // fator
    return audio.astype("float32"), int(sr)


def f0_mediano(audio, sr: int) -> float:
    """F0 mediana (Hz) de um trecho; 0.0 quando não há fala suficiente.

    Autocorrelação por FFT, com o primeiro atraso que chega a 90% do pico
    (evita escolher o dobro do período, o erro de oitava clássico). É a mesma
    família de método do recurso de `tools/banco_vozes.py`, mas sem librosa:
    tem de correr na geração, a cada segmento, sem custo perceptível.
    """
    audio = np.asarray(audio, dtype="float32").reshape(-1)
    if sr <= 0 or audio.size < int(sr * DURACAO_MINIMA_S):
        return 0.0
    audio, sr = _reduzir(audio, sr)

    janela = max(64, int(_JANELA_S * sr))
    salto = max(1, janela // 2)
    baixo, alto = int(sr / F0_MAX_HZ), int(sr / F0_MIN_HZ)
    if alto <= baixo + 1:
        return 0.0

    valores: list[float] = []
    for inicio in range(0, audio.size - janela + 1, salto):
        trecho = audio[inicio:inicio + janela]
        if float(np.sqrt(np.mean(trecho ** 2))) < _RMS_MINIMO:
            continue
        trecho = trecho - float(np.mean(trecho))
        espectro = np.fft.rfft(trecho, 2 * janela)
        corr = np.fft.irfft(espectro * np.conj(espectro))[:janela]
        if not corr[0]:
            continue
        corr = corr / corr[0]
        recorte = corr[baixo:alto]
        pico = float(np.max(recorte))
        if pico < 0.3:
            continue
        atraso = int(np.argmax(recorte))
        # Erro de oitava: se a meio do atraso houver um pico quase tão forte,
        # esse é o período verdadeiro (o dobro do período também correlaciona).
        meio = atraso // 2
        inicio = max(baixo, meio - 2) - baixo
        fim = min(alto, meio + 3) - baixo
        if fim > inicio:
            trecho_meio = recorte[inicio:fim]
            if trecho_meio.size and float(np.max(trecho_meio)) >= pico * 0.9:
                dentro = int(np.argmax(trecho_meio))
                if dentro > 0:
                    atraso = inicio + dentro
        # Interpolação parabólica: afina o atraso entre amostras (o tom real
        # raramente cai num atraso inteiro, e sem isto a altura sai 3-8% alta).
        if 0 < atraso < len(recorte) - 1:
            y0, y1, y2 = recorte[atraso - 1], recorte[atraso], recorte[atraso + 1]
            denominador = y0 - 2 * y1 + y2
            if denominador:
                atraso = atraso + 0.5 * (y0 - y2) / denominador
        atraso += baixo
        if atraso <= 0:
            continue
        valores.append(sr / atraso)
    return round(float(np.median(valores)), 1) if valores else 0.0


def f0_do_ficheiro(path) -> float:
    """F0 mediana de um WAV; 0.0 se não houver medida fiável."""
    lido = _ler(path)
    if lido is None:
        return 0.0
    return f0_mediano(lido[0], lido[1])


def desvio_semitons(f0_a: float, f0_b: float) -> float:
    """Distância entre duas alturas, em semitons (0.0 se faltar alguma)."""
    if not f0_a or not f0_b or f0_a <= 0 or f0_b <= 0:
        return 0.0
    return abs(12.0 * math.log2(f0_a / f0_b))


def registo_compativel(f0_saida: float, f0_referencia: float,
                       tolerancia: float = TOLERANCIA_SEMITONS) -> bool:
    """True quando a voz gerada está na mesma zona de altura da referência.

    Sem medida (áudio curto, silêncio, ficheiro ilegível) devolve True: o
    objetivo é apanhar falantes trocados, não bloquear a geração por falta de
    dados — quem decide a validade do áudio é o `validate_audio`.
    """
    if not f0_saida or not f0_referencia:
        return True
    return desvio_semitons(f0_saida, f0_referencia) <= tolerancia


def descrever(f0_saida: float, f0_referencia: float) -> str:
    """Frase para o log: quanto é que a voz se afastou da referência."""
    return (f"voz fora do registo ({f0_saida:.0f} Hz contra "
            f"{f0_referencia:.0f} Hz, "
            f"{desvio_semitons(f0_saida, f0_referencia):.1f} semitons)")
