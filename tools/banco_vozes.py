#!/usr/bin/env python3
# tools/banco_vozes.py
# ─── Constrói o banco de vozes de referência PT-PT ────────────────────────────
#
# O banco (`voices/banco_de_vozes/`) é a fonte das vozes das personagens: gravações PT-PT
# reais, catalogadas por género e idade, de onde cada personagem recebe a sua
# própria voz. Substitui as duas soluções anteriores, ambas com defeito:
#
#   * âncora por descrição (VoiceDesign) — obedece ao prompt, mas o Qwen3-TTS
#     não tem português de Portugal: saía com fonética do Brasil;
#   * referência única de sotaque — sotaque europeu, mas todas as personagens
#     eram a mesma voz deslocada em pitch (sem identidade, timbre sintético).
#
# Fontes (via API pública do datasets-server; nada de descarregar 55 GB):
#
#   falar   inesc-id/FalAR-TTS   24 kHz, 280 falantes, idade 20-79, CC BY 4.0
#   camoes  inesc-id/camoes_SI   16 kHz, 177 falantes, idade 15-92, CC BY-NC 4.0
#
#   # 20 vozes adultas de cada género (a partir do FalAR-TTS)
#   python tools/banco_vozes.py --fonte falar --categorias adulto_m,adulto_f \
#       --por-categoria 20
#   # jovens e idosos (o CAMÕES cobre 15-92 anos)
#   python tools/banco_vozes.py --fonte camoes --categorias jovem_m,jovem_f,idoso_m,idoso_f
#   # uma gravação própria (a melhor voz que existe para o que se quer)
#   python tools/banco_vozes.py --wav a_minha_voz.wav --categoria adulto_f \
#       --idade 34 --texto "texto exatamente igual ao que se ouve no ficheiro"
#   # uma coleção já separada por tipo de voz (uma subpasta por categoria)
#   python tools/banco_vozes.py --pacote ~/Downloads/audio --transcrever
#   # um catálogo externo com nome/idade/sotaque por voz (Gemini Studio)
#   python tools/banco_vozes.py --catalogo ~/Downloads/catalogo --catalogo-pasta ~/Downloads/catalogo
#   # o catálogo que JÁ é o banco (inclui a pasta narrador/), sem copiar WAV
#   # (incremental: só mede as vozes novas ou alteradas)
#   python tools/banco_vozes.py --indexar
#   python tools/banco_vozes.py --listar
#
# Cada referência é UM trecho de fala contínua de 6-25 s (ideal 9-18 s) com a
# transcrição EXATA desse trecho: o motor clona em modo ICL (texto alinhado com
# o áudio), que é o que dá estabilidade e timbre. Cortar áudio pela transcrição
# de outro trecho, ou colar trechos sem juntar os textos, estraga a clonagem.
#
# ATENÇÃO às licenças: o FalAR-TTS é CC BY 4.0 e o CAMÕES SI é CC BY-NC 4.0
# (não comercial). O ficheiro `LEIA-ME.md` do banco regista a origem e a
# licença de cada voz importada.

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import subprocess
import sys
import time
import unicodedata
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np                      # noqa: E402
import soundfile as sf                  # noqa: E402

from config import settings             # noqa: E402
from tts import voice_bank              # noqa: E402
from core.subprocess_utils import no_window_kwargs  # noqa: E402

API = "https://datasets-server.huggingface.co"
UA = {"User-Agent": "Portugal-Narrator-Qwen3-Pro/banco-vozes"}

# ─── Fontes conhecidas ───────────────────────────────────────────────────────
FONTES: dict[str, dict] = {
    "falar": {
        "dataset": "inesc-id/FalAR-TTS",
        "config": "default",
        "split": "train",
        "licenca": "CC BY 4.0",
        "url": "https://huggingface.co/datasets/inesc-id/FalAR-TTS",
        "credito": "FalAR-TTS, INESC-ID Lisboa",
        "col_audio": "file_name",
        "col_texto": "ref_trans_clean",
        "col_idade": "age",
        "col_genero": "gender",
        "col_falante": "speaker_id",
        "col_qualidade": "cer",
        "col_segmentos": "raw_stm_content",
        "amostragem": 24000,
        "prefixo": "falar",
    },
    "camoes": {
        "dataset": "inesc-id/camoes_SI",
        "config": "default",
        "split": "test",
        "licenca": "CC BY-NC 4.0",
        "url": "https://huggingface.co/datasets/inesc-id/camoes_SI",
        "credito": "CAMÕES SI, INESC-ID Lisboa",
        "col_audio": "audio",
        "col_texto": "reference",
        "col_idade": "age",
        "col_genero": "sex",
        "col_falante": "speaker_id",
        "col_qualidade": "wer",
        "col_segmentos": "",
        "amostragem": 16000,
        "prefixo": "camoes",
    },
}

_GENERO_LETRA = {
    "m": "m", "male": "m", "masculino": "m", "homem": "m",
    "f": "f", "female": "f", "feminino": "f", "mulher": "f",
}

# Duração da referência de clonagem. Abaixo de 6 s a clonagem fica instável
# (o validador da app também exige fala suficiente); acima de 25 s só atrasa
# cada segmento sintetizado.
DURACAO_MIN = 6.0
DURACAO_MAX = 25.0
DURACAO_IDEAL = (9.0, 18.0)
# Trechos curtos de um mesmo falante podem ser juntados até chegar aqui.
DURACAO_JUNTAO_MIN = 9.0

# ─── Género da voz: medido, não lido ────────────────────────────────────────
# O rótulo do corpus NÃO é fiável: o falante «43a M» do FalAR-TTS mede 176 Hz
# de F0 mediana e 1613 Hz de centroide espectral — soa inequivocamente a voz
# feminina. Como é o som que decide se a personagem é homem ou mulher, o género
# do banco é medido no áudio: o F0 decide fora da zona ambígua (140-170 Hz) e o
# centroide espectral só decide dentro dela (ver `_genero_da_voz`). O rótulo do
# corpus só é usado como indício e para a idade.
F0_FEMININA_MIN = 170.0
F0_MASCULINA_MAX = 140.0
CENTROIDE_FEMININA_MIN = 1450.0
CENTROIDE_MASCULINA_MAX = 1250.0

# ─── Neutralidade da entrega ─────────────────────────────────────────────────
# A clonagem copia o TIMBRE da referência, mas a ENTREGA também atravessa: uma
# âncora de discurso exaltado (deputados a gritar, aplausos, exortações) gera
# falas exaltadas. Como o corpus é de parlamento, cada trecho candidato é
# pontuado e escolhe-se o mais calmo do falante:
#
#   * variação de F0 entre os percentis 25 e 75, em semitons (grito abre a
#     entoação: 8-14 semitons; conversa calma fica em 3-6);
#   * coeficiente de variação do RMS em janelas de 0,4 s (picos e vales);
#   * percentagem de amostras em clipping;
#   * exclamações na transcrição.
NEUTRALIDADE_MAX = 12.0        # acima disto, o trecho é considerado exaltado


def _setup_stdout() -> None:
    """Evita o UnicodeEncodeError do console cp1252 (o log tem emojis).

    Sem isto, num terminal Windows não-UTF-8 a última linha de um `--wav`
    rebentava DEPOIS de o índice e o ficheiro terem sido escritos: o comando
    dizia que falhou e o comando seguinte repetia o trabalho.
    """
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:                                        # noqa: BLE001
        pass


def log(msg: str) -> None:
    print(msg, flush=True)


def _sem_acentos(texto: str) -> str:
    return "".join(
        c for c in unicodedata.normalize("NFD", texto)
        if unicodedata.category(c) != "Mn"
    )


def _slug(texto: str) -> str:
    base = re.sub(r"[^a-z0-9]+", "_", _sem_acentos(str(texto)).lower())
    return base.strip("_") or "voz"


# ─── HTTP ────────────────────────────────────────────────────────────────────
def _get_json(url: str, tentativas: int = 4, espera: float = 2.0) -> dict:
    ultimo: Exception | None = None
    for tentativa in range(1, tentativas + 1):
        try:
            pedido = urllib.request.Request(url, headers=UA)
            with urllib.request.urlopen(pedido, timeout=180) as resposta:
                return json.loads(resposta.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            detalhe = exc.read()[:200].decode("utf-8", "replace")
            ultimo = RuntimeError(f"HTTP {exc.code}: {detalhe}")
            if exc.code in (400, 404):
                break
        except Exception as exc:                             # noqa: BLE001
            ultimo = exc
        time.sleep(espera * tentativa)
    raise RuntimeError(f"Falha a consultar {url}: {ultimo}")


def _descarregar(url: str, destino: Path, tentativas: int = 3) -> bool:
    for tentativa in range(1, tentativas + 1):
        try:
            pedido = urllib.request.Request(url, headers=UA)
            with urllib.request.urlopen(pedido, timeout=180) as resposta:
                destino.write_bytes(resposta.read())
            if destino.is_file() and destino.stat().st_size > 4096:
                return True
        except Exception as exc:                             # noqa: BLE001
            log(f"      ⚠️ download falhou ({exc}); tentativa {tentativa}")
        time.sleep(2.0 * tentativa)
    return False


def paginas(fonte: dict, offset: int, tamanho: int) -> dict:
    consulta = urllib.parse.urlencode({
        "dataset": fonte["dataset"],
        "config": fonte["config"],
        "split": fonte["split"],
        "offset": offset,
        "length": tamanho,
    })
    return _get_json(f"{API}/rows?{consulta}")


# ─── Áudio ───────────────────────────────────────────────────────────────────
def _f0_mediana(audio: np.ndarray, sr: int) -> float:
    """F0 mediana (Hz) do trecho, com `pyin`.

    A autocorrelação simples errava uma oitava em vozes masculinas graves
    (dava 220 Hz a um homem de 54 anos), e é essa medida que valida se o género
    dos metadados corresponde à voz. `pyin` é mais lento e muito mais fiável.
    """
    try:
        import librosa
        f0, _, _ = librosa.pyin(
            np.asarray(audio, dtype="float32"), fmin=60.0, fmax=400.0, sr=sr,
            frame_length=2048,
        )
        valores = f0[np.isfinite(f0)] if f0 is not None else np.array([])
        if valores.size:
            return round(float(np.median(valores)), 1)
    except Exception:                                        # noqa: BLE001
        pass
    # Recurso: autocorrelação, com preferência pelo primeiro pico forte (evita
    # metade do período, que é o erro de oitava).
    janela = int(0.04 * sr)
    salto = janela // 2
    baixo, alto = int(sr / 400), int(sr / 60)
    valores = []
    for inicio in range(0, max(1, len(audio) - janela), salto):
        trecho = audio[inicio:inicio + janela]
        if float(np.sqrt(np.mean(trecho ** 2))) < 0.02:
            continue
        trecho = trecho - float(np.mean(trecho))
        corr = np.correlate(trecho, trecho, mode="full")[janela - 1:]
        corr = corr / (corr[0] or 1.0)
        recorte = corr[baixo:alto]
        if not len(recorte):
            continue
        pico = float(np.max(recorte))
        if pico < 0.3:
            continue
        # Primeiro lag que já vale 90% do pico (evita o dobro do período).
        primeiro = int(np.argmax(recorte >= pico * 0.9)) + baixo
        valores.append(sr / primeiro)
    return round(float(np.median(valores)), 1) if valores else 0.0


def _genero_da_voz(f0: float, centroide: float) -> str:
    """Género pelo som: 'f', 'm' ou '' quando não há pista que decida.

    A altura (F0 mediana) manda quando está fora da zona ambígua: uma voz
    masculina de 110-140 Hz é homem mesmo que a gravação tenha ruído que
    suba o centroide espectral, e uma voz de 170 Hz ou mais é mulher mesmo
    com centroide baixo. Só na zona ambígua (140-170 Hz, ou sem F0) é que o
    centroide espectral decide; se também não decidir, devolve-se '' e o
    trecho é descartado.
    """
    if f0:
        if f0 >= F0_FEMININA_MIN:
            return "f"
        if f0 <= F0_MASCULINA_MAX:
            return "m"
    if centroide:
        if centroide >= CENTROIDE_FEMININA_MIN:
            return "f"
        if centroide <= CENTROIDE_MASCULINA_MAX:
            return "m"
    return ""


def _importar_audio(origem: Path, destino: Path, inicio: float | None = None,
                    fim: float | None = None,
                    ajuste: float = 1.0,
                    duracao_min: float = DURACAO_MIN) -> dict | None:
    """Corta (opcional), normaliza (mono 24 kHz, nível estável) e mede.

    `ajuste` desfaz um artefacto de reamostragem do corpus (por exemplo 0,6667
    quando o áudio é 1,5× mais rápido e mais agudo do que devia: devolve o
    tom e o tempo ao original). Devolve `None` quando o áudio não serve —
    curto, longo ou ilegível — para o chamador tentar outro trecho.
    """
    import subprocess

    destino.parent.mkdir(parents=True, exist_ok=True)
    tmp = destino.with_suffix(".tmp.wav")
    entrada: list[str] = []
    if inicio is not None and fim is not None and fim > inicio:
        entrada = ["-ss", f"{max(0.0, inicio):.3f}",
                   "-t", f"{(fim - inicio):.3f}"]
    filtros = []
    if abs(ajuste - 1.0) > 1e-3:
        # asetrate + aresample = reamostragem; corrige tom E tempo de uma vez,
        # que é o que um erro de taxa faz.
        filtros.append(f"asetrate=24000*{ajuste:.6f}")
        filtros.append("aresample=24000")
    filtros += ["highpass=f=70", "loudnorm=I=-19:TP=-2:LRA=11"]
    cmd = [
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
        *entrada, "-i", str(origem),
        "-ac", "1", "-ar", "24000",
        "-af", ",".join(filtros),
        "-c:a", "pcm_s16le", str(tmp),
    ]
    try:
        subprocess.run(cmd, capture_output=True, check=True, timeout=300, **no_window_kwargs())
    except Exception as exc:                                 # noqa: BLE001
        log(f"      ⚠️ ffmpeg falhou: {exc}")
        tmp.unlink(missing_ok=True)
        return None

    try:
        audio, sr = sf.read(str(tmp), dtype="float32", always_2d=False)
    except Exception as exc:                                 # noqa: BLE001
        log(f"      ⚠️ áudio ilegível: {exc}")
        tmp.unlink(missing_ok=True)
        return None
    if getattr(audio, "ndim", 1) > 1:
        audio = audio.mean(axis=1)

    # Silêncio nas pontas: uma referência com 3 s de silêncio inicial ensina o
    # modelo a começar a falar tarde.
    try:
        import librosa
        recortado, _ = librosa.effects.trim(audio, top_db=35)
        if len(recortado) > sr:                              # pelo menos 1 s
            audio = recortado
    except Exception:                                        # noqa: BLE001
        pass

    duracao = len(audio) / float(sr)
    if duracao < duracao_min or duracao > DURACAO_MAX:
        tmp.unlink(missing_ok=True)
        return None

    sf.write(str(destino), audio, sr)
    tmp.unlink(missing_ok=True)
    return {
        "duracao_s": round(duracao, 2),
        "rms": round(float(np.sqrt(np.mean(audio.astype("float64") ** 2))), 4),
        "f0_hz": _f0_mediana(audio, sr),
        "amostragem": sr,
    }


# ─── Cobertura da transcrição ────────────────────────────────────────────────
# Uma referência do banco é uma fala contínua: o texto tem de cobrir o áudio
# todo. A `falar_516` ficou com 20,17 s de áudio e 165 caracteres (o texto do
# 1.º segmento STM, «…ao CDS, ou se.»), porque o passo dos trechos curtos usou
# o ficheiro inteiro com o texto de um só segmento; a transcrição cobria ~75%
# do áudio. Medido nas 18 vozes FalAR legítimas: 10,6-20,1 caracteres por
# segundo de fala (mínimo na `falar_420`); o texto truncado da `falar_516` dá
# 8,2 (8,8 por segundo de fala ativa). O limiar de 10,0 fica entre os dois.
COBERTURA_CHARS_S_MIN = 10.0
_PAUSA_NIVEL_RMS = 0.008      # 20 ms com RMS abaixo disto é pausa/silêncio
_PAUSA_JANELA_S = 0.02


def _duracao_com_fala_s(caminho: Path, duracao_s: float = 0.0) -> float:
    """Segundos do áudio em que há fala (exclui pausas e silêncios)."""
    try:
        audio, sr = sf.read(str(caminho), dtype="float32", always_2d=False)
    except Exception:                                        # noqa: BLE001
        return float(duracao_s)
    if getattr(audio, "ndim", 1) > 1:
        audio = audio.mean(axis=1)
    if not len(audio) or not sr:
        return float(duracao_s)
    janela = max(1, int(_PAUSA_JANELA_S * sr))
    quadros = audio[: len(audio) // janela * janela].reshape(-1, janela)
    if not len(quadros):
        return float(duracao_s)
    rms = np.sqrt(np.mean(quadros.astype("float64") ** 2, axis=1))
    ativos = int(np.count_nonzero(rms >= _PAUSA_NIVEL_RMS))
    return ativos * janela / float(sr)


def _transcricao_cobre_audio(texto: str, duracao_s: float) -> bool:
    """True se o texto for compatível com falar durante toda a duração dada.

    `duracao_s` é o tempo com fala (não conta pausas). Abaixo de ~10 caracteres
    por segundo, o texto não chega para encher o áudio: é sinal de transcrição
    parcial (p. ex. só um segmento de um áudio maior).
    """
    texto = re.sub(r"\s+", " ", (texto or "").strip())
    if not texto or duracao_s <= 0:
        return False
    return len(texto) / duracao_s >= COBERTURA_CHARS_S_MIN


def _medir_neutralidade(origem: Path, inicio: float | None, fim: float | None,
                        texto: str) -> dict:
    """Métricas de entrega de um trecho, para escolher o menos exaltado.

    Mede-se no áudio CRU (antes do `loudnorm`): normalizar o nível apagaria
    exatamente o sinal que interessa — a dinâmica de quem grita.
    """
    import subprocess

    tmp = origem.with_suffix(".medir.wav")
    entrada: list[str] = []
    if inicio is not None and fim is not None and fim > inicio:
        entrada = ["-ss", f"{max(0.0, inicio):.3f}", "-t", f"{(fim - inicio):.3f}"]
    try:
        subprocess.run(
            ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
             *entrada, "-i", str(origem), "-ac", "1", "-ar", "24000",
             "-c:a", "pcm_s16le", str(tmp)],
            capture_output=True, check=True, timeout=120,
            **no_window_kwargs(),
        )
        audio, sr = sf.read(str(tmp), dtype="float32", always_2d=False)
    except Exception as exc:                                 # noqa: BLE001
        log(f"      ⚠️ não foi possível medir a entrega: {exc}")
        return {}
    finally:
        tmp.unlink(missing_ok=True)

    if getattr(audio, "ndim", 1) > 1:
        audio = audio.mean(axis=1)
    if not len(audio):
        return {}

    clipes = float(np.mean(np.abs(audio) >= 0.985))
    janela = max(1, int(0.4 * sr))
    quadros = audio[: len(audio) // janela * janela].reshape(-1, janela)
    rms = (np.sqrt(np.mean(quadros.astype("float64") ** 2, axis=1))
           if len(quadros) else np.array([]))
    rms_cv = float(np.std(rms) / (np.mean(rms) + 1e-9)) if rms.size else 0.0

    f0_hz = 0.0
    semitons = 0.0
    centroide = 0.0
    try:
        import librosa
        amostra = np.asarray(audio, dtype="float32")
        f0, _, _ = librosa.pyin(amostra, fmin=60.0, fmax=400.0, sr=sr,
                                frame_length=2048)
        valores = f0[np.isfinite(f0)] if f0 is not None else np.array([])
        if valores.size > 10:
            p25, p75 = np.percentile(valores, [25, 75])
            f0_hz = float(np.median(valores))
            if p25 > 0:
                semitons = float(12.0 * math.log2(max(p75, 1.0) / p25))
        centroide = float(np.median(
            librosa.feature.spectral_centroid(y=amostra, sr=sr)))
    except Exception:                                        # noqa: BLE001
        pass

    excl = texto.count("!") / max(1, len(texto)) * 1000.0
    return {
        "neutralidade": round(semitons + 4.0 * rms_cv + 40.0 * clipes + 0.4 * excl, 2),
        "f0_hz": round(f0_hz, 1),
        "centroide_hz": round(centroide, 0),
        "genero": _genero_da_voz(f0_hz, centroide),
        "f0_semitons_iqr": round(semitons, 2),
        "rms_cv": round(rms_cv, 3),
        "clipes": round(clipes, 5),
        "exclamacoes": round(excl, 2),
        "duracao_s": round(len(audio) / float(sr), 2),
    }


def _juntar_trechos(caminhos: list[Path], destino_tmp: Path) -> Path | None:
    """Junta falas curtas do MESMO falante numa referência utilizável.

    É para fontes sem fronteiras anotadas (ex.: CAMÕES SI): cada fala tem 3-5 s
    e uma referência precisa de 9-18 s. As transcrições são juntadas na mesma
    ordem, pelo que o texto de referência continua a corresponder ao áudio.
    """
    pedacos = []
    sr_ref = 0
    for caminho in caminhos:
        try:
            audio, sr = sf.read(str(caminho), dtype="float32", always_2d=False)
        except Exception:                                    # noqa: BLE001
            continue
        if getattr(audio, "ndim", 1) > 1:
            audio = audio.mean(axis=1)
        if not len(audio):
            continue
        sr_ref = sr_ref or sr
        pedacos.append(audio)
    if not pedacos:
        return None
    pausa = np.zeros(int(0.35 * (sr_ref or 24000)), dtype="float32")
    juntos = []
    for indice, pedaco in enumerate(pedacos):
        if indice:
            juntos.append(pausa)
        juntos.append(pedaco)
    destino_tmp.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(destino_tmp), np.concatenate(juntos), sr_ref or 24000)
    return destino_tmp if destino_tmp.is_file() else None


# ─── Índice ──────────────────────────────────────────────────────────────────
def ler_indice() -> dict:
    caminho = voice_bank.index_path()
    if not caminho.is_file():
        return {"versao": 1, "vozes": []}
    try:
        dados = json.loads(caminho.read_text(encoding="utf-8"))
    except Exception as exc:                                 # noqa: BLE001
        log(f"⚠️ Índice ilegível ({exc}); a começar de novo.")
        return {"versao": 1, "vozes": []}
    dados.setdefault("vozes", [])
    _limpar_em_falta(dados)
    return dados


def _limpar_em_falta(dados: dict) -> int:
    """Tira do índice as vozes cujo ficheiro de áudio já não existe no disco.

    Aconteceu neste projeto: o índice dizia 13 vozes e o banco estava vazio
    (as gravações tinham saído do disco), pelo que `--listar` e o LEIA-ME
    contavam vozes que a app não tinha — e as metas pareciam mais perto do que
    estavam. Uma voz sem ficheiro não é clone de ninguém: sai do índice, e as
    gravações voltam com `--pacote`, `--wav` ou `--pasta`.
    """
    em_falta = {
        str(v.get("id")) for v in dados["vozes"]
        if not (voice_bank.bank_dir() / str(v.get("wav") or "")).is_file()
    }
    if not em_falta:
        return 0
    dados["vozes"] = [v for v in dados["vozes"]
                      if str(v.get("id")) not in em_falta]
    nomes = sorted(em_falta)
    log(f"🗑️ {len(nomes)} voz(es) do índice sem ficheiro de áudio — a entrada "
        f"sai (não contam para as metas): {', '.join(nomes[:8])}"
        + (" …" if len(nomes) > 8 else ""))
    gravar_indice(dados)
    return len(nomes)


def gravar_indice(dados: dict) -> None:
    caminho = voice_bank.index_path()
    caminho.parent.mkdir(parents=True, exist_ok=True)
    dados["atualizado"] = datetime.now().isoformat(timespec="seconds")
    tmp = caminho.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(dados, ensure_ascii=False, indent=2),
                   encoding="utf-8")
    tmp.replace(caminho)
    voice_bank.vozes(forcar=True)


def _adicionar(dados: dict, entrada: dict) -> None:
    dados["vozes"] = [v for v in dados["vozes"] if v.get("id") != entrada["id"]]
    dados["vozes"].append(entrada)
    dados["vozes"].sort(key=lambda v: (str(v.get("categoria")), str(v.get("id"))))


def _preservar_estado(entrada: dict, anteriores: dict[str, dict],
                      rel: str) -> None:
    """Mantém no índice as marcas manuais do índice anterior.

    A reindexação volta a medir e a montar a entrada a partir do catálogo; sem
    isto, uma voz marcada à mão como ``utilizavel: false`` voltava a ficar
    utilizável na reindexação seguinte.

    Também mantém a transcrição (``texto``) que dá a clonagem ICL: o catálogo
    não a traz (o ``sampleSentence`` é a frase pedida ao Gemini, não o que o
    WAV diz), e apagá-la na reindexação devolvia a voz à clonagem só pelo
    timbre (x-vector), menos estável. A transcrição só se mantém se o áudio
    não mudou desde a última indexação (hash igual ou ausente): uma gravação
    substituída precisa de transcrição nova.
    """
    anterior = anteriores.get(rel)
    if not isinstance(anterior, dict):
        return
    for chave in ("utilizavel", "motivo_desutilizacao"):
        if chave in anterior:
            entrada[chave] = anterior[chave]
    texto = str(anterior.get("texto") or "").strip()
    antigo_hash = str(anterior.get("wav_hash") or "")
    novo_hash = str(entrada.get("wav_hash") or "")
    if texto and (not antigo_hash or antigo_hash == novo_hash):
        entrada["texto"] = texto
        if anterior.get("texto_origem"):
            entrada["texto_origem"] = anterior["texto_origem"]


def _por_categoria(dados: dict) -> dict[str, list[dict]]:
    mapa: dict[str, list[dict]] = {}
    for item in dados["vozes"]:
        mapa.setdefault(str(item.get("categoria") or ""), []).append(item)
    return mapa


# ─── Metas do banco ─────────────────────────────────────────────────────────
# Quantas vozes de cada tipo fazem falta para um elenco completo: um narrador,
# crianças, jovens, adultos e idosos dos dois géneros. Não é um limite — é o
# alvo que diz o que ainda falta (`--listar` e o LEIA-ME mostram a diferença).
OBJETIVO = {
    "narrador": 1,
    "crianca_f": 10, "crianca_m": 10,
    "jovem_f": 10, "jovem_m": 10,
    "adulto_f": 20, "adulto_m": 20,
    "idoso_f": 5, "idoso_m": 5,
}


# ─── Pacotes de vozes já separadas por categoria ─────────────────────────────
# Uma pasta com uma subpasta por tipo de voz — o formato de quem descarrega (ou
# grava) vozes para os papéis de um livro:
#
#   audios/                    python tools/banco_vozes.py --pacote audios
#     criança_menina/   (5 ficheiros)
#     criança_menino/   (3 ficheiros)
#     mulher/           homem/
#     jovem_mulher/     jovem_homem/
#     idosa/            idoso/
#
# Cada ficheiro é UMA pessoa (não se procura quem fala dentro dele) e o nome da
# subpasta decide a categoria. O género do áudio é medido e fica no relatório,
# para poder ser auditado com `--ouvir`. Os nomes são lidos sem acentos e sem
# maiúsculas: `criança_menina` = `crianca_menina` = `menina`.
PASTAS_CATEGORIA: dict[str, str] = {
    # crianças
    "crianca_f": "crianca_f", "crianca_feminina": "crianca_f",
    "crianca_menina": "crianca_f", "criancas_meninas": "crianca_f",
    "menina": "crianca_f", "meninas": "crianca_f",
    "crianca_m": "crianca_m", "crianca_masculina": "crianca_m",
    "crianca_menino": "crianca_m", "criancas_meninos": "crianca_m",
    "menino": "crianca_m", "meninos": "crianca_m",
    # adultos
    "adulto_f": "adulto_f", "mulher": "adulto_f", "mulheres": "adulto_f",
    "mulher_adulta": "adulto_f",
    "adulto_m": "adulto_m", "homem": "adulto_m", "homens": "adulto_m",
    "homem_adulto": "adulto_m",
    # jovens
    "jovem_f": "jovem_f", "jovem_mulher": "jovem_f",
    "mulher_jovem": "jovem_f", "rapariga": "jovem_f",
    "jovem_m": "jovem_m", "jovem_homem": "jovem_m",
    "homem_jovem": "jovem_m", "rapaz": "jovem_m",
    # idosos
    "idoso_f": "idoso_f", "idosa": "idoso_f", "idosas": "idoso_f",
    "idoso_m": "idoso_m", "idoso": "idoso_m", "idosos": "idoso_m",
    # narração
    "narrador": "narrador", "narradora": "narrador",
}


def _converter_para_wav(origem: Path, destino: Path) -> bool:
    """Cópia de trabalho do ficheiro (mono 24 kHz) para analisar e cortar.

    Os ficheiros dos pacotes são MP3/M4A de estúdio (44,1-48 kHz, estéreo) e o
    resto do importador (janelas, cortes, medições) lê WAV com soundfile e
    assume uma taxa só. A conversão é a mesma que o motor faz aos WAVs do
    utilizador: mono, 24 kHz, PCM.
    """
    destino.parent.mkdir(parents=True, exist_ok=True)
    try:
        subprocess.run(
            ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
             "-i", str(origem), "-ac", "1", "-ar", "24000",
             "-c:a", "pcm_s16le", str(destino)],
            capture_output=True, check=True, timeout=600,
            **no_window_kwargs(),
        )
    except Exception as exc:                                 # noqa: BLE001
        log(f"   ⚠️ não foi possível converter {origem.name}: {exc}")
        return False
    return destino.is_file() and destino.stat().st_size > 1024


def _trechos_do_pacote(normalizado: Path, marca: str,
                       audicoes: int) -> list[dict]:
    """Trechos candidatos de um ficheiro do pacote, do mais calmo para o resto.

    Cada ficheiro é uma pessoa: procura-se a locução contínua mais calma de
    9-18 s, partindo do início, do meio e do fim de cada locução (a mesma voz
    muda de entrega ao longo de uma demo, e é a entrega que atravessa a
    clonagem).
    """
    janelas = _janelas_de_fala(normalizado, janela_s=JANELA_FINA_S,
                               passo_s=PASSO_FINO_S, com_assinatura=False)
    cortes: list[tuple[float, float]] = []
    for corrida in _corridas(janelas):
        inicio = float(corrida[0]["inicio"])
        fim = float(corrida[-1]["fim"])
        duracao = fim - inicio
        if duracao < DURACAO_MIN:
            continue
        comprimento = min(duracao, DURACAO_IDEAL[1])
        for posicao in {inicio, inicio + (duracao - comprimento) / 2.0,
                        fim - comprimento}:
            inicio_corte = max(0.0, round(posicao, 3))
            cortes.append((inicio_corte,
                           round(inicio_corte + comprimento, 3)))
    candidatos: list[dict] = []
    for indice, (inicio, fim) in enumerate(cortes[: max(3, audicoes * 2)]):
        prova = _cortar(normalizado, inicio, fim, f"{marca}_{indice}")
        if prova is None:
            continue
        entrega = _medir_neutralidade(prova, None, None, "")
        if not entrega:
            prova.unlink(missing_ok=True)
            continue
        candidatos.append({"caminho": prova, "entrega": entrega})
    candidatos.sort(key=lambda c: c["entrega"].get("neutralidade", 99.0))
    return candidatos


def _duracao(caminho: Path) -> float | None:
    """Duração do ficheiro em segundos (None quando o soundfile não o lê)."""
    try:
        return float(sf.info(str(caminho)).duration)
    except Exception:                                        # noqa: BLE001
        return None


def _referencia_de_gravacao(origem: Path, destino: Path, marca: str,
                            provas: Path,
                            audicoes: int) -> tuple[dict | None, dict]:
    """Escreve em `destino` a melhor referência de clonagem desta gravação.

    Uma gravação que já caiba em 6-25 s de fala entra tal e qual (normalizada);
    uma mais longa — uma leitura de minutos — não serve de referência e dela
    escolhe-se o trecho contínuo mais calmo de 9-18 s, o mesmo critério dos
    pacotes. Devolve `(medidas, entrega)`; `medidas` é `None` quando não há
    fala utilizável e `entrega` é {} quando não foi possível medi-la.
    """
    entrega: dict = {}
    duracao = _duracao(origem)
    if duracao is not None and duracao <= DURACAO_MAX:
        # A entrega mede-se no áudio CRU (antes do `loudnorm`): é a dinâmica
        # que interessa, e normalizar o nível apagá-la-ia.
        entrega = _medir_neutralidade(origem, None, None, "")
        medidas = _importar_audio(origem, destino)
        return (medidas, entrega) if medidas else (None, entrega)
    # Sem duração conhecida (formatos que o soundfile não lê) ou logo acima do
    # limite (o recorte do silêncio das pontas pode fazê-la caber) tenta-se o
    # ficheiro inteiro antes de procurar um trecho.
    if duracao is None or duracao <= DURACAO_MAX + 5.0:
        medidas = _importar_audio(origem, destino)
        if medidas is not None:
            return medidas, entrega
    normalizado = provas / f"{marca}_origem.wav"
    if not _converter_para_wav(origem, normalizado):
        return None, entrega
    candidatos: list[dict] = []
    try:
        candidatos = _trechos_do_pacote(normalizado, marca, audicoes)
        for candidato in candidatos:
            medidas = _importar_audio(candidato["caminho"], destino)
            if medidas is not None:
                return medidas, candidato["entrega"]
        return None, entrega
    finally:
        normalizado.unlink(missing_ok=True)
        for resto in candidatos:
            resto["caminho"].unlink(missing_ok=True)


def _importar_ficheiro(origem: Path, categoria: str, voz_id: str, dados: dict,
                       provas: Path, *, audicoes: int,
                       transcrever: bool) -> bool:
    """Importa UM ficheiro do pacote (uma pessoa) para a categoria indicada."""
    destino = voice_bank.bank_dir() / categoria / f"{voz_id}.wav"
    medidas, entrega = _referencia_de_gravacao(origem, destino, voz_id, provas,
                                               audicoes)
    if medidas is None:
        log(f"   ⚠️ {voz_id}: sem locução de {DURACAO_MIN:.0f}-"
            f"{DURACAO_MAX:.0f} s em {origem.name}.")
        return False
    letra = categoria.rsplit("_", 1)[-1]
    letra = letra if letra in ("f", "m") else ""
    genero_medido = str(entrega.get("genero") or "")
    texto = _transcrever(destino) if transcrever else ""
    if texto and not _transcricao_cobre_audio(
            texto, _duracao_com_fala_s(destino, medidas["duracao_s"])):
        log(f"   ⚠️ {voz_id}: a transcrição ({len(texto)} car.) não cobre "
            f"{medidas['duracao_s']} s de áudio — fica sem texto.")
        texto = ""
    _adicionar(dados, {
        "id": voz_id,
        "categoria": categoria,
        # O género vem da PASTA (é a curadoria de quem organizou as vozes); a
        # medição fica ao lado, para o relatório a poder mostrar e o utilizador
        # a poder ouvir e corrigir.
        "genero": letra,
        "genero_medido": genero_medido,
        "wav": f"{categoria}/{voz_id}.wav",
        "texto": texto,
        "fonte": "pacote",
        "fonte_dataset": str(origem),
        "fonte_url": "",
        "licenca": "por confirmar",
        "credito": (f"Voz da pasta {origem.parent.name}/ "
                    f"({origem.name})"),
        "falante": voz_id,
        "f0_hz": medidas["f0_hz"],
        "rms": medidas["rms"],
        "duracao_s": medidas["duracao_s"],
        "neutralidade": entrega.get("neutralidade", 0.0),
        "entrega": entrega,
        "criado": datetime.now().isoformat(timespec="seconds"),
    })
    gravar_indice(dados)
    aviso = ""
    if letra and genero_medido and genero_medido != letra:
        aviso = (f"  ⚠️ a medição diz "
                 f"{'feminina' if genero_medido == 'f' else 'masculina'}"
                 f" (F0 {medidas['f0_hz']} Hz) — ouve antes de usar")
    log(f"   ✅ {voz_id} → {categoria} ({medidas['duracao_s']}s, "
        f"F0 {medidas['f0_hz']} Hz, "
        f"entrega {entrega.get('neutralidade')}){aviso}")
    return True


def escrever_leia_me(dados: dict) -> None:
    """Relatório legível do banco: o que existe, de onde veio e com que licença."""
    voice_bank.bank_dir().mkdir(parents=True, exist_ok=True)
    caminho = voice_bank.bank_dir() / "LEIA-ME.md"
    linhas = [
        "# Banco de vozes PT-PT",
        "",
        "Gravações usadas como referência de clonagem pelas personagens. "
        "Construído por `tools/banco_vozes.py`; as vozes do catálogo do "
        "Gemini Studio foram fornecidas pelo utilizador. `texto` é a "
        "transcrição do próprio WAV; as gravações que são anúncio ou "
        "atendimento telefónico estão desativadas.",
        "",
        "| categoria | vozes ativas | fontes |",
        "|---|---|---|",
    ]
    mapa = _por_categoria(dados)
    # As vozes desativadas (`utilizavel: false`) continuam no índice e na
    # tabela final, mas não são oferecidas nem contam para as metas: mostrá-las
    # aqui fazia o banco parecer maior do que a escolha tem à disposição.
    mapa_ativas = _por_categoria({
        "vozes": [v for v in dados["vozes"] if voice_bank.voz_utilizavel(v)],
    })
    for categoria in voice_bank.CATEGORIAS:
        todas = mapa.get(categoria) or []
        if not todas:
            continue
        vozes = mapa_ativas.get(categoria) or []
        fontes = sorted({str(v.get("fonte") or "?") for v in vozes})
        desativadas = len(todas) - len(vozes)
        extra = f" ({desativadas} desativadas)" if desativadas else ""
        linhas.append(
            f"| {categoria} ({voice_bank.ROTULOS.get(categoria, '')}) | "
            f"{len(vozes)}{extra} | {', '.join(fontes) or '—'} |"
        )
    linhas += [
        "",
        "## O que falta (metas do banco)",
        "",
        "Só contam as vozes ativas; as desativadas aparecem com «(desativada)» "
        "na tabela final e não são escolhidas.",
        "",
        "| categoria | vozes ativas | alvo | falta |",
        "|---|---|---|---|",
    ]
    for categoria in voice_bank.CATEGORIAS:
        alvo = OBJETIVO.get(categoria, 0)
        if not alvo:
            continue
        quantas = len(mapa_ativas.get(categoria) or [])
        linhas.append(f"| {categoria} | {quantas} | {alvo} | "
                      f"{max(0, alvo - quantas)} |")
    linhas += [
        "",
        "## De onde pode vir uma voz",
        "",
        "Só áudio que se tenha o direito de usar. Bancos de locutores "
        "comerciais (o tipo de site que vende demos de locutores "
        "profissionais) vendem LICENÇAS DE USO POR PROJETO: a demo serve para "
        "escolher a voz, não autoriza clonagem, treino de modelos nem TTS — "
        "clonar uma demo dessas é usar a voz de uma pessoa sem autorização "
        "(e viola os termos do banco). As fontes legítimas são: gravação "
        "própria (`--wav`), locução contratada com licença que permita "
        "síntese, áudio que se tenha o direito de usar (os teus podcasts ou "
        "vídeos, com crédito) e corpora públicos como o FalAR-TTS ou o "
        "CAMÕES SI (CC BY 4.0), cujo crédito fica neste ficheiro.",
        "",
        "## Vozes (auditar antes de usar)",
        "",
        f"`entrega` é a medida de exaltação do trecho (mais baixo = mais "
        f"calmo; acima de {NEUTRALIDADE_MAX:.0f} é discurso exaltado). "
        "Ouve-se uma voz com `--ouvir <id>`.",
        "",
        "Sem transcrição (`texto` vazio no índice), a voz é clonada só pelo "
        "timbre; com transcrição, a clonagem alinha o texto com o áudio "
        "(modo ICL) e fica mais estável. `--transcrever` preenche-a na "
        "importação (precisa de `pip install faster-whisper`).",
        "",
        "| id | categoria | idade | voz | medida no áudio | duração | F0 | entrega |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for voz in sorted(dados["vozes"],
                      key=lambda v: (str(v.get("categoria")),
                                     str(v.get("id")))):
        letra = str(voz.get("genero") or "").upper()
        medida = {"f": "F", "m": "M"}.get(
            str(voz.get("genero_medido") or ""), "—")
        if medida != "—" and letra and medida != letra:
            aviso = " ⚠️ mede o contrário"
        elif (voz.get("genero_corpus")
              and str(voz.get("genero_corpus")).lower() != letra.lower()):
            aviso = " (corpus dizia o contrário)"
        else:
            aviso = ""
        marca = ("" if voice_bank.voz_utilizavel(voz)
                 else " (desativada)")
        linhas.append(
            f"| {voz.get('id')}{marca} | {voz.get('categoria')} | "
            f"{voz.get('idade', '?')} | {letra or '?'}{aviso} | {medida} | "
            f"{voz.get('duracao_s', '?')}s | {voz.get('f0_hz', '?')} Hz | "
            f"{voz.get('neutralidade', '-')} |"
        )
    linhas += [
        "",
        "## Como o elenco recebe voz",
        "",
        "A atribuição é feita de uma vez, para o elenco inteiro "
        "(`voice_bank.atribuir_elenco`), antes de as âncoras de voz serem "
        "escritas. As regras vivem em `tts/voice_bank.py`; esta lista é só o "
        "resumo, para não haver duas versões delas:",
        "",
        "- a categoria sai do género e da idade da personagem (descrição de "
        "voz, campo `gender` do elenco e, por último, o nome): criança até "
        "12 anos, jovem 13-24, adulto 25-59, idoso 60+;",
        f"- um menino com menos de {voice_bank.IDADE_MENINA_ATE} anos é "
        "servido pelas vozes de `crianca_f` (menina): as de `crianca_m` são "
        "de rapazes com a voz já mudada. Se não existirem vozes de menina, "
        "fica com a melhor voz masculina que houver;",
        "- categoria vazia cai para a mais próxima SEM trocar de género "
        "(nunca uma criança com voz de mulher);",
        "- a voz de cada personagem sai da hash do seu id: é sempre a mesma "
        "entre execuções (o cache do áudio continua a bater) e não se repete "
        "dentro do mesmo elenco;",
        "- um `.wav` escolhido à mão no painel nunca é substituído pelo banco.",
    ]
    linhas += ["", "## Licenças e créditos", ""]
    fontes: dict[str, dict[str, list[str]]] = {}
    tem_pacote = False
    pastas_pacote = sorted({
        Path(str(v.get("fonte_dataset") or "")).parent.name
        for v in dados["vozes"] if str(v.get("fonte") or "") == "pacote"
    } - {""})
    gemini = [v for v in dados["vozes"] if str(v.get("fonte") or "") == "gemini"]
    for voz in dados["vozes"]:
        chave = str(voz.get("fonte") or "?")
        if chave in ("pacote", "gemini"):
            # Uma linha só para cada coleção: o crédito ficheiro a ficheiro não
            # diz nada (são dezenas/centenas) — o que interessa é a origem.
            tem_pacote = tem_pacote or chave == "pacote"
            continue
        # Uma linha por FONTE, com os créditos e as licenças distintos de todas
        # as vozes dela. Antes usava-se a última voz lida: com dois ficheiros
        # `--wav` o crédito saía sobreposto («Gravação própria. do utilizador.»)
        # e bastava uma reimportação para a linha passar a descrever outra voz.
        info = fontes.setdefault(chave, {})
        for campo, valor in (("créditos", voz.get("credito")),
                             ("licenças", voz.get("licenca")),
                             ("urls", voz.get("fonte_url"))):
            texto = str(valor or "").strip().rstrip(".")
            if texto and texto not in info.setdefault(campo, []):
                info[campo].append(texto)
    rendidas: list[str] = []
    if tem_pacote:
        rendidas.append(
            "- **pacote** — vozes descarregadas pelo utilizador, uma pasta "
            f"por tipo ({', '.join(pastas_pacote) or '—'}). Licença por "
            "confirmar com quem as disponibilizou (ver «De onde pode vir "
            "uma voz», acima)."
        )
    if gemini:
        refs = sorted({str(v.get("tts_voice_ref") or "")
                       for v in gemini} - {""})
        rendidas.append(
            f"- **gemini** — {len(gemini)} vozes sintéticas do catálogo "
            "criado no Gemini Studio pelo utilizador"
            + (f" (vozes Gemini: {', '.join(refs)})" if refs else "")
            + ". Licença: do utilizador; confirma nos termos do Gemini se o "
            "uso comercial do áudio gerado é permitido."
        )
    for chave in sorted(fontes):
        info = fontes[chave]
        linha = f"- **{chave}** — {'; '.join(info.get('créditos') or ['?'])}."
        if info.get("licenças"):
            linha += f" Licença: {', '.join(info['licenças'])}."
        if info.get("urls"):
            linha += f" {' '.join(info['urls'])}"
        rendidas.append(linha)
    linhas += rendidas or ["(sem vozes)"]
    linhas += [
        "",
        "Vozes com licença **CC BY-NC 4.0** não podem ser usadas em trabalho "
        "comercial.",
        "",
        f"Atualizado: {dados.get('atualizado', '-')}",
    ]
    caminho.write_text("\n".join(linhas) + "\n", encoding="utf-8")
    log(f"📝 {caminho}")


# ─── Trechos candidatos ──────────────────────────────────────────────────────
# O FalAR-TTS anota, em cada linha, as falas que pertencem ao áudio, no formato
#   audio/13_1_21_10_0001.wav 1 686 0.031 12.738 <o,f0,unknown>  Senhor presidente…
_STM_RE = re.compile(
    r"^(?P<ficheiro>\S+)\s+\S+\s+(?P<falante>\S+)\s+(?P<inicio>[0-9.]+)\s+"
    r"(?P<fim>[0-9.]+)\s+\S+\s+(?P<resto>.*)$"
)


def _segmentos_stm(linha: dict, fonte: dict, falante: str) -> list[dict]:
    """Trechos (início, fim, texto) que o corpus anota dentro deste áudio."""
    coluna = str(fonte.get("col_segmentos") or "")
    if not coluna:
        return []
    out: list[dict] = []
    for parte in str(linha.get(coluna) or "").splitlines():
        match = _STM_RE.match(parte.strip())
        if not match or match.group("falante") != str(falante):
            continue
        try:
            inicio = float(match.group("inicio"))
            fim = float(match.group("fim"))
        except ValueError:
            continue
        texto = re.sub(r"<[^>]*>", " ", match.group("resto"))
        texto = re.sub(r"\[[^\]]*\]\s*$", "", texto).strip()
        if not texto or fim <= inicio:
            continue
        out.append({"inicio": inicio, "fim": fim, "texto": texto,
                    "duracao": round(fim - inicio, 2)})
    return out


def _stm_so_do_falante(linha: dict, fonte: dict, falante: str) -> bool:
    """True se todos os segmentos STM da linha forem do falante dado."""
    coluna = str(fonte.get("col_segmentos") or "")
    if not coluna:
        return False
    vistos = 0
    for parte in str(linha.get(coluna) or "").splitlines():
        match = _STM_RE.match(parte.strip())
        if not match:
            continue
        vistos += 1
        if match.group("falante") != str(falante):
            return False
    return vistos > 0


def _f0_na_faixa(categoria: str, f0: float) -> bool:
    """True se o F0 medido cabe na faixa de F0 da categoria.

    Uma voz fora da faixa não é oferecida pela escolha
    (`voice_bank.f0_plausivel`); importá-la só enchia o banco com vozes que
    nunca saem. Sem F0 medido, aceita-se.
    """
    from tts.f0_calibration import FAIXAS_F0, f0_em_faixa

    return f0_em_faixa(f0, FAIXAS_F0.get(categoria))


def _candidatos(falas: list[dict], fonte: dict, falante: str) -> list[dict]:
    """Trechos candidatos a referência, do melhor para o pior.

    Prefere-se o que caia na janela ideal (9-18 s): abaixo disso há pouca voz
    para clonar, acima atrasa cada segmento sintetizado. Empate decidido pela
    qualidade da transcrição do corpus (CER/WER).
    """
    candidatos: list[dict] = []
    for linha in falas:
        audio = (linha.get(fonte["col_audio"]) or [{}])
        audio = (audio[0] if audio and isinstance(audio[0], dict)
                 else {})
        url = audio.get("src")
        if not url:
            continue
        segmentos = _segmentos_stm(linha, fonte, falante)
        texto_linha = str(linha.get(fonte["col_texto"]) or "").strip()
        if not segmentos:
            if texto_linha:
                segmentos = [{"inicio": None, "fim": None, "texto": texto_linha,
                              "duracao": None}]
        try:
            qualidade = float(linha.get(fonte["col_qualidade"]))
        except (TypeError, ValueError):
            qualidade = 1.0
        # Fontes com segmentos anotados (FalAR): a linha inteira, com o texto
        # de referência (`ref_trans_clean`), é a única transcrição que cobre o
        # áudio todo. Só entra quando o áudio cabe em DURACAO_MAX e o STM não
        # tem outros falantes; os segmentos ficam de alternativa para quando a
        # linha inteira não servir (mais de 25 s ou texto que não cobre).
        if (segmentos and texto_linha
                and segmentos[0]["inicio"] is not None
                and _stm_so_do_falante(linha, fonte, falante)):
            inicio_linha = min(s["inicio"] for s in segmentos)
            fim_linha = max(s["fim"] for s in segmentos)
            if fim_linha - inicio_linha <= DURACAO_MAX:
                candidatos.append({
                    "inicio": None, "fim": None, "texto": texto_linha,
                    "duracao": None, "linha_inteira": True,
                    "url": url, "qualidade": qualidade,
                })
        for segmento in segmentos:
            candidato = dict(segmento)
            candidato.update({"url": url, "qualidade": qualidade})
            candidatos.append(candidato)

    centro = sum(DURACAO_IDEAL) / 2

    def ordem(candidato: dict):
        duracao = candidato.get("duracao")
        if duracao is None:
            distancia = 0.3
        elif duracao < DURACAO_MIN or duracao > DURACAO_MAX:
            distancia = 5.0 + abs(duracao - centro) / 10.0
        else:
            distancia = abs(duracao - centro) / 20.0
        return (distancia, candidato.get("qualidade", 1.0))

    return sorted(candidatos, key=ordem)


# ─── Construção a partir de um corpus ────────────────────────────────────────
def construir_fonte(fonte_nome: str, categorias: list[str], por_categoria: int,
                    dados: dict, max_pedidos: int = 40,
                    tamanho_pagina: int = 100, pausa: float = 0.4,
                    refazer: bool = False, audicoes: int = 3,
                    ajuste: float = 1.0) -> int:
    fonte = FONTES[fonte_nome]
    prefixo = fonte["prefixo"]

    faltam = {categoria: por_categoria - len(
              _por_categoria(dados).get(categoria) or [])
              for categoria in categorias}
    if not refazer:
        faltam = {c: n for c, n in faltam.items() if n > 0}
    if not faltam:
        log(f"✅ {fonte_nome}: todas as categorias pedidas já estão completas.")
        return 0
    log(f"📚 {fonte_nome} ({fonte['dataset']}, {fonte['licenca']}) — faltam: "
        + ", ".join(f"{c}:{n}" for c, n in sorted(faltam.items())))

    existentes = {str(v.get("id")) for v in dados["vozes"]}
    adicionados = 0
    offset = 0
    pedidos = 0
    falantes_vistos: set[str] = set()
    while faltam and pedidos < max_pedidos:
        try:
            pagina = paginas(fonte, offset, tamanho_pagina)
        except Exception as exc:                             # noqa: BLE001
            log(f"❌ {exc}")
            break
        pedidos += 1
        linhas = pagina.get("rows") or []
        if not linhas:
            log("⏹️ fim do corpus.")
            break
        total = int(pagina.get("num_rows_total") or 0)

        por_falante: dict[str, list[dict]] = {}
        for item in linhas:
            linha = item.get("row") or {}
            falante = str(linha.get(fonte["col_falante"]) or "")
            if falante:
                por_falante.setdefault(falante, []).append(linha)

        for falante, falas in por_falante.items():
            if falante in falantes_vistos:
                continue
            falantes_vistos.add(falante)
            voz_id = f"{prefixo}_{falante}"
            if voz_id in existentes:
                continue
            linha0 = falas[0]
            letra = _GENERO_LETRA.get(
                str(linha0.get(fonte["col_genero"]) or "").strip().lower(), "")
            try:
                # O CAMÕES traz a idade como "16.0": aceita os dois formatos.
                idade = int(float(str(linha0.get(fonte["col_idade"])
                                      or "").strip()))
            except (TypeError, ValueError):
                idade = None
            if idade is None:
                continue
            # A idade decide a faixa; o género decide-se depois, pelo som.
            faixa = voice_bank.categoria_base("m", idade).rsplit("_", 1)[0]
            if not any(faltam.get(f"{faixa}_{g}", 0) > 0 for g in ("f", "m")):
                continue

            candidatos = _candidatos(falas, fonte, falante)
            if not candidatos:
                continue
            # Pasta de trabalho: a categoria só é conhecida depois de se medir
            # a voz, e as provas são apagadas no fim.
            destino = voice_bank.bank_dir() / "_provas" / f"{voz_id}.wav"
            descarregados: dict[str, Path] = {}
            provas: list[dict] = []

            def obter(url: str) -> Path | None:
                if url in descarregados:
                    return descarregados[url]
                tmp = voice_bank.bank_dir() / "_provas" / (
                    f".descarga_{falante}_"
                    f"{hashlib.sha1(url.encode()).hexdigest()[:8]}.wav")
                tmp.parent.mkdir(parents=True, exist_ok=True)
                if _descarregar(url, tmp):
                    descarregados[url] = tmp
                    return tmp
                return None

            def avaliar(origem: Path, inicio: float | None,
                        fim: float | None, texto: str,
                        minimo: float = DURACAO_MIN) -> None:
                prova = destino.with_suffix(f".prova{len(provas)}.wav")
                medidas = _importar_audio(origem, prova, inicio, fim,
                                          ajuste=ajuste)
                if not medidas or medidas["duracao_s"] < minimo:
                    prova.unlink(missing_ok=True)
                    return
                duracao_fala = _duracao_com_fala_s(prova,
                                                   medidas["duracao_s"])
                if not _transcricao_cobre_audio(texto, duracao_fala):
                    log(f"      ⚠️ {voz_id}: a transcrição "
                        f"({len(texto.strip())} car.) não cobre "
                        f"{medidas['duracao_s']:.1f} s de áudio — trecho "
                        "rejeitado.")
                    prova.unlink(missing_ok=True)
                    return
                provas.append({
                    "caminho": prova,
                    "texto": texto,
                    "medidas": medidas,
                    "entrega": _medir_neutralidade(origem, inicio, fim, texto),
                })

            try:
                # 1. A linha inteira com o texto de referência (ref_trans_clean)
                #    é a transcrição que cobre o áudio todo; fica só se a
                #    validação de cobertura passar. Se não servir (mais de
                #    25 s ou texto que não cobre), usam-se os segmentos
                #    anotados pelo próprio corpus (FalAR-TTS).
                linha_inteira = [c for c in candidatos
                                 if c.get("linha_inteira")]
                for candidato in linha_inteira[:1]:
                    origem = obter(candidato["url"])
                    if origem is not None:
                        avaliar(origem, None, None, candidato["texto"])
                anotados = [c for c in candidatos
                            if c.get("inicio") is not None]
                if not provas:
                    for candidato in anotados[: max(1, audicoes)]:
                        origem = obter(candidato["url"])
                        if origem is None:
                            continue
                        avaliar(origem, candidato["inicio"], candidato["fim"],
                                candidato["texto"])

                # 2. Falas curtas sem fronteiras (ex.: CAMÕES SI): juntam-se
                #    até dar uma referência utilizável. Só para fontes SEM
                #    segmentos anotados: no FalAR, juntar o ficheiro inteiro
                #    com o texto de UM segmento foi o que deu à `falar_516`
                #    20,2 s de áudio para 165 caracteres de texto.
                if not anotados and len(provas) < audicoes:
                    pedacos: list[Path] = []
                    textos: list[str] = []
                    duracao_junta = 0.0
                    for candidato in candidatos:
                        if len(pedacos) >= 6 or \
                                duracao_junta >= DURACAO_IDEAL[0]:
                            break
                        origem = obter(candidato["url"])
                        if origem is None:
                            continue
                        try:
                            duracao_junta += sf.info(str(origem)).duration
                        except Exception:                    # noqa: BLE001
                            pass
                        pedacos.append(origem)
                        textos.append(candidato["texto"])
                    if pedacos:
                        junto = _juntar_trechos(
                            pedacos, destino.with_suffix(".junto.wav"))
                        if junto is not None:
                            antes = len(provas)
                            avaliar(junto, None, None, " ".join(textos),
                                    DURACAO_JUNTAO_MIN)
                            if len(provas) == antes:
                                log(f"      ⚠️ {voz_id}"
                                    ": trechos curtos não chegaram para uma "
                                    "referência.")
                            junto.unlink(missing_ok=True)
            finally:
                for tmp in descarregados.values():
                    tmp.unlink(missing_ok=True)

            if not provas:
                continue
            # O trecho MAIS CALMO é o que vai para o banco: é a entrega dele
            # que a clonagem vai repetir.
            melhor = min(provas,
                         key=lambda p: p["entrega"].get("neutralidade", 99.0))
            for prova in provas:
                if prova is not melhor:
                    prova["caminho"].unlink(missing_ok=True)
            entrega = melhor["entrega"]

            # Género pelo som e só depois a categoria: é o que o ouvido vai
            # receber que decide se a voz serve a um homem ou a uma mulher.
            letra_voz = str(entrega.get("genero") or "")
            if not letra_voz:
                log(f"      · {voz_id}: voz ambígua (F0 "
                    f"{entrega.get('f0_hz')} Hz, "
                    f"centroide {entrega.get('centroide_hz')} Hz) — a saltar.")
                melhor["caminho"].unlink(missing_ok=True)
                continue
            categoria = voice_bank.categoria_base(letra_voz, idade)
            if faltam.get(categoria, 0) <= 0:
                log(f"      · {voz_id}: a voz soa {letra_voz} e {categoria} já "
                    "está cheia — a saltar.")
                melhor["caminho"].unlink(missing_ok=True)
                continue
            # Fora da faixa de F0 da categoria, a voz não serve (o banco não a
            # oferece): salta-se para não gastar uma quota com ela.
            f0_voz = float(melhor["medidas"].get("f0_hz") or 0.0)
            if not _f0_na_faixa(categoria, f0_voz):
                log(f"      · {voz_id}: F0 {f0_voz:.1f} Hz fora da faixa de "
                    f"{categoria} — a saltar.")
                melhor["caminho"].unlink(missing_ok=True)
                continue
            if letra and letra != letra_voz:
                log(f"      ⚠️ {voz_id}: o corpus diz {letra}, a voz soa "
                    f"{letra_voz} — fica como soa.")
            destino_final = voice_bank.bank_dir() / categoria / f"{voz_id}.wav"
            destino_final.parent.mkdir(parents=True, exist_ok=True)
            melhor["caminho"].replace(destino_final)
            if entrega.get("neutralidade", 0.0) > NEUTRALIDADE_MAX:
                log(f"      ⚠️ {voz_id}: é o trecho mais calmo do falante, mas "
                    f"a entrega é exaltada ({entrega.get('neutralidade')}).")
            elif len(provas) > 1:
                log(f"      ↕️ {len(provas)} trechos comparados; escolhido o "
                    f"mais calmo (entrega {entrega.get('neutralidade')}).")

            entrada = {
                "id": voz_id,
                "categoria": categoria,
                "genero": letra_voz,
                "genero_corpus": letra,
                "idade": idade,
                "wav": f"{categoria}/{voz_id}.wav",
                "texto": melhor["texto"],
                "fonte": fonte_nome,
                "fonte_dataset": fonte["dataset"],
                "fonte_url": fonte["url"],
                "licenca": fonte["licenca"],
                "credito": fonte["credito"],
                "falante": falante,
                "f0_hz": melhor["medidas"]["f0_hz"],
                "rms": melhor["medidas"]["rms"],
                "duracao_s": melhor["medidas"]["duracao_s"],
                "neutralidade": entrega.get("neutralidade", 0.0),
                "entrega": entrega,
                "ajuste": ajuste,
                "criado": datetime.now().isoformat(timespec="seconds"),
            }
            _adicionar(dados, entrada)
            gravar_indice(dados)
            adicionados += 1
            faltam[categoria] -= 1
            existentes.add(voz_id)
            resta = ", ".join(f"{c}:{n}"
                              for c, n in sorted(faltam.items()) if n > 0)
            log(f"   ✅ {voz_id} → {categoria} ({idade}a, "
                f"{melhor['medidas']['duracao_s']}s, "
                f"F0 {melhor['medidas']['f0_hz']} Hz, "
                f"entrega {entrega.get('neutralidade')})"
                + (f" — faltam {resta}" if resta else ""))
            if not any(n > 0 for n in faltam.values()):
                break

        offset += len(linhas)
        if offset >= total:
            log("⏹️ fim do corpus.")
            break
        time.sleep(pausa)

    # A pasta de trabalho das provas não pode ficar a poluir o banco.
    provas_dir = voice_bank.bank_dir() / "_provas"
    if provas_dir.is_dir():
        for resto in provas_dir.glob("*"):
            resto.unlink(missing_ok=True)
        provas_dir.rmdir()

    return adicionados


# ─── Importar uma gravação própria ───────────────────────────────────────────
def _transcrever(caminho: Path) -> str:
    """Transcrição do trecho, se houver um motor local (faster-whisper).

    O `ref_text` é o que faz a clonagem em modo ICL (texto alinhado com o
    áudio). Sem transcrição a clonagem continua a funcionar (só pelo timbre),
    por isso isto é opcional e não falha a importação.
    """
    try:
        from faster_whisper import WhisperModel    # type: ignore
    except Exception:                                        # noqa: BLE001
        log("      ℹ️ faster-whisper não está instalado: o trecho fica sem "
            "transcrição (clonagem só pelo timbre). Instala com "
            "`pip install faster-whisper` para melhorar.")
        return ""
    try:
        modelo = WhisperModel("small", device="cpu", compute_type="int8")
        segmentos, _ = modelo.transcribe(str(caminho), language="pt",
                                         vad_filter=True)
        return " ".join(s.text.strip() for s in segmentos).strip()
    except Exception as exc:                                 # noqa: BLE001
        log(f"      ⚠️ transcrição falhou: {exc}")
        return ""


# ─── Diarização: separar QUEM fala dentro de um ficheiro ─────────────────────
# Um podcast tem 2-4 pessoas e a mesma pessoa repete-se entre episódios (o
# autor, o convidado que volta). Importar «o trecho mais calmo» de cada
# ficheiro daria o mesmo par de vozes repetido em cada episódio — e duas
# personagens do livro acabariam com a voz da mesma pessoa. Como funciona:
#
#   1. o ficheiro é lido em janelas de 8 s (avanço 2 s), só dentro da fala;
#   2. cada janela recebe uma ASSINATURA DE LOCUTOR (WeSpeaker CAM++ LM, ONNX,
#      29 MB, Apache-2.0): fbank 80 do Kaldi, média temporal subtraída (CMN,
#      sem CVN) e vetor de 512 valores normalizado. Medido nestes áudios
#      (episódios de podcast PT de 50-130 min): a mesma pessoa dá 0,75-0,85 de
#      cosseno entre janelas, pessoas diferentes ficam abaixo de 0,30.
#
#      O comprimento da janela NÃO é livre: medido em 10 comprimentos, o
#      modelo só devolve embeddings válidos em segundos INTEIROS PARES. Com
#      4,5 s / 5 s / 7 s o vetor sai com norma 75-148 (em vez de ~20) e
#      ortogonal aos vizinhos (0,05-0,16 de cosseno) — sem erro nenhum, só
#      lixo, que o agrupamento lê como «pessoa nova». Foi o que partiu o mesmo
#      locutor em dezenas de «locutores» (90 grupos em 230 janelas) enquanto
#      as janelas eram de 2,5 s. Os 8 s são o comprimento com melhor
#      parecença: 0,81-0,91 nas mesmas janelas em que 4 s dava 0,66-0,87.
#      `_embedding_locutor` vigia a norma e avisa se voltar a haver lixo.
#
#      (O MFCC médio que aqui esteve ainda mais atrás colapsava tudo num
#      locutor só: o cosseno entre duas falas quaisquer era ~1.)
#   3. as janelas de cada FICHEIRO são agrupadas por CENTROS: o centro é a
#      janela que mais se parece com todas as outras (é o locutor mais
#      provável, não uma média contaminada) e absorve as que lhe estão a 0,55
#      ou menos de distância; repete-se com o que sobra. Quem fala muito vira
#      um grupo grande; música, risos por cima e vozes sobrepostas acabam em
#      grupos pequenos que o importador descarta;
#   4. cada grupo é comparado com os locutores já no banco: 0,70 de cosseno
#      entre centroides é a MESMA pessoa noutro episódio (medido: 0,95-0,97
#      para a mesma pessoa, <=0,30 entre pessoas diferentes) e não volta a
#      entrar — é isto que impede duas personagens do livro de ficarem com a
#      voz da mesma pessoa;
#   5. janelas contaminadas (música, risos por cima, duas vozes na mesma
#      janela) saem pelo afastamento ao centroide do grupo;
#   6. do grupo, a região mais densa é reanalisada com avanço fino; a locução
#      contínua mais CALMA de 9-18 s vira uma voz do banco.
#
# Os modelos são transferidos uma vez para `models/voz_locutor/`: usa-se o
# primeiro da lista que exista ou se consiga transferir. Sem nenhum (sem rede
# e sem onnxruntime) cada ficheiro entra como um locutor só, com aviso.
DIR_MODELOS_LOCUTOR = settings.PROJECT_ROOT / "models" / "voz_locutor"
MODELOS_LOCUTOR: tuple[tuple[str, str], ...] = (
    # CAM++ do VoxCeleb: o que melhor separa estas gravações.
    ("voxceleb_campplus_LM.onnx",
     "https://huggingface.co/Wespeaker/wespeaker-voxceleb-campplus-LM/"
     "resolve/main/voxceleb_CAM%2B%2B_LM.onnx"),
    # CAM++ do 3D-Speaker (zh-cn, 200k locutores): equivalente na medição.
    ("campplus_200k.onnx",
     "https://huggingface.co/csukuangfj/speaker-embedding-models/resolve/"
     "main/3dspeaker_speech_campplus_sv_zh-cn_16k-common.onnx"),
    # ResNet34-LM do VoxCeleb: parte o mesmo locutor em dois com mais
    # frequência, mas serve quando os outros não estiverem.
    ("voxceleb_resnet34_LM.onnx",
     "https://huggingface.co/Wespeaker/wespeaker-voxceleb-resnet34-LM/"
     "resolve/main/voxceleb_resnet34_LM.onnx"),
)
BLOCO_S = 60.0               # leitura em blocos (uma hora de áudio não cabe à memória)
JANELA_S = 8.0               # janela de análise do locutor (segundos INTEIROS PARES)
PASSO_S = 2.0                # avanço entre janelas
JANELA_FINA_S = 8.0          # janela da passagem fina (que corta a referência)
PASSO_FINO_S = 1.0           # avanço da passagem fina (encontra o trecho contínuo)
NORMA_MAXIMA = 60.0          # norma da assinatura acima da qual o modelo deu lixo
PEDIDO_MIN_S = 4.0           # locução mínima para valer uma janela
PAUSA_MAX_S = 1.2            # pausa que ainda conta como a mesma locução
AMOSTRA_FICHEIRO = 200       # janelas por ficheiro no agrupamento
LIMIAR_LOCUTOR = 0.55        # cosseno mínimo para ser o mesmo locutor
DESVIO_MAX = 0.45            # distância ao centroide acima da qual é contaminação
MIN_JANELAS = 6              # janelas mínimas para aceitar um locutor (~24 s)
ZOOM_S = 150.0               # região reanalisada com avanço fino
COS_REFERENCIA = 0.60        # semelhança ao centroide exigida na referência
SALTO_MAX_S = 1.6            # pausa que ainda deixa a locução "contínua"
SIM_ENTRE_FICHEIROS = 0.70   # cosseno que diz «é a mesma pessoa» noutro ficheiro

_SESSAO_LOCUTOR: object | None = None
_SESSAO_TENTADA = False


def _sessao_locutor():
    """Sessão ONNX do modelo de locutor (transfere-o na primeira utilização).

    Percorre `MODELOS_LOCUTOR` pela ordem: o que já estiver no disco serve sem
    rede; os que faltarem são transferidos um a um, e o primeiro que carregar
    fica. Os três têm a mesma interface (fbank 80 → vetor normalizado).
    """
    global _SESSAO_LOCUTOR, _SESSAO_TENTADA
    if _SESSAO_LOCUTOR is not None or _SESSAO_TENTADA:
        return _SESSAO_LOCUTOR
    _SESSAO_TENTADA = True
    try:
        import onnxruntime as ort
    except Exception as exc:                                 # noqa: BLE001
        log(f"   ⚠️ onnxruntime indisponível ({exc}): sem separação de "
            "locutores (cada ficheiro entra como um locutor só).")
        return None
    DIR_MODELOS_LOCUTOR.mkdir(parents=True, exist_ok=True)
    disponiveis = ort.get_available_providers()
    ordem = [p for p in ("CUDAExecutionProvider", "CPUExecutionProvider")
             if p in disponiveis]
    for nome, url in MODELOS_LOCUTOR:
        caminho = DIR_MODELOS_LOCUTOR / nome
        if not caminho.is_file():
            log(f"   ℹ️ modelo de locutor em falta; a transferir {nome} "
                f"(~29 MB) para {caminho} …")
            if not _descarregar(url, caminho):
                log(f"   ⚠️ não foi possível transferir {nome}.")
                continue
        try:
            _SESSAO_LOCUTOR = ort.InferenceSession(str(caminho),
                                                   providers=ordem or None)
        except Exception as exc:                             # noqa: BLE001
            log(f"   ⚠️ {nome} não carregou ({exc}).")
            continue
        log(f"   ℹ️ locutores por embeddings {nome} "
            f"({_SESSAO_LOCUTOR.get_providers()[0]}).")
        return _SESSAO_LOCUTOR
    log("   ⚠️ sem modelo de locutor: cada ficheiro entra como um locutor só.")
    return None


def _embedding_locutor(audio: np.ndarray, sr: int) -> np.ndarray | None:
    """Assinatura de locutor da janela (fbank 80 do Kaldi → CMN → ONNX → L2)."""
    sessao = _sessao_locutor()
    if sessao is None or len(audio) < int(1.2 * sr):
        return None
    try:
        import torch
        import torchaudio
        from torchaudio.compliance import kaldi
        onda = torch.from_numpy(np.ascontiguousarray(audio, dtype=np.float32))
        if sr != 16000:
            onda = torchaudio.functional.resample(onda, sr, 16000)
        mat = kaldi.fbank(onda.unsqueeze(0) * (1 << 15), num_mel_bins=80,
                          frame_length=25, frame_shift=10, dither=0.0,
                          sample_frequency=16000, window_type="hamming",
                          use_energy=False)
        mat = mat - mat.mean(dim=0)                      # CMN, sem CVN
        saida = sessao.run(None, {sessao.get_inputs()[0].name:
                                  mat.numpy()[None].astype(np.float32)})[0][0]
        vetor = np.asarray(saida, dtype=np.float32)
        norma = float(np.linalg.norm(vetor))
        # Um comprimento de janela inválido (segundos que não sejam inteiros
        # pares) devolve norma 75-148 em vez de ~20, sem dar erro. Melhor
        # ficar sem a assinatura do que agrupar lixo como se fosse locutor.
        if norma > NORMA_MAXIMA:
            log(f"      ⚠️ assinatura de locutor com norma {norma:.0f} "
                f"(esperado ~20): janela de {len(audio) / sr:.1f} s não serve "
                "— os comprimentos válidos são segundos inteiros pares.")
            return None
        return vetor / norma if norma else None
    except Exception as exc:                                 # noqa: BLE001
        log(f"      ⚠️ assinatura de locutor falhou: {exc}")
        return None


def _normalizar(matriz: np.ndarray) -> np.ndarray:
    normas = np.linalg.norm(matriz, axis=1, keepdims=True)
    return matriz / np.where(normas == 0, 1.0, normas)


def _juntar_intervalos(intervalos, sr: int,
                       pausa_max_s: float = PAUSA_MAX_S) -> list[tuple]:
    """Junta intervalos de fala separados por pausas curtas.

    O VAD corta a cada micro-silêncio: medido num destes podcasts, dá ~108
    intervalos por minuto, de ~0,5 s cada — nenhum serve para uma janela de
    4 s, e era por isso que 18 minutos de conversa davam 16 janelas. Juntando
    os intervalos a menos de `pausa_max_s` uns dos outros, cada locução vira
    um trecho contínuo; ficam só os trechos com fala que dá para uma janela.
    """
    juntos: list[tuple] = []
    for inicio, fim in intervalos:
        if juntos and inicio - juntos[-1][1] <= pausa_max_s * sr:
            juntos[-1] = (juntos[-1][0], fim)
        else:
            juntos.append((inicio, fim))
    return [par for par in juntos if (par[1] - par[0]) / sr >= PEDIDO_MIN_S]


def _janelas_de_fala(caminho: Path, *, janela_s: float = JANELA_S,
                     passo_s: float = PASSO_S, limite: int | None = None,
                     regiao: tuple[float, float] | None = None,
                     max_segundos: float | None = None,
                     com_assinatura: bool = True) -> list[dict]:
    """Janelas de fala do ficheiro, com a assinatura de locutor de cada uma.

    `limite` reparte as janelas pelo ficheiro inteiro (é o que o agrupamento
    global usa, e o que mantém o custo baixo em 24 h de áudio). Sem limite,
    devolve TODAS as janelas de `regiao` — é a passagem fina, que monta a
    referência de 9-18 s a partir de janelas vizinhas.
    """
    import librosa
    posicoes: list[tuple[float, float]] = []
    try:
        with sf.SoundFile(str(caminho)) as ficheiro:
            sr = ficheiro.samplerate
            inicio_regiao = max(0.0, regiao[0]) if regiao else 0.0
            if inicio_regiao > 0:
                ficheiro.seek(int(inicio_regiao * sr))
            lido = inicio_regiao
            fim_regiao = min(regiao[1] if regiao else float("inf"),
                             (max_segundos or float("inf")))
            for bloco in ficheiro.blocks(blocksize=int(BLOCO_S * sr),
                                         dtype="float32", always_2d=True):
                audio = bloco.mean(axis=1)
                base = lido
                lido += len(audio) / sr
                if base >= fim_regiao:
                    break
                if base + len(audio) / sr > fim_regiao:
                    audio = audio[: max(1, int((fim_regiao - base) * sr))]
                intervalos = _juntar_intervalos(
                    librosa.effects.split(audio, top_db=35), sr)
                for inicio, fim in intervalos:
                    duracao = (fim - inicio) / sr
                    quantas = max(1, int((duracao - janela_s) / passo_s) + 1)
                    for indice in range(quantas):
                        t = base + inicio / sr + indice * passo_s
                        if t + janela_s > base + fim / sr:
                            break
                        posicoes.append((round(t, 3), round(t + janela_s, 3)))
    except Exception as exc:                                 # noqa: BLE001
        log(f"   ⚠️ não foi possível analisar: {exc}")
        return []
    if not posicoes:
        return []
    if limite is not None and len(posicoes) > limite:
        passo_amostra = len(posicoes) / limite
        posicoes = [posicoes[int(i * passo_amostra)] for i in range(limite)]
    janelas = [{"inicio": inicio, "fim": fim, "assinatura": None}
               for inicio, fim in posicoes]
    if not com_assinatura:
        return janelas
    try:
        with sf.SoundFile(str(caminho)) as ficheiro:
            sr = ficheiro.samplerate
            completas = []
            for janela in janelas:
                ficheiro.seek(int(janela["inicio"] * sr))
                trecho = ficheiro.read(
                    max(1, int((janela["fim"] - janela["inicio"]) * sr)),
                    dtype="float32", always_2d=True).mean(axis=1)
                janela["assinatura"] = _embedding_locutor(trecho, sr)
                if janela["assinatura"] is not None:
                    completas.append(janela)
    except Exception as exc:                                 # noqa: BLE001
        log(f"   ⚠️ não foi possível ler as janelas: {exc}")
        return []
    return completas


def _agrupar_por_centro(vetores: np.ndarray,
                        limiar: float = LIMIAR_LOCUTOR) -> list[dict]:
    """Grupos de janelas do MESMO locutor, definidos por centros.

    Medido nestes áudios: a mesma pessoa dá 0,69-0,83 de cosseno entre janelas
    de 4 s e duas pessoas diferentes ficam abaixo de 0,30, pelo que 0,55 deixa
    margem para os dois lados. Cada grupo começa na janela mais parecida com
    todas as outras — é o locutor mais provável, e não uma média já
    contaminada — que absorve as janelas próximas dela; o resto volta a ser
    agrupado, pelo que música, risos e vozes sobrepostas sobram em grupos
    pequenos.

    Devolve os grupos do maior para o menor: `indices` são posições em
    `vetores`, `centroide` é a média normalizada e `semelhanca` é a parecença
    média dos membros ao centro (a evidência de que aquilo é uma pessoa só).
    """
    livres = list(range(len(vetores)))
    grupos: list[dict] = []
    while livres:
        sub = vetores[livres]
        sem = sub @ sub.T
        centro_idx = int(np.argmax(sem.mean(axis=1)))
        membros = [i for i, valor in enumerate(sem[centro_idx])
                   if float(valor) >= limiar]
        indices = [livres[i] for i in membros]
        centroide = _normalizar(vetores[indices].mean(axis=0).reshape(1, -1))[0]
        grupos.append({
            "indices": indices,
            "centroide": centroide,
            "semelhanca": round(float(np.mean(sem[centro_idx][membros])), 3),
        })
        fora = set(indices)
        livres = [i for i in livres if i not in fora]
    grupos.sort(key=lambda grupo: -len(grupo["indices"]))
    return grupos


def _limpar_grupo(matriz: np.ndarray) -> tuple[list[int], np.ndarray]:
    """Tira do grupo as janelas afastadas do centroide (música, duas vozes).

    O centroide é recalculado a cada passagem: assim as janelas mais parecidas
    com o locutor é que definem quem ele é, e não a média com o lixo.
    """
    indices = list(range(len(matriz)))
    for _ in range(4):
        centro = _normalizar(np.mean(matriz[indices], axis=0)
                             .reshape(1, -1))[0]
        distancia = 1.0 - matriz[indices] @ centro
        mantidos = [i for i, d in zip(indices, distancia)
                    if float(d) <= DESVIO_MAX]
        if len(mantidos) == len(indices) or not mantidos:
            break
        indices = mantidos
    centro = _normalizar(np.mean(matriz[indices], axis=0).reshape(1, -1))[0]
    return indices, centro


def _grupo_mais_proximo(centroide: np.ndarray, grupos: list[dict],
                        limiar: float = SIM_ENTRE_FICHEIROS) -> dict | None:
    """Locutor já conhecido que corresponde a este centroide (se houver)."""
    melhor, semelhanca = None, 0.0
    alvo = centroide / (np.linalg.norm(centroide) or 1.0)
    for grupo in grupos:
        vetor = np.asarray(grupo.get("centroide") or [], dtype="float32")
        if vetor.size != alvo.size:
            continue
        vetor = vetor / (np.linalg.norm(vetor) or 1.0)
        valor = float(np.dot(alvo, vetor))
        if valor > semelhanca:
            melhor, semelhanca = grupo, valor
    if melhor is not None and semelhanca >= limiar:
        melhor["_semelhanca"] = round(semelhanca, 3)
        return melhor
    return None


def _atualizar_centroide(grupo: dict, centroide: np.ndarray,
                         trechos: int) -> None:
    antigo = np.asarray(grupo.get("centroide") or [], dtype="float32")
    if antigo.size != centroide.size:
        grupo["centroide"] = centroide.tolist()
        grupo["trechos"] = trechos
        return
    peso = max(1, int(grupo.get("trechos") or 0))
    novo = (antigo * peso + centroide * trechos) / (peso + trechos)
    grupo["centroide"] = novo.tolist()
    grupo["trechos"] = peso + trechos


def _corridas(janelas: list[dict],
              salto_max: float = SALTO_MAX_S) -> list[list[dict]]:
    """Locuções contínuas: janelas seguidas sem pausa longa pelo meio."""
    corridas: list[list[dict]] = []
    for janela in sorted(janelas, key=lambda j: j["inicio"]):
        if corridas and janela["inicio"] - corridas[-1][-1]["fim"] <= salto_max:
            corridas[-1].append(janela)
        else:
            corridas.append([janela])
    return corridas


def _cortar(caminho: Path, inicio: float, fim: float, marca: str) -> Path | None:
    """Corta um intervalo contínuo para um ficheiro de provas (sem ffmpeg)."""
    destino = voice_bank.bank_dir() / "_provas" / f"janela_{marca}.wav"
    try:
        with sf.SoundFile(str(caminho)) as ficheiro:
            sr = ficheiro.samplerate
            ficheiro.seek(int(inicio * sr))
            audio = ficheiro.read(max(1, int((fim - inicio) * sr)),
                                  dtype="float32", always_2d=True).mean(axis=1)
        if len(audio) < int(4.0 * sr):
            return None
        destino.parent.mkdir(parents=True, exist_ok=True)
        sf.write(str(destino), audio, sr)
        return destino
    except Exception as exc:                                 # noqa: BLE001
        log(f"      ⚠️ não foi possível cortar o trecho: {exc}")
        return None


def _extrair_janela(caminho: Path, janela: list[dict], marca: str) -> Path | None:
    """Junta janelas de um locutor numa referência de 9-18 s."""
    pedacos: list[np.ndarray] = []
    total = 0.0
    try:
        with sf.SoundFile(str(caminho)) as ficheiro:
            sr = ficheiro.samplerate
            for segmento in janela:
                inicio = int(segmento["inicio"] * sr)
                n = max(1, int((segmento["fim"] - segmento["inicio"]) * sr))
                ficheiro.seek(inicio)
                pedacos.append(
                    ficheiro.read(n, dtype="float32", always_2d=True).mean(axis=1))
                total += segmento["fim"] - segmento["inicio"]
                if total >= DURACAO_IDEAL[1]:
                    break
    except Exception as exc:                                 # noqa: BLE001
        log(f"      ⚠️ não foi possível extrair a janela: {exc}")
        return None
    if not pedacos or total < DURACAO_JUNTAO_MIN:
        return None
    sr = sf.info(str(caminho)).samplerate
    pausa = np.zeros(int(0.25 * sr), dtype="float32")
    juntos: list[np.ndarray] = []
    for indice, pedaco in enumerate(pedacos):
        if indice:
            juntos.append(pausa)
        juntos.append(pedaco)
    destino = (voice_bank.bank_dir() / "_provas" / f"janela_{marca}.wav")
    destino.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(destino), np.concatenate(juntos), sr)
    return destino


def _janelas_candidatas(janelas: list[dict], quantas: int) -> list[list[dict]]:
    """Janelas de 9-18 s do locutor, espalhadas pelo ficheiro (recurso)."""
    membros = sorted(janelas, key=lambda m: m["inicio"])
    if len(membros) < 2:
        return []
    candidatas: list[list[dict]] = []
    for fracao in (0.15, 0.5, 0.8):
        if len(candidatas) >= quantas:
            break
        inicio = int(fracao * len(membros))
        janela: list[dict] = []
        total = 0.0
        for segmento in membros[inicio:]:
            janela.append(segmento)
            total += segmento["fim"] - segmento["inicio"]
            if total >= DURACAO_IDEAL[0]:
                break
        if janela and total >= DURACAO_JUNTAO_MIN:
            candidatas.append(janela)
    return candidatas


def _montar_referencia(membros: list[dict], centroide: np.ndarray | None,
                       marca: str, caminhos: dict[str, Path],
                       audicoes: int) -> list[dict]:
    """Trechos candidatos do locutor, do mais calmo para o mais exaltado.

    Com assinatura: a região mais densa do ficheiro onde o locutor mais fala é
    reanalisada com avanço fino, ficam só as janelas que continuam a parecer-se
    com ele (>= 0.60) e junta-se a locução contínua que daí sair. Sem
    assinatura (modelo indisponível): junta-se janelas da amostra.
    """
    por_ficheiro: dict[str, list[dict]] = {}
    for membro in membros:
        por_ficheiro.setdefault(membro["ficheiro"], []).append(membro)
    nome = max(por_ficheiro, key=lambda n: len(por_ficheiro[n]))
    caminho = caminhos[nome]
    candidatos: list[dict] = []
    if centroide is None:
        provas = _janelas_candidatas(por_ficheiro[nome], audicoes)
        for indice, janela in enumerate(provas):
            prova = _extrair_janela(caminho, janela, f"{marca}_{indice}")
            if prova is None:
                continue
            entrega = _medir_neutralidade(prova, None, None, "")
            if not entrega:
                prova.unlink(missing_ok=True)
                continue
            candidatos.append({"caminho": prova, "entrega": entrega})
    else:
        membros_nome = sorted(por_ficheiro[nome], key=lambda j: j["inicio"])
        meio = float(np.median([j["inicio"] for j in membros_nome]))
        regiao = (max(0.0, meio - ZOOM_S / 2), meio + ZOOM_S / 2)
        finas = _janelas_de_fala(caminho, janela_s=JANELA_FINA_S,
                                 passo_s=PASSO_FINO_S, regiao=regiao)
        parecidas = [j for j in finas
                     if float(np.dot(j["assinatura"], centroide))
                     >= COS_REFERENCIA]
        corridas = [c for c in _corridas(parecidas)
                    if c[-1]["fim"] - c[0]["inicio"] >= DURACAO_JUNTAO_MIN - 2.0]
        # As mais longas primeiro (mais fala por corte), e só as que se vai
        # mesmo ouvir: cada candidato custa um corte e uma medição de entrega.
        corridas.sort(key=lambda c: c[0]["inicio"] - c[-1]["fim"])
        for indice, corrida in enumerate(corridas[: max(audicoes, 3)]):
            inicio = corrida[0]["inicio"]
            fim = min(corrida[-1]["fim"], inicio + DURACAO_IDEAL[1])
            prova = _cortar(caminho, inicio, fim, f"{marca}_{indice}")
            if prova is None:
                continue
            entrega = _medir_neutralidade(prova, None, None, "")
            if not entrega:
                prova.unlink(missing_ok=True)
                continue
            candidatos.append({"caminho": prova, "entrega": entrega})
        # Trecho de recurso: a locução mais longa que existir, mesmo sem
        # parecença medida (é melhor do que deixar a pessoa sem voz).
        if not candidatos:
            corridas = [c for c in _corridas(por_ficheiro[nome])
                        if c[-1]["fim"] - c[0]["inicio"] >= DURACAO_JUNTAO_MIN]
            for indice, corrida in enumerate(corridas[:audicoes]):
                prova = _cortar(caminho, corrida[0]["inicio"],
                                min(corrida[-1]["fim"],
                                    corrida[0]["inicio"] + DURACAO_IDEAL[1]),
                                f"{marca}_r{indice}")
                if prova is None:
                    continue
                entrega = _medir_neutralidade(prova, None, None, "")
                if not entrega:
                    prova.unlink(missing_ok=True)
                    continue
                candidatos.append({"caminho": prova, "entrega": entrega})
    candidatos.sort(key=lambda c: c["entrega"].get("neutralidade", 99.0))
    return candidatos


def _ficheiros_de_audio(pasta: Path) -> list[Path]:
    """Áudios da pasta, sem contar duas vezes o mesmo conteúdo.

    As descargas trazem o mesmo episódio em .opus/.webm/.wav: fica o de maior
    qualidade (WAV > resto) por nome base.
    """
    extensoes = {'.wav', '.mp3', '.m4a', '.aac', '.flac', '.ogg', '.opus',
                 '.webm', '.wma'}
    escolhidos: dict[str, Path] = {}
    ordem = {'.wav': 0, '.flac': 1, '.m4a': 2, '.aac': 3, '.mp3': 4,
             '.ogg': 5, '.opus': 6, '.webm': 7, '.wma': 8}
    for caminho in sorted(pasta.rglob('*')):
        if not caminho.is_file() or caminho.suffix.lower() not in extensoes:
            continue
        if any(parte.startswith(('_', '.')) for parte in caminho.parts):
            continue                    # _teste/, _provas/: não são fonte
        chave = _slug(caminho.stem).replace('_opus', '').replace('_webm', '')
        anterior = escolhidos.get(chave)
        if anterior is None or ordem[caminho.suffix.lower()] < ordem[anterior.suffix.lower()]:
            escolhidos[chave] = caminho
    return sorted(escolhidos.values())


def importar_pasta(pasta: Path, dados: dict, ajuste: float = 1.0,
                   max_minutos: float | None = None, audicoes: int = 3,
                   transcrever: bool = False) -> int:
    """Separa os locutores de cada ficheiro, junta os repetidos e importa-os.

    Devolve quantas vozes NOVAS entraram no banco. Quem já tem voz (a mesma
    pessoa noutro episódio) não volta a entrar: é isso que evita a mesma pessoa
    contar como duas personagens com vozes diferentes.
    """
    if not pasta.is_dir():
        log(f"❌ Pasta não encontrada: {pasta}")
        return 1
    ficheiros = _ficheiros_de_audio(pasta)
    if not ficheiros:
        log(f"❌ Nenhum ficheiro de áudio em {pasta}")
        return 1
    grupos: list[dict] = dados.setdefault("grupos", [])
    proximo = max((int(str(g.get("id", "g0"))[1:] or 0) for g in grupos),
                  default=0) + 1
    caminhos = {ficheiro.name: ficheiro for ficheiro in ficheiros}
    com_locutor = _sessao_locutor() is not None
    log(f"🎧 {len(ficheiros)} ficheiro(s); {len(grupos)} locutor(es) já "
        f"conhecidos; separação de locutores "
        f"{'ligada' if com_locutor else 'DESLIGADA'}.")

    # 1) Ficheiro a ficheiro: janelas de fala e quem fala dentro delas
    adicionados = 0
    for ficheiro in ficheiros:
        janelas = _janelas_de_fala(
            ficheiro,
            limite=AMOSTRA_FICHEIRO if com_locutor else None,
            max_segundos=(max_minutos * 60) if max_minutos else None,
            com_assinatura=com_locutor)
        if not janelas:
            log(f"   ⚠️ {ficheiro.name}: fala a menos para analisar.")
            continue
        for janela in janelas:
            janela["ficheiro"] = ficheiro.name
        if com_locutor:
            vetores = np.asarray([j["assinatura"] for j in janelas],
                                 dtype="float32")
            locutores = _agrupar_por_centro(vetores)
            usaveis = [l for l in locutores
                       if len(l["indices"]) >= MIN_JANELAS]
            log(f"   · {ficheiro.name}: {len(janelas)} janelas de análise, "
                f"{len(usaveis)} locutor(es) com fala suficiente "
                f"(grupos: {', '.join(str(len(l['indices'])) for l in locutores[:5])} janelas).")
        else:
            locutores = [{"indices": list(range(len(janelas))),
                          "centroide": None, "semelhanca": 0.0}]

        # 2) Locutor a locutor: limpar, identificar, montar a referência
        for posicao, locutor in enumerate(locutores):
            membros = [janelas[i] for i in locutor["indices"]]
            if len(membros) < MIN_JANELAS:
                continue            # música, risos, vozes sobrepostas
            if locutor["centroide"] is not None:
                matriz_grupo = np.asarray([m["assinatura"] for m in membros],
                                          dtype="float32")
                mantidos, centroide = _limpar_grupo(matriz_grupo)
                membros = [membros[i] for i in mantidos]
                if len(membros) < MIN_JANELAS:  # a limpeza comeu o locutor
                    continue
            else:
                centroide = None
            segundos = len(membros) * JANELA_S
            grupo = (_grupo_mais_proximo(centroide, grupos)
                     if centroide is not None else None)
            novo = grupo is None
            if novo:
                grupo = {"id": f"g{proximo:02d}", "nome": "", "idade": None,
                         "genero": "", "categoria": "", "voz_id": "",
                         "ficheiros": [], "trechos": 0}
                grupos.append(grupo)
                proximo += 1
            if centroide is not None:
                _atualizar_centroide(grupo, centroide, len(membros))
            fichas = grupo.setdefault("ficheiros", [])
            ficha = next((f for f in fichas
                          if f.get("ficheiro") == ficheiro.name), None)
            if ficha is None:
                ficha = {"ficheiro": ficheiro.name, "segundos": 0.0,
                         "trechos": 0}
                fichas.append(ficha)
            ficha["segundos"] = round(
                float(ficha.get("segundos") or 0) + segundos, 1)
            ficha["trechos"] = int(ficha.get("trechos") or 0) + len(membros)
            semelhanca = grupo.pop("_semelhanca", None)
            log(f"   · {grupo['id']}{'  (novo)' if novo else ''}: "
                f"{len(membros)} janelas (~{segundos:.0f} s de fala) em "
                f"{ficheiro.name} "
                f"(parecença entre as janelas do grupo {locutor['semelhanca']:.2f})"
                + (f", e {semelhanca:.2f} com a voz já no banco"
                   if semelhanca else ""))
            gravar_indice(dados)
            if grupo.get("voz_id"):
                continue                 # pessoa já importada antes
            candidatos = _montar_referencia(membros, centroide,
                                            f"{grupo['id']}_{posicao}",
                                            caminhos, audicoes)
            if not candidatos:
                log(f"   ⚠️ {grupo['id']}: nenhum trecho utilizável (só pausas, "
                    "música ou vozes sobrepostas?).")
                continue
            importado = False
            genero_ambiguo = False
            for candidato in candidatos:
                letra = str(candidato["entrega"].get("genero") or "")
                if not letra:
                    genero_ambiguo = True
                    candidato["caminho"].unlink(missing_ok=True)
                    continue
                categoria = (grupo.get("categoria")
                             or voice_bank.categoria_base(letra, grupo.get("idade")))
                voz_id = f"pod_{grupo['id']}"
                destino = voice_bank.bank_dir() / categoria / f"{voz_id}.wav"
                medidas = _importar_audio(candidato["caminho"], destino,
                                          ajuste=ajuste)
                candidato["caminho"].unlink(missing_ok=True)
                if not medidas:
                    continue
                texto = _transcrever(destino) if transcrever else ""
                entrega = candidato["entrega"]
                evidencias = [f"{f['ficheiro']} ({f['segundos']}s)"
                              for f in grupo.get("ficheiros") or []]
                _adicionar(dados, {
                    "id": voz_id,
                    "categoria": categoria,
                    "genero": letra,
                    "idade": grupo.get("idade"),
                    "wav": f"{categoria}/{voz_id}.wav",
                    "texto": texto,
                    "fonte": "podcast",
                    "fonte_dataset": ", ".join(sorted({m["ficheiro"]
                                                       for m in membros}))[:300],
                    "fonte_url": "",
                    "licenca": "por confirmar com quem publicou",
                    "credito": "Excerto de podcast/vídeo importado pelo utilizador",
                    "falante": grupo["id"],
                    "evidencias": evidencias,
                    "f0_hz": medidas["f0_hz"],
                    "rms": medidas["rms"],
                    "duracao_s": medidas["duracao_s"],
                    "neutralidade": entrega.get("neutralidade", 0.0),
                    "entrega": entrega,
                    "ajuste": ajuste,
                    "criado": datetime.now().isoformat(timespec="seconds"),
                })
                grupo.update({"voz_id": voz_id, "categoria": categoria,
                              "genero": letra, "f0_hz": medidas["f0_hz"],
                              "neutralidade": entrega.get("neutralidade", 0.0)})
                adicionados += 1
                importado = True
                if entrega.get("neutralidade", 0.0) > NEUTRALIDADE_MAX:
                    log(f"   ⚠️ {voz_id}: é o trecho mais calmo deste locutor, mas "
                        f"a entrega é exaltada ({entrega.get('neutralidade')}).")
                log(f"   ✅ {voz_id} → {categoria} ({medidas['duracao_s']}s, "
                    f"F0 {medidas['f0_hz']} Hz, "
                    f"entrega {entrega.get('neutralidade')})")
                break
            for resto in candidatos:                     # limpa o que não serviu
                resto["caminho"].unlink(missing_ok=True)
            if not importado:
                if genero_ambiguo:
                    log(f"   · {grupo['id']}: voz ambígua (nem feminina nem "
                        "masculina) — fica no relatório para ouvires e decidires.")
                else:
                    log(f"   ⚠️ {grupo['id']}: nenhum candidato passou a validação "
                        "de 6-25 s de fala.")
            gravar_indice(dados)

    provas_dir = voice_bank.bank_dir() / "_provas"
    if provas_dir.is_dir():
        for resto in provas_dir.glob("*"):
            resto.unlink(missing_ok=True)
        provas_dir.rmdir()
    return adicionados


def escrever_grupos(dados: dict) -> None:
    """Relatório dos locutores encontrados, para ouvir e corrigir."""
    grupos = dados.get("grupos") or []
    caminho = voice_bank.bank_dir() / "GRUPOS.md"
    linhas = [
        "# Locutores encontrados nos áudios importados",
        "",
        "Cada linha é uma pessoa (juntando os episódios em que aparece). "
        "Ouve com `python tools/banco_vozes.py --ouvir <id>` e corrige com "
        "`--nomear <id> --nome \"Nome\" --idade 45` ou "
        "`--mover <id> --categoria idoso_m`.",
        "",
        f"| grupo | voz | nome | idade | categoria | medido | F0 | fala "
        f"amostrada | entrega | ficheiros |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for grupo in sorted(grupos, key=lambda g: str(g.get("id"))):
        ficheiros = grupo.get("ficheiros") or []
        segundos = sum(float(f.get("segundos") or 0) for f in ficheiros)
        evidencias = ", ".join(
            f"{f.get('ficheiro')} ({f.get('segundos')}s)" for f in ficheiros[:3]
        ) + (" …" if len(ficheiros) > 3 else "")
        letra = {'f': 'F', 'm': 'M'}.get(str(grupo.get("genero")), "?")
        linhas.append(
            f"| {grupo.get('id')} | {grupo.get('voz_id') or '—'} | "
            f"{grupo.get('nome') or '—'} | "
            f"{grupo.get('idade') if grupo.get('idade') else '—'} | "
            f"{grupo.get('categoria') or '—'} | {letra} | "
            f"{grupo.get('f0_hz') or '—'} Hz | {segundos:.0f} s | "
            f"{grupo.get('neutralidade') if grupo.get('neutralidade') is not None else '—'} | "
            f"{evidencias or '—'} |"
        )
    if not grupos:
        linhas.append("| — | — | — | — | — | — | — | — | — | — |")
    linhas += [
        "",
        "## Como corrigir",
        "",
        "```",
        "python tools/banco_vozes.py --ouvir pod_g03",
        "python tools/banco_vozes.py --nomear pod_g03 --nome \"Nome\" --idade 45",
        "python tools/banco_vozes.py --mover pod_g03 --categoria idoso_m",
        "python tools/banco_vozes.py --remover pod_g03",
        "python tools/banco_vozes.py --narrador pod_g03",
        "```",
        "",
    ]
    caminho.write_text("\n".join(linhas) + "\n", encoding="utf-8")
    log(f"🗂️ {caminho}")


def nomear(dados: dict, voz_id: str, nome: str, idade: int | None = None,
           categoria: str | None = None) -> int:
    """Dá nome (e idade/categoria) a uma voz já importada."""
    voz = next((v for v in dados["vozes"] if v.get("id") == voz_id), None)
    if voz is None:
        log(f"❌ Voz {voz_id} não está no banco.")
        return 1
    grupo = next((g for g in dados.get("grupos", [])
                  if g.get("voz_id") == voz_id), None)
    if nome:
        voz["nome"] = nome
        if grupo is not None:
            grupo["nome"] = nome
    if idade is not None:
        voz["idade"] = idade
        if grupo is not None:
            grupo["idade"] = idade
        if not categoria:
            categoria = voice_bank.categoria_base(str(voz.get("genero")), idade)
    if categoria and categoria != voz.get("categoria"):
        origem = voice_bank.bank_dir() / str(voz.get("wav"))
        destino = voice_bank.bank_dir() / categoria / origem.name
        destino.parent.mkdir(parents=True, exist_ok=True)
        if origem.is_file():
            origem.replace(destino)
        voz["categoria"] = categoria
        voz["wav"] = f"{categoria}/{origem.name}"
        if grupo is not None:
            grupo["categoria"] = categoria
    _adicionar(dados, voz)
    gravar_indice(dados)
    log(f"✅ {voz_id}: nome={voz.get('nome') or '—'}, "
        f"idade={voz.get('idade') or '—'}, categoria={voz.get('categoria')}")
    return 0


def mover(dados: dict, voz_id: str, categoria: str) -> int:
    """Move uma voz para outra categoria (ex.: 'idoso_m')."""
    if categoria not in voice_bank.CATEGORIAS:
        log(f"❌ Categoria desconhecida: {categoria} "
            f"({', '.join(voice_bank.CATEGORIAS)})")
        return 1
    return nomear(dados, voz_id, "", None, categoria)


def importar_wav(caminho: Path, categoria: str, idade: int | None,
                 genero: str, texto: str, dados: dict,
                 audicoes: int = 3) -> int:
    """Importa uma gravação própria como voz do banco.

    O ficheiro original não é tocado: a voz entra em `<categoria>/local_<nome>`.
    Uma gravação longa (uma leitura de minutos) não serve de referência de
    clonagem e dela guarda-se o trecho contínuo mais calmo de 9-18 s, com a
    mesma medição dos pacotes — antes, tudo o que passasse dos 25 s era recusado.
    """
    if not caminho.is_file():
        log(f"❌ Ficheiro não encontrado: {caminho}")
        return 1
    letra = voice_bank.genero_curto(genero) or voice_bank.genero_curto(categoria)
    voz_id = _slug(caminho.stem)
    destino = voice_bank.bank_dir() / categoria / f"local_{voz_id}.wav"
    provas = voice_bank.bank_dir() / "_provas"
    provas.mkdir(parents=True, exist_ok=True)
    try:
        medidas, entrega = _referencia_de_gravacao(
            caminho, destino, voz_id, provas, max(1, audicoes)
        )
    finally:
        for resto in provas.glob("*"):
            resto.unlink(missing_ok=True)
        try:
            provas.rmdir()
        except OSError:
            pass
    if medidas is None:
        log("❌ Não foi possível normalizar o áudio (precisa de 6-25 s de fala).")
        return 1
    if texto and not _transcricao_cobre_audio(
            texto, _duracao_com_fala_s(destino, medidas["duracao_s"])):
        log(f"❌ O texto ({len(texto.strip())} car.) não cobre "
            f"{medidas['duracao_s']} s de áudio — a gravação não entra com "
            "esse texto. Corrige o --texto ou usa o trecho certo.")
        destino.unlink(missing_ok=True)
        return 1
    genero_medido = str(entrega.get("genero") or "")
    entrada = {
        "id": f"local_{voz_id}",
        "categoria": categoria,
        "genero": letra,
        "genero_medido": genero_medido,
        "wav": f"{categoria}/local_{voz_id}.wav",
        "texto": texto,
        "fonte": "local",
        "fonte_dataset": str(caminho),
        "fonte_url": "",
        "licenca": "do utilizador",
        "credito": "Gravação fornecida pelo utilizador",
        "falante": voz_id,
        "f0_hz": medidas["f0_hz"],
        "rms": medidas["rms"],
        "duracao_s": medidas["duracao_s"],
        "neutralidade": entrega.get("neutralidade", 0.0),
        "entrega": entrega,
        "criado": datetime.now().isoformat(timespec="seconds"),
    }
    if idade is not None:
        entrada["idade"] = idade
    _adicionar(dados, entrada)
    gravar_indice(dados)
    aviso = ""
    if letra and genero_medido and genero_medido != letra:
        aviso = (f"  ⚠️ a medição diz "
                 f"{'feminina' if genero_medido == 'f' else 'masculina'}"
                 f" (F0 {medidas['f0_hz']} Hz) — ouve antes de usar")
    log(f"✅ local_{voz_id} → {categoria} ({medidas['duracao_s']}s, "
        f"F0 {medidas['f0_hz']} Hz, entrega {entrega.get('neutralidade')}){aviso}")
    return 0


def importar_pacote(pasta: Path, dados: dict, audicoes: int = 3,
                    transcrever: bool = False, refazer: bool = False) -> int:
    """Importa uma pasta com uma subpasta por categoria de voz.

    É o caminho das coleções já separadas por tipo (uma pasta `mulher/`, outra
    `homem/`, outra `criança_menina/`…): cada FICHEIRO é uma pessoa e a
    subpasta decide a categoria, sem diarização pelo meio.
    (`--pasta` continua a ser o caminho dos podcasts, onde a app tem de
    descobrir quem fala e juntar a mesma pessoa entre episódios.)

    Devolve quantas vozes NOVAS entraram no banco.
    """
    if not pasta.is_dir():
        log(f"❌ Pasta não encontrada: {pasta}")
        return 0
    subpastas = [p for p in sorted(pasta.iterdir())
                 if p.is_dir() and not p.name.startswith(("_", "."))]
    if not subpastas:
        log(f"❌ {pasta} não tem subpastas: o --pacote espera uma pasta por "
            f"categoria ({', '.join(sorted(set(PASTAS_CATEGORIA)))}) — "
            "para uma pasta solta de gravações usa --pasta.")
        return 0
    provas = voice_bank.bank_dir() / "_provas"
    provas.mkdir(parents=True, exist_ok=True)
    conhecidas = {str(v.get("id")) for v in dados.get("vozes") or []}
    ignoradas: list[str] = []
    novos = 0
    try:
        for subpasta in subpastas:
            categoria = PASTAS_CATEGORIA.get(_slug(subpasta.name))
            if categoria is None:
                ignoradas.append(subpasta.name)
                continue
            ficheiros = _ficheiros_de_audio(subpasta)
            log(f"🎧 {categoria} ← {subpasta.name}: "
                f"{len(ficheiros)} ficheiro(s)")
            for ficheiro in ficheiros:
                voz_id = _slug(ficheiro.stem)
                if voz_id in conhecidas and not refazer:
                    log(f"   · {voz_id}: já está no banco "
                        "(--refazer substitui).")
                    continue
                if _importar_ficheiro(ficheiro, categoria, voz_id, dados,
                                      provas, audicoes=max(1, audicoes),
                                      transcrever=transcrever):
                    novos += 1
                    conhecidas.add(voz_id)
    finally:
        for resto in provas.glob("*"):
            resto.unlink(missing_ok=True)
        try:
            provas.rmdir()
        except OSError:
            pass
    if ignoradas:
        log(f"   ⚠️ subpasta sem categoria conhecida (ignorada): "
            f"{', '.join(ignoradas)} — nomes aceites: "
            f"{', '.join(sorted(set(PASTAS_CATEGORIA)))}")
    return novos


# ─── Catálogo criado fora da app (Gemini Studio) ─────────────────────────────
# O Gemini Studio entrega uma pasta por tipo de voz, cada uma com
# `perfil_vozes.json`, e opcionalmente um `voice_catalog.json` com todas. Cada
# voz traz nome, idade, sotaque, timbre, papel sugerido e a frase que foi
# gravada — é essa frase que dá à clonagem o modo ICL (texto alinhado com o
# áudio), mais estável do que clonar só pelo timbre.
#
# O importador NÃO corta a amostra: são gravações de 4-12 s já pensadas para
# clonagem. A categoria do banco é decidida pela IDADE, não pela pasta do
# catálogo: uma "mulher jovem" de 29 anos cai em `adulto_f`, que é a categoria
# que as personagens dessa idade procuram. A pasta original fica em
# `categoria_origem`, para se saber de onde a voz veio.

# Queda quando a voz não tem idade (não é o caso do catálogo do Gemini, mas
# um perfil editado à mão pode não ter).
CATEGORIAS_CATALOGO: dict[str, str] = {
    "criancas_meninas": "crianca_f",
    "criancas_meninos": "crianca_m",
    "adolescentes_raparigas": "jovem_f",
    "adolescentes_rapazes": "jovem_m",
    "mulheres_jovens": "jovem_f",
    "homens_jovens": "jovem_m",
    "mulheres_adultas": "adulto_f",
    "homens_adultos": "adulto_m",
    "mulheres_idosas": "idoso_f",
    "homens_idosos": "idoso_m",
}


def _ler_json(caminho: Path) -> dict:
    try:
        dados = json.loads(caminho.read_text(encoding="utf-8"))
    except Exception as exc:                                 # noqa: BLE001
        log(f"   ⚠️ {caminho.name}: JSON ilegível ({exc})")
        return {}
    return dados if isinstance(dados, dict) else {}


def _vozes_do_catalogo(caminho: Path, pasta: Path | None = None) -> list[dict]:
    """Vozes do catálogo, cada uma com a gravação resolvida em `_audio`.

    Aceita a pasta (lê `*/perfil_vozes.json`, um por categoria) ou o
    `voice_catalog.json`. Num JSON fora da pasta das gravações, `--catalogo-pasta`
    diz onde estão os WAVs; sem ele, as vozes cujo ficheiro não existe dão erro.
    """
    if not caminho.exists():
        log(f"❌ Catálogo não encontrado: {caminho}")
        return []

    itens: list[dict] = []
    if caminho.is_dir():
        raiz = caminho
        for perfil in sorted(caminho.glob("*/perfil_vozes.json")):
            dados = _ler_json(perfil)
            for voz in dados.get("vozes") or []:
                if not isinstance(voz, dict):
                    continue
                base = perfil.parent
                audio = base / str(voz.get("audioFilename") or "")
                itens.append({**voz, "_audio": audio,
                              "_categoria_origem": perfil.parent.name})
        if not itens:
            mestre = caminho / "voice_catalog.json"
            if mestre.is_file():
                return _vozes_do_catalogo(mestre, caminho)
        return itens

    dados = _ler_json(caminho)
    raiz = pasta or caminho.parent
    for voz in dados.get("vozes") or []:
        if not isinstance(voz, dict):
            continue
        base = raiz / str(voz.get("folder") or "")
        audio = base / str(voz.get("audioFilename") or "")
        itens.append({**voz, "_audio": audio,
                      "_categoria_origem": str(voz.get("folder") or "")})
    # Um catálogo sem a lista completa mas com as categorias: lê os perfis.
    if not itens:
        for categoria in dados.get("categorias") or []:
            perfil = (raiz / str(categoria.get("folder") or "")
                      / "perfil_vozes.json")
            if not perfil.is_file():
                continue
            for voz in _ler_json(perfil).get("vozes") or []:
                if isinstance(voz, dict):
                    itens.append({**voz,
                                  "_audio": perfil.parent / str(
                                      voz.get("audioFilename") or ""),
                                  "_categoria_origem": perfil.parent.name})
    return itens


def _categoria_do_catalogo(voz: dict) -> str:
    """Categoria do banco pela idade e género (pasta só como recurso)."""
    idade = voice_bank.idade_valida(voz.get("age"))
    letra = voice_bank.genero_curto(voz.get("gender"))
    if idade is not None and letra:
        return voice_bank.categoria_base(letra, idade)
    chave = _slug(str(voz.get("categoryKey") or voz.get("_categoria_origem")
                      or voz.get("folder") or ""))
    if chave in CATEGORIAS_CATALOGO:
        return CATEGORIAS_CATALOGO[chave]
    direto = PASTAS_CATEGORIA.get(chave)
    if direto:
        return direto
    for pasta, categoria in CATEGORIAS_CATALOGO.items():
        if pasta in chave or chave in pasta:
            return categoria
    return ""


def importar_catalogo(caminho: Path, dados: dict, pasta: Path | None = None,
                      refazer: bool = False,
                      transcrever: bool = False) -> int:
    """Importa um catálogo externo (Gemini Studio) para o banco de vozes.

    Cada gravação é normalizada para mono 24 kHz e medida (F0, duração). Sem
    `transcrever`, o índice fica com `texto` vazio: o `sampleSentence` do
    catálogo é a frase pedida, não a transcrição do WAV, e usá-lo em ICL
    estraga a clonagem. Com `transcrever`, a transcrição é feita a partir do
    áudio importado (faster-whisper) e fica pronta para ICL. O ficheiro
    original não é tocado. Devolve quantas vozes entraram (novas ou refeitas).
    """
    vozes = _vozes_do_catalogo(caminho, pasta)
    if not vozes:
        log("❌ Nenhuma voz encontrada no catálogo "
            "(esperava `*/perfil_vozes.json` ou `voice_catalog.json`).")
        return 0
    log(f"🎙️ Catálogo: {len(vozes)} voz(es) em {caminho}")

    conhecidas = {str(v.get("id")) for v in dados.get("vozes") or []}
    novos = 0
    falhas: list[str] = []
    for posicao, voz in enumerate(vozes, 1):
        bruto = str(voz.get("id") or "").strip()
        voz_id = re.sub(r"[^A-Za-z0-9_.-]+", "_", bruto).strip("_.")
        if not voz_id:
            falhas.append(f"#{posicao}: sem id")
            continue
        if voz_id in conhecidas and not refazer:
            continue
        origem = Path(str(voz.get("_audio") or ""))
        if not origem.is_file():
            falhas.append(f"{voz_id}: gravação em falta ({origem})")
            continue
        categoria = _categoria_do_catalogo(voz)
        if not categoria:
            falhas.append(f"{voz_id}: sem categoria (género/idade ausentes)")
            continue

        destino = voice_bank.bank_dir() / categoria / f"{voz_id}.wav"
        medidas = _importar_audio(origem, destino, duracao_min=2.0)
        if medidas is None:
            falhas.append(f"{voz_id}: áudio ilegível ou fora de 2-25 s")
            continue

        idade = voice_bank.idade_valida(voz.get("age"))
        letra = voice_bank.genero_curto(voz.get("gender"))
        entrega: dict = {}
        try:
            entrega = _medir_neutralidade(destino, None, None,
                                          str(voz.get("sampleSentence") or ""))
        except Exception:                                    # noqa: BLE001
            entrega = {}
        # `sampleSentence` é a frase PEDIDA ao Gemini Studio, não a
        # transcrição do áudio que ficou em disco: há vozes cujo WAV diz
        # "Olá, esta é uma amostra..." ou outra frase do catálogo. Usá-la
        # como `ref_text` mete o Qwen em modo ICL com texto desalinhado e o
        # segmento sai repetido/aldrabado. Fica só como metadado; `texto`
        # recebe a transcrição do áudio quando `transcrever` é pedido.
        texto = _transcrever(destino) if transcrever else ""
        texto_catalogo = str(voz.get("sampleSentence") or "").strip()
        nome = str(voz.get("name") or voz_id)
        ref_gemini = str(voz.get("ttsVoiceRef") or "")
        entrada = {
            "id": voz_id,
            "nome": nome,
            "categoria": categoria,
            "categoria_origem": str(voz.get("_categoria_origem") or ""),
            "genero": letra,
            "genero_medido": str(entrega.get("genero") or ""),
            "wav": f"{categoria}/{voz_id}.wav",
            "texto": texto,
            "texto_catalogo": texto_catalogo,
            "fonte": "gemini",
            "fonte_dataset": str(origem),
            "fonte_url": "",
            "licenca": "vozes sintéticas criadas pelo utilizador (Gemini Studio)",
            "credito": f"{nome} — Gemini Studio"
                       + (f" (voz {ref_gemini})" if ref_gemini else ""),
            "falante": nome,
            "sotaque": str(voz.get("accent") or ""),
            "timbre": str(voz.get("timbre") or ""),
            "papel": str(voz.get("suggestedRole") or ""),
            "faixa_etaria": str(voz.get("ageGroup") or ""),
            "tts_voice_ref": ref_gemini,
            "tts_prompt": str(voz.get("ttsPrompt") or ""),
            "f0_hz": medidas["f0_hz"],
            "rms": medidas["rms"],
            "duracao_s": medidas["duracao_s"],
            "neutralidade": entrega.get("neutralidade", 0.0),
            "entrega": entrega,
            "criado": datetime.now().isoformat(timespec="seconds"),
        }
        if idade is not None:
            entrada["idade"] = idade
        _adicionar(dados, entrada)
        gravar_indice(dados)
        conhecidas.add(voz_id)
        novos += 1
        log(f"   ✅ {voz_id} → {categoria} "
            f"({idade or '?'}a, {medidas['duracao_s']}s, "
            f"F0 {medidas['f0_hz']} Hz)")

    if falhas:
        log(f"   ⚠️ {len(falhas)} voz(es) não entraram:")
        for motivo in falhas[:10]:
            log(f"      · {motivo}")
        if len(falhas) > 10:
            log(f"      · … e mais {len(falhas) - 10}")
    log(f"🎙️ Catálogo: {novos} voz(es) importada(s) nesta execução.")
    return novos


def _relativo(caminho: Path, pasta: Path) -> str:
    """Caminho do WAV relativo à pasta do banco ("" se estiver fora)."""
    try:
        return caminho.resolve().relative_to(pasta.resolve()).as_posix()
    except (ValueError, OSError):
        return ""


def _medir_no_lugar(caminho: Path, texto: str = "") -> dict:
    """Duração, amostragem e F0 de um WAV — sem o copiar para o banco."""
    try:
        info = sf.info(str(caminho))
    except Exception as exc:                                 # noqa: BLE001
        log(f"      ⚠️ {caminho.name}: áudio ilegível ({exc})")
        return {}
    metricas = _medir_neutralidade(caminho, None, None, texto)
    medidas = {
        "duracao_s": round(float(info.duration), 2),
        "amostragem": int(info.samplerate),
        "canais": int(info.channels),
    }
    for chave in ("f0_hz", "genero", "centroide_hz", "neutralidade"):
        if chave in metricas:
            medidas[chave] = metricas[chave]
    return medidas


# Métricas guardadas no índice que dependem só do áudio. Com a impressão
# digital do conteúdo (`wav_hash`) ao lado, uma reindexação reaproveita-as
# enquanto o áudio não mudar — sem voltar a correr ffmpeg + librosa em cada voz.
def _entradas_por_wav(indice: Path) -> dict[str, dict]:
    """Entradas do índice anterior, pelo caminho relativo do WAV."""
    try:
        dados = json.loads(Path(indice).read_text(encoding="utf-8"))
    except Exception:                                        # noqa: BLE001
        return {}
    entradas = dados.get("vozes") if isinstance(dados, dict) else None
    return {
        str(item.get("wav")): item for item in entradas or []
        if isinstance(item, dict) and item.get("wav")
    }


def _impressao_audio(caminho: Path) -> dict[str, int | str]:
    """Impressão digital do conteúdo + mtime/tamanho (diagnóstico)."""
    digest = voice_bank.hash_audio(caminho)
    if not digest:
        return {}
    try:
        info = Path(caminho).stat()
    except OSError:
        return {}
    return {"wav_hash": digest,
            "wav_mtime_ns": int(info.st_mtime_ns),
            "wav_bytes": int(info.st_size)}


def _metricas_reutilizaveis(anteriores: dict[str, dict], rel: str,
                            impressao: dict[str, int | str],
                            indice_ns: int | None) -> dict | None:
    """Métricas do índice anterior, se o áudio não mudou desde a medição.

    A decisão é pelo conteúdo (`wav_hash`); mtime e tamanho só são usados em
    índices antigos, sem hash. Um índice de uma versão anterior à assinatura
    também sem `wav_mtime_ns` confia nas métricas quando o WAV é mais antigo
    do que o índice (foi medido antes de este ser escrito) — é o que permite a
    primeira reindexação depois de cada atualização ser incremental.
    """
    entrada = anteriores.get(rel)
    if not entrada or not impressao:
        return None
    guardado_hash = str(entrada.get("wav_hash") or "")
    if guardado_hash:
        if guardado_hash != str(impressao.get("wav_hash") or ""):
            return None
    else:
        guardado_ns = int(entrada.get("wav_mtime_ns") or 0)
        guardado_bytes = int(entrada.get("wav_bytes") or 0)
        if guardado_ns and guardado_bytes:
            if (guardado_ns != impressao["wav_mtime_ns"]
                    or guardado_bytes != impressao["wav_bytes"]):
                return None
        elif indice_ns is None or impressao["wav_mtime_ns"] > indice_ns:
            return None

    metricas = {chave: entrada[chave]
                for chave in ("f0_hz", "duracao_s", "amostragem",
                              "centroide_hz", "neutralidade")
                if chave in entrada}
    if entrada.get("genero_medido"):
        metricas["genero"] = entrada["genero_medido"]
    if not metricas.get("duracao_s"):
        return None
    return metricas


def _nome_do_ficheiro(caminho: Path) -> str:
    """Nome legível a partir do ficheiro ("PT_Marcos_Fernandes" → "Marcos
    Fernandes")."""
    nome = re.sub(r"^(local_|pt_)+", "", caminho.stem, flags=re.IGNORECASE)
    nome = nome.replace("_", " ").strip()
    return (nome[:1].upper() + nome[1:]) if nome else caminho.stem


def _grupos_por_duracao(caminhos: list[Path]) -> list[list[Path]]:
    """Agrupa ficheiros que são o MESMO áudio em resoluções diferentes.

    A pasta `narrador/` tem, por vezes, o WAV original (44/48 kHz, estéreo) e
    a cópia já normalizada (24 kHz mono). São a mesma voz: contam como uma só.
    """
    grupos: list[tuple[float, list[Path]]] = []
    for caminho in caminhos:
        try:
            duracao = float(sf.info(str(caminho)).duration)
        except Exception as exc:                             # noqa: BLE001
            log(f"      ⚠️ {caminho.name}: áudio ilegível ({exc})")
            continue
        for referencia, grupo in grupos:
            if abs(referencia - duracao) <= 0.15:
                grupo.append(caminho)
                break
        else:
            grupos.append((duracao, [caminho]))
    return [grupo for _referencia, grupo in grupos]


def _versao_preferida(grupo: list[Path]) -> Path:
    """A versão 24 kHz mono do grupo (a que a clonagem usa), se existir."""
    def _ordem(caminho: Path) -> tuple[int, str]:
        try:
            info = sf.info(str(caminho))
            pronta = info.samplerate == 24000 and info.channels == 1
        except Exception:                                    # noqa: BLE001
            pronta = False
        return (0 if pronta else 1, caminho.name)
    return min(grupo, key=_ordem)


def indexar_catalogo(pasta: Path, log_fn=None) -> int:
    """Escreve o índice de um catálogo que JÁ é o banco, sem copiar áudio.

    O `--catalogo` normaliza e copia cada gravação para `categoria/`; quando o
    catálogo é ele próprio a pasta do banco (`voices/banco_de_vozes`), isso
    duplicaria as 143 vozes dentro da mesma pasta. Aqui as entradas do índice
    apontam para os ficheiros que já lá estão e só se mede o que a escolha usa
    (F0, duração, género medido).

    A subpasta `narrador/` entra na categoria de narração. Versões do mesmo
    áudio em resoluções diferentes contam como UMA voz: fica a de 24 kHz mono.

    A reindexação é incremental: cada entrada guarda `wav_hash` (BLAKE2b do
    conteúdo) e, se o áudio não mudou, as métricas do índice anterior são
    reaproveitadas. Só as vozes novas ou alteradas passam por ffmpeg +
    librosa; o resto é só reler perfis e comparar a impressão digital.

    `log_fn` recebe cada linha de progresso (por omissão, imprime no stdout):
    o arranque da app reindexa em segundo plano e encaminha-as para o registo.
    """
    dizer = log_fn or log
    pasta = Path(pasta)
    if not pasta.is_dir():
        dizer(f"❌ Pasta não encontrada: {pasta}")
        return 0
    vozes = _vozes_do_catalogo(pasta)
    if not vozes:
        dizer("❌ Nenhuma voz encontrada no catálogo "
              "(esperava `*/perfil_vozes.json` ou `voice_catalog.json`).")
        return 0

    banco = voice_bank.bank_dir()
    if pasta.resolve() != banco.resolve():
        dizer(f"⚠️ Esta pasta não é o banco configurado ({banco}): o índice "
              "fica aqui, mas só é usado se `VOICE_BANK_DIR` apontar para ela.")

    dizer(f"🎙️ Catálogo no lugar: {len(vozes)} voz(es) em {pasta}")
    dados: dict = {"versao": 1, "fonte": "catalogo_no_lugar", "vozes": []}
    falhas: list[str] = []
    # Um WAV do `narrador/` que também está no catálogo herda nome, idade,
    # sotaque e prompt da entrada correspondente.
    por_audio = {
        Path(str(v.get("audioFilename") or "")).name: v
        for v in vozes if v.get("audioFilename")
    }
    por_id = {str(v.get("id")): v for v in vozes if v.get("id")}
    indice_antigo = pasta / "indice.json"
    anteriores = _entradas_por_wav(indice_antigo)
    try:
        indice_ns = indice_antigo.stat().st_mtime_ns
    except OSError:
        indice_ns = None
    reutilizadas = remedidas = 0

    for posicao, voz in enumerate(vozes, 1):
        bruto = str(voz.get("id") or "").strip()
        voz_id = re.sub(r"[^A-Za-z0-9_.-]+", "_", bruto).strip("_ .")
        origem = Path(str(voz.get("_audio") or ""))
        if not voz_id or not origem.is_file():
            falhas.append(f"#{posicao}: "
                          + ("sem id" if not voz_id
                             else f"gravação em falta ({origem})"))
            continue
        rel = _relativo(origem, pasta)
        if not rel:
            falhas.append(f"{voz_id}: gravação fora de {pasta}")
            continue
        categoria = _categoria_do_catalogo(voz)
        if not categoria:
            falhas.append(f"{voz_id}: sem categoria (género/idade ausentes)")
            continue

        idade = voice_bank.idade_valida(voz.get("age"))
        letra = voice_bank.genero_curto(voz.get("gender"))
        texto_catalogo = str(voz.get("sampleSentence") or "").strip()
        impressao = _impressao_audio(origem)
        medidas = _metricas_reutilizaveis(anteriores, rel, impressao,
                                          indice_ns)
        if medidas is not None:
            reutilizadas += 1
        else:
            medidas = _medir_no_lugar(origem, texto_catalogo)
            remedidas += 1
            impressao = _impressao_audio(origem)
        if not medidas or not (1.0 <= medidas["duracao_s"] <= DURACAO_MAX):
            falhas.append(f"{voz_id}: áudio ilegível ou fora de "
                          f"1-{DURACAO_MAX:.0f} s")
            continue

        nome = str(voz.get("name") or voz_id)
        ref_gemini = str(voz.get("ttsVoiceRef") or "")
        entrada = {
            "id": voz_id,
            "nome": nome,
            "categoria": categoria,
            "categoria_origem": str(voz.get("folder")
                                    or voz.get("_categoria_origem") or ""),
            "genero": letra or str(medidas.get("genero") or ""),
            "genero_medido": str(medidas.get("genero") or ""),
            "wav": rel,
            "texto": "",
            "texto_catalogo": texto_catalogo,
            "fonte": "gemini",
            "fonte_dataset": str(origem),
            "licenca": "vozes sintéticas criadas pelo utilizador (Gemini Studio)",
            "credito": f"{nome} — Gemini Studio"
                       + (f" (voz {ref_gemini})" if ref_gemini else ""),
            "falante": nome,
            "sotaque": str(voz.get("accent") or ""),
            "timbre": str(voz.get("timbre") or ""),
            "papel": str(voz.get("suggestedRole") or ""),
            "faixa_etaria": str(voz.get("ageGroup") or ""),
            "tts_voice_ref": ref_gemini,
            "tts_prompt": str(voz.get("ttsPrompt") or ""),
            "f0_hz": medidas.get("f0_hz", 0.0),
            "duracao_s": medidas["duracao_s"],
            "amostragem": medidas.get("amostragem", 0),
            "wav_hash": str(impressao.get("wav_hash") or ""),
            "wav_mtime_ns": impressao.get("wav_mtime_ns", 0),
            "wav_bytes": impressao.get("wav_bytes", 0),
            "criado": datetime.now().isoformat(timespec="seconds"),
        }
        if idade is not None:
            entrada["idade"] = idade
        _preservar_estado(entrada, anteriores, rel)
        _adicionar(dados, entrada)
        if posicao % 20 == 0:
            dizer(f"   … {posicao}/{len(vozes)} indexadas")

    # ── Narrador: a pasta que o catálogo não descreve ────────────────────────
    narrador = pasta / "narrador"
    narradores = 0
    if narrador.is_dir():
        ficheiros = sorted(p for p in narrador.iterdir()
                           if p.is_file() and p.suffix.lower() == ".wav")
        for grupo in _grupos_por_duracao(ficheiros):
            escolhido = _versao_preferida(grupo)
            rel = _relativo(escolhido, pasta)
            if not rel:
                falhas.append(f"{escolhido.name}: gravação fora de {pasta}")
                continue
            impressao = _impressao_audio(escolhido)
            medidas = _metricas_reutilizaveis(anteriores, rel, impressao,
                                              indice_ns)
            if medidas is not None:
                reutilizadas += 1
            else:
                medidas = _medir_no_lugar(escolhido)
                remedidas += 1
                impressao = _impressao_audio(escolhido)
            if not medidas or not (1.0 <= medidas["duracao_s"] <= DURACAO_MAX):
                falhas.append(f"{escolhido.name}: áudio ilegível ou fora de "
                              f"1-{DURACAO_MAX:.0f} s")
                continue
            # A voz do narrador pode ser o WAV do catálogo (mesmo nome) ou a
            # sua cópia com o id do catálogo como nome de ficheiro.
            catalogado = (por_audio.get(escolhido.name)
                          or por_id.get(escolhido.stem))
            if catalogado is not None:
                base_id = re.sub(r"[^A-Za-z0-9_.-]+", "_",
                                 str(catalogado.get("id") or "")).strip("_ .")
                voz_id = (f"{base_id}_narrador" if base_id
                          else f"narrador_{_slug(escolhido.stem)}")
                nome = str(catalogado.get("name") or voz_id)
                letra = voice_bank.genero_curto(catalogado.get("gender"))
                idade = voice_bank.idade_valida(catalogado.get("age"))
                sotaque = str(catalogado.get("accent") or "")
                timbre = str(catalogado.get("timbre") or "")
                papel = str(catalogado.get("suggestedRole") or "")
                prompt = str(catalogado.get("ttsPrompt") or "")
                ref_gemini = str(catalogado.get("ttsVoiceRef") or "")
                texto_catalogo = str(catalogado.get("sampleSentence") or "")
                licenca = "vozes sintéticas criadas pelo utilizador (Gemini Studio)"
                fonte = "gemini"
            else:
                voz_id = _slug(re.sub(r"^local_+", "", escolhido.stem))
                originais = [p for p in grupo
                             if not p.stem.lower().startswith("local_")]
                nome = _nome_do_ficheiro(originais[0] if originais else escolhido)
                letra = str(medidas.get("genero") or "")
                if not letra:
                    # `_genero_da_voz` só devolve quando F0 e centroide
                    # concordam; no narrador a F0 sozinha chega (a voz foi
                    # escolhida pelo utilizador, não veio de um corpus).
                    f0 = float(medidas.get("f0_hz") or 0.0)
                    if f0 >= F0_FEMININA_MIN:
                        letra = "f"
                    elif 0 < f0 <= F0_MASCULINA_MAX:
                        letra = "m"
                idade = None
                sotaque = timbre = papel = prompt = ref_gemini = ""
                texto_catalogo = ""
                licenca = "gravação do utilizador"
                fonte = "utilizador"
            entrada = {
                "id": voz_id,
                "nome": nome,
                "categoria": "narrador",
                "categoria_origem": "narrador",
                "genero": letra,
                "genero_medido": str(medidas.get("genero") or ""),
                "wav": rel,
                "texto": "",
                "texto_catalogo": texto_catalogo,
                "fonte": fonte,
                "fonte_dataset": str(escolhido),
                "licenca": licenca,
                "credito": (f"{nome} — Gemini Studio" if fonte == "gemini"
                            else f"{nome} — gravação do utilizador"),
                "falante": nome,
                "sotaque": sotaque,
                "timbre": timbre,
                "papel": papel,
                "tts_voice_ref": ref_gemini,
                "tts_prompt": prompt,
                "f0_hz": medidas.get("f0_hz", 0.0),
                "duracao_s": medidas["duracao_s"],
                "amostragem": medidas.get("amostragem", 0),
                "wav_hash": str(impressao.get("wav_hash") or ""),
                "wav_mtime_ns": impressao.get("wav_mtime_ns", 0),
                "wav_bytes": impressao.get("wav_bytes", 0),
                "criado": datetime.now().isoformat(timespec="seconds"),
            }
            if idade is not None:
                entrada["idade"] = idade
            _preservar_estado(entrada, anteriores, rel)
            _adicionar(dados, entrada)
            narradores += 1
            dizer(f"   🎙️ narrador: {nome} ({voz_id}, "
                  f"{medidas['duracao_s']}s, F0 {medidas.get('f0_hz', 0)} Hz)")

    # ── Vozes de corpus (--fonte falar/camoes) ─────────────────────────────
    # Não vivem no catálogo do Gemini: a reindexação reconstrói o índice só a
    # partir do catálogo e, sem isto, apagava-as (e o `texto` para ICL). Ficam
    # como estavam no índice anterior enquanto o WAV existir no banco.
    ids_no_catalogo = {str(v.get("id")) for v in dados["vozes"]}
    importadas = 0
    for rel, anterior in anteriores.items():
        if not isinstance(anterior, dict):
            continue
        if str(anterior.get("fonte") or "") not in FONTES:
            continue
        if str(anterior.get("id") or "") in ids_no_catalogo:
            continue
        if not (pasta / rel).is_file():
            continue
        _adicionar(dados, dict(anterior))
        importadas += 1

    _gravar_indice_em(pasta, dados)
    if importadas:
        dizer(f"   📚 {importadas} voz(es) de corpus mantidas (fora do catálogo)")
    if falhas:
        dizer(f"   ⚠️ {len(falhas)} voz(es) não entraram:")
        for motivo in falhas[:10]:
            dizer(f"      · {motivo}")
        if len(falhas) > 10:
            dizer(f"      · … e mais {len(falhas) - 10}")
    dizer(f"✅ Índice: {len(dados['vozes'])} voz(es) "
          f"({narradores} de narração, {reutilizadas} reutilizadas, "
          f"{remedidas} medidas) em {pasta / 'indice.json'}")
    return len(dados["vozes"])


def _gravar_indice_em(pasta: Path, dados: dict) -> None:
    """Grava o índice na pasta INDICADA (o `gravar_indice` usa o banco)."""
    caminho = pasta / "indice.json"
    dados["atualizado"] = datetime.now().isoformat(timespec="seconds")
    tmp = caminho.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(dados, ensure_ascii=False, indent=2),
                   encoding="utf-8")
    tmp.replace(caminho)
    voice_bank.vozes(forcar=True)


def listar(dados: dict) -> int:
    mapa = _por_categoria(dados)
    if not dados["vozes"]:
        log("Banco vazio. Constrói-o com --fonte falar / --fonte camoes.")
        return 1
    log(f"🎙️ Banco de vozes: {voice_bank.bank_dir()}")
    for categoria in voice_bank.CATEGORIAS:
        vozes = mapa.get(categoria) or []
        alvo = OBJETIVO.get(categoria, 0)
        contagem = f"{len(vozes)}/{alvo}" if alvo else str(len(vozes))
        rotulo = voice_bank.ROTULOS.get(categoria, '')
        if not vozes:
            log(f"  {categoria:10} — {contagem:>5} (vazio)  [{rotulo}]")
            continue
        log(f"  {categoria:10} — {contagem:>5} voz(es)  [{rotulo}]")
        for voz in vozes:
            idade = voz.get("idade")
            marca = "" if voice_bank.voz_utilizavel(voz) else "  [desativada]"
            log(f"      • {voz['id']:24} "
                f"{str(idade) + ' a' if idade else '  ?':>4} "
                f"{str(voz.get('genero', '?')).upper()} "
                f"{voz.get('duracao_s', 0):>5}s F0 {voz.get('f0_hz', 0):>5} Hz "
                f"({voz.get('fonte', '?')}){marca}")
    faltam = [f"{categoria} {faltam_n}"
              for categoria in voice_bank.CATEGORIAS
              if (alvo := OBJETIVO.get(categoria, 0))
              and (faltam_n := alvo - len(mapa.get(categoria) or [])) > 0]
    log(f"  Falta importar: {', '.join(faltam)}" if faltam
        else "  Metas do banco atingidas.")
    return 0


def ouvir(dados: dict, voz_id: str) -> int:
    """Abre uma voz do banco no leitor do sistema — é assim que se avalia se
    a entrega serve (o que se ouve é o que a clonagem vai repetir)."""
    voz = next((v for v in dados["vozes"] if v.get("id") == voz_id), None)
    if voz is None:
        log(f"❌ Voz {voz_id} não está no banco (usa --listar).")
        return 1
    caminho = (voice_bank.bank_dir() / str(voz.get("wav"))).resolve()
    if not caminho.is_file():
        log(f"❌ Ficheiro em falta: {caminho}")
        return 1
    log(f"🔊 {voice_bank.descricao_da_voz(voz)} — {caminho}")
    log(f"   {voz.get('duracao_s')}s | F0 {voz.get('f0_hz')} Hz | "
        f"entrega {voz.get('neutralidade')} "
        f"({(voz.get('entrega') or {}).get('f0_semitons_iqr')} semitons, "
        f"dinâmica {(voz.get('entrega') or {}).get('rms_cv')})")
    try:
        if os.name == "nt":
            os.startfile(str(caminho))
        elif sys.platform == "darwin":
            subprocess.run(["open", str(caminho)], check=False)
        else:
            subprocess.run(["xdg-open", str(caminho)], check=False)
    except Exception as exc:                                 # noqa: BLE001
        log(f"⚠️ Não foi possível abrir o leitor: {exc}")
        log("   Abre o ficheiro à mão para ouvir.")
    return 0


def remover(dados: dict, voz_id: str) -> int:
    """Tira uma voz do banco (depois de ouvida e recusada)."""
    voz = next((v for v in dados["vozes"] if v.get("id") == voz_id), None)
    if voz is None:
        log(f"❌ Voz {voz_id} não está no banco.")
        return 1
    (voice_bank.bank_dir() / str(voz.get("wav"))).unlink(missing_ok=True)
    dados["vozes"] = [v for v in dados["vozes"] if v.get("id") != voz_id]
    gravar_indice(dados)
    log(f"🗑️ {voz_id} removida do banco.")
    return 0


def marcar_narrador(voz_id: str, dados: dict) -> int:
    """Copia uma voz existente para a categoria de narração."""
    origem = next((v for v in dados["vozes"] if v.get("id") == voz_id), None)
    if origem is None:
        log(f"❌ Voz {voz_id} não está no banco.")
        return 1
    destino_rel = f"narrador/{voz_id}.wav"
    destino = voice_bank.bank_dir() / destino_rel
    destino.parent.mkdir(parents=True, exist_ok=True)
    destino.write_bytes((voice_bank.bank_dir() / origem["wav"]).read_bytes())
    novo = dict(origem)
    novo.update({"id": f"{voz_id}_narrador", "categoria": "narrador",
                 "wav": destino_rel})
    _adicionar(dados, novo)
    gravar_indice(dados)
    log(f"✅ {novo['id']} passa a narrador ({origem['id']}).")
    return 0


def _leia_me_se_mudou(resultado: int, dados: dict) -> None:
    """Reescreve o LEIA-ME quando um comando mudou o banco com sucesso.

    O LEIA-ME é a vista do banco (o que existe, de onde veio e com que
    licença): um `--wav`, `--mover`, `--nomear`, `--remover` ou `--narrador`
    que lhe mexa tem de o deixar atualizado, senão o ficheiro passa a mentir.
    """
    if resultado == 0:
        escrever_leia_me(dados)


def main(argv: list[str] | None = None) -> int:
    _setup_stdout()
    parser = argparse.ArgumentParser(
        description="Constrói o banco de vozes PT-PT usado nas âncoras."
    )
    parser.add_argument("--fonte", choices=sorted(FONTES),
                        help="corpus de onde tirar as vozes")
    parser.add_argument("--categorias", default=None,
                        help="categorias separadas por vírgula "
                             f"({', '.join(voice_bank.CATEGORIAS)}; "
                             "omissão: todas)")
    parser.add_argument("--por-categoria", type=int, default=20,
                        help="vozes a juntar por categoria (omissão: 20)")
    parser.add_argument("--paginas", type=int, default=40,
                        help="máximo de pedidos à API por execução (omissão: 40)")
    parser.add_argument("--tamanho-pagina", type=int, default=100,
                        help="linhas por pedido (máx. 100)")
    parser.add_argument("--pausa", type=float, default=0.4,
                        help="segundos entre pedidos (cortesia com a API)")
    parser.add_argument("--refazer", action="store_true",
                        help="ignora o que já existe e volta a procurar")
    parser.add_argument("--audicoes", type=int, default=3,
                        help="trechos ouvidos por falante antes de escolher o "
                             "mais calmo (omissão: 3)")
    parser.add_argument("--ouvir", metavar="ID",
                        help="abre uma voz do banco no leitor do sistema")
    parser.add_argument("--remover", metavar="ID",
                        help="tira uma voz do banco")
    parser.add_argument("--wav", type=Path,
                        help="importa uma gravação própria")
    parser.add_argument("--pasta", type=Path,
                        help="importa todos os áudios de uma pasta (gravações, "
                             "podcasts, vídeos): os trechos mais calmos viram vozes")
    parser.add_argument("--pacote", type=Path,
                        help="importa uma pasta com uma subpasta por categoria "
                             "(mulher/, homem/, criança_menina/…): cada ficheiro "
                             "é uma pessoa e a subpasta decide a categoria")
    parser.add_argument("--catalogo", type=Path,
                        help="importa um catálogo do Gemini Studio: a pasta "
                             "com */perfil_vozes.json ou o voice_catalog.json")
    parser.add_argument("--indexar", nargs="?", const="", default=None,
                        metavar="PASTA",
                        help="indexa um catálogo que JÁ é o banco, sem copiar "
                             "as gravações (sem valor: a pasta do banco); só "
                             "mede as vozes novas ou alteradas")
    parser.add_argument("--catalogo-pasta", type=Path,
                        help="pasta das gravações quando --catalogo é um JSON "
                             "guardado fora dela")
    parser.add_argument("--max-minutos", type=float, default=None,
                        help="minutos a analisar por ficheiro (omissão: tudo)")
    parser.add_argument("--grupos", action="store_true",
                        help="escreve o relatório de locutores (GRUPOS.md) e sai")
    parser.add_argument("--nomear", metavar="ID",
                        help="dá nome a uma voz importada")
    parser.add_argument("--nome", default="",
                        help="nome a gravar com --nomear")
    parser.add_argument("--mover", metavar="ID",
                        help="muda uma voz de categoria (com --categoria)")
    parser.add_argument("--categoria", default="",
                        help="categoria destino de --mover/--nomear")
    parser.add_argument("--transcrever", action="store_true",
                        help="transcreve os trechos importados (requer "
                             "faster-whisper; sem ele a clonagem é só pelo "
                             "timbre)")
    parser.add_argument("--ajuste", type=float, default=1.0,
                        help="corrige um artefacto de taxa do corpus (ex.: "
                             "0.66667 para áudio 1,5x mais rápido e agudo). "
                             "Ouve antes com --ouvir")
    parser.add_argument("--texto", default="",
                        help="transcrição exata da gravação importada")
    parser.add_argument("--idade", type=int, help="idade da voz importada")
    parser.add_argument("--genero", choices=("f", "m", "feminina", "masculina"),
                        default="")
    parser.add_argument("--narrador", metavar="ID",
                        help="copia uma voz do banco para a categoria narrador")
    parser.add_argument("--listar", action="store_true")
    args = parser.parse_args(argv)

    categorias = [c.strip() for c in (args.categorias or "").split(",") if c.strip()]
    invalidas = [c for c in categorias if c not in voice_bank.CATEGORIAS]
    if invalidas:
        parser.error(f"categorias desconhecidas: {', '.join(invalidas)}")
    if not categorias:
        categorias = list(voice_bank.CATEGORIAS)

    if args.indexar is not None:
        pasta = Path(args.indexar) if args.indexar else voice_bank.bank_dir()
        return 0 if indexar_catalogo(pasta) else 1

    dados = ler_indice()

    if args.listar:
        return listar(dados)
    if args.ouvir:
        return ouvir(dados, args.ouvir)
    if args.remover:
        resultado = remover(dados, args.remover)
        _leia_me_se_mudou(resultado, dados)
        return resultado
    if args.narrador:
        resultado = marcar_narrador(args.narrador, dados)
        _leia_me_se_mudou(resultado, dados)
        return resultado
    if args.wav:
        # `--categoria` é o nome que os exemplos do topo usam (e o que o
        # `--mover`/`--nomear` também usa); `--categorias` continua a valer para
        # quem vem do `--fonte`/`--pacote`. Exatamente uma, e conhecida.
        alvos = ([args.categoria] if args.categoria
                 else [c.strip() for c in (args.categorias or "").split(",")
                       if c.strip()])
        if len(alvos) != 1:
            parser.error("com --wav indica exatamente uma --categoria "
                         "(ou --categorias com uma só)")
        if alvos[0] not in voice_bank.CATEGORIAS:
            parser.error(f"categoria desconhecida: {alvos[0]} "
                         f"({', '.join(voice_bank.CATEGORIAS)})")
        resultado = importar_wav(args.wav, alvos[0], args.idade,
                                 args.genero, args.texto, dados,
                                 audicoes=max(1, args.audicoes))
        _leia_me_se_mudou(resultado, dados)
        return resultado
    if args.nomear:
        resultado = nomear(dados, args.nomear, args.nome, args.idade,
                           args.categoria or None)
        _leia_me_se_mudou(resultado, dados)
        return resultado
    if args.mover:
        if not args.categoria:
            parser.error("--mover precisa de --categoria")
        resultado = mover(dados, args.mover, args.categoria)
        _leia_me_se_mudou(resultado, dados)
        return resultado
    if args.grupos:
        escrever_grupos(dados)
        return listar(dados)
    if args.catalogo:
        adicionados = importar_catalogo(
            args.catalogo, dados, pasta=args.catalogo_pasta,
            refazer=args.refazer, transcrever=args.transcrever,
        )
        escrever_leia_me(dados)
        log(f"🎙️ Banco: {len(dados['vozes'])} voz(es) "
            f"(+{adicionados} nesta execução).")
        listar(dados)
        return 0
    if args.pacote:
        adicionados = importar_pacote(
            args.pacote, dados, audicoes=max(1, args.audicoes),
            transcrever=args.transcrever, refazer=args.refazer,
        )
        escrever_leia_me(dados)
        log(f"🎙️ Banco: {len(dados['vozes'])} voz(es) "
            f"(+{adicionados} nesta execução).")
        listar(dados)
        return 0
    if args.pasta:
        adicionados = importar_pasta(
            args.pasta, dados, ajuste=args.ajuste,
            max_minutos=args.max_minutos, audicoes=max(1, args.audicoes),
            transcrever=args.transcrever,
        )
        escrever_leia_me(dados)
        escrever_grupos(dados)
        log(f"🎙️ Banco: {len(dados['vozes'])} voz(es) "
            f"(+{adicionados} nesta execução).")
        listar(dados)
        return 0

    if not args.fonte:
        parser.error("indica --fonte, --wav, --catalogo, --narrador ou --listar")

    adicionados = construir_fonte(
        args.fonte, categorias, args.por_categoria, dados,
        max_pedidos=args.paginas, tamanho_pagina=min(100, args.tamanho_pagina),
        pausa=args.pausa, refazer=args.refazer, audicoes=max(1, args.audicoes),
        ajuste=args.ajuste,
    )
    escrever_leia_me(dados)
    log(f"🎙️ Banco: {len(dados['vozes'])} voz(es) (+{adicionados} nesta execução).")
    listar(dados)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
