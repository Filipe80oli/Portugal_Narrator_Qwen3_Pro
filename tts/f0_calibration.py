# tts/f0_calibration.py
# ─── A voz gerada ficou na altura da voz pedida? ─────────────────────────────
#
# O Qwen3-TTS não segue o F0 da referência de forma previsível: no ensaio do
# capítulo, a voz de 149 Hz da Kaitlyn saiu a 181 Hz e a de 206 Hz da Casey
# também a 181 Hz. A atribuição separa as REFERÊNCIAS (voice_bank), mas o áudio
# final pode voltar a juntar duas personagens.
#
# A calibração mede o F0 mediano de cada personagem no áudio já gerado e aplica
# UM deslocamento de pitch por personagem (não por segmento), para a aproximar
# do F0 da voz do banco. Assim:
#
# * a separação decidida na atribuição chega ao áudio final;
# * a entoação dentro da personagem é preservada (todas as falas levam o mesmo
#   deslocamento; não se achata cada segmento para o mesmo F0);
# * a duração não muda (`asetrate` + `atempo`).
#
# A medição usa `voice_guard.f0_do_ficheiro` (autocorrelação, sem librosa), a
# mesma família de método que já valida a voz durante a geração.

from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import subprocess
from datetime import datetime
from pathlib import Path
from statistics import median
from typing import Iterable

from core.subprocess_utils import no_window_kwargs
from tts.voice_guard import f0_do_ficheiro

logger = logging.getLogger(__name__)

# Um deslocamento maior do que isto deixa de ser correção e passa a ser outra
# voz (e o ffmpeg perde qualidade). Nesse caso fica o áudio original: um erro
# de 6 semitons é o limite que o `voice_guard` já considera outra pessoa.
SEMITONS_MAX = 6.0
# Abaixo disto o deslocamento é ruído de medição; não vale a pena reescrever.
SEMITONS_MIN = 0.15


def semitons_para(f0_atual: float, f0_alvo: float) -> float:
    """Semitons necessários para levar `f0_atual` a `f0_alvo` (0 se inválido)."""
    if not f0_atual or not f0_alvo or f0_atual <= 0 or f0_alvo <= 0:
        return 0.0
    return 12.0 * math.log2(float(f0_alvo) / float(f0_atual))


def medir_f0(caminhos: Iterable[Path]) -> float:
    """F0 mediano de um conjunto de segmentos (0.0 se nenhum for medível)."""
    valores = []
    for caminho in caminhos:
        try:
            f0 = f0_do_ficheiro(caminho)
        except Exception as exc:                                 # noqa: BLE001
            logger.debug("F0: não foi possível medir %s: %s", caminho, exc)
            continue
        if f0 > 0:
            valores.append(float(f0))
    return float(median(valores)) if valores else 0.0


def f0_alvo_personagem(cdata: dict | None) -> float:
    """F0 da voz a que a personagem deve soar (0.0 se não houver alvo).

    A voz do banco manda, porque é ela que a geração usa em modo clone; se
    não tiver F0 medido, cai para o ficheiro de referência. É o mesmo alvo
    usado na calibração final e na pré-visualização do painel, para os dois
    caminhos não divergirem.
    """
    if not isinstance(cdata, dict):
        return 0.0
    from tts import voice_bank

    voz_id = str(cdata.get("bank_voice") or "")
    if voz_id:
        alvo = voice_bank.f0_da_voz(voice_bank.entrada_por_id(voz_id)) or 0.0
        if alvo > 0:
            return float(alvo)
    ref = str(cdata.get("ref_audio") or "")
    if ref and Path(ref).is_file():
        try:
            return float(f0_do_ficheiro(ref) or 0.0)
        except Exception as exc:                                 # noqa: BLE001
            logger.debug("F0: não foi possível medir a referência %s: %s",
                         ref, exc)
    return 0.0


# ─── Faixa de F0 esperada por género e idade ─────────────────────────────────
# O VoiceDesign não respeita o género nem a idade como se pretende: duas
# personagens com a MESMA descrição ("Voz neutra, tom neutro") saíram a 85 Hz e
# a 217 Hz — o homem de 217 Hz soa a mulher/criança. Medido no «Contando
# Milagres»: 50 âncoras, das quais três mulheres ficaram em 134-139 Hz (zona
# masculina) e um homem em 217 Hz.
#
# As faixas são as da fala adulta europeia, largas de propósito: o objetivo é
# apanhar a personagem claramente trocada, não discutir timbres. Quem decide a
# faixa é a mesma categorização do banco de vozes (`voice_bank.categoria_base`),
# para a voz pedida e a voz aceite usarem os mesmos limites de idade.
FAIXAS_F0: dict[str, tuple[float, float]] = {
    "crianca_f": (210.0, 420.0),
    "crianca_m": (200.0, 400.0),
    "jovem_f":   (175.0, 275.0),
    "jovem_m":   (95.0, 185.0),
    "adulto_f":  (165.0, 255.0),
    "adulto_m":  (85.0, 155.0),
    "idoso_f":   (150.0, 245.0),
    "idoso_m":   (85.0, 165.0),
}


def faixa_f0(genero: str = "", idade: int | None = None
             ) -> tuple[float, float] | None:
    """Faixa de F0 (Hz) em que a voz desta personagem deve cair.

    ``None`` quando o género é desconhecido: sem saber se é homem ou mulher não
    há faixa para onde corrigir, e rejeitar às cegas só gastaria GPU.
    """
    from tts import voice_bank

    letra = voice_bank.genero_curto(genero)
    if not letra:
        return None
    return FAIXAS_F0.get(voice_bank.categoria_base(letra, idade))


def desvio_da_faixa(f0: float, faixa: tuple[float, float] | None) -> float:
    """Semitons até à borda mais próxima da faixa (0.0 quando já está dentro).

    Positivo = a voz está grave de mais (sobe-se); negativo = aguda de mais.
    """
    if not faixa or not f0 or f0 <= 0:
        return 0.0
    minimo, maximo = faixa
    if f0 < minimo:
        return round(12.0 * math.log2(minimo / f0), 2)
    if f0 > maximo:
        return round(12.0 * math.log2(maximo / f0), 2)
    return 0.0


def f0_em_faixa(f0: float, faixa: tuple[float, float] | None) -> bool:
    """True se o F0 medido está dentro da faixa (ou não há faixa/medida)."""
    if not faixa or not f0 or f0 <= 0:
        return True
    return faixa[0] <= float(f0) <= faixa[1]


def genero_e_idade(cdata: dict | None) -> tuple[str, int | None]:
    """Género e idade de uma personagem, com a mesma leitura do motor."""
    if not isinstance(cdata, dict):
        return "", None
    from tts import voice_bank

    descricao = str(cdata.get("description") or "")
    genero = (voice_bank.genero_curto(descricao)
              or voice_bank.genero_curto(cdata.get("gender"))
              or voice_bank.genero_curto(cdata.get("name"))
              or voice_bank.genero_curto(cdata))
    idade = voice_bank.idade_valida(cdata.get("age"))
    if idade is None:
        idade = voice_bank.idade_da_descricao(descricao)
    return genero, idade


def ancora_fora_da_faixa(cdata: dict | None, f0: float | None = None) -> bool:
    """True se a voz da personagem está fora da faixa do seu género/idade.

    Só olha para âncoras geradas pela app: uma voz do banco é escolhida por
    categoria (já validada na origem) e um WAV escolhido pelo utilizador manda
    sobre qualquer regra nossa. ``f0`` evita medir o mesmo ficheiro duas vezes.
    """
    if not isinstance(cdata, dict):
        return False
    if str(cdata.get("bank_voice") or "").strip():
        return False
    genero, idade = genero_e_idade(cdata)
    faixa = faixa_f0(genero, idade)
    if faixa is None:
        return False
    ref = str(cdata.get("ref_audio") or "")
    if f0 is None:
        if not ref or not Path(ref).is_file():
            return False
        try:
            f0 = f0_do_ficheiro(ref)
        except Exception as exc:                                 # noqa: BLE001
            logger.debug("F0: não foi possível medir %s: %s", ref, exc)
            return False
    return not f0_em_faixa(f0, faixa)


def _hash_referencia(ref: str) -> str:
    """Hash do conteúdo da referência (estável quando o ficheiro é movido)."""
    caminho = Path(str(ref or ""))
    if not caminho.is_file():
        return ""
    try:
        digest = hashlib.md5()
        with open(caminho, "rb") as handle:
            for bloco in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(bloco)
        return digest.hexdigest()
    except OSError as exc:
        logger.debug("F0: não foi possível identificar %s: %s", caminho, exc)
        return ""


def assinatura_voz(cdata: dict | None, motor: str = "") -> str:
    """Identidade da voz a que um deslocamento de F0 pertence.

    O deslocamento medido no M4B só vale para a mesma referência, o mesmo
    modo, o mesmo texto de clonagem e o mesmo motor. A referência entra pelo
    hash do conteúdo (não pelo caminho): mover o WAV para ``voices/`` depois
    da exportação não invalida a calibração, mas escolher outro WAV invalida.
    """
    dados = cdata if isinstance(cdata, dict) else {}
    return json.dumps({
        "motor": str(motor or "").strip().lower(),
        "modo": str(dados.get("voice_mode") or "").strip().lower(),
        "banco": str(dados.get("bank_voice") or "").strip(),
        "texto": str(dados.get("ref_text") or "").strip(),
        "ref": _hash_referencia(str(dados.get("ref_audio") or "")),
    }, ensure_ascii=False, sort_keys=True)


def calibracao_guardada(
    cdata: dict | None,
    *,
    motor: str = "",
    f0_alvo: float | None = None,
) -> dict | None:
    """Deslocamento final guardado na análise, se ainda corresponder à voz.

    Devolve ``None`` quando não há calibração, quando a voz/motor mudou ou
    quando o alvo já não é o mesmo. Nesse caso o chamador volta a medir a
    amostra; nunca se aplica o deslocamento de outra voz.
    """
    if not isinstance(cdata, dict):
        return None
    cal = cdata.get("f0_calibracao")
    if not isinstance(cal, dict):
        return None
    if str(cal.get("assinatura") or "") != assinatura_voz(cdata, motor):
        return None
    try:
        semitons = float(cal.get("semitons"))
    except (TypeError, ValueError):
        return None
    if not math.isfinite(semitons) or abs(semitons) > SEMITONS_MAX:
        return None
    if f0_alvo is None:
        f0_alvo = f0_alvo_personagem(cdata)
    try:
        alvo_guardado = float(cal.get("f0_alvo") or 0.0)
    except (TypeError, ValueError):
        alvo_guardado = 0.0
    if f0_alvo > 0 and not (
        alvo_guardado > 0 and abs(alvo_guardado - f0_alvo) <= 0.5
    ):
        return None
    return cal


def _entrada_calibracao(
    cdata: dict,
    resultado: dict,
    motor: str = "",
) -> dict:
    """Registo pequeno que fica em ``characters[cid].f0_calibracao``."""
    try:
        semitons = float(resultado.get("semitons_efetivos", 0.0))
    except (TypeError, ValueError):
        semitons = 0.0
    return {
        "semitons": semitons,
        "f0_antes": resultado.get("f0_antes"),
        "f0_depois": resultado.get("f0_depois"),
        "f0_alvo": resultado.get("f0_alvo"),
        "alterados": int(resultado.get("alterados") or 0),
        "motor": str(motor or "").strip().lower(),
        "assinatura": assinatura_voz(cdata, motor),
        "em": datetime.now().isoformat(timespec="seconds"),
    }


def deslocar_ficheiro(origem, destino, semitons: float) -> bool:
    """Escreve `origem` em `destino` com o pitch deslocado, mantendo duração."""
    origem = Path(origem)
    destino = Path(destino)
    if not origem.is_file() or not semitons:
        return False
    try:
        import soundfile as sf

        sr = int(sf.info(str(origem)).samplerate or 24000)
    except Exception:                                           # noqa: BLE001
        sr = 24000
    fator = 2 ** (float(semitons) / 12.0)
    tmp = destino.with_suffix(destino.suffix + ".tmp.wav")
    try:
        destino.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            [
                "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
                "-i", str(origem),
                "-af", (f"asetrate={sr}*{fator:.6f},"
                        f"aresample={sr},atempo={1.0 / fator:.6f}"),
                "-ac", "1", "-ar", str(sr), "-c:a", "pcm_s16le",
                str(tmp),
            ],
            capture_output=True, check=True, timeout=120,
            **no_window_kwargs(),
        )
        if not tmp.is_file() or tmp.stat().st_size < 512:
            return False
        os.replace(tmp, destino)
        return True
    except Exception as exc:                                     # noqa: BLE001
        logger.warning("F0: falha ao deslocar %s: %s", origem.name, exc)
        return False
    finally:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass


def calibrar_ficheiros(
    caminhos: Iterable[Path],
    f0_alvo: float,
    *,
    substituir: bool = False,
    semitons_max: float = SEMITONS_MAX,
    log_fn=None,
) -> dict:
    """Aproxima o F0 mediano de `caminhos` de `f0_alvo`.

    Devolve ``{"f0_antes", "f0_depois", "semitons", "caminhos", "alterados"}``.
    Com ``substituir=True`` cada ficheiro é reescrito no lugar (o chamador deve
    guardar uma cópia se precisar do original); caso contrário, os ficheiros
    deslocados ficam ao lado com o sufixo ``_f0``.
    """
    log = log_fn or logger.info
    lista = [Path(p) for p in caminhos if Path(p).is_file()]
    antes = medir_f0(lista)
    desvio = semitons_para(antes, f0_alvo)
    desvio = max(-semitons_max, min(semitons_max, desvio))
    resultado = {
        "f0_antes": round(antes, 1),
        "f0_alvo": round(float(f0_alvo or 0.0), 1),
        "f0_depois": round(antes, 1),
        "semitons": 0.0,
        "semitons_exatos": round(desvio, 6),
        "semitons_efetivos": 0.0,
        "caminhos": [str(p) for p in lista],
        "alterados": 0,
    }
    if not lista or not f0_alvo or abs(desvio) < SEMITONS_MIN:
        return resultado

    novos, alterados = _aplicar_desvio(lista, desvio, substituir=substituir)
    depois = medir_f0(novos)
    resultado.update({
        "f0_depois": round(depois, 1),
        "semitons": round(desvio, 2),
        "semitons_exatos": round(desvio, 6),
        "semitons_efetivos": desvio if alterados else 0.0,
        "caminhos": [str(p) for p in novos],
        "alterados": alterados,
    })
    if alterados:
        log(f"🎚️ F0: {antes:.1f} -> {depois:.1f} Hz "
            f"({desvio:+.2f} semitons, {alterados} ficheiro(s)).")
    return resultado


def _aplicar_desvio(
    lista: Iterable[Path],
    desvio: float,
    *,
    substituir: bool,
) -> tuple[list[Path], int]:
    """Aplica o mesmo desvio a cada ficheiro; devolve os caminhos finais."""
    novos: list[Path] = []
    alterados = 0
    for origem in lista:
        origem = Path(origem)
        if substituir:
            destino = origem.with_suffix(origem.suffix + ".f0.wav")
            ok = deslocar_ficheiro(origem, destino, desvio)
            if ok:
                os.replace(destino, origem)
                novos.append(origem)
                alterados += 1
            else:
                novos.append(origem)
        else:
            destino = origem.with_name(f"{origem.stem}_f0{origem.suffix}")
            if deslocar_ficheiro(origem, destino, desvio):
                novos.append(destino)
                alterados += 1
            else:
                novos.append(origem)
    return novos, alterados


def aplicar_semitons(
    caminho,
    semitons: float,
    *,
    substituir: bool = True,
    log_fn=None,
) -> dict:
    """Aplica um deslocamento já decidido, sem recalcular o alvo.

    É o caminho do ▶ quando a análise já tem a calibração final: a amostra
    leva exatamente o mesmo desvio que o M4B, em vez de um novo desvio medido
    na amostra (que é outro texto).
    """
    log = log_fn or logger.info
    caminho = Path(caminho)
    lista = [caminho] if caminho.is_file() else []
    try:
        desvio = float(semitons or 0.0)
    except (TypeError, ValueError):
        desvio = 0.0
    if not math.isfinite(desvio):
        desvio = 0.0

    antes = medir_f0(lista)
    resultado = {
        "f0_antes": round(antes, 1),
        "f0_alvo": (round(antes * (2 ** (desvio / 12.0)), 1)
                    if antes else 0.0),
        "f0_depois": round(antes, 1),
        "semitons": round(desvio, 2),
        "semitons_exatos": round(desvio, 6),
        "semitons_efetivos": 0.0,
        "caminhos": [str(p) for p in lista],
        "alterados": 0,
    }
    if not lista or abs(desvio) < SEMITONS_MIN:
        return resultado

    novos, alterados = _aplicar_desvio(lista, desvio, substituir=substituir)
    depois = medir_f0(novos)
    resultado.update({
        "f0_depois": round(depois, 1),
        "semitons_efetivos": desvio if alterados else 0.0,
        "caminhos": [str(p) for p in novos],
        "alterados": alterados,
    })
    if alterados:
        log(f"🎚️ F0: {antes:.1f} -> {depois:.1f} Hz "
            f"({desvio:+.2f} semitons, {alterados} ficheiro(s)).")
    return resultado


def calibrar_preview(
    caminho,
    cdata: dict | None,
    *,
    log_fn=None,
    semitons_max: float = SEMITONS_MAX,
    motor: str = "",
) -> dict:
    """Leva a amostra do painel ao mesmo deslocamento do M4B.

    Se a análise já tiver o deslocamento final da personagem, ele é aplicado
    à amostra tal como foi aplicado aos segmentos: é isso que faz o ▶ soar
    igual à voz exportada. Sem calibração guardada (ou com a voz/motor
    alterados), mede-se a amostra para o F0 da voz atribuída, como antes.

    Em «design» não há voz de referência a atingir, e o M4B também não é
    calibrado, pelo que a amostra fica como saiu.

    ``substituir=True``: a amostra é um ficheiro temporário do painel; não há
    cache de segmentos para preservar. Devolve o resultado de
    `aplicar_semitons`/`calibrar_ficheiros`, ou ``{}`` quando não há nada a
    fazer.
    """
    caminho = Path(caminho)
    if not caminho.is_file() or not isinstance(cdata, dict):
        return {}
    if str(cdata.get("voice_mode") or "").strip().lower() == "design":
        return {}
    alvo = f0_alvo_personagem(cdata)
    cal = calibracao_guardada(cdata, motor=motor, f0_alvo=alvo)
    if cal is not None:
        return aplicar_semitons(
            caminho, float(cal.get("semitons") or 0.0),
            substituir=True, log_fn=log_fn,
        )
    if alvo <= 0:
        return {}
    return calibrar_ficheiros(
        [caminho], alvo, substituir=True, semitons_max=semitons_max,
        log_fn=log_fn,
    )


def calibrar_sequencia(
    audio_seq: list,
    audio_entries: list[dict] | None,
    segments: list[dict],
    personagens: dict,
    *,
    log_fn=None,
    motor: str = "",
) -> dict[str, dict]:
    """Calibra as vozes de uma sequência final (antes do M4B).

    ``audio_seq`` e ``audio_entries`` são os mesmos da mistura: as entradas de
    tipo ``voice`` dizem qual é o segmento e, por ele, a personagem. O alvo é
    o F0 da voz do banco atribuída (ou da referência própria, quando não há
    banco). Os ficheiros com pitch corrigido ficam ao lado (``*_f0.wav``) e as
    duas listas passam a apontar para eles; o cache original não é alterado.

    O deslocamento efetivo de cada personagem fica também em
    ``personagens[cid]["f0_calibracao"]``. É esse registo que o ▶ reutiliza
    para tocar exatamente o mesmo desvio do M4B; um desvio de zero também é
    guardado (e não deve ser recalculado na amostra).

    Devolve o resultado por personagem (vazio quando não há alvo medível).
    """
    log = log_fn or logger.info
    if not audio_seq or not audio_entries:
        return {}

    grupos: dict[str, list[Path]] = {}
    alvos: dict[str, float] = {}
    for entry in audio_entries:
        if not isinstance(entry, dict) or entry.get("kind") != "voice":
            continue
        try:
            indice = int(entry.get("segment_index", -1))
        except (TypeError, ValueError):
            continue
        if not 0 <= indice < len(segments or []):
            continue
        seg = segments[indice] if isinstance(segments[indice], dict) else {}
        cid = str(seg.get("character_id") or "narrator")
        cdata = (personagens or {}).get(cid) or {}
        if not isinstance(cdata, dict):
            continue
        # Em «design» a voz sai da descrição em cada segmento; a voz do banco
        # (se estiver guardada) não é a referência usada.
        if str(cdata.get("voice_mode") or "").strip().lower() == "design":
            continue
        alvo = f0_alvo_personagem(cdata)
        if alvo <= 0:
            continue
        caminho = Path(str(entry.get("path") or ""))
        if not caminho.is_file():
            continue
        grupos.setdefault(cid, []).append(caminho)
        alvos[cid] = alvo

    resultados: dict[str, dict] = {}
    mapa: dict[str, str] = {}
    for cid, caminhos in grupos.items():
        resultado = calibrar_ficheiros(
            caminhos, alvos[cid], substituir=False, log_fn=log,
        )
        resultados[cid] = resultado
        cdata = (personagens or {}).get(cid)
        if isinstance(cdata, dict):
            cdata["f0_calibracao"] = _entrada_calibracao(
                cdata, resultado, motor,
            )
        for antigo, novo in zip(caminhos, map(Path, resultado["caminhos"])):
            if str(antigo) != str(novo):
                mapa[str(antigo)] = str(novo)

    if mapa:
        for entry in audio_entries:
            if isinstance(entry, dict):
                caminho = str(entry.get("path") or "")
                if caminho in mapa:
                    entry["path"] = mapa[caminho]
        for i, caminho in enumerate(audio_seq):
            if str(caminho) in mapa:
                audio_seq[i] = mapa[str(caminho)]
        corrigidas = sum(1 for r in resultados.values() if r.get("alterados"))
        if corrigidas:
            log(f"🎚️ F0 final: {corrigidas} personagem(ns) calibrada(s) "
                f"para a voz atribuída.")
    return resultados
