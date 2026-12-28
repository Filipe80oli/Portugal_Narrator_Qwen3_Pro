#!/usr/bin/env python
# tools/verificar_icl_banco.py
# ─── Verificação real (GPU) da clonagem ICL com o ref_text do banco ───────────
#
# O banco de vozes guarda, em `texto`, a transcrição real da gravação. O motor
# passa-a como `ref_text` e o Qwen3 Base clona em modo ICL (texto + áudio) em
# vez de x-vector (só o timbre). Este script repete a verificação quando o
# banco muda: escolhe uma voz utilizável com transcrição, clona no modo ICL
# (individual e em lote) e compara com o modo x-vector.
#
# O que mede, por segmento: validação de qualidade (`validate_audio`), F0 contra
# a referência (`tts/voice_guard.py`, tolerância de 6 semitons), duração e se
# ficou a marca `voice_check` no sidecar. No lote, regista se algum item saiu
# do registo e foi refeito individualmente.
#
# Transcrição automática (faster-whisper, modelo `small`, CPU):
#   - WAV de referência vs `texto` do banco: erro de palavras (WER), erro de
#     caracteres (CER) e repetição na transcrição.
#   - cada WAV gerado vs texto pedido: WER, CER, repetição consecutiva e
#     colagem (4+ palavras seguidas do `ref_text` ou de outro texto do mesmo
#     bloco que aparecem na transcrição gerada).
# Um item falha se o WER passar o limite, houver repetição acima do limite ou
# colagem, ou se a transcrição do WAV de referência não conferir com o texto
# do banco. Na referência com menos de 25 palavras também passa se o CER
# for <= 0.20 (WER e CER castigam de forma diferente divisões de palavras).
# Sem ASR disponível, o teste continua sem essa parte (avisa).
#
# Semelhança do falante (vetor do próprio Qwen):
#   - para cada WAV gerado, calcula o `ref_spk_embedding` (2048 dimensões) com
#     o `create_voice_clone_prompt` do Qwen e compara-o com o das vozes do
#     banco por cosseno centrado na média das vozes.
#   - regista a semelhança com a voz pedida, a voz mais semelhante, a posição
#     e a margem. O critério do bloco é a mediana dos cossenos do ICL (6
#     segmentos) >= 0.50 (FALANTE_MEDIANA_MIN). A posição 1 com margem > 0 por
#     segmento é um aviso: deteta vozes trocadas com o mesmo F0, mas não faz
#     falhar o teste.
# O cosseno cru não serve (fica ~0.93–0.99 para todas as vozes). O cosseno
# centrado varia muito em vozes sintéticas (0.42–0.68 no ICL e 0.34–0.42 no
# x-vector, com sobreposição); por isso o critério é a mediana, não um limiar
# absoluto por segmento. Usar `--sem-falante` para desligar.
#
# O resultado regista a mediana do ICL e de cada bloco, e os avisos de
# posição/margem por segmento.
#
# Dependência (opcional): `pip install "faster-whisper" "av<16"`. O `av` 19 é
# incompatível com o faster-whisper 1.2.1 (`metadata_errors`); o erro explica
# isso e o teste continua sem ASR se o import falhar.
#
# Âmbito: o `ref_text` é comparado com uma transcrição automática do WAV de
# referência; o ASR pode ter erros próprios. Números por extenso e em dígitos
# são normalizados para dígitos ("vinte e seis" = "26"). Limiar do bloco do
# falante consolidado com 12 vozes do banco (mediana ICL >= 0.50 em todas);
# os limites de ASR são auxiliares (referência curta: WER <= 0.35 ou CER <= 0.20).
# O resultado guarda a identidade da
# gravação e do índice (`wav_hash`, `bank_stamp`, `indice_sha256`) para se
# saber o que foi testado quando o banco mudar.
#
# Uso:
#   python tools/verificar_icl_banco.py
#   python tools/verificar_icl_banco.py --voz-id pt_pt_mulheres_adultas_05_cristina_lemos
#   python tools/verificar_icl_banco.py --lote 4 --sem-xvector
#   python tools/verificar_icl_banco.py --asr-modelo small   # ou --sem-asr
#   python tools/verificar_icl_banco.py --so-referencia  # só ASR ref, CPU, sem geração
#   python tools/verificar_icl_banco.py --sem-falante
#   python tools/verificar_icl_banco.py --varias-vozes todas \
#       --varias-categorias adulto_m,crianca_f,crianca_m --varias-por-categoria 2
#   python tools/verificar_icl_banco.py --varias-vozes id1,id2
#   python tools/verificar_icl_banco.py --ref-text "outro texto"   # teste
#   python tools/verificar_icl_banco.py --ref-audio outro.wav --ref-text "..."
#
# --varias-vozes corre o mesmo teste, uma voz de cada vez, com o modelo
# carregado e os vetores do falante calculados uma só vez. Cada voz entra no
# histórico do JSON (uma execução por voz) e o resumo comparativo fica em
# `varias_vozes` (mediana do ICL por voz, para consolidar o limiar de 0.50).
# O código de saída é 0 só se todas as vozes passarem.
#
# Por omissão escolhe a voz do banco para «mulher adulta, voz calma» (como a
# app faz) e os primeiros 4 segmentos de narração de Contando Milagres. Sem
# `--voz-id`, uma voz escolhida pelo banco que não tenha transcrição é
# substituída por outra voz utilizável com transcrição (e o script avisa).
#
# Escreve:
#   tools/icl_banco_resultado.json   (último resultado + histórico; local, fora do git)
#   O modo --so-referencia não escreve ficheiros nem altera o banco.
#
# Código de saída: 0 se o modo ICL (individual e lote) passou em todos os
# segmentos (voz, validação, transcrição e semelhança do falante); 1 se algum
# segmento falhou ou a
# preparação falhou; 2 em erro inesperado. A comparação x-vector não conta para
# o código de saída, salvo com --exigir-xvector. Com --so-referencia (só ASR
# da referência, CPU, sem geração): 0 se todas passarem, 1 se alguma falhar,
# 2 se a ASR não carregar.

from __future__ import annotations

import argparse
import difflib
import hashlib
import json
import os
import re
import shutil
import sys
import tempfile
import time
import traceback
import wave
from datetime import datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

MODELO_LOCAL = Path(
    r"N:/laboratório/tts-studio/pyqt6/modelos/Qwen3-TTS-12Hz-1.7B-Base"
)
ANALISE_PADRAO = ROOT / "analyses" / "Contando Milagres - Nicholas Sparks.analysis.json"
SAIDA_PADRAO = ROOT / "tools" / "icl_banco_resultado.json"

NOTA = (
    "Mede validação/F0/duração, transcrição automática (faster-whisper) e "
    "semelhança do falante pelo vetor do próprio Qwen (ref_spk_embedding, "
    "cosseno centrado na média das vozes do banco; o critério do bloco é a "
    "mediana dos cossenos do ICL >= 0.50 e a posição 1 + margem > 0 por "
    "segmento é aviso). O ref_text é comparado com uma transcrição "
    "automática, que pode ter erros próprios; números por extenso e em "
    "dígitos são normalizados para dígitos (ex.: 'vinte e seis' = '26'). O cosseno cru do vetor do Qwen "
    "não separa vozes (0.93–0.99); o cosseno centrado varia muito (0.42–0.68 "
    "no ICL, 0.34–0.42 no x-vector) e sobrepõe-se. Limiar do bloco do falante "
    "consolidado com 12 vozes do banco (mediana ICL >= 0.50 em todas; mínimo "
    "0.564)."
)

ASR_MODELO_PADRAO = "small"
ASR_WER_MAX = 0.35        # acima disto, a transcrição não confere com o texto
ASR_REF_CURTA_PALAVRAS = 25  # referência com menos palavras: tolera CER
ASR_REF_CER_MAX = 0.20    # CER máximo da referência curta
ASR_REPETICAO_MAX = 0.10  # fração máxima de palavras em repetições seguidas
ASR_COLAGEM_N = 4         # palavras seguidas do ref_text/outro texto = colagem
FALANTE_MEDIANA_MIN = 0.50  # mediana do ICL (6 segmentos) mínima para o bloco

TEXTOS_FIXOS = [
    "A luz da manhã entrava pela janela e desenhava sombras compridas no chão da sala vazia.",
    "Ele fechou o livro devagar, como se quisesse guardar cada palavra para o resto da noite.",
    "Do outro lado da rua, uma mulher chamava por alguém que não respondia.",
    "O comboio saiu da estação com um ruído surdo, e a plataforma ficou outra vez em silêncio.",
]


def duracao_s(path) -> float:
    with wave.open(str(path), "rb") as w:
        return w.getnframes() / float(w.getframerate())


def _textos_da_analise(caminho: Path, n: int) -> list[str]:
    """Segmentos de narração limpos (o mesmo filtro do teste original)."""
    try:
        data = json.loads(caminho.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return []
    segs = data.get("segments") if isinstance(data, dict) else data
    textos: list[str] = []
    for s in segs or []:
        if not isinstance(s, dict):
            continue
        if (s.get("character_id") or "") != "narrator":
            continue
        t = str(s.get("text") or "").strip()
        if not (50 <= len(t) <= 220):
            continue
        low = t.lower()
        if any(w in low for w in ("copyright", "isbn", "cip", "editora",
                                  "direitos", "título", "www", "http", "©",
                                  "cataloga", "recurso eletr",
                                  "dados internacionais")):
            continue
        if any(ch.isdigit() for ch in t):
            continue
        if t.count(" ") < 8:
            continue
        textos.append(t)
        if len(textos) >= n:
            break
    return textos


def escolher_textos(analise: str, n: int) -> tuple[list[str], str]:
    """Devolve (textos, origem) com pelo menos `n` textos PT-PT."""
    candidato = Path(analise) if analise else (
        ANALISE_PADRAO if ANALISE_PADRAO.is_file() else None
    )
    if candidato is None or not candidato.is_file():
        analises = sorted(
            (ROOT / "analyses").glob("*.analysis.json"),
            key=lambda p: p.stat().st_mtime, reverse=True,
        )
        if analise:
            print(f"⚠️ Análise não encontrada: {analise}", flush=True)
        candidato = analises[0] if analises else None
    do_livro: list[str] = []
    if candidato is not None and candidato.is_file():
        do_livro = _textos_da_analise(candidato, n)
    textos = list(do_livro)
    fixos = 0
    for t in TEXTOS_FIXOS:
        if len(textos) >= n:
            break
        textos.append(t)
        fixos += 1
    if len(textos) < n:
        raise SystemExit(
            f"Não há {n} textos de teste (fixos: {len(TEXTOS_FIXOS)})."
        )
    if do_livro and fixos:
        origem = f"{candidato.name} + {fixos} texto(s) fixo(s)"
    elif do_livro:
        origem = candidato.name
    else:
        origem = "textos fixos"
        if candidato is not None:
            print(
                f"⚠️ A análise {candidato.name} não tem segmentos de narração "
                "suficientes; a usar textos fixos.",
                flush=True,
            )
    return textos[:n], origem


def escolher_voz(args) -> tuple[dict, str]:
    """Voz utilizável com transcrição (`texto`) e a origem da escolha."""
    from tts import voice_bank

    if not voice_bank.disponivel():
        raise SystemExit(
            "Banco de vozes indisponível (índice em falta ou ilegível)."
        )
    if args.voz_id:
        entrada = voice_bank.entrada_por_id(args.voz_id)
        if entrada is None:
            raise SystemExit(
                f"Voz {args.voz_id!r} não existe no banco ou não é utilizável."
            )
        if not str(entrada.get("texto") or "").strip():
            raise SystemExit(
                f"A voz {args.voz_id!r} não tem transcrição (`texto`); "
                "o teste ICL precisa de um ref_text real."
            )
        return entrada, "pedida"

    entrada = voice_bank.escolher(
        args.personagem, args.descricao, args.genero, idade=args.idade
    )
    if entrada is not None and str(entrada.get("texto") or "").strip():
        return entrada, "escolhida pelo banco"

    # A escolhida não tem transcrição (ou não há escolha): outra voz
    # utilizável com texto, de preferência da mesma categoria.
    categoria = str((entrada or {}).get("categoria") or "")
    candidatas = [
        v for v in voice_bank.vozes()
        if str(v.get("texto") or "").strip()
    ]
    mesma = [v for v in candidatas if str(v.get("categoria") or "") == categoria]
    alternativa = (mesma or candidatas or [None])[0]
    if alternativa is None:
        raise SystemExit(
            "O banco não tem vozes utilizáveis com transcrição (`texto`); "
            "o teste ICL precisa de um ref_text real."
        )
    print(
        "⚠️ A voz escolhida pelo banco "
        f"({(entrada or {}).get('id') or 'nenhuma'}) não tem transcrição; "
        f"a usar {alternativa.get('id')}.",
        flush=True,
    )
    return alternativa, "alternativa (sem transcrição na escolhida)"


def _ok_txt(v) -> str:
    """Resultado em texto: OK, FALHOU ou não correu (None)."""
    return "não correu" if v is None else ("OK" if v else "FALHOU")


def _selecionar_vozes(args) -> list[tuple[dict, str]]:
    """Vozes de --varias-vozes: 'todas' (com filtros) ou lista de IDs."""
    from tts import voice_bank

    if not voice_bank.disponivel():
        raise SystemExit(
            "Banco de vozes indisponível (índice em falta ou ilegível)."
        )
    pedido = [x.strip() for x in args.varias_vozes.split(",") if x.strip()]
    cats = {x.strip() for x in args.varias_categorias.split(",") if x.strip()}
    todas = any(p.lower() == "todas" for p in pedido)
    if todas and len(pedido) > 1:
        raise SystemExit("--varias-vozes: use 'todas' ou uma lista de IDs.")
    if todas:
        vozes = [v for v in voice_bank.vozes()
                 if str(v.get("texto") or "").strip()]
        if cats:
            vozes = [v for v in vozes
                     if str(v.get("categoria") or "") in cats]
        if not vozes:
            raise SystemExit(
                "Nenhuma voz do banco com transcrição para --varias-vozes "
                "(verifique --varias-categorias)."
            )
        n = args.varias_por_categoria
        if n > 0:
            por_cat: dict[str, list[dict]] = {}
            for v in vozes:
                por_cat.setdefault(str(v.get("categoria") or "?"), []).append(v)
            escolhidas: list[dict] = []
            for cat in sorted(por_cat):
                lista = sorted(por_cat[cat],
                               key=lambda v: (float(v.get("f0_hz") or 0),
                                              str(v.get("id"))))
                if len(lista) <= n:
                    escolhidas.extend(lista)
                    continue
                if n == 1:
                    idx = [len(lista) // 2]
                else:
                    idx = [round(i * (len(lista) - 1) / (n - 1))
                           for i in range(n)]
                escolhidas.extend(lista[i] for i in sorted(set(idx)))
            vozes = escolhidas
        return [(v, "varias (banco)") for v in vozes]

    alvos: list[tuple[dict, str]] = []
    vistos: set[str] = set()
    for vid in pedido:
        if vid in vistos:
            continue
        vistos.add(vid)
        entrada = voice_bank.entrada_por_id(vid)
        if entrada is None:
            raise SystemExit(
                f"A voz {vid!r} não existe no banco ou não é utilizável."
            )
        if not str(entrada.get("texto") or "").strip():
            raise SystemExit(
                f"A voz {vid!r} não tem transcrição (`texto`); "
                "o teste ICL precisa de um ref_text real."
            )
        if cats and str(entrada.get("categoria") or "") not in cats:
            continue
        alvos.append((entrada, "pedida"))
    if not alvos:
        raise SystemExit("Nenhuma voz escolhida para --varias-vozes.")
    return alvos


def _parse_args(argv=None):
    p = argparse.ArgumentParser(
        description="Verificação real (GPU) da clonagem ICL com o ref_text do banco.",
    )
    p.add_argument("--voz-id", default="",
                   help="ID da voz do banco (omissão: voz utilizável "
                        "escolhida pelo banco).")
    p.add_argument("--personagem", default="icl_banco_teste",
                   help="ID de personagem usado na escolha automática.")
    p.add_argument("--descricao", default="mulher adulta, voz calma",
                   help="Descrição usada na escolha automática.")
    p.add_argument("--genero", default="f",
                   help="Género usado na escolha automática (f/m).")
    p.add_argument("--idade", type=int, default=35,
                   help="Idade usada na escolha automática.")
    p.add_argument("--analise", default="",
                   help="Análise com os textos de teste (omissão: Contando "
                        "Milagres ou a mais recente).")
    p.add_argument("--modelo", default="",
                   help="Caminho ou ID do modelo Base (omissão: modelo local "
                        "se existir, senão QWEN3_MODEL_BASE).")
    p.add_argument("--lote", type=int, default=4,
                   help="Segmentos no lote ICL (omissão: 4).")
    p.add_argument("--individuais", type=int, default=2,
                   help="Segmentos no teste individual ICL (omissão: 2).")
    p.add_argument("--sem-xvector", action="store_true",
                   help="Não correr a comparação x-vector (mais rápido).")
    p.add_argument("--exigir-xvector", action="store_true",
                   help="Fazer o código de saída depender também da comparação "
                        "x-vector.")
    p.add_argument("--asr-modelo", default=ASR_MODELO_PADRAO,
                   help="Modelo do faster-whisper para a transcrição "
                        "automática (omissão: small).")
    p.add_argument("--sem-asr", action="store_true",
                   help="Não correr a transcrição automática (mais rápido).")
    p.add_argument("--so-referencia", action="store_true",
                   help="Só ASR da referência (CPU, sem geração): transcreve "
                        "o WAV de cada voz ativa do banco, aplica a regra da "
                        "referência e lista as que falham (código 1). Não "
                        "escreve o JSON do teste nem altera o banco.")
    p.add_argument("--sem-falante", action="store_true",
                   help="Não correr a semelhança do falante (vetor do "
                        "próprio Qwen).")
    p.add_argument("--varias-vozes", default="",
                   help="Corre o teste para várias vozes: 'todas' (vozes do "
                        "banco com transcrição) ou IDs separados por "
                        "vírgulas. Cada voz fica no histórico e o resumo fica "
                        "em 'varias_vozes' no JSON.")
    p.add_argument("--varias-categorias", default="",
                   help="Com --varias-vozes: só vozes destas categorias "
                        "(ex.: adulto_m,crianca_f,crianca_m).")
    p.add_argument("--varias-por-categoria", type=int, default=0,
                   help="Com --varias-vozes todas: máximo de vozes por "
                        "categoria (0 = todas), espaçadas pelo F0.")
    p.add_argument("--ref-text", default="",
                   help="Teste: usa este ref_text em vez do texto do banco "
                        "(o banco não muda; o WAV de referência é o mesmo).")
    p.add_argument("--ref-audio", default="",
                   help="Teste: usa este WAV de referência em vez do WAV do "
                        "banco (o banco não muda).")
    p.add_argument("--saida", default=str(SAIDA_PADRAO),
                   help="Ficheiro JSON dos resultados (omissão: "
                        "tools/icl_banco_resultado.json; não usado com "
                        "--so-referencia).")
    return p.parse_args(argv)


def _instrumentar(mb, chamadas: list[dict]):
    """Regista as chamadas ao modelo e devolve o `create_voice_clone_prompt`."""
    orig_prompt = mb.create_voice_clone_prompt
    orig_gen = mb.generate_voice_clone

    def _resumo_val(v):
        if v is None:
            return None
        if isinstance(v, str):
            return v[:150]
        if isinstance(v, (list, tuple)):
            return [("..." if isinstance(x, (list, tuple)) else str(x)[:100])
                    for x in v][:8]
        return type(v).__name__

    def criar(**kw):
        t = time.monotonic()
        rec = {
            "tipo": "prompt",
            "ref_audio": os.path.basename(str(kw.get("ref_audio"))),
            "ref_text": str(kw.get("ref_text") or "")[:200],
            "x_vector_only_mode": kw.get("x_vector_only_mode"),
        }
        chamadas.append(rec)
        try:
            r = orig_prompt(**kw)
            rec["dur"] = round(time.monotonic() - t, 3)
            rec["itens"] = len(r) if isinstance(r, list) else None
            if r and isinstance(r, list) and r[0] is not None:
                it = r[0]
                rec["item_ref_text"] = str(getattr(it, "ref_text", "") or "")[:200]
                rec["item_icl"] = getattr(it, "icl_mode", None)
                rec["item_xvec"] = getattr(it, "x_vector_only_mode", None)
                rec["tem_ref_code"] = getattr(it, "ref_code", None) is not None
            return r
        except Exception as e:  # noqa: BLE001
            rec["erro"] = repr(e)
            raise

    def gerar(**kw):
        t = time.monotonic()
        vcp = kw.get("voice_clone_prompt")
        rec = {
            "tipo": "gerar",
            "text": _resumo_val(kw.get("text")),
            "n_textos": len(kw.get("text")) if isinstance(kw.get("text"), list) else 1,
            "voice_clone_prompt": (len(vcp) if isinstance(vcp, list)
                                   else (vcp is not None)),
            "ref_audio": (os.path.basename(str(kw.get("ref_audio")))
                          if kw.get("ref_audio") else None),
            "ref_text": (str(kw.get("ref_text") or "")[:200]
                         if kw.get("ref_text") else None),
            "x_vector_only_mode": kw.get("x_vector_only_mode"),
            "temperature": kw.get("temperature"),
            "top_p": kw.get("top_p"),
            "max_new_tokens": kw.get("max_new_tokens"),
        }
        chamadas.append(rec)
        try:
            r = orig_gen(**kw)
            rec["dur"] = round(time.monotonic() - t, 2)
            wavs = r[0] if isinstance(r, tuple) else r
            rec["n_wavs"] = len(wavs) if isinstance(wavs, (list, tuple)) else None
            return r
        except Exception as e:  # noqa: BLE001
            rec["erro"] = repr(e)
            raise

    mb.create_voice_clone_prompt = criar
    mb.generate_voice_clone = gerar
    return orig_prompt


def _lote(engine, textos, ref_audio, ref_text, prefixo, tmp, personagem,
          genero, descricao, cache_prefix) -> tuple[list[str], list[dict]]:
    """Saídas e itens de um lote (o mesmo formato que a UI envia ao motor)."""
    outs = [str(tmp / ("%s_%d.wav" % (prefixo, k))) for k in range(len(textos))]
    itens = [{
        "text": textos[k], "ref_audio": ref_audio, "emotion": "neutral",
        "pace": 1.0, "out_path": outs[k], "ref_text": ref_text,
        "voice_description": descricao,
        "cache_key": "%s|%d" % (cache_prefix, k),
        "character_id": personagem, "tts_voice": "", "gender": genero,
    } for k in range(len(textos))]
    return outs, itens


def _bloco(nome: str, fn, chamadas: list[dict]):
    """Corre um bloco, imprime as chamadas ao modelo e devolve (res, s, ch)."""
    t0 = time.monotonic()
    inicio = len(chamadas)
    res = fn()
    dur = time.monotonic() - t0
    ch = chamadas[inicio:]
    print("== %s: %.1fs" % (nome, dur), flush=True)
    for c in ch:
        if c["tipo"] == "prompt":
            print("   prompt: ref=%s xvec=%s ref_text=%r | dur=%.2fs "
                  "itens=%s item_icl=%s item_xvec=%s item_ref_text=%r "
                  "ref_code=%s"
                  % (c.get("ref_audio"), c.get("x_vector_only_mode"),
                     (c.get("ref_text") or "")[:70], c.get("dur", 0),
                     c.get("itens"), c.get("item_icl"), c.get("item_xvec"),
                     (c.get("item_ref_text") or "")[:70],
                     c.get("tem_ref_code")), flush=True)
        else:
            print("   gerar: n_textos=%s n_wavs=%s vcp=%s ref_audio=%s "
                  "ref_text=%s xvec=%s temp=%s dur=%s"
                  % (c.get("n_textos"), c.get("n_wavs"),
                     c.get("voice_clone_prompt"), c.get("ref_audio"),
                     ("sim" if c.get("ref_text") else None),
                     c.get("x_vector_only_mode"), c.get("temperature"),
                     c.get("dur", 0)), flush=True)
    return res, dur, ch


_NAO_ALNUM = re.compile(r"[^\w\s]", re.UNICODE)

# Números por extenso (português) -> dígitos. "um"/"uma" só contam como
# número dentro de uma expressão ("vinte e um", "um mil", "um milhão");
# fora disso ficam como palavra (artigo).
_NUM_UNIDADES = {"dois": 2, "duas": 2, "tres": 3, "três": 3, "quatro": 4,
                 "cinco": 5, "seis": 6, "sete": 7, "oito": 8, "nove": 9}
_NUM_DEZ_19 = {"dez": 10, "onze": 11, "doze": 12, "treze": 13,
               "catorze": 14, "quatorze": 14, "quinze": 15,
               "dezasseis": 16, "dezesseis": 16,
               "dezassete": 17, "dezessete": 17,
               "dezoito": 18, "dezanove": 19, "dezenove": 19}
_NUM_DEZENAS = {"vinte": 20, "trinta": 30, "quarenta": 40, "cinquenta": 50,
                "sessenta": 60, "setenta": 70, "oitenta": 80, "noventa": 90}
_NUM_CENTENAS = {"cem": 100, "cento": 100,
                 "duzentos": 200, "duzentas": 200,
                 "trezentos": 300, "trezentas": 300,
                 "quatrocentos": 400, "quatrocentas": 400,
                 "quinhentos": 500, "quinhentas": 500,
                 "seiscentos": 600, "seiscentas": 600,
                 "setecentos": 700, "setecentas": 700,
                 "oitocentos": 800, "oitocentas": 800,
                 "novecentos": 900, "novecentas": 900}
_NUM_ESPECIAIS = {"mil", "milhão", "milhões", "um", "uma"}
_NUM_PALAVRAS = (set(_NUM_UNIDADES) | set(_NUM_DEZ_19) | set(_NUM_DEZENAS)
                 | set(_NUM_CENTENAS) | _NUM_ESPECIAIS)
_NUM_OR_E = _NUM_PALAVRAS | {"e"}


def _num_resto(seq, pos):
    """Lê 1..99 (dezena, 10..19 ou unidade). Devolve (valor, pos)."""
    n = len(seq)
    if pos >= n:
        return None, pos
    t = seq[pos]
    if t in _NUM_DEZENAS:
        valor = _NUM_DEZENAS[t]
        pos += 1
        if pos + 1 < n and seq[pos] == "e":
            u = _NUM_UNIDADES.get(seq[pos + 1])
            if u is None and seq[pos + 1] in ("um", "uma"):
                u = 1
            if u is not None:
                return valor + u, pos + 2
        return valor, pos
    if t in _NUM_DEZ_19:
        return _NUM_DEZ_19[t], pos + 1
    u = _NUM_UNIDADES.get(t)
    if u is not None:
        return u, pos + 1
    return None, pos


def _num_g999(seq, pos):
    """Lê 1..999 em palavras. Devolve (valor, pos) ou (None, pos)."""
    n = len(seq)
    if pos >= n or seq[pos] not in _NUM_CENTENAS:
        return _num_resto(seq, pos)
    valor = _NUM_CENTENAS[seq[pos]]
    pos += 1
    if seq[pos - 1] == "cem" and not (pos + 1 < n and seq[pos] == "e"):
        return valor, pos
    if pos + 1 < n and seq[pos] == "e":
        v, p = _num_resto(seq, pos + 1)
        if v is None and seq[pos + 1] in ("um", "uma"):
            v, p = 1, pos + 2
        if v is not None:
            return valor + v, p
        return valor, pos
    v, p = _num_resto(seq, pos)
    if v is not None:
        return valor + v, p
    return valor, pos


def _num_extenso(seq):
    """Valor de uma sequência de palavras-número, ou None se não for válida."""
    n = len(seq)
    pos = 0
    total = 0
    # milhões, milhares (com "e" opcional entre grupos) e resto 1..999
    for escala, nomes in ((1000000, ("milhão", "milhões")), (1000, ("mil",))):
        q = pos + 1 if (total and pos < n and seq[pos] == "e") else pos
        g, p = None, q
        if q + 1 < n and seq[q] in ("um", "uma") and seq[q + 1] in nomes:
            g, p = 1, q + 1
        else:
            g, p = _num_g999(seq, q)
            if escala == 1000000 and not (p < n and seq[p] in nomes):
                # "mil milhões" e "mil e quinhentos milhões"
                if p < n and seq[p] == "mil":
                    g, p = (g or 1) * 1000, p + 1
                elif (g is None and q + 1 < n and seq[q] in ("um", "uma")
                      and seq[q + 1] == "mil"):
                    g, p = 1000, q + 2
                else:
                    g = None
                if g is not None:
                    q2 = p + 1 if (p < n and seq[p] == "e") else p
                    h, p2 = _num_g999(seq, q2)
                    if h is not None and p2 < n and seq[p2] in nomes:
                        g, p = g + h, p2
        if g is not None and p < n and seq[p] in nomes:
            total += g * escala
            pos = p + 1
        elif q < n and seq[q] in nomes:
            total += escala
            pos = q + 1
    q = pos
    if total and q < n and seq[q] == "e":
        q += 1
    g, p = _num_g999(seq, q)
    if g is not None:
        total += g
        pos = p
    elif total and q == pos + 1 and q < n and seq[q] in ("um", "uma"):
        total += 1
        pos = q + 1
    return total if total and pos == n else None


def _numeros_para_digitos(tokens):
    """Substitui expressões de número por extenso por dígitos ("26", "738")."""
    res = []
    i = 0
    n = len(tokens)
    while i < n:
        if tokens[i] not in _NUM_PALAVRAS:
            res.append(tokens[i])
            i += 1
            continue
        j = i
        while j < n and tokens[j] in _NUM_OR_E:
            j += 1
        k = j
        while k > i:
            if tokens[k - 1] in _NUM_PALAVRAS:
                v = _num_extenso(tokens[i:k])
                if v is not None:
                    res.append(str(v))
                    i = k
                    break
            k -= 1
        else:
            res.append(tokens[i])
            i += 1
    return res


def _palavras(texto: str) -> list[str]:
    """Palavras normalizadas: minúsculas, sem pontuação nem hífens, e números
    por extenso convertidos para dígitos (ex.: "vinte e seis" -> "26")."""
    t = str(texto or "").replace("’", "'").lower()
    t = _NAO_ALNUM.sub(" ", t.replace("_", " ").replace("-", " "))
    return _numeros_para_digitos(t.split())


def _distancia_edicao(a, b) -> int:
    """Distância de Levenshtein entre duas sequências (listas ou strings)."""
    if len(a) < len(b):
        a, b = b, a
    anterior = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        atual = [i]
        for j, y in enumerate(b, 1):
            atual.append(min(anterior[j] + 1, atual[j - 1] + 1,
                             anterior[j - 1] + (x != y)))
        anterior = atual
    return anterior[-1]


def _wer_cer(texto: str, transcricao: str) -> dict:
    """Erro de palavras (WER) e de caracteres (CER) da transcrição."""
    rp = _palavras(texto)
    hp = _palavras(transcricao)
    rc = " ".join(rp)
    hc = " ".join(hp)
    return {
        "wer": round(_distancia_edicao(rp, hp) / max(1, len(rp)), 3),
        "cer": round(_distancia_edicao(list(rc), list(hc))
                     / max(1, len(rc)), 3),
        "palavras_ref": len(rp),
        "palavras_asr": len(hp),
    }


def _mediana(valores) -> float | None:
    """Mediana de uma lista de números (None se estiver vazia)."""
    xs = sorted(valores)
    n = len(xs)
    if not n:
        return None
    m = n // 2
    return (xs[m - 1] + xs[m]) / 2 if n % 2 == 0 else float(xs[m])


def _repeticao(palavras: list[str]) -> dict:
    """Repetições imediatas: 1 a 6 palavras repetidas seguidas."""
    n = len(palavras)
    if not n:
        return {"palavras": 0, "repetidas": 0, "fracao": 0.0, "ngrama_max": 0}
    marcadas = [False] * n
    ngrama_max = 0
    for i in range(n):
        for k in range(1, 7):
            if i + 2 * k <= n and palavras[i:i + k] == palavras[i + k:i + 2 * k]:
                for j in range(i, i + 2 * k):
                    marcadas[j] = True
                ngrama_max = max(ngrama_max, k)
    rep = sum(marcadas)
    return {"palavras": n, "repetidas": rep,
            "fracao": round(rep / n, 3), "ngrama_max": ngrama_max}


def _maior_sequencia(a: list[str], b: list[str]) -> int:
    """Maior sequência contígua de palavras de `a` que aparece em `b`."""
    if not a or not b:
        return 0
    return difflib.SequenceMatcher(
        None, a, b, autojunk=False
    ).find_longest_match(0, len(a), 0, len(b)).size


def _colagem(hip: list[str], ref_text: str, outros) -> dict:
    """Sequências do ref_text ou de outro texto do lote presentes na saída.

    Colagem = 4 ou mais palavras seguidas (ASR_COLAGEM_N) de outro texto.
    """
    maior_ref = _maior_sequencia(_palavras(ref_text), hip)
    res = {
        "ngrama": ASR_COLAGEM_N,
        "ref": {"maior_sequencia": maior_ref,
                "colou": maior_ref >= ASR_COLAGEM_N},
        "outros": [],
    }
    for idx, outro in outros or []:
        m = _maior_sequencia(_palavras(outro), hip)
        res["outros"].append({"indice": idx, "maior_sequencia": m,
                              "colou": m >= ASR_COLAGEM_N})
    return res


def _carregar_asr(modelo: str):
    """Modelo faster-whisper em CPU (int8); devolve (modelo, erro)."""
    try:
        from faster_whisper import WhisperModel
    except Exception as exc:  # noqa: BLE001
        return None, f"faster-whisper indisponível: {exc}"
    try:
        return WhisperModel(modelo, device="cpu", compute_type="int8"), None
    except Exception as exc:  # noqa: BLE001
        return None, f"não carregou o modelo ASR {modelo!r}: {exc}"


def _transcrever(asr, caminho: str) -> str:
    segs, _info = asr.transcribe(
        str(caminho), language="pt", vad_filter=False, beam_size=5,
        condition_on_previous_text=False,
    )
    return " ".join(
        s.text.strip() for s in segs if getattr(s, "text", "")
    ).strip()


def _erro_asr(exc) -> str:
    """Mensagem de erro do ASR (explica o `av` 19 incompatível)."""
    if "metadata_errors" in str(exc):
        return ("av 19 incompatível com faster-whisper 1.2.1 "
                "(metadata_errors); instalar 'av<16'")
    return f"ASR falhou: {exc}"


def _asr_gerado(asr, caminho: str, texto: str, ref_text: str, outros=()):
    """WAV gerado vs texto pedido: WER/CER, repetição e colagem."""
    if asr is None:
        return None
    try:
        hip = _transcrever(asr, caminho)
        hp = _palavras(hip)
        res = _wer_cer(texto, hip)
        rep = _repeticao(hp)
        col = _colagem(hp, ref_text, outros)
        res.update({"transcricao": hip, "repeticao": rep, "colagem": col})
        res["ok"] = bool(
            res["wer"] <= ASR_WER_MAX
            and rep["fracao"] <= ASR_REPETICAO_MAX
            and not col["ref"]["colou"]
            and not any(o["colou"] for o in col["outros"])
        )
        return res
    except Exception as exc:  # noqa: BLE001
        return {"erro": _erro_asr(exc), "ok": False}


def _asr_referencia(asr, caminho: str, ref_text: str):
    """WAV de referência vs texto do banco: WER/CER e repetição."""
    if asr is None:
        return None
    try:
        hip = _transcrever(asr, caminho)
        res = _wer_cer(ref_text, hip)
        res.update({"transcricao": hip,
                    "repeticao": _repeticao(_palavras(hip))})
        curta = res["palavras_ref"] < ASR_REF_CURTA_PALAVRAS
        if res["wer"] <= ASR_WER_MAX:
            res["regra"] = "wer"
        elif curta and res["cer"] <= ASR_REF_CER_MAX:
            res["regra"] = "cer_curto"
        else:
            res["regra"] = "falhou"
        res["ok"] = bool(res["regra"] != "falhou")
        return res
    except Exception as exc:  # noqa: BLE001
        return {"erro": _erro_asr(exc), "ok": False}


def _verificar_referencias(asr, vozes) -> tuple[list[dict], list[str]]:
    """Transcreve o WAV de cada voz e aplica a regra da ASR da referência.

    Usa o `caminho` que `voice_bank.vozes()` dá a cada entrada (já com a
    pasta do banco). Devolve (resultados, ignoradas): uma entrada por voz
    com `texto` e a lista de IDs das vozes sem `texto`.
    """
    resultados: list[dict] = []
    ignoradas: list[str] = []
    for v in vozes:
        vid = str(v.get("id") or "?")
        texto = str(v.get("texto") or "").strip()
        if not texto:
            ignoradas.append(vid)
            continue
        res = _asr_referencia(asr, str(v.get("caminho") or ""), texto)
        resultados.append({
            "id": vid,
            "categoria": v.get("categoria"),
            "wav": str(v.get("wav") or ""),
            **res,
            "ok": bool(res.get("ok")),
        })
    return resultados, ignoradas


def _correr_so_referencia(args) -> int:
    """Modo --so-referencia: só ASR da referência, em CPU e sem geração."""
    from tts import voice_bank

    if not voice_bank.disponivel():
        raise SystemExit(
            "Banco de vozes indisponível (índice em falta ou ilegível)."
        )
    vozes = voice_bank.vozes()
    asr, erro = _carregar_asr(args.asr_modelo)
    if asr is None:
        print("ASR indisponível:", erro, flush=True)
        return 2
    t0 = time.monotonic()
    print("Vozes ativas no banco:", len(vozes), "| ASR:", args.asr_modelo,
          flush=True)
    resultados, ignoradas = _verificar_referencias(asr, vozes)
    falham = [r for r in resultados if not r["ok"]]
    print("Referências com texto: %d | passam: %d | falham: %d | sem texto "
          "(ignoradas): %d | %.1fs" % (
              len(resultados), len(resultados) - len(falham), len(falham),
              len(ignoradas), time.monotonic() - t0), flush=True)
    print("Regra: WER <= %.2f; com menos de %d palavras também CER <= %.2f"
          % (ASR_WER_MAX, ASR_REF_CURTA_PALAVRAS, ASR_REF_CER_MAX), flush=True)
    for r in falham:
        if r.get("erro"):
            print("  FALHA %s | erro: %s" % (r["id"], r["erro"]), flush=True)
        else:
            print("  FALHA %s | pal=%s wer=%s cer=%s regra=%s | ASR: %r" % (
                r["id"], r["palavras_ref"], r["wer"], r["cer"],
                r["regra"], r["transcricao"]), flush=True)
    for vid in ignoradas:
        print("  sem texto (ignorada):", vid, flush=True)
    if not falham:
        print("Nenhuma falha na ASR da referência.", flush=True)
    print("Resultado:", "FALHOU" if falham else "OK", flush=True)
    return 1 if falham else 0


def _embedding_falante(prompt_fn, caminho: str):
    """Vetor do falante (ref_spk_embedding) do WAV, pelo próprio Qwen."""
    if prompt_fn is None:
        return None
    try:
        itens = prompt_fn(ref_audio=str(caminho), x_vector_only_mode=True)
    except Exception:  # noqa: BLE001
        return None
    if not itens:
        return None
    emb = getattr(itens[0], "ref_spk_embedding", None)
    if emb is None:
        return None
    try:
        return emb.detach().float().cpu().reshape(-1).numpy()
    except Exception:  # noqa: BLE001
        try:
            return np.asarray(emb, dtype=np.float32).reshape(-1)
        except Exception:  # noqa: BLE001
            return None


def _carregar_falante(prompt_fn, voz_id: str):
    """Vetores do falante das vozes do banco (uma vez)."""
    from tts import voice_bank

    if prompt_fn is None:
        return None, "create_voice_clone_prompt indisponível"
    try:
        vozes = [v for v in voice_bank.vozes()
                 if v.get("caminho") and Path(v["caminho"]).is_file()]
    except Exception as exc:  # noqa: BLE001
        return None, f"banco indisponível para o vetor do falante: {exc}"
    ids: list[str] = []
    embs: list = []
    for v in vozes:
        e = _embedding_falante(prompt_fn, v["caminho"])
        if e is not None:
            ids.append(v["id"])
            embs.append(e)
    if not embs:
        return None, "sem embeddings das vozes do banco"
    if voz_id not in ids:
        return None, f"a voz {voz_id!r} não está nas vozes do banco com WAV"
    E = np.stack(embs)
    return {
        "ids": ids,
        "E": E,
        "mu": E.mean(axis=0),
        "idx": {vid: k for k, vid in enumerate(ids)},
        "voz_id": voz_id,
        "dimensao": int(E.shape[1]),
        "vozes_comparadas": len(ids),
    }, None


def _semelhanca_falante(prompt_fn, ctx, caminho: str):
    """Cosseno centrado do WAV gerado contra as vozes do banco.

    `ok` é o aviso por segmento (posição 1 com margem > 0); não é o critério
    do bloco (o critério é a mediana do ICL em `main`). O cosseno é centrado
    na média das vozes do banco (o cosseno cru fica ~0.93–0.99 para todas);
    não tem limiar absoluto (varia muito em vozes sintéticas e sobrepõe-se
    entre o ICL e o x-vector).
    """
    if ctx is None or prompt_fn is None:
        return None
    try:
        e = _embedding_falante(prompt_fn, caminho)
        if e is None:
            return {"erro": "sem embedding do falante para o WAV gerado",
                    "ok": None}
        mu = ctx["mu"]
        X = ctx["E"] - mu
        q = e - mu
        nq = float(np.linalg.norm(q))
        nx = np.linalg.norm(X, axis=1)
        if nq == 0:
            return {"erro": "embedding do falante nulo", "ok": None}
        nx_safe = np.where(nx == 0, 1.0, nx)
        cos = (X @ q) / (nx_safe * nq)
        cos[nx == 0] = 0.0
        k = ctx["idx"][ctx["voz_id"]]
        ordem = np.argsort(-cos, kind="stable")
        pos = int(np.where(ordem == k)[0][0]) + 1
        s_ref = float(cos[k])
        s_out = float(max(cos[i] for i in range(len(cos)) if i != k))
        return {
            "cosseno": round(s_ref, 3),
            "posicao": pos,
            "vozes_comparadas": len(cos),
            "mais_proxima": ctx["ids"][int(ordem[0])],
            "cosseno_max": round(float(cos[int(ordem[0])]), 3),
            "margem": round(s_ref - s_out, 3),
            "ok": bool(pos == 1 and s_ref > s_out),
        }
    except Exception as exc:  # noqa: BLE001
        return {"erro": f"semelhança do falante falhou: {exc}", "ok": None}


def _medir(engine, out: str, texto: str, f0_ref: float, asr=None,
           ref_text: str = "", outros=(), prompt_fn=None,
           falante_ctx=None) -> dict:
    """Validação, F0, duração, sidecar, transcrição e semelhança do falante."""
    from tts.audio_validator import validate_audio
    from tts import voice_guard

    p = Path(out)
    if not p.is_file():
        return {"existe": False}
    q = validate_audio(str(p), texto)
    f0 = voice_guard.f0_do_ficheiro(str(p))
    meta = {}
    mp = engine._meta_path(p)
    if mp.is_file():
        try:
            meta = json.loads(mp.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            meta = {}
    asr_res = _asr_gerado(asr, str(p), texto, ref_text, outros)
    fal = _semelhanca_falante(prompt_fn, falante_ctx, str(p))
    return {
        "existe": True,
        "val_ok": bool(q.ok),
        "val_reason": getattr(q, "reason", ""),
        "f0": round(f0, 1),
        "dev_st": (round(voice_guard.desvio_semitons(f0, f0_ref), 2)
                   if f0 and f0_ref else None),
        "compat": (bool(voice_guard.registo_compativel(f0, f0_ref))
                   if f0 and f0_ref else False),
        "dur_s": round(duracao_s(p), 2),
        "voice_check": meta.get("voice_check"),
        "meta": {k: meta.get(k) for k in ("mode", "emotion", "validation")},
        "asr": asr_res,
        "asr_ok": (asr_res.get("ok") if isinstance(asr_res, dict) else None),
        "falante": fal,
        "falante_ok": (fal.get("ok") if isinstance(fal, dict) else None),
    }


def _resumo_bloco(b: dict) -> dict:
    its = b["itens"]
    f0s = [x["f0"] for x in its if x.get("f0")]
    asrs = [x["asr"] for x in its
            if isinstance(x.get("asr"), dict) and "wer" in x["asr"]]
    wers = [a["wer"] for a in asrs]
    reps = [a.get("repeticao", {}).get("fracao", 0) for a in asrs]
    fals = [x["falante"] for x in its
            if isinstance(x.get("falante"), dict) and "cosseno" in x["falante"]]
    return {
        "ok": b["ok"],
        "segundos": b["dur"],
        "segundos_por_segmento": b["s_por_seg"],
        "validos": f"{sum(1 for x in its if x.get('val_ok'))}/{len(its)}",
        "compativeis": f"{sum(1 for x in its if x.get('compat'))}/{len(its)}",
        "f0_media": round(sum(f0s) / len(f0s), 1) if f0s else None,
        "desvio_max_st": max((x.get("dev_st") or 0) for x in its),
        "voice_check": [x.get("voice_check") for x in its],
        "chamadas_lote": sum(1 for c in b["chamadas"]
                             if c["tipo"] == "gerar" and c.get("n_textos", 1) > 1),
        "chamadas_individuais": sum(1 for c in b["chamadas"]
                                    if c["tipo"] == "gerar" and c.get("n_textos", 1) == 1),
        "asr_ok": (f"{sum(1 for x in its if x.get('asr_ok') is True)}/{len(its)}"
                   if asrs else None),
        "wer_medio": round(sum(wers) / len(wers), 3) if wers else None,
        "wer_max": max(wers) if wers else None,
        "colagens_ref": sum(1 for a in asrs
                            if a.get("colagem", {}).get("ref", {}).get("colou")),
        "colagens_outros": sum(
            1 for a in asrs
            if any(o.get("colou") for o in a.get("colagem", {}).get("outros", []))
        ),
        "repeticoes": sum(1 for r in reps if r > ASR_REPETICAO_MAX),
        "repeticao_fracao_max": max(reps) if reps else None,
        "falante_ok": (f"{sum(1 for x in its if x.get('falante_ok') is True)}"
                       f"/{len(its)}" if fals else None),
        "cosseno_medio": (round(sum(f["cosseno"] for f in fals) / len(fals), 3)
                          if fals else None),
        "cosseno_min": min(f["cosseno"] for f in fals) if fals else None,
        "cosseno_mediana": (round(_mediana([f["cosseno"] for f in fals]), 3)
                            if fals else None),
        "avisos_falante": sum(1 for f in fals if not f.get("ok")),
        "posicao_max": max(f["posicao"] for f in fals) if fals else None,
        "margem_min": min(f["margem"] for f in fals) if fals else None,
    }


def _bloco_passou(b: dict) -> bool:
    its = b["itens"]
    return bool(its) and all(b["ok"]) and all(
        x.get("val_ok") and x.get("compat") and x.get("asr_ok") is not False
        for x in its
    )


def _metadados_banco(entrada: dict, cdata: dict) -> dict:
    """Identidade da gravação testada e do índice do banco."""
    from tts import voice_bank

    info: dict = {
        "voz_wav": entrada.get("wav"),
        "voz_wav_hash": entrada.get("wav_hash"),
        "voz_bank_stamp": cdata.get("bank_stamp"),
    }
    try:
        idx = voice_bank.index_path()
        bruto = idx.read_bytes()
        dados = json.loads(bruto.decode("utf-8"))
        info.update({
            "indice": str(idx),
            "indice_sha256": hashlib.sha256(bruto).hexdigest(),
            "indice_mtime": datetime.fromtimestamp(
                idx.stat().st_mtime
            ).strftime("%Y-%m-%d %H:%M:%S"),
            "indice_atualizado": dados.get("atualizado"),
            "indice_versao": dados.get("versao"),
            "indice_fonte": dados.get("fonte"),
            "indice_vozes": len(dados.get("vozes") or []),
        })
    except Exception as exc:  # noqa: BLE001
        info["indice_erro"] = repr(exc)
    return info


def _gravar_resultado(saida: Path, meta: dict, resumo: dict,
                      blocos: dict) -> list[dict]:
    """Grava o resultado e acrescenta-o ao histórico do ficheiro.

    Mantém o resumo `varias_vozes` que já exista: uma corrida de uma só voz
    não o apaga (`--varias-vozes` substitui-o no fim da corrida).
    """
    historico: list[dict] = []
    antigo = None
    if saida.is_file():
        try:
            antigo = json.loads(saida.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            antigo = None
        if isinstance(antigo, dict):
            if isinstance(antigo.get("historico"), list):
                historico = list(antigo["historico"])
            elif isinstance(antigo.get("meta"), dict):
                historico = [{"meta": antigo["meta"],
                              "resumo": antigo.get("resumo")}]
    historico.append({"meta": meta, "resumo": resumo})
    resultado = {
        "meta": meta,
        "resumo": resumo,
        "blocos": blocos,
        "historico": historico,
    }
    if isinstance(antigo, dict) and "varias_vozes" in antigo:
        resultado["varias_vozes"] = antigo["varias_vozes"]
    saida.parent.mkdir(parents=True, exist_ok=True)
    saida.write_text(
        json.dumps(resultado, ensure_ascii=False, indent=1), encoding="utf-8"
    )
    return historico


def _gravar_varias(saida: Path, dados: dict) -> None:
    """Junta o resumo de várias vozes ao ficheiro de resultado."""
    try:
        resultado = json.loads(saida.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return
    if not isinstance(resultado, dict):
        return
    resultado["varias_vozes"] = dados
    saida.write_text(
        json.dumps(resultado, ensure_ascii=False, indent=1), encoding="utf-8"
    )


def main(argv=None) -> int:
    args = _parse_args(argv)
    if args.lote < 2:
        raise SystemExit(
            "--lote tem de ser ≥ 2 (o lote ICL precisa de 2 ou mais segmentos)."
        )
    if args.individuais < 1:
        raise SystemExit("--individuais tem de ser ≥ 1.")
    if args.exigir_xvector and args.sem_xvector:
        raise SystemExit("--exigir-xvector não pode ser usado com --sem-xvector.")
    if args.varias_vozes and args.voz_id:
        raise SystemExit("--varias-vozes não pode ser usado com --voz-id.")
    if not args.varias_vozes and (args.varias_categorias
                                  or args.varias_por_categoria):
        raise SystemExit("--varias-categorias/--varias-por-categoria só com "
                         "--varias-vozes.")
    if args.so_referencia:
        if args.sem_asr:
            raise SystemExit(
                "--so-referencia precisa da ASR: não use --sem-asr."
            )
        if (args.varias_vozes or args.voz_id
                or str(args.ref_text or "").strip()
                or str(args.ref_audio or "").strip()):
            raise SystemExit(
                "--so-referencia não pode ser usado com --varias-vozes, "
                "--voz-id, --ref-text nem --ref-audio."
            )
        return _correr_so_referencia(args)

    from tts.engine import TTSEngine
    from tts import voice_guard

    n_textos = max(args.lote, args.individuais)
    textos, origem_textos = escolher_textos(args.analise, n_textos)
    alvos = _selecionar_vozes(args) if args.varias_vozes else [escolher_voz(args)]
    if args.varias_vozes:
        por_cat: dict[str, int] = {}
        for e, _ in alvos:
            cat = str(e.get("categoria") or "?")
            por_cat[cat] = por_cat.get(cat, 0) + 1
        print("VÁRIAS VOZES: %d voz(es) (%s)" % (
            len(alvos), ", ".join("%s=%d" % (k, por_cat[k])
                                  for k in sorted(por_cat))), flush=True)

    tmp = Path(tempfile.mkdtemp(prefix="icl_banco_"))
    print("TMP:", tmp, flush=True)

    def log(m):
        print(str(m), flush=True)

    engine = TTSEngine(temp_dir=tmp, log_fn=log)
    try:
        # 1. Modelo Base.
        import torch
        from qwen_tts import Qwen3TTSModel

        if args.modelo:
            alvo = args.modelo
        elif MODELO_LOCAL.is_dir():
            alvo = str(MODELO_LOCAL)
        else:
            alvo = ""
        if alvo:
            device = "cuda" if torch.cuda.is_available() else "cpu"
            t0 = time.monotonic()
            engine.model_base = Qwen3TTSModel.from_pretrained(
                alvo, device_map=device,
                dtype=(torch.bfloat16 if device == "cuda" else torch.float32),
                attn_implementation=("sdpa" if device == "cuda" else "eager"),
            )
            modelo_usado = alvo
        else:
            from config import settings
            import asyncio
            t0 = time.monotonic()
            asyncio.run(engine.load_base())
            modelo_usado = str(getattr(settings, "QWEN3_MODEL_BASE", ""))
        t_carga = time.monotonic() - t0
        print("CARGA: %.1fs | modelo: %s" % (t_carga, modelo_usado), flush=True)

        chamadas: list[dict] = []
        prompt_orig = _instrumentar(engine.model_base, chamadas)

        # 3. Warmup (fora da voz do banco, se houver âncora; x-vector).
        ancoras = sorted((ROOT / "voices").glob("*/anchor_*.wav"))
        warm_ref = (str(ancoras[0]) if ancoras
                    else str(alvos[0][0].get("wav") or ""))
        t0 = time.monotonic()
        try:
            okw = engine.clone_with_emotion(
                "Aquecimento curto do modelo de voz.", warm_ref, "neutral", 1.0,
                str(tmp / "warm.wav"), cache_key="warm|0",
            )
        except Exception as e:  # noqa: BLE001
            okw = False
            print("WARMUP ERRO:", e, flush=True)
        print("WARMUP: %.1fs ok=%s" % (time.monotonic() - t0, okw), flush=True)

        # 3b. Transcrição automática (ASR) nas duas pontas.
        if args.sem_asr:
            asr, asr_erro = None, "desligado (--sem-asr)"
        else:
            t0 = time.monotonic()
            asr, asr_erro = _carregar_asr(args.asr_modelo)
            print("ASR: %s (%.1fs)%s" % (
                args.asr_modelo if asr is not None else "indisponível",
                time.monotonic() - t0,
                "" if asr is not None else " — " + str(asr_erro),
            ), flush=True)
        # 3c. Semelhança do falante (vetor do próprio Qwen). Os vetores do
        # banco são calculados uma vez e reutilizados em todas as vozes.
        base_ctx, falante_erro = None, "desligado (--sem-falante)"
        if not args.sem_falante:
            t0 = time.monotonic()
            base_ctx, falante_erro = _carregar_falante(
                prompt_orig, alvos[0][0]["id"]
            )
            print("FALANTE: %s (%.1fs)%s" % (
                ("vetor Qwen, %d vozes" % base_ctx["vozes_comparadas"])
                if base_ctx else "indisponível",
                time.monotonic() - t0,
                "" if base_ctx else " — " + str(falante_erro),
            ), flush=True)
            if base_ctx:
                print("FALANTE ref: dim=%d | cosseno centrado; a voz pedida "
                      "tem de ser a mais semelhante entre as vozes do banco"
                      % base_ctx["dimensao"], flush=True)

        gpu = "n/d"
        try:
            if torch.cuda.is_available():
                gpu = torch.cuda.get_device_name(0)
        except Exception:  # noqa: BLE001
            pass
        saida = Path(args.saida)

        def correr(entrada, origem_voz):
            """Corre o teste para uma voz e junta o resultado ao histórico."""
            # A voz do banco e o ref_text real, pelo mesmo caminho da app.
            cdata = {
                "description": args.descricao,
                "gender": args.genero,
                "age": args.idade,
                "voice_mode": "clone",
                "bank_voice": entrada["id"],
                "bank_voice_manual": True,
            }
            ok_banco = engine._ensure_bank_anchor(
                args.personagem, cdata, tmp / "anchor_banco.wav"
            )
            ref_audio = str(cdata.get("ref_audio") or "")
            ref_text_banco = str(entrada.get("texto") or "")
            ref_text = str(cdata.get("ref_text") or "")
            if not ok_banco or not ref_audio or not Path(ref_audio).is_file():
                raise SystemExit(
                    "Não foi possível preparar a âncora da voz do banco "
                    f"({entrada.get('id')})."
                )
            if ref_text != ref_text_banco:
                raise SystemExit(
                    "O ref_text da âncora não é o texto do banco "
                    f"({entrada.get('id')})."
                )
            ref_text_teste = bool(str(args.ref_text or "").strip())
            if ref_text_teste:
                ref_text = str(args.ref_text).strip()
            ref_audio_teste = bool(str(args.ref_audio or "").strip())
            if ref_audio_teste:
                ref_audio = str(args.ref_audio).strip()
                if not Path(ref_audio).is_file():
                    raise SystemExit(
                        f"O WAV de --ref-audio não existe: {ref_audio}"
                    )
            f0_ref = voice_guard.f0_do_ficheiro(ref_audio)
            dur_ref = duracao_s(ref_audio)
            print(
                "BANCO:", entrada["id"], f"[{entrada.get('categoria')}]",
                "| origem:", origem_voz,
                f"| f0_ref: {f0_ref:.1f} Hz | dur_ref: {dur_ref:.2f}s",
                flush=True,
            )
            print("REF_TEXT REAL:", repr(ref_text), flush=True)

            ref_asr = _asr_referencia(
                asr, ref_audio,
                ref_text if ref_audio_teste else ref_text_banco,
            )
            if ref_asr and "wer" in ref_asr:
                print("ASR ref: WER=%.3f CER=%.3f %s | %r" % (
                    ref_asr["wer"], ref_asr["cer"],
                    "OK" if ref_asr.get("ok") else "AVISO (não confere)",
                    ref_asr["transcricao"]), flush=True)
            elif ref_asr and ref_asr.get("erro"):
                print("⚠️ ASR ref falhou:", ref_asr["erro"], flush=True)

            # Os vetores do falante são os do banco; só muda a coluna que
            # conta como «voz pedida».
            falante_ctx = None
            falante_erro_voz = "desligado (--sem-falante)"
            if not args.sem_falante:
                if base_ctx is None:
                    falante_erro_voz = falante_erro
                elif entrada["id"] in base_ctx["idx"]:
                    falante_ctx = {**base_ctx, "voz_id": entrada["id"]}
                    falante_erro_voz = None
                else:
                    falante_erro_voz = (
                        f"a voz {entrada['id']!r} não está nas vozes do banco "
                        "com WAV"
                    )

            blocos: dict[str, dict] = {}

            # A. ICL individual.
            outs_a = [str(tmp / ("A_%d.wav" % k))
                      for k in range(args.individuais)]

            def run_a():
                oks = []
                for k in range(args.individuais):
                    timer = time.monotonic()
                    ok = engine.clone_with_emotion(
                        textos[k], ref_audio, "neutral", 1.0, outs_a[k],
                        ref_text=ref_text, cache_key="icl_ind|%d" % k,
                        character_id=args.personagem, gender=args.genero,
                    )
                    print("   ind[%d] ok=%s %.1fs" % (k, bool(ok),
                                                      time.monotonic() - timer),
                          flush=True)
                    oks.append(bool(ok))
                return oks

            res_a, dur_a, ch_a = _bloco(
                "A. ICL individual (%d segmentos)" % args.individuais,
                run_a, chamadas,
            )
            blocos["A_icl_individual"] = {
                "ok": res_a, "dur": round(dur_a, 1),
                "s_por_seg": round(dur_a / args.individuais, 2),
                "chamadas": ch_a,
                "itens": [_medir(
                    engine, outs_a[k], textos[k], f0_ref, asr, ref_text,
                    [(j, textos[j]) for j in range(args.individuais) if j != k],
                    prompt_fn=prompt_orig, falante_ctx=falante_ctx,
                ) for k in range(args.individuais)],
            }

            # B. ICL em lote.
            outs_b, itens_b = _lote(
                engine, textos[:args.lote], ref_audio, ref_text, "B", tmp,
                args.personagem, args.genero, args.descricao, "icl_lote",
            )
            res_b, dur_b, ch_b = _bloco(
                "B. ICL lote (%d segmentos)" % args.lote,
                lambda: engine.clone_batch_with_emotion(itens_b), chamadas,
            )
            blocos["B_icl_lote"] = {
                "ok": list(res_b), "dur": round(dur_b, 1),
                "s_por_seg": round(dur_b / args.lote, 2), "chamadas": ch_b,
                "itens": [_medir(
                    engine, outs_b[k], textos[k], f0_ref, asr, ref_text,
                    [(j, textos[j]) for j in range(args.lote) if j != k],
                    prompt_fn=prompt_orig, falante_ctx=falante_ctx,
                ) for k in range(args.lote)],
            }

            # C. x-vector em lote (comparação, sem ref_text).
            if not args.sem_xvector:
                outs_c, itens_c = _lote(
                    engine, textos[:args.lote], ref_audio, "", "C", tmp,
                    args.personagem, args.genero, args.descricao, "xv_lote",
                )
                res_c, dur_c, ch_c = _bloco(
                    "C. x-vector lote (%d segmentos) [comparação]" % args.lote,
                    lambda: engine.clone_batch_with_emotion(itens_c), chamadas,
                )
                blocos["C_xvector_lote"] = {
                    "ok": list(res_c), "dur": round(dur_c, 1),
                    "s_por_seg": round(dur_c / args.lote, 2), "chamadas": ch_c,
                    "itens": [_medir(
                        engine, outs_c[k], textos[k], f0_ref, asr, ref_text,
                        [(j, textos[j]) for j in range(args.lote) if j != k],
                        prompt_fn=prompt_orig, falante_ctx=falante_ctx,
                    ) for k in range(args.lote)],
                }

            # Resumo e resultado.
            resumo = {nome: _resumo_bloco(b) for nome, b in blocos.items()}
            passou_icl = (_bloco_passou(blocos["A_icl_individual"])
                          and _bloco_passou(blocos["B_icl_lote"]))
            passou_xvector = (
                _bloco_passou(blocos["C_xvector_lote"])
                if "C_xvector_lote" in blocos else None
            )
            valores_asr = [x.get("asr_ok")
                           for nome in ("A_icl_individual", "B_icl_lote")
                           for x in blocos[nome]["itens"]]
            if asr is None:
                passou_asr = None
            else:
                ref_ok = bool(ref_asr and "wer" in ref_asr
                              and ref_asr.get("ok"))
                passou_asr = bool(all(v is True for v in valores_asr) and ref_ok)
            cossenos_icl = [
                x["falante"]["cosseno"]
                for nome in ("A_icl_individual", "B_icl_lote")
                for x in blocos[nome]["itens"]
                if isinstance(x.get("falante"), dict)
                and "cosseno" in x["falante"]
            ]
            mediana_icl = (round(_mediana(cossenos_icl), 3)
                           if cossenos_icl else None)
            if falante_ctx is None:
                passou_falante = None
            else:
                passou_falante = bool(mediana_icl is not None
                                      and mediana_icl >= FALANTE_MEDIANA_MIN)
            ok_final = bool(
                passou_icl
                and passou_asr is not False
                and passou_falante is not False
                and (not args.exigir_xvector or passou_xvector is True)
            )
            meta = {
                "data": datetime.now().strftime("%Y-%m-%d %H:%M"),
                "gpu": gpu,
                "modelo": modelo_usado,
                "voz": entrada["id"],
                "voz_origem": origem_voz,
                "voz_categoria": entrada.get("categoria"),
                "voz_f0_hz": entrada.get("f0_hz"),
                "f0_ref": round(f0_ref, 1),
                "ref_duracao_s": round(dur_ref, 2),
                "ref_text": ref_text,
                "textos_origem": origem_textos,
                "textos": textos,
                "carga_s": round(t_carga, 1),
                "warmup_ok": bool(okw),
                "passou": bool(passou_icl),
                "passou_asr": passou_asr,
                "passou_falante": passou_falante,
                "passou_xvector": passou_xvector,
                "exigir_xvector": bool(args.exigir_xvector),
                "passou_final": ok_final,
                "asr": {
                    "motor": "faster-whisper" if asr is not None else None,
                    "modelo": None if args.sem_asr else args.asr_modelo,
                    "disponivel": asr is not None,
                    "erro": asr_erro,
                    "limiares": {
                        "wer_max": ASR_WER_MAX,
                        "ref_palavras_curta": ASR_REF_CURTA_PALAVRAS,
                        "ref_cer_max": ASR_REF_CER_MAX,
                        "repeticao_fracao_max": ASR_REPETICAO_MAX,
                        "colagem_ngrama": ASR_COLAGEM_N,
                    },
                    "nota": "limiares: WER <= wer_max nos segmentos gerados; "
                            "referência com menos de ref_palavras_curta "
                            "palavras também passa se o CER <= ref_cer_max; "
                            "números por extenso e em dígitos normalizados "
                            "para dígitos (ex.: 'vinte e seis' = '26')",
                    "ref": ref_asr,
                },
                "falante": {
                    "motor": "qwen" if falante_ctx is not None else None,
                    "vetor": "ref_spk_embedding",
                    "dimensao": (falante_ctx["dimensao"]
                                 if falante_ctx else None),
                    "metodo": "cosseno centrado na média das vozes do banco; "
                              "posição entre as vozes do banco (1 = voz pedida)",
                    "vozes_comparadas": (falante_ctx["vozes_comparadas"]
                                         if falante_ctx else None),
                    "mediana_icl": mediana_icl,
                    "segmentos_icl": len(cossenos_icl),
                    "mediana_xvector": (resumo["C_xvector_lote"]["cosseno_mediana"]
                                        if "C_xvector_lote" in resumo else None),
                    "limiar_mediana": FALANTE_MEDIANA_MIN,
                    "criterio": "mediana_icl >= 0.50 (bloco); posicao 1 + "
                                "margem > 0 por segmento = aviso",
                    "disponivel": falante_ctx is not None,
                    "erro": falante_erro_voz,
                    "nota": "o cosseno cru não separa vozes (0.93–0.99); "
                            "o cosseno centrado varia muito (0.42–0.68 no ICL, "
                            "0.34–0.42 no x-vector) e sobrepõe-se; o critério "
                            "é a posição e a margem (aviso). O critério do "
                            "bloco é a mediana do ICL >= 0.50; a "
                            "posição/margem por segmento é aviso e não faz "
                            "falhar",
                },
                "nota": NOTA,
                "banco": _metadados_banco(entrada, cdata),
            }
            if ref_text_teste:
                if ref_audio_teste:
                    meta["ref_text_origem"] = (
                        "teste (--ref-text; banco igual; "
                        "WAV de referência de --ref-audio)")
                else:
                    meta["ref_text_origem"] = (
                        "teste (--ref-text; banco igual; "
                        "WAV de referência do banco)")
            if ref_audio_teste:
                meta["ref_audio_origem"] = ("teste (--ref-audio; banco igual)")
                meta["ref_audio_teste"] = ref_audio
            historico = _gravar_resultado(saida, meta, resumo, blocos)

            print("========== RESUMO ==========", flush=True)
            print("voz:", entrada["id"], "| f0_ref:", round(f0_ref, 1),
                  "| ref_text:", ref_text, flush=True)
            for nome, r in resumo.items():
                print("  %s: ok=%s | %.1fs (%.2f s/seg) | val=%s compativeis=%s "
                      "| f0_media=%s | max_dev=%s st | voice_check=%s"
                      % (nome, r["ok"], r["segundos"],
                         r["segundos_por_segmento"], r["validos"],
                         r["compativeis"], r["f0_media"],
                         r["desvio_max_st"], r["voice_check"]), flush=True)
                if r.get("asr_ok") is not None:
                    print("     ASR: ok=%s | wer_medio=%s wer_max=%s | "
                          "colagens ref=%s outros=%s | rep_fracao_max=%s"
                          % (r["asr_ok"], r["wer_medio"], r["wer_max"],
                             r["colagens_ref"], r["colagens_outros"],
                             r["repeticao_fracao_max"]), flush=True)
                if r.get("falante_ok") is not None:
                    print("     Falante (aviso): ok=%s avisos=%s | "
                          "cosseno_medio=%s mediana=%s min=%s | "
                          "posicao_max=%s | margem_min=%s"
                          % (r["falante_ok"], r.get("avisos_falante"),
                             r["cosseno_medio"], r["cosseno_mediana"],
                             r["cosseno_min"], r["posicao_max"],
                             r["margem_min"]), flush=True)
            x_txt = _ok_txt(passou_xvector)
            asr_txt = _ok_txt(passou_asr)
            fal_txt = _ok_txt(passou_falante)
            conta = ("" if args.exigir_xvector
                     else " (não conta para o código de saída)")
            print("ICL:", "OK" if passou_icl else "FALHOU",
                  "| ASR:", asr_txt,
                  "| Falante:", fal_txt,
                  "| x-vector (comparação):", x_txt + conta, flush=True)
            print("Mediana ICL: %s (%d segmentos) | critério do falante >= 0,50: "
                  "%s" % (mediana_icl, len(cossenos_icl),
                           _ok_txt(passou_falante)), flush=True)
            print("Resultado:", "OK" if ok_final else "FALHOU",
                  "| ficheiro:", saida,
                  "| execuções no histórico:", len(historico), flush=True)
            wers = [resumo[n]["wer_max"]
                    for n in ("A_icl_individual", "B_icl_lote")
                    if resumo[n].get("wer_max") is not None]
            registo = {
                "voz": entrada["id"],
                "categoria": entrada.get("categoria"),
                "f0_voz": entrada.get("f0_hz"),
                "f0_ref": round(f0_ref, 1),
                "mediana_icl": mediana_icl,
                "segmentos_icl": len(cossenos_icl),
                "mediana_xvector": meta["falante"]["mediana_xvector"],
                "wer_max_icl": max(wers) if wers else None,
                "passou_icl": bool(passou_icl),
                "passou_asr": passou_asr,
                "passou_falante": passou_falante,
                "passou_xvector": passou_xvector,
                "passou_final": bool(ok_final),
            }
            return bool(ok_final), registo

        registos: list[dict] = []
        todos_ok = True
        for entrada, origem_voz in alvos:
            ok_voz, registo = correr(entrada, origem_voz)
            registos.append(registo)
            todos_ok = todos_ok and ok_voz

        if args.varias_vozes:
            # Vozes ordenadas pela mediana do ICL (só as que têm mediana).
            com_med = sorted((r for r in registos
                              if r["mediana_icl"] is not None),
                             key=lambda r: r["mediana_icl"])
            falantes = [r["passou_falante"] for r in registos]
            dados_varias = {
                "data": datetime.now().strftime("%Y-%m-%d %H:%M"),
                "criterio": "mediana ICL >= %.2f" % FALANTE_MEDIANA_MIN,
                "textos_origem": origem_textos,
                "asr_modelo": None if args.sem_asr else args.asr_modelo,
                "total": len(registos),
                "passaram_final": sum(1 for r in registos
                                      if r["passou_final"]),
                "passaram_falante": (
                    sum(1 for v in falantes if v is True)
                    if any(v is not None for v in falantes) else None
                ),
                "mediana_min": com_med[0]["mediana_icl"] if com_med else None,
                "mediana_min_voz": com_med[0]["voz"] if com_med else None,
                "mediana_max": com_med[-1]["mediana_icl"] if com_med else None,
                "mediana_max_voz": com_med[-1]["voz"] if com_med else None,
                "vozes": registos,
            }
            _gravar_varias(saida, dados_varias)
            print("========== VÁRIAS VOZES ==========", flush=True)
            for r in registos:
                print("  %s [%s] | mediana_icl=%s | ICL=%s ASR=%s Falante=%s "
                      "x-vector=%s | %s"
                      % (r["voz"], r["categoria"], r["mediana_icl"],
                         _ok_txt(r["passou_icl"]), _ok_txt(r["passou_asr"]),
                         _ok_txt(r["passou_falante"]),
                         _ok_txt(r["passou_xvector"]),
                         "OK" if r["passou_final"] else "FALHOU"), flush=True)
            print("Critério do falante >= %.2f: %s de %s vozes passaram | "
                  "mediana mínima %s (%s) | máxima %s (%s)"
                  % (FALANTE_MEDIANA_MIN, dados_varias["passaram_falante"],
                     len(registos), dados_varias["mediana_min"],
                     dados_varias["mediana_min_voz"],
                     dados_varias["mediana_max"],
                     dados_varias["mediana_max_voz"]), flush=True)
            print("Resultado geral:", "OK" if todos_ok else "FALHOU",
                  "| ficheiro:", saida, "| vozes:", len(registos), flush=True)
        return 0 if todos_ok else 1
    finally:
        try:
            engine.release_base()
        except Exception:  # noqa: BLE001
            pass
        shutil.rmtree(tmp, ignore_errors=True)
        print("TMP apagado:", not tmp.exists(), flush=True)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except SystemExit:
        raise
    except Exception:  # noqa: BLE001
        traceback.print_exc()
        sys.exit(2)
