# core/cast_sheet.py
# ─── Folha de elenco para revisão antes da geração ───────────────────────────
#
# A app já sabe que voz cada personagem vai usar, mas essa decisão estava
# espalhada por widgets e pelo banco. Esta folha reúne-a num CSV que se pode
# rever (e corrigir) fora da app, antes de gastar tempo/VRAM a gerar áudio.
#
# É só leitura: não altera a análise, o banco nem as âncoras. A coluna «Modo»
# é o modo efetivo do motor ativo (design/clone), não apenas o valor gravado.

from __future__ import annotations

import csv
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Callable

from core.voice_profile import character_gender
from tts import voice_bank

COLUNAS: tuple[str, ...] = (
    "Personagem",
    "Voz",
    "Idade (personagem)",
    "Idade (voz)",
    "Género",
    "Sotaque",
    "Modo",
    "Clonagem",
    "Origem",
    "Estado",
    "ID",
    "ID da voz",
    "Referência",
)

# Alguns campos técnicos ficam no fim: quem revê o elenco vê primeiro os
# nomes, as vozes e os modos; os IDs servem para diagnosticar.
_ANCHOR_PREFIX = "anchor_"


def _texto(valor: Any) -> str:
    return str(valor or "").strip()


def _idade(valor: Any) -> str:
    idade = voice_bank.idade_valida(valor)
    return str(idade) if idade is not None else ""


def _idade_personagem(cdata: Mapping[str, Any]) -> str:
    idade = voice_bank.idade_valida(cdata.get("age"))
    if idade is None:
        idade = voice_bank.idade_da_descricao(_texto(cdata.get("description")))
    return str(idade) if idade is not None else ""


def _genero(cdata: Mapping[str, Any], cid: str,
            entrada: dict | None) -> str:
    letra = voice_bank.genero_curto(character_gender(cdata, cid))
    if not letra:
        # Sem género na personagem, a voz escolhida é a informação que resta.
        letra = voice_bank.genero_curto((entrada or {}).get("genero"))
    return "F" if letra == "f" else "M" if letra == "m" else ""


def _voz_e_origem(cdata: Mapping[str, Any], modo: str,
                  entrada: dict | None) -> tuple[str, str]:
    """Nome legível da voz e de onde ela vem."""
    if modo == "design":
        if cdata.get("bank_voice_manual") and entrada is not None:
            nome = _texto(entrada.get("nome")) or _texto(entrada.get("id"))
            return nome or "prompt do banco", "prompt do banco"
        return "por descrição", "descrição"

    if entrada is not None:
        return (_texto(entrada.get("nome")) or _texto(entrada.get("id"))
                or "banco"), "banco"

    ref = Path(_texto(cdata.get("ref_audio")))
    if ref.name.startswith(_ANCHOR_PREFIX):
        return "âncora", "âncora"
    if ref.name:
        return ref.stem, "WAV próprio"
    return "", "sem referência"


def _sotaque(cdata: Mapping[str, Any], modo: str,
             entrada: dict | None) -> str:
    usa_banco = bool(entrada) and (
        modo == "clone" or bool(cdata.get("bank_voice_manual"))
    )
    if usa_banco:
        return _texto((entrada or {}).get("sotaque")) or "pt-PT"
    # Sem voz do banco, a voz sai da descrição (design ou âncora por criar).
    if modo == "design" or not _texto(cdata.get("ref_audio")):
        return "pt-PT (descrição)"
    return ""


def _clonagem(modo: str, entrada: dict | None) -> str:
    """Como o clone é feito: com a transcrição (ICL) ou só pelo timbre."""
    if modo != "clone" or not entrada:
        return ""
    return "ICL" if _texto(entrada.get("texto")) else "timbre"


def _estado(cid: str, cdata: Mapping[str, Any],
            estado_de: Callable[[str, Mapping[str, Any]], Any] | None) -> str:
    if estado_de is None:
        return ""
    try:
        return _texto(estado_de(cid, cdata))
    except Exception:                                         # noqa: BLE001
        return ""


def linhas_elenco(
    characters: Mapping[str, Any],
    *,
    modo_de: Callable[[Mapping[str, Any]], str] | None = None,
    estado_de: Callable[[str, Mapping[str, Any]], Any] | None = None,
    vozes: Callable[[str], dict | None] | None = None,
) -> list[dict[str, str]]:
    """Uma linha por personagem, na ordem em que aparece no livro.

    ``modo_de`` é o `voice_mode_of` da GUI (modo efetivo do motor);
    ``estado_de`` é o `voice_status_for` (chip do painel); e ``vozes`` é o
    lookup do banco. Os três podem ser injetados nos testes.
    """
    if modo_de is None:
        modo_de = lambda cdata: str(cdata.get("voice_mode") or "clone")
    if vozes is None:
        vozes = voice_bank.entrada_por_id

    linhas: list[dict[str, str]] = []
    for cid, cdata in (characters or {}).items():
        if not isinstance(cdata, Mapping):
            continue

        bank_id = _texto(cdata.get("bank_voice"))
        entrada = vozes(bank_id) if bank_id else None
        if not isinstance(entrada, dict):
            entrada = None

        try:
            modo = _texto(modo_de(cdata)).lower()
        except Exception:                                     # noqa: BLE001
            modo = _texto(cdata.get("voice_mode")).lower()
        if modo not in ("design", "clone"):
            modo = "clone" if cdata.get("ref_audio") else "design"

        voz, origem = _voz_e_origem(cdata, modo, entrada)
        ref = Path(_texto(cdata.get("ref_audio")))
        mostra_id_voz = bool(entrada) and (
            modo == "clone" or bool(cdata.get("bank_voice_manual"))
        )

        linhas.append({
            "Personagem": _texto(cdata.get("name")) or str(cid),
            "Voz": voz,
            "Idade (personagem)": _idade_personagem(cdata),
            "Idade (voz)": _idade((entrada or {}).get("idade")),
            "Género": _genero(cdata, str(cid), entrada),
            "Sotaque": _sotaque(cdata, modo, entrada),
            "Modo": modo,
            "Clonagem": _clonagem(modo, entrada),
            "Origem": origem,
            "Estado": _estado(str(cid), cdata, estado_de),
            "ID": str(cid),
            "ID da voz": (_texto((entrada or {}).get("id"))
                          if mostra_id_voz else ""),
            "Referência": ref.name,
        })
    return linhas


def escrever_csv(caminho: str | Path,
                 linhas: list[dict[str, str]]) -> Path:
    """Grava a folha em CSV UTF-8 com BOM e separador «;».

    O BOM e o ponto e vírgula são para o Excel em português abrir as colunas
    diretamente (sem assistente de importação). O ficheiro fica em UTF-8 para
    os acentos e os nomes das vozes não perderem caracteres.
    """
    destino = Path(caminho)
    destino.parent.mkdir(parents=True, exist_ok=True)
    with open(destino, "w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.DictWriter(
            fh,
            fieldnames=COLUNAS,
            delimiter=";",
            lineterminator="\r\n",
            extrasaction="ignore",
        )
        writer.writeheader()
        writer.writerows(linhas)
    return destino
