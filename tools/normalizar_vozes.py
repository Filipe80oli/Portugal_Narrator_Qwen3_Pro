#!/usr/bin/env python
# tools/normalizar_vozes.py
# ─── Normalização PT-PT das descrições de voz de uma análise ─────────────────
#
# Corrige as descrições de voz de um `.analysis.json` sem reanalisar o livro:
#
#   * todas as personagens passam a falar português de Portugal (PT-PT);
#   * só uma personagem explicitamente brasileira mantém "português do Brasil";
#   * frases que não dizem nada passam a informar algo —
#     "sotaque não especificado"/"sotaque neutro"/"sotaque americano padrão"
#     → "português de Portugal", "tom não especificado" → "tom neutro" e
#     "idade não especificada" desaparece;
#   * o nome da personagem deixa de aparecer entre parênteses —
#     "Voz neutra, português de Portugal, tom neutro. (Jovem Boné)" passa a
#     "Voz feminina, português de Portugal, tom neutro." (o género é inferido
#     do nome/ID quando é inequívoco);
#   * o género fica gravado no elenco (`gender`), inferido da descrição, do
#     nome ou do ID. É o que impede uma "Voz neutra" — tom sem expressão — de
#     virar voz masculina para uma personagem feminina.
#
# Uso:
#   python tools/normalizar_vozes.py                    # análise mais recente
#   python tools/normalizar_vozes.py caminho.json       # análise específica
#   python tools/normalizar_vozes.py --todas            # todas as análises
#   python tools/normalizar_vozes.py --aplicar          # grava (com .json.bak)
#
# Âncoras de voz (o WAV de referência, gerado a partir da descrição):
#   python tools/normalizar_vozes.py --ancoras           # lista as desatualizadas
#   python tools/normalizar_vozes.py --ancoras --limpar  # remove-as
#
# Sem --aplicar/--limpar é só leitura: mostra o que mudaria.

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from config.settings import ANALYSIS_DIR, VOICES_DIR  # noqa: E402
from core.analysis_audit import latest_analysis_path  # noqa: E402
from core.analysis_cache import (  # noqa: E402
    load_analysis, update_analysis_characters,
)
from core.voice_profile import (  # noqa: E402
    NEUTRAL, character_gender, normalize_character_voices,
    normalize_gender_field, standardize_voice_description,
)
from tts.engine import (  # noqa: E402
    anchor_description_hash, anchor_name_character, anchor_name_hash,
    is_anchor_filename, quarantine_anchor_file,
)


def _setup_stdout() -> None:
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass


def _analyze(path: Path) -> tuple[list[tuple[str, str, str, str]], list[str], int]:
    """Devolve [(id, antes, depois, género), …], entradas sem género gravado
    e o total de personagens."""
    data = load_analysis(str(path))
    if not isinstance(data, dict):
        return [], [], 0
    characters = data.get("characters")
    if not isinstance(characters, dict):
        return [], [], 0

    changes: list[tuple[str, str, str, str]] = []
    missing_gender: list[str] = []
    for cid, cdata in characters.items():
        if not isinstance(cdata, dict):
            continue
        old = str(cdata.get("description", "") or "")
        gender = character_gender(cdata, str(cid))
        new = standardize_voice_description(
            old, name=str(cdata.get("name") or ""), cid=str(cid),
            gender=gender,
        )
        if new != old:
            changes.append((str(cid), old, new, gender))
        if (normalize_gender_field(cdata.get("gender")) != gender
                and gender != NEUTRAL):
            missing_gender.append(f"{cid} [{gender}]")
    return changes, missing_gender, len(characters)


def _stale_anchors(path: Path) -> tuple[list[tuple[str, str]], int, dict]:
    """Âncoras geradas para uma descrição diferente da atual.

    Devolve [(id, caminho da âncora), …], o total de âncoras referenciadas e o
    elenco da análise (para a limpeza não ter de reler o ficheiro).
    """
    data = load_analysis(str(path))
    characters = data.get("characters") if isinstance(data, dict) else None
    if not isinstance(characters, dict):
        return [], 0, {}

    stale: list[tuple[str, str]] = []
    total = 0
    for cid, cdata in characters.items():
        if not isinstance(cdata, dict):
            continue
        ref = str(cdata.get("ref_audio") or "")
        if not is_anchor_filename(ref):
            continue
        total += 1
        current = anchor_description_hash(str(cdata.get("description") or ""))
        if anchor_name_hash(ref) != current:
            stale.append((str(cid), ref))
    return stale, total, {"characters": characters, "data": data}


def _orphan_anchor_files(data: dict) -> list[Path]:
    """Âncoras do livro no disco que já não correspondem à descrição atual.

    A cópia persistente vive em ``voices/<namespace do livro>/``: são os
    ficheiros que ficam para trás quando uma âncora é regerada (ou quando as
    vozes foram normalizadas depois de as âncoras existirem) e que mantêm a
    voz antiga disponível.
    """
    characters = data.get("characters") if isinstance(data, dict) else None
    if not isinstance(characters, dict):
        return []
    namespace = str(data.get("book_hash") or "")[:16]
    if not namespace:
        return []

    expected = {
        str(cid): anchor_description_hash(str(cdata.get("description") or ""))
        for cid, cdata in characters.items() if isinstance(cdata, dict)
    }
    stale: list[Path] = []
    try:
        files = sorted((Path(VOICES_DIR) / namespace).glob("anchor_*.wav"))
    except OSError:
        return []
    for file in files:
        cid = anchor_name_character(file)
        if cid in expected and anchor_name_hash(file) != expected[cid]:
            stale.append(file)
    return stale


def _remove_stale_anchor(cid: str, ref: str) -> list[str]:
    """Tira de circulação a âncora antiga.

    A cópia do cache temporário é apagada; a cópia persistente em `voices/`
    é movida para `obsoletas/` (deixa de alimentar a voz antiga, mas fica
    recuperável à mão).
    """
    removed: list[str] = []
    name = Path(ref).name
    source = Path(ref)
    if source.is_file():
        try:
            source.unlink()
            removed.append(str(source))
        except OSError as exc:
            print(f"   ⚠️ Não foi possível remover {source}: {exc}", file=sys.stderr)
    try:
        persisted = sorted(Path(VOICES_DIR).glob(f"*/{name}"))
    except OSError:
        persisted = []
    for path in persisted:
        moved = quarantine_anchor_file(path)
        if moved:
            removed.append(moved)
    return removed


def _anchor_report(path: Path, limpar: bool) -> int:
    stale, total, loaded = _stale_anchors(path)
    print(f"\n=== {path.name} — âncoras de voz ({total} referenciada(s)) ===")

    orfas = _orphan_anchor_files(loaded.get("data") or {})
    if not stale and not orfas:
        if not total:
            print("   Nenhuma âncora de voz referenciada na análise.")
        print("   ✅ Todas as âncoras correspondem à descrição de voz atual.")
        return 0

    for cid, ref in stale:
        print(f"   🔁 {cid}: {Path(ref).name} (gerada para outra descrição)")
    for file in orfas:
        print(f"   🧹 {anchor_name_character(file)}: {file.name} "
              f"(cópia em {Path(VOICES_DIR).name}/ ancorada na voz antiga)")
    print(f"   → {len(stale)} referência(s) a limpar e {len(orfas)} ficheiro(s) obsoleto(s)."
          " A app regera as âncoras na próxima geração;"
          " usa --limpar para as remover já.")

    if not limpar:
        return 0

    removed: list[str] = []
    for cid, ref in stale:
        removed.extend(_remove_stale_anchor(cid, ref))
    for file in orfas:
        moved = quarantine_anchor_file(file)
        if moved:
            removed.append(moved)

    partes = [f"{len(removed)} ficheiro(s) fora de circulação (voices/ → obsoletas/)"]
    if stale:
        characters = loaded.get("characters") or {}
        for cid, _ref in stale:
            cdata = characters.get(cid)
            if isinstance(cdata, dict):
                cdata["ref_audio"] = None
                cdata["ref_text"] = None
        if not update_analysis_characters(
            str(path), characters,
            note=f"{len(stale)} âncora(s) de voz obsoleta(s) removida(s)",
        ):
            print(f"   ❌ Falha ao gravar {path.name}.", file=sys.stderr)
            return 1
        partes.append(f"análise atualizada ({path.name}.bak criado)")
    print("   🧹 " + "; ".join(partes) + ".")
    return 0


def _apply(path: Path, changes: int) -> bool:
    data = load_analysis(str(path))
    if not isinstance(data, dict):
        return False
    characters = data.get("characters")
    if not isinstance(characters, dict):
        return False
    # Reescreve as descrições e grava o campo `gender` (o mesmo caminho que a
    # app usa ao carregar uma análise, para os dois nunca divergirem).
    normalize_character_voices(characters)
    return update_analysis_characters(
        str(path), characters,
        note=f"{changes} descrição(ões) de voz normalizadas (PT-PT, género)",
    )


def _report(path: Path, changes, missing_gender, total: int, aplicar: bool) -> int:
    print(f"\n=== {path.name} ({total} personagens) ===")
    if not changes and not missing_gender:
        print("   Já está tudo normalizado — nada a alterar.")
        return 0

    for cid, old, new, gender in changes:
        print(f"   • {cid} [{gender}]")
        print(f"       antes : {old}")
        print(f"       depois: {new}")

    restantes = sum(1 for *_r, gender in changes if gender == NEUTRAL)
    if changes:
        print(f"   → {len(changes)} descrição(ões) a alterar"
              f"{f' ({restantes} sem género inferível)' if restantes else ''}.")
    if missing_gender:
        amostra = ", ".join(missing_gender[:12])
        if len(missing_gender) > 12:
            amostra += f", … (+{len(missing_gender) - 12})"
        print(f"   → {len(missing_gender)} entrada(s) passam a ter `gender` gravado"
              f" (sem mexer na descrição): {amostra}")

    if not aplicar:
        print("   (modo leitura: usa --aplicar para gravar)")
        return 0

    if _apply(path, len(changes)):
        print(f"   💾 Gravado em {path.name} (backup: {path.name}.bak).")
        return 0
    print(f"   ❌ Falha ao gravar {path.name}.", file=sys.stderr)
    return 1


def main(argv: list[str] | None = None) -> int:
    _setup_stdout()
    parser = argparse.ArgumentParser(
        description="Normaliza as descrições de voz (PT-PT) de uma análise."
    )
    parser.add_argument(
        "analysis", nargs="?",
        help="caminho do .analysis.json (por omissão: o mais recente em analyses/)",
    )
    parser.add_argument(
        "--todas", action="store_true",
        help="processa todas as análises de analyses/",
    )
    parser.add_argument(
        "--aplicar", action="store_true",
        help="grava as alterações (cria .json.bak); sem esta opção é só leitura",
    )
    parser.add_argument(
        "--ancoras", action="store_true",
        help="lista as âncoras de voz geradas para outra descrição (não normaliza)",
    )
    parser.add_argument(
        "--limpar", action="store_true",
        help="com --ancoras, remove as âncoras obsoletas e limpa o ref_audio",
    )
    args = parser.parse_args(argv)

    if args.todas:
        paths = sorted(Path(ANALYSIS_DIR).glob("*.analysis.json"))
    else:
        path = Path(args.analysis) if args.analysis else latest_analysis_path()
        paths = [Path(path)] if path else []

    if not paths:
        print("ERRO: nenhuma análise encontrada.", file=sys.stderr)
        return 2

    code = 0
    for path in paths:
        if not Path(path).is_file():
            print(f"ERRO: ficheiro inexistente: {path}", file=sys.stderr)
            code = 2
            continue
        if args.ancoras:
            code = max(code, _anchor_report(Path(path), args.limpar))
            continue
        changes, missing_gender, total = _analyze(Path(path))
        code = max(code, _report(Path(path), changes, missing_gender,
                                 total, args.aplicar))
    return code


if __name__ == "__main__":
    raise SystemExit(main())
