#!/usr/bin/env python
# tools/verificar_vozes.py
# ─── Encontra os segmentos que saíram com a voz errada ────────────────────────
#
# O Qwen3-TTS em modo x-vector às vezes gera outro falante (ver
# `tts/voice_guard.py`). A chave do cache só guarda o texto e a voz *pedida*,
# por isso o áudio com a voz trocada fica em cache e a app nunca o refaz: o
# livro sai com vozes a saltar entre segmentos. Esta ferramenta compara a
# altura (F0) de cada segmento com a da voz que lhe foi atribuída e mostra (ou
# retira do cache) os que não batem.
#
# Uso:
#   python tools/verificar_vozes.py                  # livro mais recente
#   python tools/verificar_vozes.py --pasta temp_audio_chunks/book_xxxxxxxx
#   python tools/verificar_vozes.py --apagar         # move os maus para rejeitados/
#   python tools/verificar_vozes.py --tolerancia 5   # mais rigoroso
#
# Sem `--apagar` é só leitura. Com `--apagar`, os WAVs (e os sidecars) saem do
# cache para `rejeitados/`; a geração seguinte da app refá-los — agora com a
# verificação de voz a repetir quando o falante volta a sair trocado.

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from config import settings  # noqa: E402
from tts import voice_bank, voice_guard  # noqa: E402


def _setup_stdout() -> None:
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass


def _pastas_de_livro() -> list[Path]:
    raiz = Path(settings.TEMP_DIR)
    if not raiz.is_dir():
        return []
    return sorted(
        (p for p in raiz.glob("book_*") if p.is_dir()),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )


def _ancora_da_personagem(pasta: Path, cid: str) -> Path | None:
    """Âncora da personagem (``anchor_<cid>_<hash>.wav``), se existir."""
    candidatos = sorted(pasta.glob(f"anchor_{cid}_*.wav"))
    return candidatos[0] if candidatos else None


def _referencia_esperada(pasta: Path, meta: dict,
                         banco: dict[str, dict]) -> tuple[float, str]:
    """(F0 esperado, descrição da voz) para um segmento, pelo sidecar.

    A chave do cache é o registo mais fiel do que foi pedido: tem o ID da
    personagem e a voz do banco. É por ela que o lado certo se decide — o
    índice do segmento não serve, porque a lista de segmentos da app pode ter
    mais divisões do que a análise gravada.
    """
    partes = str(meta.get("voice_key") or "").split("|")
    cid = partes[2] if len(partes) > 2 else ""
    voz = next((p.split(":", 1)[1] for p in partes if p.startswith("banco:")), "")
    if voz:
        entrada = banco.get(voz)
        if entrada and entrada.get("f0_hz"):
            return float(entrada["f0_hz"]), f"{cid} · banco:{voz}"
    ancora = _ancora_da_personagem(pasta, cid) if cid else None
    if ancora is not None:
        f0 = voice_guard.f0_do_ficheiro(ancora)
        if f0:
            return f0, f"{cid} · {ancora.name}"
    return 0.0, ""


def analisar_pasta(pasta: Path, tolerancia: float = voice_guard.TOLERANCIA_SEMITONS,
                   banco: dict[str, dict] | None = None) -> list[dict]:
    """Segmentos do cache cuja voz não confere com a que foi pedida.

    Devolve uma lista de dicionários com o índice, a voz esperada, as alturas
    e o desvio. Segmentos sem referência mensurável ficam de fora: não há como
    saber se estão certos.
    """
    if banco is None:
        banco = {str(v.get("id")): v for v in voice_bank.vozes()}
    problemas: list[dict] = []
    for meta_path in sorted(pasta.glob("seg_*.meta.json")):
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except Exception:                                    # noqa: BLE001
            continue
        try:
            indice = int(meta_path.name.split("_")[1].split(".")[0])
        except (IndexError, ValueError):
            continue
        wav = meta_path.with_name(meta_path.name.replace(".meta.json", ".wav"))
        if not wav.is_file():
            continue
        f0_esperado, descricao = _referencia_esperada(pasta, meta, banco)
        if not f0_esperado:
            continue
        f0 = voice_guard.f0_do_ficheiro(wav)
        if not f0:
            continue
        if not voice_guard.registo_compativel(f0, f0_esperado, tolerancia):
            problemas.append({
                "indice": indice,
                "wav": wav,
                "meta": meta_path,
                "voz": descricao,
                "f0": f0,
                "f0_esperado": f0_esperado,
                "semitons": voice_guard.desvio_semitons(f0, f0_esperado),
                "marcado": bool(meta.get("voice_check")),
            })
    return problemas


def mover_para_rejeitados(problemas: list[dict], pasta: Path) -> int:
    """Tira do cache os segmentos maus, para a app os regenerar."""
    destino = pasta / "rejeitados"
    movidos = 0
    for problema in problemas:
        destino.mkdir(parents=True, exist_ok=True)
        try:
            shutil.move(str(problema["wav"]), str(destino / problema["wav"].name))
            problema["meta"].unlink(missing_ok=True)
            movidos += 1
        except OSError as exc:
            print(f"AVISO: não foi possível mover {problema['wav'].name}: {exc}",
                  file=sys.stderr)
    return movidos


def main(argv: list[str] | None = None) -> int:
    _setup_stdout()
    parser = argparse.ArgumentParser(
        description="Verifica se cada segmento saiu com a voz que lhe foi pedida.",
    )
    parser.add_argument(
        "--pasta", default="",
        help="pasta do cache do livro (por omissão: a mais recente)",
    )
    parser.add_argument(
        "--tolerancia", type=float, default=voice_guard.TOLERANCIA_SEMITONS,
        help=("desvio máximo em semitons "
              f"(por omissão: {voice_guard.TOLERANCIA_SEMITONS:g})"),
    )
    parser.add_argument(
        "--apagar", action="store_true",
        help="move os segmentos errados para rejeitados/ (a app refá-los)",
    )
    parser.add_argument(
        "--top", type=int, default=20,
        help="quantos casos mostrar (por omissão: 20)",
    )
    args = parser.parse_args(argv)

    if args.pasta:
        pasta = Path(args.pasta)
    else:
        pastas = _pastas_de_livro()
        if not pastas:
            print(f"ERRO: nenhuma pasta book_* em {settings.TEMP_DIR}",
                  file=sys.stderr)
            return 2
        pasta = pastas[0]
    if not pasta.is_dir():
        print(f"ERRO: pasta inexistente: {pasta}", file=sys.stderr)
        return 2

    banco = {str(v.get("id")): v for v in voice_bank.vozes()}
    if not banco:
        print(f"AVISO: banco de vozes vazio ({voice_bank.bank_dir()}); "
              "só as âncoras em disco podem servir de referência.",
              file=sys.stderr)

    problemas = analisar_pasta(pasta, args.tolerancia, banco)
    total = len(list(pasta.glob("seg_*.meta.json")))
    print(f"Cache: {pasta}")
    print(f"Segmentos: {total} · com voz fora do registo: {len(problemas)} "
          f"(tolerância {args.tolerancia:g} semitons)")

    if problemas:
        marcados = sum(1 for p in problemas if p["marcado"])
        if marcados:
            print(f"  ({marcados} já marcados pela geração — `voice_check`)")
        print(f"\nPrimeiros {min(args.top, len(problemas))}:")
        for p in problemas[:args.top]:
            print(f"  seg {p['indice']:>5}  {p['voz']:<42} "
                  f"{p['f0']:>6.1f} Hz (esperado {p['f0_esperado']:.1f}) "
                  f"— {p['semitons']:.1f} st")
        if args.apagar:
            movidos = mover_para_rejeitados(problemas, pasta)
            print(f"\n{movidos} segmento(s) movidos para {pasta / 'rejeitados'}.")
            print("A próxima geração da app refá-los com a verificação de voz.")
        else:
            print("\nSó leitura. Para os retirar do cache e voltar a gerar: "
                  "--apagar")
        return 1

    print("Todas as vozes conferem com a referência.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
