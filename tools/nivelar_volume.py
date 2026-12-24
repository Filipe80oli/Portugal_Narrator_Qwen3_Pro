#!/usr/bin/env python
# tools/nivelar_volume.py
# ─── Volume das vozes geradas: diagnóstico e nivelamento (EBU R128) ──────────
#
# As falas de um mesmo livro saem do motor com níveis muito diferentes: no
# mesmo capítulo há segmentos a ~-20 LUFS e outros a ~-13 LUFS, e cada voz
# (narrador, personagens, clonagens do XTTS) tem a sua "altura" média. O
# resultado é um audiolivro em que o volume tem de ser ajustado a cada troca de
# fala.
#
# Esta ferramenta faz duas coisas:
#   1. MEDE a loudness integrada de cada WAV já gerado e mostra a dispersão
#      por voz — o diagnóstico do "algumas vozes estão a sair baixas";
#   2. com --aplicar, nivela tudo para o mesmo alvo SEM regenerar nada (ganho
#      constante: a duração e a dinâmica interna de cada fala não mudam).
#
# A mesma função usada aqui (tts/loudness.py) é a que corre na geração, por
# isso o que fica nivelado à mão e o que sai da geração são o mesmo tipo de
# ficheiro — repetir --aplicar não acumula erro nenhum (o ganho fica abaixo da
# tolerância).
#
# Uso:
#   python tools/nivelar_volume.py                    # só mede (leitura)
#   python tools/nivelar_volume.py --aplicar          # nivela os segmentos
#   python tools/nivelar_volume.py --aplicar --ancoras  # inclui âncoras/referências
#   python tools/nivelar_volume.py --alvo -20 --aplicar  # outro alvo (LUFS)
#   python tools/nivelar_volume.py --pasta D:/outro/cache
#
# Notas:
#   * As cópias com efeitos de voz (`seg_00042_fx_telephone_*.wav`) e os
#     ficheiros de silêncio são ignorados: são artefactos derivados, refeitos a
#     partir do WAV base quando ele é mais recente.
#   * Os sidecars `.meta.json` não são tocados: o fingerprint do cache é do
#     texto/voz, não do volume, e a duração não muda.

from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from config.settings import TEMP_DIR, VOICES_DIR, TTS_TARGET_LUFS  # noqa: E402
from tts.loudness import (  # noqa: E402
    LevelResult, leveling_limits, measure_file, normalize_file,
    noisy_results, summarize_results,
    target_lufs_from_settings, loudness_enabled,
)


def _setup_stdout() -> None:
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass


def _load_settings() -> dict:
    """As definições do utilizador (alvo e interruptor), se existirem."""
    path = PROJECT_ROOT / "config" / "user_settings.json"
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def _voice_of(wav: Path) -> str:
    """
    Rótulo da voz para agrupar no relatório.

    O sidecar do segmento guarda a chave de voz usada no cache
    (`<motor>|<modo>|<personagem>|<voz>|<emoção>|<pace>|<velocidade>`); o
    terceiro campo é a personagem, que é o que interessa para responder a
    "quais vozes estão baixas". Sem sidecar (cache histórico) agrupa por pasta.
    """
    meta = wav.with_suffix(".meta.json")
    if meta.is_file():
        try:
            data = json.loads(meta.read_text(encoding="utf-8"))
            key = str(data.get("voice_key") or "")
            parts = key.split("|")
            if len(parts) >= 3 and parts[2]:
                return parts[2]
        except Exception:
            pass
    return f"({wav.parent.name})"


def _collect(root: Path, include_anchors: bool) -> list[Path]:
    """WAVs de voz a considerar, sem as cópias com efeito nem o silêncio."""
    if not root.is_dir():
        return []
    found: list[Path] = []
    for path in sorted(root.rglob("*.wav")):
        name = path.name
        if name.startswith("_") or "_fx_" in name:
            continue
        if name.startswith("seg_") or name.startswith("pause_"):
            if name.startswith("pause_"):
                continue
            found.append(path)
            continue
        if include_anchors and (name.startswith("anchor_")
                                or name.startswith("ref_")):
            found.append(path)
    return found


def _measure_all(paths: list[Path]) -> list[tuple[Path, float | None, float, float]]:
    results = []
    for path in paths:
        try:
            lufs, peak, floor, _duration = measure_file(path)
        except Exception as exc:
            print(f"   ⚠️ {path.name}: {exc}", file=sys.stderr)
            continue
        results.append((path, lufs, peak, floor))
    return results


def _report(measured: list[tuple[Path, float | None, float, float]],
            target: float) -> None:
    """Dispersão global e por voz — o retrato do problema."""
    usable = [(p, l, f) for p, l, _k, f in measured if l is not None]
    silent = len(measured) - len(usable)
    if not usable:
        print("   (nenhum ficheiro com sinal para medir)")
        if silent:
            print(f"   {silent} ficheiro(s) sem sinal.")
        return

    loudness = [l for _p, l, _f in usable]
    pelo = statistics.median(loudness)
    print(f"   {len(usable)} ficheiro(s) medidos"
          f"{f' (+{silent} sem sinal)' if silent else ''}")
    print(f"   Dispersão global: {min(loudness):.1f} a {max(loudness):.1f} LUFS "
          f"(mediana {pelo:.1f}; amplitude {max(loudness) - min(loudness):.1f} LU)")
    abaixo = sum(1 for l in loudness if l < target - 1.0)
    acima = sum(1 for l in loudness if l > target + 1.0)
    print(f"   Face ao alvo de {target:.1f} LUFS: {abaixo} baixo(s), "
          f"{acima} alto(s), {len(loudness) - abaixo - acima} perto do alvo")

    floors = [f for _p, _l, f in usable if f != float("-inf")]
    if floors:
        linha = (f"   Ruído de fundo: {min(floors):.1f} a "
                 f"{max(floors):.1f} dBFS")
        teto = target - 30.0
        acima = sum(1 for f in floors if f > teto)
        if acima:
            linha += (f" — {acima} acima de {teto:.1f} dBFS: audível "
                      "debaixo da fala, vale a pena regenerar")
        print(linha)

    groups: dict[str, list[float]] = {}
    for path, value, _peak, _floor in measured:
        if value is None:
            continue
        groups.setdefault(_voice_of(path), []).append(value)

    print("   Por voz:")
    for key, values in sorted(groups.items(),
                              key=lambda kv: statistics.median(kv[1])):
        marca = "  ⚠️" if statistics.median(values) < target - 1.5 else ""
        print(f"     {key:28s} {len(values):5d} ficheiro(s)  "
              f"mediana {statistics.median(values):6.1f} LUFS  "
              f"({min(values):.1f} a {max(values):.1f}){marca}")


def _apply(measured: list[tuple[Path, float | None, float, float]],
           target: float) -> list[LevelResult]:
    results: list[LevelResult] = []
    for index, (path, _lufs, _peak, _floor) in enumerate(measured, start=1):
        result = normalize_file(path, target_lufs=target)
        results.append(result)
        if result.applied and abs(result.gain_db) >= 1.0:
            limits = leveling_limits(result, target_lufs=target)
            note = f"  ⚠️ {', '.join(limits)}" if limits else ""
            print(f"   [{index}/{len(measured)}] {path.name}: "
                  f"{result.measured_lufs:.1f} → "
                  f"{result.measured_lufs + result.gain_db:.1f} LUFS "
                  f"({result.gain_db:+.1f} dB){note}")
    return results


def main(argv: list[str] | None = None) -> int:
    _setup_stdout()
    settings = _load_settings()

    parser = argparse.ArgumentParser(
        description="Mede e nivela o volume das vozes geradas (EBU R128)."
    )
    parser.add_argument(
        "--pasta", action="append", default=None,
        help="raiz a varrer (por omissão: temp_audio_chunks e voices)",
    )
    parser.add_argument(
        "--alvo", type=float, default=None,
        help=f"alvo em LUFS (por omissão: definição do utilizador; "
             f"config = {TTS_TARGET_LUFS})",
    )
    parser.add_argument(
        "--ancoras", action="store_true",
        help="inclui as âncoras/vozes de referência (anchor_*.wav, ref_*.wav)",
    )
    parser.add_argument(
        "--aplicar", action="store_true",
        help="escreve a nivelação; sem esta opção é só medição",
    )
    args = parser.parse_args(argv)

    target = float(args.alvo) if args.alvo is not None else \
        target_lufs_from_settings(settings)

    roots = [Path(p) for p in (args.pasta or [])] or \
        [Path(TEMP_DIR), Path(VOICES_DIR)]
    roots = [root for root in roots if root.is_dir()]
    if not roots:
        print("ERRO: nenhuma pasta de áudio encontrada.", file=sys.stderr)
        return 2

    print("🔊 Nivelamento de volume das vozes (EBU R128)")
    print(f"   Alvo: {target:.1f} LUFS"
          f"{'  (nivelamento da geração está desligado nas definições)' if not loudness_enabled(settings) else ''}")
    for root in roots:
        print(f"   Pasta: {root}")

    paths = []
    for root in roots:
        paths.extend(_collect(root, args.ancoras))
    # Sem duplicados quando `voices/` e o temporário partilham ficheiros.
    unique = sorted({p.resolve(): p for p in paths}.values())
    if not unique:
        print("   (nenhum ficheiro de voz encontrado)")
        return 1

    print("\n📏 Medição")
    measured = _measure_all(unique)
    _report(measured, target)

    if not args.aplicar:
        print("\n(modo leitura: usa --aplicar para nivelar)")
        return 0

    print("\n🔧 A nivelar")
    results = _apply(measured, target)
    print("\n" + summarize_results(results))

    noisy = noisy_results(results, target_lufs=target)
    if noisy:
        print(f"\n⚠️ {len(noisy)} segmento(s) com ruído de fundo audível "
              "depois do ganho (o volume já está certo; a correção é "
              "regenerar):")
        for result in sorted(noisy, key=lambda r: r.floor_db or 0.0)[:15]:
            print(f"   {Path(result.path).name}: fundo "
                  f"{result.floor_db:.1f} dBFS ({result.measured_lufs:.1f} LUFS)")

    # Prova do resultado: medir de novo TUDO o que foi escrito (é barato:
    # ~15 ms por ficheiro) e mostrar a dispersão final por voz.
    changed = [r.path for r in results if r.applied]
    if changed:
        print("\n✅ Verificação (medição depois da nivelação)")
        again = _measure_all([Path(p) for p in changed])
        _report(again, target)
    else:
        print("\n✅ Nada a corrigir: já estava tudo no alvo.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
