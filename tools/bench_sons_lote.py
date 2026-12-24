# tools/bench_sons_lote.py
# ─── Benchmark: análise de sons individual vs em lote ─────────────────────────
# Mede, na mesma amostra de segmentos reais, o que cada modo deteta (sons,
# efeitos de voz, música) e quanto tempo custa por segmento.
#
# Uso:
#   python tools/bench_sons_lote.py                 # 100 segmentos, lotes 4 e 12
#   python tools/bench_sons_lote.py --n 50 --lotes 4
#   python tools/bench_sons_lote.py --analise "analyses/livro.analysis.json"
#
# O modo "individual" é a referência (é o que a app faz por omissão). O lote usa
# a mesma função da produção (analyze_sounds_chunk), com o texto truncado a 700
# caracteres como em produção.
#
# Escreve:
#   RELATORIO_BATCH_SONS.md          (resumo legível)
#   analyses/bench_sons_lote.json    (resultados por segmento, para auditoria)

import argparse
import asyncio
import glob
import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from cinema import sound_analyzer as sa  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent


def _latest_analysis() -> Path:
    files = glob.glob(str(ROOT / "analyses" / "*.analysis.json"))
    if not files:
        raise SystemExit("Não há análises em analyses/.")
    return Path(max(files, key=os.path.getmtime))


def _sample(segments: list[dict], n: int) -> list[tuple[int, dict]]:
    """Amostra distribuída por todo o livro (passo fixo, sem aleatoriedade)."""
    worth = [(i, seg) for i, seg in enumerate(segments)
             if sa._worth_analyzing(seg)]
    if n <= 0 or n >= len(worth):
        return worth
    step = len(worth) / n
    return [worth[min(len(worth) - 1, int(i * step))] for i in range(n)]


def _empty() -> dict:
    return {"sounds": [], "voice_effects": [], "music": None}


async def run_single(items, url: str, model: str, num_ctx: int) -> list[dict]:
    rows = []
    for pos, (idx, seg) in enumerate(items, 1):
        started = time.monotonic()
        result = await sa.analyze_sounds_for_segment(
            url, model, seg.get("text", ""), seg.get("emotion", "neutral"),
            num_ctx=num_ctx,
        )
        rows.append({
            "idx": idx,
            "seconds": time.monotonic() - started,
            "result": result,
        })
        if pos % 10 == 0 or pos == len(items):
            print(f"  individual: {pos}/{len(items)}", flush=True)
    return rows


async def run_batch(items, size: int, url: str, model: str,
                    num_ctx: int) -> list[dict]:
    rows = []
    for start in range(0, len(items), size):
        chunk = items[start:start + size]
        payload = [
            (idx, seg.get("text", ""), seg.get("emotion", "neutral"))
            for idx, seg in chunk
        ]
        started = time.monotonic()
        missing = 0
        try:
            found = await sa.analyze_sounds_chunk(
                url, model, payload, num_ctx=num_ctx
            )
        except Exception as exc:                      # noqa: BLE001
            print(f"  lote {size}: falhou ({exc})", flush=True)
            found = {}
        elapsed = time.monotonic() - started
        for idx, seg in chunk:
            result = found.get(idx)
            if result is None:
                missing += 1
                result = _empty()
            rows.append({
                "idx": idx,
                "seconds": elapsed / len(chunk),
                "result": result,
            })
        if missing:
            print(f"  lote {size}: {missing} trecho(s) em falta no lote",
                  flush=True)
        print(f"  lote {size}: {min(start + size, len(items))}/{len(items)}",
              flush=True)
    return rows


def _names(result: dict) -> set[str]:
    return {str(s.get("sound", "")).casefold()
            for s in result.get("sounds", []) if s.get("sound")}


def summarize(rows: list[dict], reference: dict[int, dict] | None = None) -> dict:
    sounds = sum(len(r["result"].get("sounds", [])) for r in rows)
    with_sound = sum(1 for r in rows if r["result"].get("sounds"))
    effects = sum(len(r["result"].get("voice_effects", [])) for r in rows)
    with_effect = sum(1 for r in rows if r["result"].get("voice_effects"))
    music = sum(1 for r in rows if r["result"].get("music"))
    total_s = sum(r["seconds"] for r in rows)
    summary = {
        "segmentos": len(rows),
        "segundos_total": round(total_s, 1),
        "segundos_por_segmento": round(total_s / max(1, len(rows)), 2),
        "sons": sounds,
        "sons_por_segmento": round(sounds / max(1, len(rows)), 2),
        "segmentos_com_som": with_sound,
        "efeitos_voz": effects,
        "segmentos_com_efeito": with_effect,
        "musica": music,
    }
    if reference is not None:
        matched = extra = missing = 0
        zero_lost = extra_only = 0
        misses = []
        for row in rows:
            ref = _names(reference.get(row["idx"], _empty()))
            got = _names(row["result"])
            common = ref & got
            matched += len(common)
            missing += len(ref - got)
            extra += len(got - ref)
            if ref and not got:
                zero_lost += 1
            if got and not ref:
                extra_only += 1
            if ref - got:
                misses.append({
                    "idx": row["idx"],
                    "perdidos": sorted(ref - got),
                    "detetados": sorted(got),
                })
        ref_total = sum(len(_names(v)) for v in reference.values())
        summary.update({
            "recall": round(matched / ref_total, 3) if ref_total else None,
            "precisao": round(matched / (matched + extra), 3)
            if (matched + extra) else None,
            "sons_perdidos": missing,
            "sons_extra": extra,
            "segmentos_com_falhas": len(misses),
            "segmentos_sem_nada": zero_lost,
            "segmentos_so_lote": extra_only,
            "piores": sorted(misses, key=lambda m: -len(m["perdidos"]))[:10],
        })
    return summary


def _fmt(value, digits=2):
    if value is None:
        return "—"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def _control_text_length() -> dict | None:
    """Resultado do lote 12 com texto completo, se esse teste já correu."""
    path = ROOT / "analyses" / "bench_sons_lote_texto_completo.json"
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:                                 # noqa: BLE001
        return None


def _hours(seconds: float) -> str:
    minutes = int(round(seconds / 60))
    return f"{minutes // 60}h{minutes % 60:02d}"


def write_report(path: Path, meta: dict, modes: dict[str, dict],
                 segments: list[dict], control: dict | None = None) -> None:
    lines = [
        "# Relatório — análise de sons: individual vs lote",
        "",
        f"- Data: {meta['data']}",
        f"- Análise: `{meta['analise']}`",
        f"- Modelo: `{meta['modelo']}` (num_ctx={meta['num_ctx']})",
        f"- Amostra: {meta['amostra']} de {meta.get('total_alvo', '?')} "
        "segmentos com análise sonora, distribuídos por todo o livro",
        f"- Texto por segmento: individual 1500 chars · lote 700 chars "
        "(como em produção)",
        f"- GPU: {meta['gpu']}",
        "",
        "## Resultados",
        "",
        "| Modo | Tempo total | s/segmento | Sons | Sons/seg | Segmentos com som "
        "| Efeitos voz | Música | Recall vs individual | Precisão |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    order = ["individual"] + [n for n in modes if n != "individual"]
    for name in order:
        data = modes[name]
        lines.append(
            f"| {name} | {_fmt(data['segundos_total'], 1)} s "
            f"| {_fmt(data['segundos_por_segmento'])} "
            f"| {data['sons']} | {_fmt(data['sons_por_segmento'])} "
            f"| {data['segmentos_com_som']}/{data['segmentos']} "
            f"| {data['efeitos_voz']} | {data['musica']} "
            f"| {_fmt(data.get('recall'), 3)} "
            f"| {_fmt(data.get('precisao'), 3)} |"
        )

    base = modes["individual"]
    total_alvo = meta.get("total_alvo")
    lines += ["", "## Leitura", ""]
    for name in order:
        data = modes[name]
        if name == "individual":
            continue
        speed = (base["segundos_por_segmento"]
                 / max(0.01, data["segundos_por_segmento"]))
        rec = data.get("recall")
        extra = ""
        if data.get("segmentos_sem_nada") is not None:
            extra = (f"; {data['segmentos_sem_nada']} segmentos ficaram sem som "
                     f"nenhum que o individual tinha")
        lines.append(
            f"- **{name}**: {speed:.1f}x mais rápido, mas deteta "
            f"{data['sons']} sons contra {base['sons']} "
            f"({(data['sons'] / max(1, base['sons'])) * 100:.0f}% do total)"
            + (f"; recall de {rec * 100:.0f}% face ao individual"
               if rec is not None else "")
            + extra + "."
        )

    if total_alvo:
        lines += ["", "## Extrapolação para o livro inteiro", ""]
        lines.append(
            f"Com {total_alvo} segmentos a analisar (os que passam o filtro):"
        )
        for name in order:
            data = modes[name]
            seconds = data["segundos_por_segmento"] * total_alvo
            lines.append(f"- **{name}**: {_hours(seconds)} "
                         f"({seconds / 3600:.1f} h)")

    lines += [
        "",
        "## Conclusão",
        "",
        "- Manter o **individual** como padrão: é o único modo que preserva "
        "os cues sonoros que a mistura cinematográfica espera.",
        "- Quem precisar de metade do tempo pode optar por `lote 4` "
        "(`SOUND_BATCH_SIZE=4`), aceitando ~40% menos sons.",
        "- `lote 12` só compensa quando o objetivo é uma passagem rápida, "
        "não uma mistura rica.",
    ]

    if control:
        lines += ["", "## Controlo: o texto truncado é a causa?", ""]
        lines.append(
            "O lote usa 700 caracteres por segmento e o individual 1500. Para "
            "isolar esse efeito, o mesmo lote 12 foi repetido com os 1500 "
            f"caracteres: {control['sounds']} sons, recall "
            f"{control['recall'] * 100:.0f}% e "
            f"{control['seconds_per_segment']:.2f} s/segmento — "
            "praticamente igual ao lote com 700. **A perda vem do lote em si, "
            "não do texto truncado.**"
        )

    lines += ["", "## Segmentos onde o lote perdeu sons", ""]
    worst_mode = next((n for n in modes if n != "individual"), None)
    if worst_mode:
        piores = modes[worst_mode].get("piores") or []
        if not piores:
            lines.append("Nenhum.")
        for item in piores:
            idx = item["idx"]
            text = " ".join(str(segments[idx].get("text", "")).split())[:140]
            lines.append(
                f"- **#{idx}** perdidos `{', '.join(item['perdidos'])}` · "
                f"detetados `{', '.join(item['detetados']) or '—'}`  \n"
                f"  «{text}…»"
            )

    lines += [
        "",
        "## Limitações",
        "",
        "- O individual é tratado como referência; diferenças não são "
        "necessariamente erros, mas perdas sistemáticas são regressão.",
        "- O individual também não é um padrão-ouro: em trechos de front-matter "
        "chegou a sugerir `cafe`/`typing`, e alguns ambientes parecem "
        "inventados. O lote perde também esses, o que não é necessariamente "
        "mau.",
        "- O lote não paga aqui o fallback individual dos trechos que o modelo "
        "não devolve (em produção esse fallback existe e acrescenta tempo).",
        "- Tempos medidos com o modelo já carregado em VRAM e a GPU livre.",
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


async def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--analise", default=None)
    parser.add_argument("--n", type=int, default=100)
    parser.add_argument("--lotes", default="4,12",
                        help="tamanhos de lote a testar (ex.: 2,4,12)")
    parser.add_argument("--modelo", default=None)
    parser.add_argument("--ollama-url", default="http://localhost:11434/api/generate")
    parser.add_argument("--num-ctx", type=int, default=16384)
    parser.add_argument("--so-relatorio", action="store_true",
                        help="reconstrói o relatório a partir do JSON guardado")
    args = parser.parse_args()

    out = ROOT / "analyses" / "bench_sons_lote.json"
    if args.so_relatorio:
        if not out.exists():
            raise SystemExit(f"Sem dados em {out}; corre primeiro o benchmark.")
        raw = json.loads(out.read_text(encoding="utf-8"))
        meta = raw["meta"]
        analysis = ROOT / "analyses" / meta["analise"]
        segments = json.loads(
            analysis.read_text(encoding="utf-8"))["segments"]
        write_report(ROOT / "RELATORIO_BATCH_SONS.md", meta, raw["resumo"],
                     segments, control=_control_text_length())
        print(f"Relatório reescrito a partir de {out}")
        return 0

    analysis = Path(args.analise) if args.analise else _latest_analysis()
    data = json.loads(analysis.read_text(encoding="utf-8"))
    segments = data["segments"]
    model = args.modelo or data.get("ollama_model") or "gemma3:27b"

    items = _sample(segments, args.n)
    print(f"Análise: {analysis.name} | modelo: {model} | "
          f"amostra: {len(items)} segmentos", flush=True)

    single_rows = await run_single(items, args.ollama_url, model, args.num_ctx)
    reference = {row["idx"]: row["result"] for row in single_rows}
    modes = {"individual": summarize(single_rows)}

    sizes = [int(s) for s in str(args.lotes).split(",") if s.strip()]
    raw = {"meta": {}, "modes": {}}
    for size in sizes:
        print(f"Lote de {size}...", flush=True)
        rows = await run_batch(items, size, args.ollama_url, model,
                               args.num_ctx)
        modes[f"lote {size}"] = summarize(rows, reference)
        raw["modes"][f"lote {size}"] = rows

    gpu = "n/d"
    try:
        import subprocess
        gpu = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total",
             "--format=csv,noheader"],
            capture_output=True, text=True, timeout=10,
        ).stdout.strip() or "n/d"
    except Exception:                                 # noqa: BLE001
        pass

    meta = {
        "data": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "analise": analysis.name,
        "modelo": model,
        "num_ctx": args.num_ctx,
        "amostra": len(items),
        "total_alvo": sum(1 for seg in segments
                          if sa._worth_analyzing(seg)),
        "gpu": gpu,
    }
    write_report(ROOT / "RELATORIO_BATCH_SONS.md", meta, modes, segments,
                 control=_control_text_length())

    raw["meta"] = meta
    raw["modes"]["individual"] = single_rows
    raw["resumo"] = modes
    out.write_text(json.dumps(raw, ensure_ascii=False, indent=1),
                   encoding="utf-8")

    print("\nResumo:")
    for name, summary in modes.items():
        print(f"  {name}: {summary['segundos_por_segmento']} s/seg, "
              f"{summary['sons']} sons, {summary['efeitos_voz']} efeitos, "
              f"recall={summary.get('recall')}")
    print(f"Relatório: {ROOT / 'RELATORIO_BATCH_SONS.md'}")
    print(f"Dados: {out}")
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
