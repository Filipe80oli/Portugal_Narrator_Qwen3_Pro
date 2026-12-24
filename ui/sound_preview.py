# ui/sound_preview.py
# ─── Rótulos dos instantes dos efeitos sonoros (partilhado Qt/Tk) ─────────────
#
# O controlador (`AudiobookController.sound_cue_instant`) devolve o instante em
# que um cue cai na narração; aqui só se escolhe como o mostrar. As duas GUIs
# usam estas funções para que o painel diga exatamente o mesmo nos dois
# front-ends — e para que "≈" signifique sempre a mesma coisa: instante
# aproximado porque há segmentos por gerar antes deste.

from __future__ import annotations

import math

# Cor do rótulo quando o instante é exato / aproximado (Qt usa em setStyleSheet).
EXACT_COLOR = "#f0b25a"
APPROX_COLOR = "#c98b4b"


def format_clock(seconds: float) -> str:
    """Segundos → "mm:ss,d" (ou "h:mm:ss,d" a partir de uma hora)."""
    try:
        value = float(seconds)
    except (TypeError, ValueError):
        value = 0.0
    if not math.isfinite(value) or value < 0:
        value = 0.0
    total = int(value)
    tenths = int(round((value - total) * 10))
    if tenths >= 10:          # arredondamento a subir de segundo
        total += 1
        tenths = 0
    hours, remainder = divmod(total, 3600)
    minutes, secs = divmod(remainder, 60)
    if hours:
        return f"{hours}:{minutes:02d}:{secs:02d},{tenths}"
    return f"{minutes:02d}:{secs:02d},{tenths}"


def instant_label(info: dict | None) -> str:
    """Rótulo curto do instante: "→ 12:04,5" ou "→ ≈ 12:04,5" (estimado)."""
    if not info:
        return "→ —"
    clock = format_clock(info.get("start", 0.0))
    return f"→ ≈ {clock}" if not info.get("exact", True) else f"→ {clock}"


def instant_color(info: dict | None) -> str:
    """Cor do rótulo consoante a precisão do instante."""
    if not info or not info.get("exact", True):
        return APPROX_COLOR
    return EXACT_COLOR


def _seconds_text(value) -> str:
    """Segundos com vírgula decimal (convenção portuguesa)."""
    try:
        return f"{float(value):.1f}".replace(".", ",") + " s"
    except (TypeError, ValueError):
        return "? s"


def instant_tooltip(info: dict | None) -> str:
    """Explicação do rótulo, para o tooltip (Qt) / texto de ajuda."""
    if not info:
        return ("Este segmento ainda não entrou na narração "
                "(sem fala gerada ou sem pausa).")

    start = format_clock(info.get("start", 0.0))
    duration = _seconds_text(info.get("duration", 0.0))
    position = str(info.get("position", "during"))
    in_voice = float(info.get("in_voice", 0.0) or 0.0)
    speed = float(info.get("speed", 1.0) or 1.0)

    lines = [f"Começa aos {start} da narração e dura {duration}."]
    if position == "before":
        lines.append("Toca antes da fala (acaba quando a voz começa).")
    elif position == "after":
        lines.append("Toca depois da fala (entra quando a voz acaba).")
    elif abs(in_voice) >= 0.05:
        when = "depois" if in_voice > 0 else "antes"
        offset_text = f"{abs(in_voice):.1f}".replace(".", ",")
        lines.append(f"Offset: {offset_text} s {when} do início da fala.")
    else:
        lines.append("Offset: começa com a fala do segmento.")
    if info.get("loop"):
        lines.append("O ficheiro repete-se para encher toda a janela.")
    if abs(speed - 1.0) > 0.005:
        speed_text = f"{speed:.2f}".replace(".", ",")
        lines.append(f"Já com a velocidade global {speed_text}x aplicada.")
    if not info.get("exact", True):
        lines.append(
            "Instante aproximado: ainda há segmentos por gerar antes deste, "
            "por isso a posição final pode variar."
        )
    return "\n".join(lines)


def preview_summary(context: dict | None) -> str:
    """Linha de resumo do painel: tempo total e precisão dos instantes."""
    if not context:
        return ""
    total = format_clock(context.get("total_seconds", 0.0))
    measured = int(context.get("measured", 0) or 0)
    estimated = int(context.get("estimated", 0) or 0)
    text = f"Narração estimada: {total}"
    if measured and not estimated:
        text += " (durações reais)"
    elif measured:
        text += (f" — {measured} com duração real, "
                 f"{estimated} por gerar (aproximado)")
    elif estimated:
        text += " (estimativa de leitura: ainda nada gerado)"
    return text
