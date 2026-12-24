# ui/sound_panel.py
# ─── Painel de eventos sonoros para o modo Cinema ─────────────────────────────

import logging

import customtkinter as ctk

from cinema.timeline import (
    SFX_OFFSET_MAX_S, set_sfx_offset, sfx_duration_seconds, sfx_offset_seconds,
)
from cinema.voice_effects import effect_label
from ui.sound_preview import (
    instant_color, instant_label, preview_summary,
)

logger = logging.getLogger(__name__)


def _offset_text(seconds: float) -> str:
    """Offset em segundos com vírgula decimal (campo editável)."""
    return f"{float(seconds):.1f}".replace(".", ",")


def _parse_offset(text: str, fallback: float = 0.0) -> float:
    """Lê o campo de offset: aceita "3,4" e "3.4"; vazio/inválido usa o anterior."""
    raw = str(text or "").strip().replace(",", ".")
    if not raw:
        return max(0.0, min(float(fallback or 0.0), SFX_OFFSET_MAX_S))
    try:
        value = float(raw)
    except ValueError:
        return max(0.0, min(float(fallback or 0.0), SFX_OFFSET_MAX_S))
    return max(0.0, min(value, SFX_OFFSET_MAX_S))


def _cue_info(app, seg_idx: int, ev: dict, name: str, position: str,
              offset_s: float, context: dict | None) -> dict | None:
    """Instante do cue segundo o controlador (mesma regra do exportador)."""
    try:
        return app.sound_cue_instant(
            seg_idx, name=name, duration=sfx_duration_seconds(ev),
            position=position, offset_s=offset_s, context=context,
        )
    except Exception as exc:
        logger.debug("Instante indisponível no painel Tk: %s", exc)
        return None


def display_sound_events(app, sound_events_per_segment: list):
    """
    Renderiza no painel de sons todos os eventos detetados.
    sound_events_per_segment: lista paralela a app.segments com dicts {sounds, music}.
    """
    # Limpar painel
    for w in app.sound_scroll.winfo_children():
        w.destroy()

    total_sounds = sum(len(e.get("sounds", [])) for e in sound_events_per_segment)
    total_music  = sum(1 for e in sound_events_per_segment if e.get("music"))
    total_voice_fx = sum(len(e.get("voice_effects", []) or [])
                         for e in sound_events_per_segment)

    summary = (f"🔊 {total_sounds} efeitos sonoros   "
               f"🎵 {total_music} momentos musicais detetados")
    if total_voice_fx:
        summary += f"   🎙️ {total_voice_fx} efeito(s) de voz"

    # Janelas da narração para o painel mostrar onde cada efeito cai. Se a
    # pré-visualização falhar, o painel continua a desenhar-se.
    try:
        context = app.sound_cue_preview()
    except Exception as exc:
        logger.debug("Pré-visualização dos instantes indisponível: %s", exc)
        context = None
    preview_text = preview_summary(context)
    if preview_text:
        summary += f"\n⏱ {preview_text}"
    ctk.CTkLabel(
        app.sound_scroll,
        text=summary,
        font=("Roboto", 12, "bold"), text_color="#e67e22"
    ).pack(pady=(5, 8))

    for i, (seg, ev) in enumerate(zip(app.segments, sound_events_per_segment)):
        sounds = ev.get("sounds", [])
        music  = ev.get("music")
        voice_effects = ev.get("voice_effects", []) or []
        if not sounds and not music and not voice_effects:
            continue

        seg_frame = ctk.CTkFrame(app.sound_scroll, fg_color="#1a1a2e")
        seg_frame.pack(fill="x", padx=5, pady=2)

        # Cabeçalho do segmento
        preview = seg.get("text", "")[:60].replace("\n", " ")
        ctk.CTkLabel(
            seg_frame,
            text=f"[{i+1}] {preview}…",
            font=("Consolas", 10), text_color="#7f8c8d", anchor="w"
        ).pack(fill="x", padx=8, pady=(4, 2))

        # Efeitos sonoros
        for ev_s in sounds:
            _sound_row(seg_frame, ev_s, i, app, context)

        # Efeitos aplicados à própria voz (eco/reverb)
        for effect in voice_effects:
            _voice_effect_row(seg_frame, effect)

        # Música
        if music:
            _music_row(seg_frame, music, i, app)


def _sound_row(parent, ev: dict, seg_idx: int, app, context: dict | None = None):
    row = ctk.CTkFrame(parent, fg_color="#16213e")
    row.pack(fill="x", padx=10, pady=1)
    row.grid_columnconfigure(2, weight=1)

    # Ícone + nome
    ctk.CTkLabel(row, text="🔊", width=24).grid(row=0, column=0, padx=(6, 2))

    name_var = ctk.StringVar(value=ev["sound"])
    name_entry = ctk.CTkEntry(row, textvariable=name_var, width=150,
                               font=("Consolas", 11))
    name_entry.grid(row=0, column=1, padx=4, pady=3)
    # Guardar referência para leitura posterior
    ev["_name_var"] = name_var

    # Descrição PT
    ctk.CTkLabel(row, text=ev.get("description_pt", ""),
                 font=("Roboto", 10), text_color="#95a5a6",
                 anchor="w").grid(row=0, column=2, padx=6, sticky="ew")

    # Duração
    ctk.CTkLabel(row, text=f"⏱ {sfx_duration_seconds(ev):.1f}s",
                 font=("Roboto", 10), text_color="#3498db",
                 width=60).grid(row=0, column=3, padx=4)

    # Posição
    pos_var = ctk.StringVar(value=ev.get("position", "during"))
    pos_menu = ctk.CTkOptionMenu(row, values=["before", "during", "after"],
                                 variable=pos_var, width=90)
    pos_menu.grid(row=0, column=4, padx=4)
    ev["_pos_var"] = pos_var

    # Offset manual: segundos de fala até o efeito entrar (0 = com a fala).
    # A análise não traz este valor, pelo que é aqui que o efeito é preso à
    # palavra certa; a velocidade global é aplicada por cima.
    off_var = ctk.StringVar(value=_offset_text(sfx_offset_seconds(ev)))
    off_entry = ctk.CTkEntry(row, textvariable=off_var, width=58,
                             font=("Consolas", 11))
    off_entry.grid(row=0, column=5, padx=4, pady=3)
    ev["_off_var"] = off_var

    # Instante em que o efeito cai na narração (mesma regra do exportador).
    instant = ctk.CTkLabel(row, text=instant_label(None),
                           font=("Roboto", 10), text_color="#c98b4b",
                           width=104)
    instant.grid(row=0, column=6, padx=4)

    # Volume
    vol_var = ctk.IntVar(value=ev.get("volume", -10))
    vol_slider = ctk.CTkSlider(row, from_=-30, to=0, variable=vol_var, width=80)
    vol_slider.grid(row=0, column=7, padx=4)
    ev["_vol_var"] = vol_var

    # Indicador DB
    from cinema.sound_db import get_db
    found = get_db().find_effect(ev["sound"]) is not None
    status_text = "✅" if found else "❌ não encontrado"
    status_color = "#2ecc71" if found else "#e74c3c"
    ctk.CTkLabel(row, text=status_text, text_color=status_color,
                 font=("Roboto", 10), width=100).grid(row=0, column=8, padx=4)
    if not found:
        ctk.CTkButton(
            row, text="⬇️", width=30, height=22,
            command=lambda n=ev["sound"]: app.download_sound_by_name(n, "sfx"),
        ).grid(row=0, column=9, padx=(0, 4))

    def refresh(*, normalize: bool = False):
        """Grava o offset no evento e atualiza o instante mostrado.

        O campo só é reescrito em `normalize` (ao sair do campo): reescrevê-lo
        a cada tecla mudava o cursor de sítio enquanto o utilizador escrevia.
        """
        offset_s = _parse_offset(off_var.get(), sfx_offset_seconds(ev))
        set_sfx_offset(ev, offset_s)
        if normalize:
            off_var.set(_offset_text(offset_s))
        during = pos_var.get() == "during"
        off_entry.configure(state="normal" if during else "disabled")
        info = _cue_info(app, seg_idx, ev, name_var.get(), pos_var.get(),
                         offset_s, context)
        instant.configure(text=instant_label(info),
                          text_color=instant_color(info))

    name_entry.bind("<KeyRelease>", lambda _e: refresh())
    pos_menu.configure(command=lambda _value: refresh())
    # O menu só chama o `command` no clique do utilizador; a escrita direta na
    # variável (carregar uma análise, testes) não passava por lá e deixava o
    # instantâneo e o campo de offset desatualizados.
    pos_var.trace_add("write", lambda *_args: refresh())
    off_entry.bind("<KeyRelease>", lambda _e: refresh())
    off_entry.bind("<FocusOut>", lambda _e: refresh(normalize=True))
    refresh(normalize=True)


def _voice_effect_row(parent, effect):
    row = ctk.CTkFrame(parent, fg_color="#1b2a3a")
    row.pack(fill="x", padx=10, pady=1)
    row.grid_columnconfigure(2, weight=1)

    if isinstance(effect, dict):
        name = str(effect.get("effect") or effect.get("name") or "")
        description = str(effect.get("description_pt") or "")
        intensity = effect.get("intensity", "")
    else:
        name, description, intensity = str(effect), "", ""

    label = str(effect.get("label_pt") or effect_label(name)) if isinstance(effect, dict) else effect_label(effect)
    ctk.CTkLabel(row, text="🎙️", width=24).grid(row=0, column=0, padx=(6, 2))
    ctk.CTkLabel(
        row, text=f"{label} (na voz)", font=("Consolas", 11),
        text_color="#8ecae6", anchor="w"
    ).grid(row=0, column=1, padx=4, pady=3, sticky="w")
    ctk.CTkLabel(
        row, text=description, font=("Roboto", 10),
        text_color="#95a5a6", anchor="w"
    ).grid(row=0, column=2, padx=6, sticky="ew")
    if intensity != "":
        try:
            intensity_text = f"intensidade {float(intensity):.0%}"
        except (TypeError, ValueError):
            intensity_text = ""
        if intensity_text:
            ctk.CTkLabel(
                row, text=intensity_text,
                font=("Roboto", 10), text_color="#3498db", width=110
            ).grid(row=0, column=3, padx=4)
    ctk.CTkLabel(
        row, text="✅ aplicado à voz", font=("Roboto", 10),
        text_color="#2ecc71", width=120
    ).grid(row=0, column=4, padx=4)


def _music_row(parent, music: dict, seg_idx: int, app):
    row = ctk.CTkFrame(parent, fg_color="#0d1b2a")
    row.pack(fill="x", padx=10, pady=1)
    row.grid_columnconfigure(2, weight=1)

    ctk.CTkLabel(row, text="🎵", width=24).grid(row=0, column=0, padx=(6, 2))

    name_var = ctk.StringVar(value=music.get("music", ""))
    ctk.CTkEntry(row, textvariable=name_var, width=160,
                 font=("Consolas", 11)).grid(row=0, column=1, padx=4, pady=3)
    music["_name_var"] = name_var

    ctk.CTkLabel(row, text="Música de fundo",
                 font=("Roboto", 10), text_color="#9b59b6",
                 anchor="w").grid(row=0, column=2, padx=6, sticky="ew")

    ctk.CTkLabel(row, text=f"⏱ {music.get('music_duration', 10.0):.0f}s",
                 font=("Roboto", 10), text_color="#3498db",
                 width=60).grid(row=0, column=3, padx=4)

    vol_var = ctk.IntVar(value=music.get("music_volume", -20))
    ctk.CTkSlider(row, from_=-40, to=-5, variable=vol_var,
                  width=80).grid(row=0, column=5, padx=4)
    music["_vol_var"] = vol_var

    from cinema.sound_db import get_db
    found = get_db().find_music(music.get("music", "")) is not None
    status_text = "✅" if found else "❌ não encontrado"
    status_color = "#2ecc71" if found else "#e74c3c"
    ctk.CTkLabel(row, text=status_text, text_color=status_color,
                 font=("Roboto", 10), width=100).grid(row=0, column=6, padx=4)
    if not found:
        ctk.CTkButton(
            row, text="⬇️", width=30, height=22,
            command=lambda n=music.get("music", ""): app.download_sound_by_name(
                n, "music"
            ),
        ).grid(row=0, column=7, padx=(0, 4))


def build_sound_panel(app):
    """Cria o painel de sons (inicialmente oculto, mostrado apenas no modo Cinema)."""
    app.sound_frame_outer = ctk.CTkFrame(app)

    ctk.CTkLabel(
        app.sound_frame_outer,
        text="🎬 Eventos Sonoros Detetados (Modo Cinema)",
        font=("Roboto", 14, "bold"), text_color="#e67e22"
    ).pack(pady=(8, 3))

    # Barra de ferramentas do painel
    toolbar = ctk.CTkFrame(app.sound_frame_outer)
    toolbar.pack(fill="x", padx=10, pady=3)

    app.btn_analyze_sounds = ctk.CTkButton(
        toolbar, text="🔊 Re-analisar Sons",
        command=app.start_sound_analysis,
        fg_color="#d35400", width=160, height=32
    )
    app.btn_analyze_sounds.pack(side="left", padx=5)

    ctk.CTkButton(
        toolbar, text="📁 Gerir Pasta de Sons",
        command=app._open_sounds_folder,
        fg_color="#555", width=160, height=32
    ).pack(side="left", padx=5)

    app.btn_download_sounds = ctk.CTkButton(
        toolbar, text="⬇️ Baixar todos em falta",
        command=app.start_missing_sound_download,
        fg_color="#8e44ad", width=190, height=32
    )
    app.btn_download_sounds.pack(side="left", padx=5)

    app.label_sounds_db = ctk.CTkLabel(
        toolbar, text="", font=("Roboto", 10), text_color="#888"
    )
    app.label_sounds_db.pack(side="left", padx=10)

    app.sound_scroll = ctk.CTkScrollableFrame(app.sound_frame_outer, height=220)
    app.sound_scroll.pack(padx=10, fill="x")

    # Placeholder inicial
    app.sound_placeholder = ctk.CTkLabel(
        app.sound_scroll,
        text="Clica em 'Re-analisar Sons' após a análise do livro.",
        text_color="#555", font=("Roboto", 11)
    )
    app.sound_placeholder.pack(pady=30)


def read_sound_panel_values(sound_data: dict) -> dict:
    """Devolve uma cópia do evento com os valores editados nos widgets Tk."""
    result = {
        "sounds": [],
        "voice_effects": list(sound_data.get("voice_effects", []) or []),
        "music": sound_data.get("music"),
    }
    for ev in sound_data.get("sounds", []):
        new_ev = dict(ev)
        if "_name_var" in ev:
            new_ev["sound"] = ev["_name_var"].get()
        if "_pos_var" in ev:
            new_ev["position"] = ev["_pos_var"].get()
        if "_vol_var" in ev:
            new_ev["volume"] = ev["_vol_var"].get()
        if "_off_var" in ev:
            # `offset_s` e `offset_ms` têm de ficar iguais: a timeline prefere
            # os milissegundos da análise.
            set_sfx_offset(
                new_ev, _parse_offset(ev["_off_var"].get(),
                                      sfx_offset_seconds(ev))
            )
        result["sounds"].append(new_ev)
    music = sound_data.get("music")
    if music:
        new_music = dict(music)
        if "_name_var" in music:
            new_music["music"] = music["_name_var"].get()
        if "_vol_var" in music:
            new_music["music_volume"] = music["_vol_var"].get()
        result["music"] = new_music
    return result
