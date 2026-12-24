# ui/character_panel.py
# ─── Painel de personagens: exibição, edição e preview de voz ─────────────────

import threading
from pathlib import Path
from tkinter import filedialog
import customtkinter as ctk


def display_characters(app):
    """Renderiza os widgets de personagem no painel lateral."""
    # Antes de destruir os campos, guardar o que lá está: o estado da voz é
    # calculado a partir da descrição, e uma re-renderização não pode perder
    # uma descrição editada (nem mostrar um estado desatualizado).
    app.ui_read_character_values()

    if app.char_placeholder.winfo_exists():
        app.char_placeholder.destroy()

    for w in app.char_scroll.winfo_children():
        w.destroy()
    app.char_widgets.clear()
    app.char_group_headers.clear()

    # Vozes que precisam de atenção no topo (obsoleta, em falta, por criar…) e
    # agrupadas por estado, com um cabeçalho a dizer quantas são.
    rows = app.characters_by_voice_status()
    counts: dict[str, int] = {}
    for _cid, _cdata, status in rows:
        state = str(status.get("state") or "")
        counts[state] = counts.get(state, 0) + 1

    current_state = None
    for cid, cdata, status in rows:
        state = str(status.get("state") or "")
        if state != current_state:
            current_state = state
            header = ctk.CTkLabel(
                app.char_scroll, anchor="w", justify="left",
                text=app.voice_group_header(status, counts.get(state, 0)),
                text_color=status.get("color") or "#8888a8",
                font=("Roboto", 12, "bold"),
            )
            header.pack(fill="x", padx=8, pady=(8, 2))
            app.char_group_headers[state] = header

        frame = ctk.CTkFrame(app.char_scroll)
        frame.pack(fill="x", padx=5, pady=3)
        frame.grid_columnconfigure(3, weight=1)

        name_entry = ctk.CTkEntry(frame, width=130, font=("Roboto", 12, "bold"))
        name_entry.insert(0, cdata.get("name", cid))
        name_entry.grid(row=0, column=0, padx=5, pady=5)

        type_label = ctk.CTkLabel(frame, text=f"[{cdata.get('type', '?')}]",
                                  width=100, text_color="#f39c12", font=("Roboto", 11))
        type_label.grid(row=0, column=1, padx=5, pady=5)

        desc_entry = ctk.CTkEntry(frame, width=380, font=("Roboto", 11))
        desc_entry.insert(0, cdata.get("description", "Voz neutra"))
        desc_entry.grid(row=0, column=2, padx=5, pady=5, sticky="ew")

        # A escolha gravada manda. Só quando não existe (análises antigas) se
        # deriva da presença de uma referência, que é o comportamento antigo.
        supports_design = bool(getattr(app.tts, "supports_voice_design", False))
        voice_mode = ctk.StringVar(value=app.voice_mode_of(cdata))
        mode_menu = ctk.CTkOptionMenu(
            frame, values=["design", "clone"],
            variable=voice_mode, width=120,
            command=lambda v, c=cid: _on_voice_mode_changed(app, c, v)
        )
        mode_menu.grid(row=0, column=3, padx=5, pady=5)
        if not supports_design:
            try:
                mode_menu.configure(state="disabled")
            except Exception:
                pass

        wav_btn = ctk.CTkButton(
            frame, text="🎙️ Selecionar .wav", width=140,
            command=lambda c=cid: _select_wav_for_char(app, c),
            state="disabled"
        )
        wav_btn.grid(row=0, column=4, padx=5, pady=5)

        ref_name = Path(cdata["ref_audio"]).name if cdata.get("ref_audio") else ""
        wav_label = ctk.CTkLabel(frame, text=(f"✅ {ref_name}" if ref_name else ""),
                                  width=150, text_color="#888",
                                  font=("Roboto", 10), anchor="w")
        wav_label.grid(row=0, column=5, padx=5, pady=5)
        if voice_mode.get() == "clone":
            wav_btn.configure(state="normal")

        voice_status = ctk.CTkLabel(
            frame, text=str(status.get("text") or ""), width=210,
            text_color=status.get("color") or "#8888a8",
            font=("Roboto", 11), anchor="w",
        )
        voice_status.grid(row=0, column=6, padx=5, pady=5)

        # Editar a descrição muda a voz pedida: o estado passa a 🔁 obsoleta
        # sem ser preciso esperar pela geração (que era o único sítio onde o
        # problema aparecia, no registo).
        desc_entry.bind("<KeyRelease>",
                        lambda _e, c=cid: _on_desc_edited(app, c))
        desc_entry.bind("<FocusOut>",
                        lambda _e, c=cid: _on_desc_edited(app, c))

        preview_btn = ctk.CTkButton(
            frame, text="▶", width=40,
            command=lambda c=cid: _preview_character(app, c)
        )
        preview_btn.grid(row=0, column=7, padx=5, pady=5)

        app.characters[cid]["_name_entry"] = name_entry
        app.characters[cid]["_desc_entry"] = desc_entry
        app.characters[cid]["_voice_mode"] = voice_mode
        app.characters[cid]["_wav_btn"] = wav_btn
        app.characters[cid]["_wav_label"] = wav_label
        app.characters[cid]["_voice_status"] = voice_status
        if "ref_audio" not in app.characters[cid]:
            app.characters[cid]["ref_audio"] = None
        app.char_widgets[cid] = frame


def sync_voice_status(app, char_id: str):
    """Atualiza o chip de estado da voz de uma personagem."""
    cdata = app.characters.get(char_id)
    label = cdata.get("_voice_status") if isinstance(cdata, dict) else None
    if label is None or not label.winfo_exists():
        return
    status = app.voice_status_for(char_id, cdata)
    label.configure(text=str(status.get("text") or ""),
                    text_color=status.get("color") or "#8888a8")


def _on_desc_edited(app, char_id: str):
    """Leva a descrição editada para os dados e reavalia o estado da voz."""
    cdata = app.characters.get(char_id)
    if not isinstance(cdata, dict):
        return
    entry = cdata.get("_desc_entry")
    try:
        text = entry.get().strip()
    except Exception:
        return
    if text:
        cdata["description"] = text
    sync_voice_status(app, char_id)


def _on_voice_mode_changed(app, char_id: str, mode: str):
    cdata = app.characters[char_id]
    cdata["voice_mode"] = mode
    # A referência NÃO é apagada ao passar para design: a escolha é
    # reversível e a âncora/voz do banco continua guardada para o clone.
    if mode == "clone":
        cdata["_wav_btn"].configure(state="normal")
    else:
        cdata["_wav_btn"].configure(state="disabled")
    sync_voice_status(app, char_id)
    app.persist_voices(f"modo de voz de {char_id} -> {mode}")


def _select_wav_for_char(app, char_id: str):
    f = filedialog.askopenfilename(filetypes=[("WAV", "*.wav")])
    if not f:
        return
    try:
        out_path = app.set_character_reference(char_id, f)
        app.characters[char_id]["_wav_label"].configure(
            text=f"✅ {Path(out_path).name}", text_color="#2ecc71")
        sync_voice_status(app, char_id)
    except Exception as e:
        app.log(f"❌ Erro ao preparar áudio: {e}")


def _preview_character(app, char_id: str):
    """A geração corre numa thread para não bloquear o loop do Tk."""
    app.ui_read_character_values()
    threading.Thread(target=app.preview_character, args=(char_id,), daemon=True).start()
