# core/subprocess_utils.py
# ─── Processos de consola sem janela no Windows ───────────────────────────────
#
# A GUI é arrancada com `pythonw.exe` pelo launcher. Nesse modo, um processo
# de consola filho (ffmpeg, ffprobe, ffplay) cria a sua própria janela quando
# não lhe é pedido o contrário. Como quase todo o trabalho de áudio é feito
# por esses programas, uma reindexação ou uma exportação parecia abrir e
# fechar o Prompt de Comando repetidamente.
#
# `CREATE_NO_WINDOW` é a flag nativa do Windows para impedir essa janela; nos
# outros sistemas não é necessária e o dicionário fica vazio.

from __future__ import annotations

import os
import subprocess
from typing import Any


def no_window_kwargs() -> dict[str, Any]:
    """Argumentos extra para `subprocess.run`/`Popen` sem consola no Windows."""
    if os.name != "nt":
        return {}
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    return {"creationflags": flags} if flags else {}
