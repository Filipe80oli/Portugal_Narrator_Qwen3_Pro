#!/usr/bin/env python3
# ─── GUI: PyQt6 (por omissão). Sem PyQt6, arranca a GUI Tk (main_tk.py). ───
# ─── SISTEMA: FFmpeg no PATH. Ollama em execução. RTX 3090 recomendada. ───

import logging
import os
import sys
import warnings

# O Python embutido (runtime\) traz um python312._pth, e nesse modo o Python não
# acrescenta a pasta do script ao sys.path. Sem isto, "import ui" / "core" /
# "config" falha — e sob o pythonw a app morre sem mostrar nada.
_PASTA_APP = os.path.dirname(os.path.abspath(__file__))
if _PASTA_APP not in sys.path:
    sys.path.insert(0, _PASTA_APP)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler()],
)
warnings.filterwarnings("ignore", category=UserWarning)

logger = logging.getLogger(__name__)


def run_qt() -> int:
    """Arranca a janela principal em PyQt6."""
    from ui.qt_app import run
    return run()


def run_tk() -> int:
    """Arranca a janela Tk/CustomTkinter (alternativa)."""
    import customtkinter as ctk
    from ui.app import AudiobookApp

    ctk.set_appearance_mode("dark")
    ctk.set_default_color_theme("blue")
    AudiobookApp().mainloop()
    return 0


def main() -> int:
    try:
        from PyQt6.QtWidgets import QApplication  # noqa: F401
    except ImportError:
        logger.warning("PyQt6 não instalado — a arrancar a GUI Tk (pip install PyQt6).")
        return run_tk()
    return run_qt()


if __name__ == "__main__":
    sys.exit(main())
