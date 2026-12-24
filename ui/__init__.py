# ─── Pacote da interface gráfica ─────────────────────────────────────────────
# Não importar .app aqui: a GUI Tk (customtkinter/tkinter) não existe no runtime
# embutido do instalador, e importá-la só para expor AudiobookApp impedia o
# arranque da GUI Qt. O nome fica disponível à procura (lazy).

__all__ = ["AudiobookApp"]


def __getattr__(nome):
    if nome == "AudiobookApp":
        from .app import AudiobookApp
        return AudiobookApp
    raise AttributeError("module 'ui' has no attribute {!r}".format(nome))
