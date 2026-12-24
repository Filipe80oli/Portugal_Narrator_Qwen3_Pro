# test/test_qt_layout.py
# ─── Layout responsivo da janela Qt ──────────────────────────────────────────
# A janela não pode abrir maior do que a área de trabalho nem crescer quando
# os painéis de personagens/sons ficam visíveis. O conteúdo principal tem de
# continuar acessível através de scroll em ecrãs baixos (768 px, 175%, etc.).

import os
import unittest
from unittest import mock

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

try:
    from PyQt6.QtWidgets import QApplication
except ImportError:  # pragma: no cover - ambiente sem GUI
    QApplication = None


@unittest.skipIf(QApplication is None, "PyQt6 não instalado")
class TestQtResponsiveLayout(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from ui.qt_app import QtAudiobookWindow

        cls.app = QApplication.instance() or QApplication([])
        # _post_init arranca o Ollama; não é necessário para testar layout.
        with mock.patch.object(QtAudiobookWindow, "_post_init", lambda _self: None):
            cls.win = QtAudiobookWindow()
        cls.win.show()
        cls.app.processEvents()

    @classmethod
    def tearDownClass(cls):
        cls.win.close()
        cls.app.processEvents()

    def test_initial_window_fits_available_screen(self):
        available = self.win.screen().availableGeometry()
        self.assertLessEqual(self.win.width(), available.width())
        self.assertLessEqual(self.win.height(), available.height())

    def test_window_minimum_allows_low_resolution_screens(self):
        self.assertLessEqual(self.win.minimumWidth(), 640)
        self.assertLessEqual(self.win.minimumHeight(), 480)
        # O minimo do QMainWindow nao pode voltar a ser ditado pela soma das
        # seccoes de altura fixa (era ~1213 px com o painel de sons aberto).
        self.assertLess(self.win.minimumSizeHint().height(), 480)

    def test_content_scrolls_and_window_does_not_grow(self):
        self.win.characters = {
            "a": {"name": "A", "description": "Voz A", "voice_mode": "design"},
        }
        self.win.segments = [{"text": "Uma frase curta."}]
        self.win.sound_events = [{
            "sounds": [{"sound": "rain", "duration": 1.0}],
            "voice_effects": [{"effect": "robot", "intensity": 0.5}],
            "music": None,
        }]

        before = self.win.size()
        self.win.ui_render_characters()
        self.win.ui_render_sounds()
        self.win.char_group.setVisible(True)
        self.win.sound_group.setVisible(True)
        self.app.processEvents()

        self.assertEqual(self.win.size(), before)
        self.assertGreaterEqual(self.win.main_scroll.verticalScrollBar().maximum(), 0)
        self.assertIsNotNone(self.win.main_scroll.widget())
        self.assertGreater(
            self.win.main_scroll.widget().minimumSizeHint().height(),
            self.win.main_scroll.viewport().height(),
        )

    def test_chapters_dialog_shows_and_saves_titles(self):
        from PyQt6.QtCore import Qt
        from PyQt6.QtWidgets import QDialog, QPushButton, QTableWidget

        chapters = [
            {"title": "Um", "start": 0.0, "end": 3925.0},
            {"title": "Dois", "start": 3925.0, "end": 8100.0},
        ]
        saved = []
        self.win.save_chapter_titles = (
            lambda titles: saved.append(titles) or True
        )
        dialogs = []
        try:
            with mock.patch.object(QDialog, "exec",
                                   lambda dialog: dialogs.append(dialog) or 0):
                self.win._open_chapters_dialog(chapters, False)
            self.assertEqual(len(dialogs), 1)
            dialog = dialogs[0]
            table = dialog.findChild(QTableWidget)
            self.assertIsNotNone(table)
            self.assertEqual(table.rowCount(), len(chapters))
            self.assertEqual(table.item(0, 0).text(), "Um")
            # Início e duração são só leitura; o título é o campo editável.
            self.assertFalse(
                table.item(0, 1).flags() & Qt.ItemFlag.ItemIsEditable
            )
            self.assertTrue(
                table.item(0, 0).flags() & Qt.ItemFlag.ItemIsEditable
            )
            self.assertEqual(table.item(0, 2).text(), "1:05:25")

            table.item(0, 0).setText("Prólogo")
            for button in dialog.findChildren(QPushButton):
                if button.text() == "Guardar títulos":
                    button.click()
                    break
            self.assertEqual(saved, [["Prólogo", "Dois"]])
        finally:
            # O override tem de viver até ao clique: sem ele, o botão chama o
            # controlador a sério e abre uma caixa modal que ninguém fecha.
            del self.win.save_chapter_titles



if __name__ == "__main__":
    unittest.main()
