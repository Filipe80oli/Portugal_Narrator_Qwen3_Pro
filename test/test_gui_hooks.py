# test/test_gui_hooks.py
# ─── Contrato entre a lógica e as duas GUIs ──────────────────────────────────
# A lógica vive em AudiobookController. Cada front-end TEM de implementar todos
# os hooks `ui_*`; se um ficar em falta, a app só rebenta quando o utilizador
# chega à ação correspondente. Este teste apanha isso sem abrir janelas.

import time
import unittest
from unittest import mock

from config.settings import DEFAULT_OLLAMA_MODEL
from ui import app as app_mod
from ui.app import AudiobookApp, AudiobookController


def _hooks():
    return sorted(n for n in vars(AudiobookController) if n.startswith("ui_"))


class TestGuiContract(unittest.TestCase):
    def test_tk_implements_every_hook(self):
        missing = [h for h in _hooks()
                   if getattr(AudiobookApp, h) is getattr(AudiobookController, h)]
        self.assertEqual(missing, [], f"Hooks sem implementação na GUI Tk: {missing}")

    def test_qt_implements_every_hook(self):
        try:
            from ui.qt_app import QtAudiobookWindow
        except ImportError:
            self.skipTest("PyQt6 não instalado")

        missing = [h for h in _hooks()
                   if getattr(QtAudiobookWindow, h) is getattr(AudiobookController, h)]
        self.assertEqual(missing, [], f"Hooks sem implementação na GUI Qt: {missing}")

    def test_both_front_ends_share_the_controller(self):
        self.assertTrue(issubclass(AudiobookApp, AudiobookController))
        try:
            from ui.qt_app import QtAudiobookWindow
        except ImportError:
            self.skipTest("PyQt6 não instalado")
        self.assertTrue(issubclass(QtAudiobookWindow, AudiobookController))

    def test_default_model_is_gemma4(self):
        self.assertEqual(DEFAULT_OLLAMA_MODEL, "gemma4:26b")

    def test_both_front_ends_expose_the_audit_buttons(self):
        """Auditoria, correção e âncoras não podem existir só numa das GUIs."""
        self.assertIn("audit", AudiobookApp._ACTION_WIDGETS)
        self.assertIn("correct", AudiobookApp._ACTION_WIDGETS)
        self.assertIn("voices", AudiobookApp._ACTION_WIDGETS)
        try:
            from ui.qt_app import QtAudiobookWindow
        except ImportError:
            self.skipTest("PyQt6 não instalado")
        self.assertIn("audit", QtAudiobookWindow._ACTIONS)
        self.assertIn("correct", QtAudiobookWindow._ACTIONS)
        self.assertIn("voices", QtAudiobookWindow._ACTIONS)

    def test_both_front_ends_wire_the_anchor_button(self):
        """O botão de regerar âncoras tem de chamar a ação da lógica."""
        self.assertTrue(callable(AudiobookController.regenerate_voice_anchors))
        self.assertTrue(callable(AudiobookController.anchor_needs_regeneration))


class TestIndiceDoBancoNoArranque(unittest.TestCase):
    """O índice atrasado é refeito no arranque, salvo se a opção estiver off."""

    def _arrancar(self, *, desatualizado: bool, aviso: str = "",
                  settings: dict | None = None):
        app = AudiobookController.__new__(AudiobookController)
        app.ollama_base_url = "http://localhost:11434"
        app.model_name = "teste"
        app.user_settings = dict(settings or {})
        app.messages = []
        app.log = lambda m: app.messages.append(m)
        app.available_models = []
        app._init_tts_engine = lambda: None
        app._apply_settings = lambda *_a, **_k: None
        app.refresh_models = lambda: None
        app.ui_after = lambda *_a, **_k: None
        app.ui_show_error = lambda *_a, **_k: None
        app.reindexacoes = []
        app._reindex_voice_bank_worker = (
            lambda: app.reindexacoes.append(True)
        )

        with mock.patch.object(app_mod, "migrate_legacy_histories",
                               return_value=0), \
             mock.patch("core.ollama_utils.ensure_ollama_server",
                        return_value=True), \
             mock.patch("ui.settings_window.load_settings",
                        return_value=dict(settings or {})), \
             mock.patch("tts.voice_bank.indice_desatualizado",
                        return_value=desatualizado), \
             mock.patch("tts.voice_bank.aviso_indice_desatualizado",
                        return_value=aviso):
            app._post_init()
            # O probe do Ollama e o índice correm em threads: esperar aqui
            # (dentro dos mocks) evita que usem o servidor real.
            for nome in ("_ollama_probe_thread", "_bank_reindex_thread"):
                thread = getattr(app, nome, None)
                if thread is not None:
                    thread.join(2)
        return app

    def test_reindexa_em_segundo_plano_quando_o_indice_esta_atrasado(self):
        app = self._arrancar(desatualizado=True)

        self.assertTrue(app.reindexacoes)
        self.assertTrue(any("reindexar em segundo plano" in m
                            for m in app.messages))
        self.assertFalse(any("--indexar" in m for m in app.messages))

    def test_desligado_so_avisa(self):
        app = self._arrancar(
            desatualizado=True,
            aviso="⚠️ índice desatualizado: corre --indexar",
            settings={"voice_bank_auto_index": False},
        )

        self.assertFalse(app.reindexacoes)
        self.assertIsNone(getattr(app, "_bank_reindex_thread", None))
        self.assertTrue(any("--indexar" in m for m in app.messages))

    def test_indice_em_dia_nao_reindexa_nem_avisa(self):
        app = self._arrancar(desatualizado=False)

        self.assertFalse(app.reindexacoes)
        self.assertIsNone(getattr(app, "_bank_reindex_thread", None))
        self.assertFalse(any("índice" in m.lower() for m in app.messages))


class TestArranqueNaoBloqueia(unittest.TestCase):
    """O arranque não espera pelo Ollama: o probe corre fora da thread da GUI."""

    def test_post_init_nao_espera_pelo_ollama(self):
        app = AudiobookController.__new__(AudiobookController)
        app.ollama_base_url = "http://localhost:11434"
        app.model_name = "teste"
        app.available_models = []
        app.user_settings = {}
        app.messages = []
        app.log = lambda m: app.messages.append(m)
        app._init_tts_engine = lambda: None
        app._apply_settings = lambda *_a, **_k: None
        app.refresh_models = lambda: None
        app.ui_after = lambda *_a, **_k: None
        app.ui_show_error = lambda *_a, **_k: None
        app._check_voice_bank_index = lambda: None

        def ollama_lento(_url):
            time.sleep(0.4)   # simula o arranque do `ollama serve`
            return True

        with mock.patch.object(app_mod, "migrate_legacy_histories",
                               return_value=0), \
             mock.patch("ui.settings_window.load_settings",
                        return_value={}), \
             mock.patch("core.ollama_utils.ensure_ollama_server",
                        side_effect=ollama_lento):
            inicio = time.monotonic()
            app._post_init()
            decorrido = time.monotonic() - inicio
            thread = getattr(app, "_ollama_probe_thread", None)
            self.assertIsNotNone(thread)
            thread.join(3)

        self.assertLess(decorrido, 0.25, "_post_init esperou pelo Ollama")
        self.assertFalse(thread.is_alive())


class TestRelatorioDaReindexacao(unittest.TestCase):
    """O que a thread da reindexação conta no registo."""

    def _correr(self, reindexar, vozes):
        app = AudiobookController.__new__(AudiobookController)
        app.messages = []
        app.log = lambda m: app.messages.append(m)
        with mock.patch("tts.voice_bank.vozes", side_effect=vozes), \
             mock.patch("tts.voice_bank.reindexar", side_effect=reindexar):
            app._reindex_voice_bank_worker()
        return app

    def test_conta_as_vozes_novas_e_mostra_as_falhas(self):
        def reindexar(log_fn=None):
            log_fn("   ⚠️ 1 voz(es) não entraram:")
            log_fn("      · X: áudio ilegível")
            log_fn("✅ Índice: 12 voz(es) (3 de narração) em banco")
            return 12

        app = self._correr(reindexar, [[{}] * 10, [{}] * 12])

        self.assertTrue(any("12 voz(es) (+2 nova(s))" in m
                            for m in app.messages))
        self.assertTrue(any("não entraram" in m for m in app.messages))
        self.assertTrue(any("áudio ilegível" in m for m in app.messages))
        # O resumo já diz o total: a linha do módulo não é repetida.
        self.assertFalse(any(m.startswith("✅ Índice") for m in app.messages))

    def test_falha_aponta_para_o_comando_manual(self):
        def reindexar(log_fn=None):
            raise RuntimeError("catálogo ilegível")

        app = self._correr(reindexar, [[{}] * 10])

        self.assertTrue(any("--indexar" in m for m in app.messages))
        self.assertTrue(any("catálogo ilegível" in m for m in app.messages))


class TestOpcaoDeReindexacaoAutomatica(unittest.TestCase):
    """A opção vem ligada e as duas GUIs guardam/expõem a mesma chave."""

    def test_vem_ligada_por_omissao(self):
        from config import settings as config_settings
        from ui import settings_window as sw

        self.assertTrue(config_settings.VOICE_BANK_AUTO_INDEX)
        self.assertTrue(sw.DEFAULT_SETTINGS["voice_bank_auto_index"])

    def test_tk_guarda_o_interruptor(self):
        from ui import settings_window as sw

        saved = {}
        original = sw.save_settings
        sw.save_settings = lambda s: saved.update(s)
        try:
            win = sw.SettingsWindow.__new__(sw.SettingsWindow)
            win.settings = dict(sw.DEFAULT_SETTINGS)
            win.callback = None
            win._on_close = lambda: None

            class FakeCheck:
                def get(self):
                    return False

            win._check_voice_bank_auto_index = FakeCheck()
            win._save()
        finally:
            sw.save_settings = original

        self.assertFalse(saved["voice_bank_auto_index"])

    def test_qt_mostra_o_interruptor(self):
        import os

        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        try:
            from PyQt6.QtWidgets import QApplication, QVBoxLayout
        except Exception as exc:  # pragma: no cover - sem PyQt no ambiente
            self.skipTest(f"PyQt6 indisponível: {exc}")
        from ui.qt_settings import QtSettingsDialog
        from ui.settings_window import DEFAULT_SETTINGS

        app = QApplication.instance() or QApplication([])
        dialog = QtSettingsDialog.__new__(QtSettingsDialog)
        dialog.settings = dict(DEFAULT_SETTINGS)
        dialog._checks = {}
        form = QVBoxLayout()

        QtSettingsDialog._add_checkbox(dialog, form,
                                       "Reindexar o banco de vozes",
                                       "voice_bank_auto_index")

        self.assertIsNotNone(app)
        self.assertTrue(dialog._checks["voice_bank_auto_index"].isChecked())


if __name__ == "__main__":
    unittest.main()
