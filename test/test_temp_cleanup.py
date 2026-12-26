# test/test_temp_cleanup.py
# ─── Limpeza dos temporários de áudio após exportação ─────────────────────────

import asyncio
import json
import os
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

import tts.engine as tts_engine
import ui.app as appmod
from tts.temp_cleanup import clean_temp_audio, persist_voice_assets


class TestCleanTempAudio(unittest.TestCase):
    def test_removes_generated_audio_and_keeps_voice_references(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "seg_00001.wav").write_bytes(b"a" * 100)
            (root / "seg_00001.meta.json").write_text("{}", encoding="utf-8")
            (root / "pause_00001.wav").write_bytes(b"b" * 50)
            (root / "preview_narrator.wav").write_bytes(b"c" * 25)
            (root / "cache_owner.json").write_text("{}", encoding="utf-8")
            (root / "segment_metadata.json").write_text("{}", encoding="utf-8")

            book = root / "book_outro"
            book.mkdir()
            (book / "seg_00002.wav").write_bytes(b"d" * 75)
            (book / "seg_00002.meta.json").write_text("{}", encoding="utf-8")
            anchor = book / "anchor_hero.wav"
            anchor.write_bytes(b"e" * 200)
            ref = root / "ref_narrator_24k.wav"
            ref.write_bytes(b"f" * 300)

            stats = clean_temp_audio(root, lambda _m: None, [ref, anchor])

            self.assertFalse((root / "seg_00001.wav").exists())
            self.assertFalse((root / "seg_00001.meta.json").exists())
            self.assertFalse((root / "pause_00001.wav").exists())
            self.assertFalse((root / "preview_narrator.wav").exists())
            self.assertFalse((root / "cache_owner.json").exists())
            self.assertFalse((root / "segment_metadata.json").exists())
            self.assertFalse((book / "seg_00002.wav").exists())
            self.assertTrue(ref.exists())
            self.assertTrue(anchor.exists())
            self.assertTrue(book.is_dir())
            self.assertEqual(stats["kept"], 2)
            self.assertEqual(stats["errors"], [])
            self.assertGreaterEqual(stats["files"], 6)
            self.assertGreater(stats["bytes"], 0)

    def test_missing_directory_is_a_noop(self):
        with tempfile.TemporaryDirectory() as tmp:
            missing = Path(tmp) / "nao_existe"
            stats = clean_temp_audio(missing, lambda _m: None)
            self.assertEqual(stats["files"], 0)
            self.assertEqual(stats["errors"], [])

    def test_path_that_is_a_file_is_not_deleted(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "audio.wav"
            path.write_bytes(b"x")
            stats = clean_temp_audio(path, lambda _m: None)
            self.assertTrue(path.exists())
            self.assertEqual(stats["files"], 0)
            self.assertEqual(len(stats["errors"]), 1)

    def test_cache_metadata_survives_a_partial_failure(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            segment = root / "seg_00001.wav"
            segment.write_bytes(b"a" * 100)
            owner = root / "cache_owner.json"
            owner.write_text("{}", encoding="utf-8")
            metadata = root / "segment_metadata.json"
            metadata.write_text("{}", encoding="utf-8")

            original_unlink = Path.unlink

            def failing_unlink(self, missing_ok=False):
                if self.name == "seg_00001.wav":
                    raise PermissionError("em uso")
                return original_unlink(self, missing_ok=missing_ok)

            with mock.patch.object(Path, "unlink", failing_unlink):
                stats = clean_temp_audio(root, lambda _m: None)

            self.assertTrue(segment.exists())
            self.assertTrue(owner.exists())
            self.assertTrue(metadata.exists())
            self.assertTrue(stats["errors"])


class TestAnchorRecovery(unittest.TestCase):
    def test_recovers_reference_from_persistent_folder(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            temp_dir = root / "temp"
            temp_dir.mkdir()
            voices = root / "voices"
            persisted = voices / "book123" / "ref_narrator_24k.wav"
            persisted.parent.mkdir(parents=True)
            persisted.write_bytes(b"voice")

            engine = tts_engine.TTSEngine(
                temp_dir=temp_dir, log_fn=lambda _m: None
            )
            engine._namespace = "book123"
            cdata = {
                "ref_audio": str(temp_dir / "ref_narrator_24k.wav"),
                "ref_text": "",
            }

            with mock.patch.object(tts_engine, "VOICES_DIR", voices):
                asyncio.run(engine.ensure_anchor("narrator", cdata))

            self.assertEqual(cdata["ref_audio"], str(persisted))


class TestPersistVoiceAssets(unittest.TestCase):
    def test_same_name_with_different_content_gets_a_unique_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            temp_dir = root / "temp"
            temp_dir.mkdir()
            source = temp_dir / "ref_narrator_24k.wav"
            source.write_bytes(b"new voice")

            voices = root / "voices"
            destination_dir = voices / "book123"
            destination_dir.mkdir(parents=True)
            existing = destination_dir / source.name
            existing.write_bytes(b"old voice")

            mapping, stats = persist_voice_assets(
                [source], temp_dir, voices, "book123", lambda _m: None
            )

            self.assertEqual(stats["moved"], 1)
            self.assertFalse(source.exists())
            self.assertEqual(existing.read_bytes(), b"old voice")
            moved = Path(mapping[str(source.resolve())])
            self.assertTrue(moved.exists())
            self.assertNotEqual(moved, existing)
            self.assertEqual(moved.read_bytes(), b"new voice")

    def test_reference_outside_temp_is_not_moved(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            temp_dir = root / "temp"
            temp_dir.mkdir()
            external = root / "minha_voz.wav"
            external.write_bytes(b"voice")

            mapping, stats = persist_voice_assets(
                [external], temp_dir, root / "voices", "book123",
                lambda _m: None,
            )

            self.assertTrue(external.exists())
            self.assertEqual(mapping, {})
            self.assertEqual(stats["moved"], 0)
            self.assertEqual(stats["skipped"], 1)


class TestCleanupAfterExport(unittest.TestCase):
    def test_cleanup_runs_only_when_m4b_exists(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            temp_dir = root / "temp_audio_chunks"
            temp_dir.mkdir()
            output = root / "output"
            output.mkdir()

            ref = temp_dir / "ref_narrator_24k.wav"
            ref.write_bytes(b"ref")
            anchor = temp_dir / "book_book123" / "anchor_hero.wav"
            anchor.parent.mkdir()
            anchor.write_bytes(b"anchor")
            orphan = temp_dir / "book_outro" / "anchor_outro.wav"
            orphan.parent.mkdir()
            orphan.write_bytes(b"outro")
            (temp_dir / "seg_00000.wav").write_bytes(b"voice")
            (temp_dir / "seg_00000.meta.json").write_text("{}", encoding="utf-8")
            (temp_dir / "cache_owner.json").write_text("{}", encoding="utf-8")

            voices = root / "voices"
            analysis_path = root / "teste.analysis.json"
            analysis_path.write_text(json.dumps({
                "characters": {
                    "narrator": {"ref_audio": str(ref)},
                    "hero": {"ref_audio": str(anchor)},
                },
                "segments": [],
            }), encoding="utf-8")

            messages = []

            class Host:
                characters = {
                    "narrator": {"ref_audio": str(ref)},
                    "hero": {"ref_audio": str(anchor)},
                }
                segments = [{"text": "a"}]
                sound_events = []
                _gen_sound_events = None
                _production_mode = "narrator"
                _gen_title = "Teste Limpeza"
                _gen_author = "Autor"
                cover_path = ""
                current_analysis_file = str(analysis_path)
                tts = types.SimpleNamespace(_namespace="book123")
                _cleanup_temp_after_export = (
                    appmod.AudiobookController._cleanup_temp_after_export
                )
                _persist_voice_paths = (
                    appmod.AudiobookController._persist_voice_paths
                )

                def __init__(self):
                    self.temp_dir = temp_dir
                    self.voices_dir = voices

                def _chapter_titles_for_export(self):
                    return None

                def log(self, message):
                    messages.append(message)

                def ui_after(self, _ms, fn):
                    fn()

                def ui_show_info(self, title, message):
                    messages.append(f"{title}: {message}")

            def fake_create_m4b(files, title, author, cover, log_fn,
                                timeline=None, **_kwargs):
                (output / f"{title}.m4b").write_bytes(b"m4b")
                return True

            host = Host()
            with mock.patch.object(appmod, "OUTPUT_DIR", output), \
                    mock.patch.object(appmod, "VOICES_DIR", voices), \
                    mock.patch.object(appmod, "create_m4b", fake_create_m4b):
                asyncio.run(appmod.AudiobookController._concatenate_and_finish(
                    host, 1, 0, [], [str(temp_dir / "seg_00000.wav")], [],
                ))

            self.assertTrue((output / "Teste Limpeza.m4b").exists())
            self.assertFalse((temp_dir / "seg_00000.wav").exists())
            self.assertFalse((temp_dir / "cache_owner.json").exists())
            self.assertEqual(list(temp_dir.iterdir()), [])

            moved_ref = voices / "book123" / ref.name
            moved_anchor = voices / "book123" / anchor.name
            self.assertTrue(moved_ref.exists())
            self.assertTrue(moved_anchor.exists())
            self.assertTrue((voices / "outro" / orphan.name).exists())
            self.assertFalse(ref.exists())
            self.assertEqual(
                host.characters["narrator"]["ref_audio"], str(moved_ref)
            )
            self.assertEqual(
                host.characters["hero"]["ref_audio"], str(moved_anchor)
            )

            saved = json.loads(analysis_path.read_text(encoding="utf-8"))
            self.assertEqual(
                saved["characters"]["narrator"]["ref_audio"], str(moved_ref)
            )
            self.assertEqual(
                saved["characters"]["hero"]["ref_audio"], str(moved_anchor)
            )
            self.assertTrue(
                any("Vozes guardadas" in m for m in messages)
            )

    def test_failed_export_keeps_cache(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            temp_dir = root / "temp_audio_chunks"
            temp_dir.mkdir()
            output = root / "output"
            output.mkdir()
            segment = temp_dir / "seg_00000.wav"
            segment.write_bytes(b"voice")

            class Host:
                characters = {}
                segments = [{"text": "a"}]
                sound_events = []
                _gen_sound_events = None
                _production_mode = "narrator"
                _gen_title = "Falha"
                _gen_author = "Autor"
                cover_path = ""

                def __init__(self):
                    self.temp_dir = temp_dir

                def _chapter_titles_for_export(self):
                    return None

                def log(self, _message):
                    pass

                def ui_after(self, _ms, fn):
                    fn()

                def ui_show_info(self, *_args):
                    pass

            with mock.patch.object(appmod, "OUTPUT_DIR", output), \
                    mock.patch.object(appmod, "create_m4b",
                                      lambda *a, **k: False):
                asyncio.run(appmod.AudiobookController._concatenate_and_finish(
                    Host(), 1, 0, [], [str(segment)], [],
                ))

            self.assertTrue(segment.exists())


class TestExportComFalhas(unittest.TestCase):
    def _host(self, temp_dir, messages, confirm, warnings):
        class Host:
            characters = {}
            segments = [{"text": "a"}]
            sound_events = []
            _gen_sound_events = None
            _production_mode = "narrator"
            _gen_title = "Incompleto"
            _gen_author = "Autor"
            cover_path = ""

            def __init__(self):
                self.temp_dir = temp_dir

            def _chapter_titles_for_export(self):
                return None

            def log(self, message):
                messages.append(message)

            def ui_after(self, _ms, fn):
                fn()

            def ui_show_info(self, title, message):
                messages.append(f"INFO {title}: {message}")

            def ui_show_warning(self, title, message):
                warnings.append(f"{title}: {message}")

            def ui_confirm_export_incomplete(self, title, message):
                messages.append(f"ASK {title}: {message}")
                return confirm

        return Host()

    def test_question_before_export_and_cache_kept_when_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            temp_dir = root / "temp_audio_chunks"
            temp_dir.mkdir()
            output = root / "output"
            output.mkdir()
            segment = temp_dir / "seg_00000.wav"
            segment.write_bytes(b"voice")
            messages, warnings = [], []
            host = self._host(temp_dir, messages, False, warnings)
            with mock.patch.object(appmod, "OUTPUT_DIR", output), \
                    mock.patch.object(appmod, "create_m4b",
                                      lambda *a, **k: self.fail(
                                          "não devia exportar sem confirmação")):
                asyncio.run(appmod.AudiobookController._concatenate_and_finish(
                    host, 1, 0, [0], [str(segment)], [],
                ))
            self.assertTrue(segment.exists())
            self.assertTrue(any("ASK" in m for m in messages))
            self.assertTrue(any("cancelada" in m for m in messages))
            self.assertFalse((output / "Incompleto.m4b").exists())
            self.assertEqual(warnings, [])

    def test_accept_export_keeps_cache_and_warns(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            temp_dir = root / "temp_audio_chunks"
            temp_dir.mkdir()
            output = root / "output"
            output.mkdir()
            segment = temp_dir / "seg_00000.wav"
            segment.write_bytes(b"voice")
            messages, warnings = [], []
            cleanup_called = []
            host = self._host(temp_dir, messages, True, warnings)

            def fake_create_m4b(files, title, author, cover, log_fn,
                                timeline=None, **_kwargs):
                (output / f"{title}.m4b").write_bytes(b"m4b")
                return True

            def fake_cleanup():
                cleanup_called.append(True)
                return {"files": 1}

            host._cleanup_temp_after_export = fake_cleanup
            with mock.patch.object(appmod, "OUTPUT_DIR", output), \
                    mock.patch.object(appmod, "create_m4b", fake_create_m4b):
                asyncio.run(appmod.AudiobookController._concatenate_and_finish(
                    host, 1, 0, [0], [str(segment)], [],
                ))
            self.assertTrue((output / "Incompleto.m4b").exists())
            self.assertTrue(segment.exists())
            self.assertEqual(cleanup_called, [])
            self.assertEqual(len(warnings), 1)
            self.assertIn("1 segmento(s) em falta", warnings[0])
            self.assertFalse(any("Sucesso" in m for m in messages))


try:
    from PyQt6.QtWidgets import QMessageBox as _QMessageBox
except ImportError:  # pragma: no cover - ambiente sem GUI
    _QMessageBox = None


class TestConfirmacaoExportacaoIncompleta(unittest.TestCase):
    def test_tk_usa_nao_por_omissao(self):
        from inspect import getsource
        fonte = getsource(appmod.AudiobookApp.ui_confirm_export_incomplete)
        self.assertIn("done.wait()", fonte)
        self.assertNotIn("wait(300)", fonte)
        app = appmod.AudiobookApp.__new__(appmod.AudiobookApp)
        with mock.patch.object(appmod.messagebox, "askyesno",
                               return_value=False) as ask:
            self.assertFalse(app.ui_confirm_export_incomplete(
                "Falhas na geração", "Exportar mesmo assim?"))
        ask.assert_called_once()
        self.assertEqual(ask.call_args.kwargs.get("default"),
                         appmod.messagebox.NO)


@unittest.skipIf(_QMessageBox is None, "PyQt6 não instalado")
class TestConfirmacaoExportacaoIncompletaQt(unittest.TestCase):
    def test_qt_usa_nao_por_omissao(self):
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PyQt6.QtWidgets import QApplication
        from ui.qt_app import QtAudiobookWindow

        from inspect import getsource
        fonte = getsource(QtAudiobookWindow.ui_confirm_export_incomplete)
        self.assertIn("done.wait()", fonte)
        self.assertNotIn("wait(300)", fonte)
        app = QApplication.instance() or QApplication([])
        self.assertIsNotNone(app)
        with mock.patch.object(QtAudiobookWindow, "_post_init",
                               lambda _self: None):
            win = QtAudiobookWindow()
        try:
            with mock.patch("ui.qt_app.QMessageBox.question",
                            return_value=_QMessageBox.StandardButton.No) as q:
                self.assertFalse(win.ui_confirm_export_incomplete(
                    "Falhas na geração", "Exportar mesmo assim?"))
            q.assert_called_once()
            self.assertEqual(q.call_args.args[4],
                             _QMessageBox.StandardButton.No)
        finally:
            win.close()
            app.processEvents()


if __name__ == "__main__":
    unittest.main(verbosity=2)
