# test/test_sound_downloader.py
# ─── Download de sons em falta (Openverse) ──────────────────────────────────

import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from cinema import sound_downloader as dl


class TestDownloaderHelpers(unittest.TestCase):
    def test_non_sonic_names_are_not_downloaded(self):
        for name in ("voice", "voice_jonah", "speech_father", "thought",
                     "hesitation", "frustration", "silence", "echo", "reverb",
                     "echo_cave", "eco", "ecoa", "ecoar", "telefone",
                     "ao telefone", "robot", "voz robótica", "rádio",
                     "megafone", "debaixo de água"):
            self.assertFalse(dl.is_downloadable(name, "sfx"), name)
        for name in ("rain", "pen_scratch", "sleep_breathing", "footsteps"):
            self.assertTrue(dl.is_downloadable(name, "sfx"), name)
        self.assertTrue(dl.is_downloadable("melancholy", "music"))

    def test_slugify(self):
        self.assertEqual(dl.slugify("Pen Scratch!"), "pen_scratch")
        self.assertEqual(dl.slugify("  "), "som")

    def test_pick_prefers_short_sfx_and_long_music(self):
        results = [
            {"title": "Rain long", "_duration_s": 300, "url": "a"},
            {"title": "Rain short", "_duration_s": 4, "url": "b"},
        ]
        self.assertEqual(
            dl._pick_result(results, "rain", "sfx")["url"], "b"
        )
        self.assertEqual(
            dl._pick_result(results, "rain", "music")["url"], "a"
        )

    def test_license_urls(self):
        self.assertIn("publicdomain/zero", dl._license_url("cc0", "1.0"))
        self.assertIn("licenses/by/4.0", dl._license_url("by", "4.0"))
        self.assertEqual(dl._license_url("by-nc", "4.0"), "")


class TestVariantesDeVoz(unittest.TestCase):
    """Só se aceita um ficheiro cujo título diga a ação E quem a faz."""

    def test_parte_o_nome_em_acao_e_quem(self):
        self.assertEqual(dl._voice_parts("crying_woman"), ("crying", "woman"))
        self.assertEqual(dl._voice_parts("scream_child"), ("scream", "child"))
        self.assertIsNone(dl._voice_parts("rain"))
        self.assertIsNone(dl._voice_parts("crying_robot"))

    def test_titulo_tem_de_dizer_a_acao_e_quem(self):
        self.assertTrue(dl._matches_voice_variant("Woman Crying.wav",
                                                  "crying_woman"))
        self.assertFalse(dl._matches_voice_variant("Possessed Laugh (Stereo)",
                                                  "crying_woman"))
        self.assertFalse(dl._matches_voice_variant("Crowd of Boys Cheering",
                                                  "shouting_man"))

    def test_estrito_pede_a_forma_exata_da_acao(self):
        """"…make the bald man cry" passa por solto, mas não por exato."""
        titulo = "LL-Q1860 (eng)-make the bald man cry"
        self.assertTrue(dl._matches_voice_variant(titulo, "crying_man"))
        self.assertFalse(
            dl._matches_voice_variant(titulo, "crying_man", estrito=True)
        )
        self.assertTrue(dl._matches_voice_variant("Crying Man", "crying_man",
                                                  estrito=True))

    def test_consultas_alternativas_para_variantes(self):
        consultas = dl._queries_for("crying_woman", "sfx")
        self.assertEqual(consultas[0], "crying woman sound effect")
        self.assertIn("woman weeping", consultas)
        # Nomes normais ficam com uma consulta só.
        self.assertEqual(dl._queries_for("rain", "sfx"),
                         ["rain sound effect"])


class TestDownloadSound(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def _result(self):
        return {
            "title": "Pen scratching paper",
            "creator": "Someone",
            "license": "by",
            "license_version": "4.0",
            "url": "https://cdn.example/sound.mp3",
            "foreign_landing_url": "https://example/sound",
            "source": "freesound",
            "duration": 3000,
            "_duration_s": 3.0,
        }

    def test_download_writes_wav_and_attribution(self):
        def fake_convert(_source, destination):
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes(b"RIFF" + b"\0" * 2048)
            return 2.5

        with mock.patch.object(
            dl, "search_openverse", return_value=[self._result()]
        ), mock.patch.object(
            dl, "_download_file"
        ), mock.patch.object(
            dl, "_convert_to_wav", side_effect=fake_convert
        ):
            result = dl.download_sound(
                "pen_scratch", "sfx", dest_root=self.root,
                log_fn=lambda _m: None,
            )

        self.assertEqual(result["status"], "downloaded")
        self.assertEqual(result["license"], "by")
        self.assertAlmostEqual(result["duration"], 2.5)
        path = Path(result["path"])
        self.assertTrue(path.exists())
        self.assertEqual(path.parent.name, "geral")
        attribution = self.root / "ATTRIBUTIONS.jsonl"
        self.assertTrue(attribution.exists())
        entry = json.loads(attribution.read_text(encoding="utf-8").splitlines()[0])
        self.assertEqual(entry["creator"], "Someone")
        self.assertIn("licenses/by", entry["license_url"])

    def test_existing_file_is_not_downloaded(self):
        target = self.root / "nature" / "rain.wav"
        target.parent.mkdir(parents=True)
        target.write_bytes(b"RIFF" + b"\0" * 2048)
        with mock.patch.object(dl, "search_openverse") as search:
            result = dl.download_sound(
                "rain", "sfx", dest_root=self.root, log_fn=lambda _m: None
            )
        self.assertEqual(result["status"], "exists")
        search.assert_not_called()

    def test_no_result_raises(self):
        with mock.patch.object(dl, "search_openverse", return_value=[]):
            with self.assertRaises(dl.SoundDownloadError):
                dl.download_sound(
                    "unicorn", "sfx", dest_root=self.root,
                    log_fn=lambda _m: None,
                )

    def test_music_goes_to_music_folder(self):
        result = self._result()
        result["title"] = "Sad piano"
        with mock.patch.object(
            dl, "search_openverse", return_value=[result]
        ), mock.patch.object(
            dl, "_download_file"
        ), mock.patch.object(
            dl, "_convert_to_wav",
            side_effect=lambda _s, destination: (
                destination.parent.mkdir(parents=True, exist_ok=True),
                destination.write_bytes(b"RIFF" + b"\0" * 2048),
                12.0,
            )[-1],
        ):
            out = dl.download_sound(
                "melancholy", "music", dest_root=self.root,
                log_fn=lambda _m: None,
            )
        self.assertEqual(Path(out["path"]).parent.name, "music")
        self.assertEqual(Path(out["path"]).name, "melancholy.wav")

    def test_bulk_limit_zero_downloads_every_unique_name(self):
        calls = []

        def fake_download(name, kind, **_kwargs):
            calls.append((name, kind))
            return {"status": "downloaded", "name": name, "kind": kind}

        names = [(f"sound_{index}", "sfx") for index in range(6)]
        with mock.patch.object(dl, "download_sound", side_effect=fake_download):
            results = dl.download_missing(
                names, dest_root=self.root, limit=0, pause_s=0,
                log_fn=lambda _m: None,
            )

        self.assertEqual(calls, names)
        self.assertEqual(len(results), len(names))

    def test_bulk_skips_non_sonic_duplicates_and_honours_limit(self):
        calls = []

        def fake_download(name, kind, **_kwargs):
            calls.append((name, kind))
            return {"status": "downloaded", "name": name, "kind": kind}

        names = [
            ("voice", "sfx"), ("rain", "sfx"), ("rain", "sfx"),
            ("thought", "sfx"), ("sad", "music"), ("wind", "sfx"),
        ]
        with mock.patch.object(dl, "download_sound", side_effect=fake_download):
            results = dl.download_missing(
                names, dest_root=self.root, limit=2, pause_s=0,
                log_fn=lambda _m: None,
            )
        self.assertEqual(calls, [("rain", "sfx"), ("sad", "music")])
        self.assertEqual(len(results), 2)


class TestUiDownloadFlow(unittest.TestCase):
    def test_collects_only_missing_sonic_names_and_clears_flag(self):
        import ui.app as appmod

        host = appmod.AudiobookController.__new__(appmod.AudiobookController)
        host.sound_events = [
            {"sounds": [{"sound": "unicorn", "duration": 1}],
             "music": {"music": "horror"}},
            {"sounds": [{"sound": "rain", "duration": 1}],
             "music": {"music": "sad"}},
            {"sounds": [{"sound": "voice_jonah", "duration": 1}],
             "music": None},
        ]
        host._sound_download_active = False
        host._production_mode = "cinema"
        host.ui_read_sound_values = lambda: host.sound_events
        host.ui_ask_yes_no = lambda *_args: True
        host.ui_show_warning = lambda *_args: None
        host.ui_show_info = lambda *_args: None
        host.log = lambda _message: None
        host.ui_set_sounds_db = lambda _text: None
        host.ui_after = lambda _ms, fn: fn()
        host._display_sound_events = lambda: None

        calls = []

        def fake_download(names, **kwargs):
            calls.append((list(names), kwargs))
            return [{"status": "downloaded"} for _ in names]

        class ImmediateThread:
            def __init__(self, target, args=(), daemon=None, **_kwargs):
                self._target = target
                self._args = args

            def start(self):
                self._target(*self._args)

        # Isolar de sounds/: "sad" e "rain" existem neste SoundDB temp; só
        # "horror" e "unicorn" ficam em falta.
        from cinema import sound_db as sound_db_module
        with tempfile.TemporaryDirectory() as sounds_tmp:
            sounds = Path(sounds_tmp)
            (sounds / "music").mkdir()
            (sounds / "music" / "sad.wav").write_bytes(b"x")
            (sounds / "nature").mkdir()
            (sounds / "nature" / "rain.wav").write_bytes(b"x")
            old_db = sound_db_module._db
            sound_db_module._db = None
            try:
                with mock.patch.object(sound_db_module, "SOUNDS_DIR", sounds), \
                        mock.patch.object(appmod, "download_missing", fake_download), \
                        mock.patch.object(appmod.threading, "Thread", ImmediateThread):
                    appmod.AudiobookController.start_missing_sound_download(host)
            finally:
                sound_db_module._db = old_db

        self.assertEqual(calls[0][0], [("horror", "music"), ("unicorn", "sfx")])
        self.assertEqual(calls[0][1].get("limit"), 0)
        self.assertFalse(host._sound_download_active)


if __name__ == "__main__":
    unittest.main(verbosity=2)
