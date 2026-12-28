# test/test_pauses.py
# ─── Pausas explícitas: classificação, valores e integração ───────────────────

import sys
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from config.settings import PAUSE_DEFAULTS  # noqa: E402
from core.pauses import (  # noqa: E402
    PAUSE_KEYS, apply_pauses, classify_pause, pause_config, pause_seconds,
)


def seg(text, cid="narrator", typ="narration", **extra):
    data = {"text": text, "character_id": cid, "type": typ}
    data.update(extra)
    return data


class TestClassify(unittest.TestCase):
    def test_dialogue_turn(self):
        a = seg("— Vens?", "maria", "dialogue")
        b = seg("— Vou.", "joao", "dialogue")
        self.assertEqual(classify_pause(a, b), "turn")

    def test_dialogue_tag(self):
        self.assertEqual(
            classify_pause(seg("disse ela.", "narrator", "dialogue_tag"),
                           seg("— Vou.", "joao", "dialogue")),
            "tag")

    def test_dialogue_before_its_tag_is_short(self):
        self.assertEqual(
            classify_pause(seg("— Vou.", "joao", "dialogue"),
                           seg("disse ele.", "narrator", "dialogue_tag")),
            "line")

    def test_paragraph_between_types(self):
        self.assertEqual(
            classify_pause(seg("A noite caiu.", "narrator", "narration"),
                           seg("— Vens?", "maria", "dialogue")),
            "paragraph")

    def test_line_same_voice(self):
        self.assertEqual(
            classify_pause(seg("Primeira frase.", "narrator", "narration"),
                           seg("Segunda frase.", "narrator", "narration")),
            "line")

    def test_title(self):
        self.assertEqual(
            classify_pause(seg("Capítulo IV", "narrator", "narration"),
                           seg("Era uma vez.", "narrator", "narration")),
            "title")
        self.assertEqual(
            classify_pause(seg("PRÓLOGO", "narrator", "narration"),
                           seg("Era uma vez.", "narrator", "narration")),
            "title")

    def test_short_dialogue_is_not_a_title(self):
        self.assertEqual(
            classify_pause(seg("CLARO", "maria", "dialogue"),
                           seg("— Vou já.", "joao", "dialogue")),
            "turn")

    def test_break_categories(self):
        self.assertEqual(
            classify_pause({"is_chapter_break": True}, seg("x")), "chapter")
        self.assertEqual(
            classify_pause({"is_scene_break": True}, seg("x")), "scene")
        self.assertEqual(
            classify_pause({"is_chapter_break": True, "break_kind": "title"},
                           seg("x")), "title")

    def test_before_break_does_not_duplicate(self):
        self.assertEqual(
            classify_pause(seg("Fim.", "narrator", "narration"),
                           {"is_chapter_break": True}), "line")


class TestApplyPauses(unittest.TestCase):
    def setUp(self):
        self.cfg = dict(PAUSE_DEFAULTS)

    def test_fills_every_segment_and_zeroes_last(self):
        segments = [
            seg("Capítulo I"),
            seg("A noite caiu.", "narrator", "narration"),
            seg("— Vens?", "maria", "dialogue"),
            seg("— Vou.", "joao", "dialogue"),
        ]
        apply_pauses(segments, cfg=self.cfg)
        self.assertEqual(segments[0]["pause_ms"], self.cfg["title"])
        self.assertEqual(segments[1]["pause_ms"], self.cfg["paragraph"])
        self.assertEqual(segments[2]["pause_ms"], self.cfg["turn"])
        self.assertEqual(segments[-1]["pause_ms"], 0)
        self.assertEqual(segments[2]["pause_kind"], "turn")

    def test_breaks_use_their_category(self):
        segments = [
            seg("Fim do capítulo."),
            {"is_chapter_break": True},
            {"is_scene_break": True, "break_kind": "scene"},
            seg("Nova cena."),
        ]
        apply_pauses(segments, cfg=self.cfg)
        self.assertEqual(segments[1]["pause_ms"], self.cfg["chapter"])
        self.assertEqual(segments[2]["pause_ms"], self.cfg["scene"])

    def test_manual_pause_survives(self):
        segments = [seg("Primeira frase.", pause_ms=1234, pause_manual=True),
                    seg("Segunda frase.")]
        apply_pauses(segments, cfg=self.cfg)
        self.assertEqual(segments[0]["pause_ms"], 1234)

    def test_force_overrides_manual(self):
        segments = [seg("Primeira frase.", pause_ms=1234, pause_manual=True),
                    seg("Segunda frase.")]
        apply_pauses(segments, cfg=self.cfg, force=True)
        self.assertEqual(segments[0]["pause_ms"], self.cfg["line"])

    def test_ignored_dialogue_tag_recalculates_previous_pause(self):
        segments = [
            seg("— Vou.", "ana", "dialogue"),
            seg("disse ela.", "narrator", "dialogue_tag"),
            seg("— Volto.", "rui", "dialogue"),
        ]
        apply_pauses(segments, cfg=self.cfg,
                     ignore_types=("dialogue_tag",))
        self.assertEqual(segments[0]["pause_kind"], "turn")
        self.assertEqual(segments[0]["pause_ms"], self.cfg["turn"])
        self.assertEqual(segments[1]["pause_ms"], 0)
        self.assertEqual(segments[2]["pause_ms"], 0)

    def test_ignored_tag_at_end_zeroes_previous_audible_pause(self):
        segments = [
            seg("— Vou.", "ana", "dialogue"),
            seg("disse ela.", "narrator", "dialogue_tag"),
        ]
        apply_pauses(segments, cfg=self.cfg,
                     ignore_types=("dialogue_tag",))
        self.assertEqual(segments[0]["pause_ms"], 0)
        self.assertEqual(segments[1]["pause_ms"], 0)

    def test_config_overrides_and_clamps(self):
        cfg = pause_config({"pauses": {"turn": 999, "chapter": 999999,
                                       "line": "x"}})
        self.assertEqual(cfg["turn"], 999)
        self.assertEqual(cfg["chapter"], 15000)
        self.assertEqual(cfg["line"], PAUSE_DEFAULTS["line"])
        self.assertEqual(set(cfg), set(PAUSE_KEYS))

    def test_pause_seconds(self):
        self.assertAlmostEqual(pause_seconds({"pause_ms": 650}), 0.65)
        self.assertEqual(pause_seconds({}), 0.0)
        self.assertEqual(pause_seconds({"pause_ms": "abc"}), 0.0)


class TestSanitizeKeepsPauseData(unittest.TestCase):
    def test_type_is_preserved(self):
        from core.ollama_analyzer import sanitize_segments
        out = sanitize_segments([
            {"text": "— Vens?", "character_id": "maria",
             "emotion": "neutral", "type": "dialogue"},
            {"text": "A noite caiu.", "character_id": "narrator",
             "emotion": "neutral", "type": "narration"},
        ])
        self.assertEqual([s["type"] for s in out], ["dialogue", "narration"])
        self.assertTrue(all(s["pause_ms"] == 0 for s in out),
                        "a pausa passa a ser calculada por core.pauses")

    def test_scene_break_is_kept(self):
        from core.ollama_analyzer import sanitize_segments
        out = sanitize_segments([
            {"is_scene_break": True, "pause_ms": 1400},
            {"text": "Nova cena.", "character_id": "narrator",
             "emotion": "neutral", "type": "narration"},
        ])
        self.assertEqual(len(out), 2)
        self.assertTrue(out[0].get("is_scene_break"))
        self.assertEqual(out[0]["pause_ms"], 1400)

    def test_manual_pause_is_kept(self):
        from core.ollama_analyzer import sanitize_segments
        out = sanitize_segments([
            {"text": "A noite caiu.", "character_id": "narrator",
             "emotion": "neutral", "pause_ms": 900, "pause_manual": True},
        ])
        self.assertEqual(out[0]["pause_ms"], 900)


class TestAppPauseIntegration(unittest.TestCase):
    def _app(self):
        from ui.app import AudiobookApp

        app = AudiobookApp.__new__(AudiobookApp)
        app.user_settings = {"pauses": {"chapter": 4200, "title": 700}}
        app.characters = {"narrator": {"name": "Narrador"}}
        return app

    def test_chapter_pauses_use_settings(self):
        app = self._app()
        out = app._detect_and_insert_chapter_pauses([
            {"text": "Texto do capítulo anterior.", "character_id": "narrator"},
            {"text": "Capítulo II", "character_id": "narrator"},
            {"text": "Texto.", "character_id": "narrator"},
        ])
        self.assertEqual(out[1]["pause_ms"], 4200)
        self.assertEqual(out[2]["text"], "Capítulo II")
        self.assertEqual(out[3]["pause_ms"], 700)

    def test_no_break_before_first_title(self):
        app = self._app()
        out = app._detect_and_insert_chapter_pauses([
            {"text": "Capítulo I", "character_id": "narrator"},
            {"text": "Texto.", "character_id": "narrator"},
        ])
        self.assertEqual(out[0]["text"], "Capítulo I")
        self.assertEqual(out[1]["pause_ms"], 700)

    def test_pause_audio_skips_zero(self):
        app = self._app()

        class FakeTTS:
            def __init__(self):
                self.calls = []

            def create_silence(self, duration, filename):
                self.calls.append((duration, filename))
                return Path("x") / filename

        app.tts = FakeTTS()
        self.assertIsNone(app._pause_audio({"pause_ms": 0}))
        self.assertTrue(app._pause_audio({"pause_ms": 650}).endswith("s_pause_650.wav"))
        self.assertEqual(app.tts.calls, [(0.65, "s_pause_650.wav")])


class TestSplitSpeechTag(unittest.TestCase):
    chars = {
        "narrator": {"name": "Narrador"},
        "carlos": {"name": "Carlos", "description": "voz masculina"},
    }

    def _split(self, text, cid="carlos"):
        from core.post_processor import fix_known_errors
        return fix_known_errors([{
            "text": text, "character_id": cid, "emotion": "neutral",
            "type": "dialogue", "pace": 1.0, "pause_ms": 0,
        }], dict(self.chars))

    def test_dash_speech_is_separated_from_tag(self):
        out = self._split("— Vou — disse ele.")
        self.assertEqual([s["text"] for s in out], ["Vou", "disse ele."])
        self.assertEqual(out[0]["character_id"], "carlos")
        self.assertEqual(out[1]["character_id"], "narrator")
        self.assertEqual(out[0]["type"], "dialogue")
        self.assertEqual(out[1]["type"], "dialogue_tag")

    def test_pauses_after_split(self):
        out = apply_pauses(self._split("— Vou — disse ele."))
        self.assertEqual([s["pause_kind"] for s in out], ["line", "paragraph"])
        self.assertEqual(out[0]["pause_ms"], PAUSE_DEFAULTS["line"])

    def test_narration_prefix_is_split_too(self):
        out = self._split("Ela entrou. — Vou — disse ele.")
        self.assertEqual([s["text"] for s in out],
                         ["Ela entrou.", "Vou", "disse ele."])
        self.assertEqual([s["character_id"] for s in out],
                         ["narrator", "carlos", "narrator"])
        self.assertEqual([s["type"] for s in out],
                         ["narration", "dialogue", "dialogue_tag"])

    def test_first_person_tag_is_not_merged_back(self):
        out = self._split("— Vou — disse eu, a fechar a porta.")
        self.assertEqual([s["text"] for s in out],
                         ["Vou", "disse eu, a fechar a porta."])
        self.assertEqual([s["character_id"] for s in out], ["carlos", "carlos"])
        self.assertEqual([s["type"] for s in out], ["dialogue", "dialogue_tag"])

    def test_pause_after_leading_narration(self):
        out = apply_pauses(self._split("Ela entrou. — Vou — disse ele."))
        self.assertEqual(out[0]["pause_kind"], "paragraph")
        self.assertEqual(out[0]["pause_ms"], PAUSE_DEFAULTS["paragraph"])

    def test_dialogue_tag_with_dash_stays_tag_and_is_not_merged(self):
        from core.post_processor import fix_known_errors
        out = fix_known_errors([
            {"text": "— Não abria este envelope há mais de trinta anos",
             "character_id": "carlos", "emotion": "whisper",
             "type": "dialogue", "pace": 1.0, "pause_ms": 0},
            {"text": "— murmurou ele.", "character_id": "carlos",
             "emotion": "neutral", "type": "dialogue_tag",
             "pace": 1.0, "pause_ms": 0},
        ], dict(self.chars))
        self.assertEqual(
            [s["text"] for s in out],
            ["Não abria este envelope há mais de trinta anos", "murmurou ele."],
        )
        self.assertEqual([s["character_id"] for s in out],
                         ["carlos", "narrator"])
        self.assertEqual([s["type"] for s in out],
                         ["dialogue", "dialogue_tag"])

    def test_dialogue_tag_with_dash_and_narrator_stays_tag(self):
        from core.post_processor import fix_known_errors
        out = fix_known_errors([
            {"text": "— perguntou Inês.", "character_id": "narrator",
             "emotion": "neutral", "type": "dialogue_tag",
             "pace": 1.0, "pause_ms": 0},
        ], dict(self.chars))
        self.assertEqual([s["text"] for s in out], ["perguntou Inês."])
        self.assertEqual([s["type"] for s in out], ["dialogue_tag"])
        self.assertEqual([s["character_id"] for s in out], ["narrator"])

    def test_speech_is_not_merged_with_a_following_tag_typed_dialogue(self):
        from core.post_processor import fix_known_errors
        out = fix_known_errors([
            {"text": "— Boa tarde, trouxe uma coisa",
             "character_id": "carlos", "emotion": "neutral",
             "type": "dialogue", "pace": 1.0, "pause_ms": 0},
            {"text": "disse Carlos.", "character_id": "carlos",
             "emotion": "neutral", "type": "dialogue",
             "pace": 1.0, "pause_ms": 0},
        ], dict(self.chars))
        self.assertEqual([s["text"] for s in out],
                         ["Boa tarde, trouxe uma coisa", "disse Carlos."])
        self.assertEqual([s["type"] for s in out],
                         ["dialogue", "dialogue_tag"])
        self.assertEqual([s["character_id"] for s in out],
                         ["carlos", "narrator"])

    def test_normal_dialogue_cut_mid_sentence_still_merges(self):
        from core.post_processor import fix_known_errors
        out = fix_known_errors([
            {"text": "Ele chegou tarde", "character_id": "carlos",
             "emotion": "neutral", "type": "dialogue",
             "pace": 1.0, "pause_ms": 0},
            {"text": "e fechou a porta.", "character_id": "carlos",
             "emotion": "neutral", "type": "dialogue",
             "pace": 1.0, "pause_ms": 0},
        ], dict(self.chars))
        self.assertEqual([s["text"] for s in out],
                         ["Ele chegou tarde e fechou a porta."])

    def test_dialogue_with_reported_speech_is_not_a_tag(self):
        from core.post_processor import fix_known_errors
        out = fix_known_errors([
            {"text": "Disse que não.", "character_id": "carlos",
             "emotion": "neutral", "type": "dialogue",
             "pace": 1.0, "pause_ms": 0},
            {"text": "Disse Carlos que vinha.", "character_id": "carlos",
             "emotion": "neutral", "type": "dialogue",
             "pace": 1.0, "pause_ms": 0},
        ], dict(self.chars))
        self.assertEqual([s["text"] for s in out],
                         ["Disse que não.", "Disse Carlos que vinha."])
        self.assertEqual([s["type"] for s in out], ["dialogue", "dialogue"])

    def test_dialogue_tag_composite_with_two_dashes_is_still_split(self):
        from core.post_processor import fix_known_errors
        out = fix_known_errors([
            {"text": "— Olá — disse ela.", "character_id": "carlos",
             "emotion": "neutral", "type": "dialogue_tag",
             "pace": 1.0, "pause_ms": 0},
        ], dict(self.chars))
        self.assertEqual([s["text"] for s in out], ["Olá", "disse ela."])
        self.assertEqual([s["type"] for s in out],
                         ["dialogue", "dialogue_tag"])
        self.assertEqual([s["character_id"] for s in out],
                         ["carlos", "narrator"])

    def test_role_possessive_and_no_period_tags_are_not_merged(self):
        from core.post_processor import fix_known_errors
        for tag in ("perguntou o velho.", "murmurou ele"):
            out = fix_known_errors([
                {"text": "— Não abria este envelope há mais de trinta anos",
                 "character_id": "carlos", "emotion": "neutral",
                 "type": "dialogue", "pace": 1.0, "pause_ms": 0},
                {"text": tag, "character_id": "carlos",
                 "emotion": "neutral", "type": "dialogue",
                 "pace": 1.0, "pause_ms": 0},
            ], dict(self.chars))
            self.assertEqual(
                [s["text"] for s in out],
                ["Não abria este envelope há mais de trinta anos", tag],
                tag,
            )
            self.assertEqual([s["type"] for s in out],
                             ["dialogue", "dialogue_tag"], tag)
            self.assertEqual([s["character_id"] for s in out],
                             ["carlos", "narrator"], tag)
        # «disse a minha mãe.» tem possessivo de 1.ª pessoa: a etiqueta
        # mantém o falante original (voz narrativa em 1.ª pessoa), mas
        # continua separada da fala.
        out = fix_known_errors([
            {"text": "— Não abria este envelope há mais de trinta anos",
             "character_id": "carlos", "emotion": "neutral",
             "type": "dialogue", "pace": 1.0, "pause_ms": 0},
            {"text": "disse a minha mãe.", "character_id": "carlos",
             "emotion": "neutral", "type": "dialogue",
             "pace": 1.0, "pause_ms": 0},
        ], dict(self.chars))
        self.assertEqual(
            [s["text"] for s in out],
            ["Não abria este envelope há mais de trinta anos",
             "disse a minha mãe."],
        )
        self.assertEqual([s["type"] for s in out],
                         ["dialogue", "dialogue_tag"])

    def test_clitic_me_in_speech_is_not_first_person_narration(self):
        from core.post_processor import fix_known_errors
        out = fix_known_errors([
            {"text": "Como sabe da carta?", "character_id": "carlos",
             "emotion": "neutral", "type": "dialogue",
             "pace": 1.0, "pause_ms": 0},
            {"text": "A Marta contou-me. Disse que o senhor Candeias ficou "
                     "muito nervoso.", "character_id": "narrator",
             "emotion": "neutral", "type": "dialogue",
             "pace": 1.0, "pause_ms": 0},
            {"text": "Ele não ficou nervoso.", "character_id": "carlos",
             "emotion": "neutral", "type": "dialogue",
             "pace": 1.0, "pause_ms": 0},
        ], dict(self.chars))
        self.assertEqual(out[1]["character_id"], "narrator")

    def test_capitalised_short_reply_is_not_a_tag(self):
        from core.post_processor import fix_known_errors
        out = fix_known_errors([
            {"text": "Disse Carlos.", "character_id": "carlos",
             "emotion": "neutral", "type": "dialogue",
             "pace": 1.0, "pause_ms": 0},
        ], dict(self.chars))
        self.assertEqual([s["text"] for s in out], ["Disse Carlos."])
        self.assertEqual([s["type"] for s in out], ["dialogue"])
        self.assertEqual([s["character_id"] for s in out], ["carlos"])


class TestSettingsSave(unittest.TestCase):
    def test_pause_sliders_are_persisted(self):
        """A janela de definições guarda os sliders em settings['pauses']."""
        from ui import settings_window as sw

        saved = {}
        original = sw.save_settings
        sw.save_settings = lambda s: saved.update(s)
        try:
            win = sw.SettingsWindow.__new__(sw.SettingsWindow)
            win.settings = dict(sw.DEFAULT_SETTINGS)
            win.callback = None
            win._on_close = lambda: None

            class FakeSlider:
                def __init__(self, value):
                    self.value = value

                def get(self):
                    return self.value

            win._pause_sliders = {"turn": FakeSlider(500),
                                   "chapter": FakeSlider(4000)}
            win._save()
        finally:
            sw.save_settings = original

        self.assertEqual(saved["pauses"]["turn"], 500)
        self.assertEqual(saved["pauses"]["chapter"], 4000)
        # Categorias não mexidas mantêm o default.
        self.assertEqual(saved["pauses"]["line"], PAUSE_DEFAULTS["line"])

    def test_lru_flush_interval_can_be_disabled(self):
        """O slider do flush periódico grava 0 para o desativar."""
        from ui import settings_window as sw

        saved = {}
        original = sw.save_settings
        sw.save_settings = lambda s: saved.update(s)
        try:
            win = sw.SettingsWindow.__new__(sw.SettingsWindow)
            win.settings = dict(sw.DEFAULT_SETTINGS)
            win.callback = None
            win._on_close = lambda: None

            class FakeSlider:
                def get(self):
                    return 0

            win._slider_cache_lru_flush_interval = FakeSlider()
            win._save()
        finally:
            sw.save_settings = original

        self.assertEqual(saved["cache_lru_flush_interval"], 0)


if __name__ == "__main__":
    unittest.main()
