# test/test_voice_effects.py
# ─── Biblioteca de efeitos na voz do falante ────────────────────────────────

import asyncio
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import soundfile as sf

import ui.app as appmod
from cinema import sound_analyzer
from cinema.sound_analyzer import _has_voice_effect_hint
from cinema.voice_effects import (
    VOICE_EFFECTS, apply_voice_effects, build_filter_chain,
    collect_effect_specs, effect_label, effect_path, effect_prompt_options,
    is_effect_blocked, normalize_effect, normalize_event,
    strip_event_effects, strip_events_effects,
)


class TestVoiceEffectParsing(unittest.TestCase):
    def test_collects_new_and_legacy_effects(self):
        specs = collect_effect_specs({
            "voice_effects": [
                {"effect": "eco", "intensity": 1.5},
                {"effect": "reverb", "intensity": 0.3},
            ],
            "sounds": [{"sound": "echo"}, {"sound": "rain"}],
        })
        self.assertEqual([s["effect"] for s in specs], ["echo", "reverb"])
        self.assertEqual(specs[0]["intensity"], 1.0)
        self.assertAlmostEqual(specs[1]["intensity"], 0.3)

    def test_ignores_regular_sound_effects(self):
        self.assertEqual(collect_effect_specs({
            "sounds": [{"sound": "rain"}, {"sound": "thunder"}],
        }), [])

    def test_filter_chain_contains_echo_and_limiter(self):
        chain = build_filter_chain([{"effect": "echo", "intensity": 0.5}])
        self.assertIn("aecho=", chain)
        self.assertIn("alimiter=", chain)

    def test_library_has_the_common_voice_effects(self):
        for effect in ("telephone", "robot", "radio", "megaphone",
                       "chorus", "flanger", "tremolo", "underwater",
                       "deep", "chipmunk"):
            self.assertIn(effect, VOICE_EFFECTS)
            self.assertTrue(effect_label(effect))
            chain = build_filter_chain([{"effect": effect}])
            self.assertIn("alimiter=", chain, effect)
        self.assertIn("telephone", effect_prompt_options())
        self.assertIn("robot", effect_prompt_options())

    def test_portuguese_aliases_cover_phone_robot_and_radio(self):
        self.assertEqual(normalize_effect("ao telefone"), "telephone")
        self.assertEqual(normalize_effect("telefone"), "telephone")
        self.assertEqual(normalize_effect("voz robótica"), "robot")
        self.assertEqual(normalize_effect("robô"), "robot")
        self.assertEqual(normalize_effect("voz de rádio"), "radio")
        self.assertEqual(normalize_effect("debaixo de água"), "underwater")
        self.assertEqual(normalize_effect("voz grave"), "deep")
        self.assertEqual(normalize_effect("voz aguda"), "chipmunk")

    def test_phone_and_robot_filters_are_distinct(self):
        phone = build_filter_chain([{"effect": "telephone"}])
        robot = build_filter_chain([{"effect": "robot"}])
        self.assertIn("highpass=f=300", phone)
        self.assertIn("lowpass=f=3400", phone)
        self.assertIn("aeval=", robot)
        self.assertNotIn("aeval=", phone)
        self.assertNotEqual(phone, robot)

    def test_text_hint_does_not_match_unrelated_word(self):
        self.assertTrue(_has_voice_effect_hint("A voz ecoou na caverna."))
        self.assertTrue(_has_voice_effect_hint("As palavras ecoaram pelo vale."))
        self.assertFalse(_has_voice_effect_hint("Ele reconheceu o amigo."))
        self.assertFalse(_has_voice_effect_hint("A economia cresceu este ano."))
        self.assertFalse(_has_voice_effect_hint("O ecossistema está frágil."))

    def test_phone_and_robot_hints_are_specific(self):
        self.assertEqual(
            [e["effect"] for e in sound_analyzer.voice_effect_hints(
                "Ele falava ao telefone."
            )], ["telephone"]
        )
        self.assertEqual(
            [e["effect"] for e in sound_analyzer.voice_effect_hints(
                "Ele falou com uma voz robótica."
            )], ["robot"]
        )
        self.assertEqual(
            [e["effect"] for e in sound_analyzer.voice_effect_hints(
                "Sou um robô."
            )], ["robot"]
        )
        # "O telefone tocou" é um som ambiente, não uma voz ao telefone.
        self.assertFalse(_has_voice_effect_hint("O telefone tocou."))
        self.assertFalse(_has_voice_effect_hint("O robô entrou na sala."))

    def test_legacy_phone_effect_is_moved_out_of_sounds(self):
        normalized = normalize_event({
            "sounds": [{"sound": "telephone"}, {"sound": "rain"}],
        })
        self.assertEqual(
            [item["sound"] for item in normalized["sounds"]], ["rain"]
        )
        self.assertEqual(
            [item["effect"] for item in normalized["voice_effects"]],
            ["telephone"],
        )
        self.assertEqual(normalized["voice_effects"][0]["label_pt"], "Telefone")

    def test_portuguese_alias_is_normalized(self):
        specs = collect_effect_specs({"voice_effects": [{"effect": "ecoa"}]})
        self.assertEqual(specs[0]["effect"], "echo")

    def test_legacy_echo_is_moved_out_of_sounds(self):
        event = {
            "sounds": [{"sound": "echo"}, {"sound": "rain"}],
            "music": None,
        }
        normalized = normalize_event(event)
        self.assertEqual(
            [item["sound"] for item in normalized["sounds"]], ["rain"]
        )
        self.assertEqual(
            [item["effect"] for item in normalized["voice_effects"]], ["echo"]
        )

    def test_narrator_never_gets_voice_effect_specs(self):
        event = {
            "voice_effects": [{"effect": "reverb"}, {"effect": "echo"}],
            "sounds": [{"sound": "door_close"}],
        }
        self.assertEqual(collect_effect_specs(event, "narrator"), [])
        self.assertEqual(
            [s["effect"] for s in collect_effect_specs(event, "maria")],
            ["reverb", "echo"],
        )
        self.assertTrue(is_effect_blocked("reverb", "narrator"))
        self.assertFalse(is_effect_blocked("reverb", "maria"))

    def test_strip_event_effects_keeps_narrator_sounds_and_music(self):
        event = {
            "sounds": [{"sound": "door_close"}],
            "voice_effects": [{"effect": "reverb"}, {"effect": "echo"}],
            "music": {"music": "tense"},
        }
        clean, removed = strip_event_effects(event, "narrator")
        self.assertEqual(removed, 2)
        self.assertEqual(clean["voice_effects"], [])
        self.assertEqual([s["sound"] for s in clean["sounds"]], ["door_close"])
        self.assertEqual(clean["music"], {"music": "tense"})
        kept, removed = strip_event_effects(event, "maria")
        self.assertEqual(removed, 0)
        self.assertEqual(
            [e["effect"] for e in kept["voice_effects"]], ["reverb", "echo"]
        )

    def test_strip_events_effects_only_touches_the_narrator(self):
        segments = [{"character_id": "narrator"}, {"character_id": "maria"}]
        events = [
            {"voice_effects": [{"effect": "reverb"}],
             "sounds": [{"sound": "rain"}]},
            {"voice_effects": [{"effect": "reverb"}], "sounds": []},
        ]
        cleaned, removed = strip_events_effects(segments, events)
        self.assertEqual(removed, 1)
        self.assertEqual(cleaned[0]["voice_effects"], [])
        self.assertEqual([s["sound"] for s in cleaned[0]["sounds"]], ["rain"])
        self.assertEqual(cleaned[1]["voice_effects"][0]["effect"], "reverb")

    def test_sanitize_indices_keep_sound_events_aligned(self):
        from core.ollama_analyzer import sanitize_segments_with_indices

        raw = [
            {"text": "Bom dia.", "character_id": "maria"},
            {"text": "...", "character_id": "joao"},
            {"text": "Outra frase.", "character_id": "narrator"},
        ]
        segments, kept = sanitize_segments_with_indices(raw)
        self.assertEqual([s["text"] for s in segments],
                         ["Bom dia.", "Outra frase."])
        self.assertEqual(kept, [0, 2])
        events = [
            {"sounds": [{"sound": "rain"}]},
            {"sounds": [{"sound": "gunshot"}]},
            {"sounds": [{"sound": "door_close"}]},
        ]
        aligned = appmod._align_sound_events(events, raw, kept)
        self.assertEqual(
            [e["sounds"][0]["sound"] for e in aligned],
            ["rain", "door_close"],
        )

    def test_align_handles_nested_segments_without_crashing(self):
        raw = [[{"text": "Bom dia."}, {"text": "Boa noite."}]]
        events = [{"sounds": []}]
        self.assertEqual(
            appmod._align_sound_events(events, raw, [0, 1]), events
        )


class TestLocalActionSounds(unittest.TestCase):
    def test_frase_curta_com_acao_recebe_som_no_timing_novo(self):
        segments = [{
            "text": "João bateu a porta com força.",
            "character_id": "narrator", "emotion": "neutral",
        }]
        with mock.patch.object(
            sound_analyzer, "analyze_sounds_for_segment",
            side_effect=AssertionError("não devia chamar o Ollama"),
        ):
            result = asyncio.run(sound_analyzer.analyze_sounds_batch(
                "http://ollama", "modelo", segments,
            ))
        sounds = result[0]["sounds"]
        self.assertEqual([s["sound"] for s in sounds], ["door_close"])
        self.assertEqual(sounds[0]["trigger"], "bateu a porta")
        self.assertEqual(sounds[0]["offset_ms"], 1500)
        self.assertEqual(result[0]["voice_effects"], [])

    def test_frase_curta_sem_acao_fica_sem_sons(self):
        segments = [{
            "text": "Bom dia.", "character_id": "narrator",
            "emotion": "neutral",
        }]
        result = asyncio.run(sound_analyzer.analyze_sounds_batch(
            "http://ollama", "modelo", segments,
        ))
        self.assertEqual(result[0]["sounds"], [])


class TestSoundAnalyzerVoiceEffects(unittest.TestCase):
    class _Response:
        def raise_for_status(self):
            return None

        def json(self):
            return {"response": ""}

    def _analyze(self, payload, text="A voz ecoou na gruta.",
                 character_id=None):
        response = self._Response()
        response.json = lambda: {"response": payload}
        with mock.patch.object(sound_analyzer.requests, "post",
                               return_value=response):
            return asyncio.run(sound_analyzer.analyze_sounds_for_segment(
                "http://ollama", "modelo", text, "neutral",
                character_id=character_id,
            ))

    def test_reads_voice_effects_from_model(self):
        result = self._analyze(
            '{"sounds": [{"sound": "rain"}], '
            '"voice_effects": [{"effect": "eco", "intensity": 0.6}], '
            '"music": null}'
        )
        self.assertEqual([e["effect"] for e in result["voice_effects"]],
                         ["echo"])
        self.assertEqual([s["sound"] for s in result["sounds"]], ["rain"])

    def test_reads_new_effects_from_model(self):
        result = self._analyze(
            '{"sounds": [], '
            '"voice_effects": [{"effect": "telephone", "intensity": 0.6}, '
            '{"effect": "robot", "intensity": 0.4}], '
            '"music": null}'
        )
        self.assertEqual(
            [e["effect"] for e in result["voice_effects"]],
            ["telephone", "robot"],
        )
        self.assertEqual(result["voice_effects"][0]["label_pt"], "Telefone")

    def test_prompt_formats_with_the_whole_library(self):
        prompt = sound_analyzer.SOUND_PROMPT_TEMPLATE.format(
            text="Ele falava ao telefone.",
            available_sfx="rain",
            available_voice_effects=effect_prompt_options(),
            available_music="sad",
        )
        for effect in VOICE_EFFECTS:
            self.assertIn(effect, prompt)
        self.assertIn("telephone", prompt)
        self.assertIn("robot", prompt)

    def test_text_hint_adds_echo_when_model_omits_it(self):
        result = self._analyze(
            '{"sounds": [], "voice_effects": [], "music": null}'
        )
        self.assertEqual(result["voice_effects"][0]["effect"], "echo")
        self.assertGreater(result["voice_effects"][0]["intensity"], 0)

    def test_text_hint_adds_telephone_when_model_omits_it(self):
        result = self._analyze(
            '{"sounds": [], "voice_effects": [], "music": null}',
            text="Ele falava ao telefone, do outro lado da linha.",
        )
        self.assertEqual(
            [e["effect"] for e in result["voice_effects"]], ["telephone"]
        )

    def test_ollama_failure_keeps_explicit_echo_hint(self):
        with mock.patch.object(sound_analyzer.requests, "post",
                               side_effect=RuntimeError("offline")):
            result = asyncio.run(sound_analyzer.analyze_sounds_for_segment(
                "http://ollama", "modelo", "A voz ecoou na gruta.", "neutral"
            ))
        self.assertEqual(result["voice_effects"][0]["effect"], "echo")

    def test_narrator_hints_have_no_voice_effects(self):
        text = "A voz ecoou na caverna."
        self.assertEqual(
            sound_analyzer.voice_effect_hints(text, "narrator"), []
        )
        self.assertTrue(sound_analyzer.voice_effect_hints(text, "maria"))

    def test_narrator_result_drops_voice_effects_from_model(self):
        result = self._analyze(
            '{"sounds": [{"sound": "door_close"}], '
            '"voice_effects": [{"effect": "reverb", "intensity": 0.6}], '
            '"music": {"music": "tense"}}',
            text="João bateu a porta com força.",
            character_id="narrator",
        )
        self.assertEqual(result["voice_effects"], [])
        self.assertEqual([s["sound"] for s in result["sounds"]], ["door_close"])
        self.assertEqual(result["music"]["music"], "tense")

    def test_character_result_keeps_voice_effects(self):
        result = self._analyze(
            '{"sounds": [], "voice_effects": [{"effect": "reverb"}], '
            '"music": null}',
            text="A voz ecoou na caverna.",
            character_id="maria",
        )
        self.assertEqual(
            [e["effect"] for e in result["voice_effects"]], ["reverb"]
        )


class TestVoiceEffectAudio(unittest.TestCase):
    def test_every_effect_produces_valid_wav(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "voz.wav"
            sr = 24000
            t = np.linspace(0, 0.35, int(sr * 0.35), endpoint=False)
            sf.write(
                source,
                (0.2 * np.sin(2 * np.pi * 220 * t)).astype(np.float32),
                sr,
            )
            for effect in VOICE_EFFECTS:
                specs = [{"effect": effect, "intensity": 0.45}]
                destination = effect_path(source, specs)
                with self.subTest(effect=effect):
                    ok = apply_voice_effects(
                        source, destination, specs, lambda _m: None
                    )
                    self.assertTrue(ok, effect)
                    info = sf.info(str(destination))
                    self.assertEqual(info.samplerate, 24000)
                    self.assertGreater(info.frames, 0)

    def test_echo_extends_the_voice(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "voz.wav"
            sr = 24000
            t = np.linspace(0, 0.4, int(sr * 0.4), endpoint=False)
            audio = (0.2 * np.sin(2 * np.pi * 220 * t)).astype(np.float32)
            sf.write(source, audio, sr)
            destination = effect_path(source, [
                {"effect": "echo", "intensity": 0.5}
            ])

            ok = apply_voice_effects(
                source, destination,
                [{"effect": "echo", "intensity": 0.5}],
                lambda _message: None,
            )

            self.assertTrue(ok)
            self.assertTrue(destination.exists())
            before = sf.info(str(source)).frames
            after = sf.info(str(destination)).frames
            self.assertGreater(after, before + int(0.2 * sr))

    def test_controller_applies_effect_without_touching_base(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "seg_00000.wav"
            sr = 24000
            t = np.linspace(0, 0.3, int(sr * 0.3), endpoint=False)
            sf.write(source, (0.2 * np.sin(2 * np.pi * 180 * t)).astype(np.float32), sr)

            host = appmod.AudiobookController.__new__(
                appmod.AudiobookController
            )
            host._production_mode = "cinema"
            host._gen_sound_events = [{
                "sounds": [{"sound": "echo"}],
                "voice_effects": [],
            }]
            host.sound_events = []
            host.log = lambda _message: None

            with_effect = appmod.AudiobookController._voice_with_effects(
                host, 0, str(source)
            )

            self.assertNotEqual(with_effect, str(source))
            self.assertTrue(Path(with_effect).exists())
            self.assertIn("_fx_echo_", Path(with_effect).name)
            self.assertTrue(source.exists())
            self.assertAlmostEqual(
                sf.info(with_effect).frames / sr, sf.info(str(source)).frames / sr,
                delta=2.0,
            )

    def test_controller_never_applies_voice_effect_to_narrator(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "seg_00000.wav"
            sr = 24000
            t = np.linspace(0, 0.3, int(sr * 0.3), endpoint=False)
            sf.write(source, (0.2 * np.sin(2 * np.pi * 180 * t)).astype(np.float32), sr)

            host = appmod.AudiobookController.__new__(
                appmod.AudiobookController
            )
            host._production_mode = "cinema"
            host.segments = [{"character_id": "narrator", "text": "A voz ecoou."}]
            host._gen_sound_events = [{
                "sounds": [{"sound": "door_close"}],
                "voice_effects": [{"effect": "reverb"}, {"effect": "echo"}],
            }]
            host.sound_events = []
            host.log = lambda _message: None

            untouched = appmod.AudiobookController._voice_with_effects(
                host, 0, str(source)
            )
            self.assertEqual(untouched, str(source))

            host.segments = [{"character_id": "maria", "text": "A voz ecoou."}]
            with_effect = appmod.AudiobookController._voice_with_effects(
                host, 0, str(source)
            )
            self.assertNotEqual(with_effect, str(source))
            self.assertIn("_fx_", Path(with_effect).name)


if __name__ == "__main__":
    unittest.main(verbosity=2)
