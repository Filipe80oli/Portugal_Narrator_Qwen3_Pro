# test/test_cinema_timeline.py
# ─── Timeline Cinema: música contínua, crossfades e SFX absolutos ────────────

import asyncio
import json
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import soundfile as sf

from cinema import sound_db as sound_db_module
from cinema.sound_db import SoundDB
from cinema.timeline import (
    build_cinema_timeline, save_timeline, summarize_timeline, _union_seconds,
)


def _make_wav(path: Path, seconds: float = 1.0, sr: int = 24000) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), np.zeros(int(sr * seconds), dtype=np.float32), sr)
    return str(path)


def _entry(path: str, segment_index: int, kind: str = "voice",
           duration: float = 10.0) -> dict:
    return {
        "path": path,
        "segment_index": segment_index,
        "kind": kind,
        "duration": duration,
    }


class TestTimelineMusic(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.voice = _make_wav(self.root / "voice.wav")
        self.music_sad = _make_wav(self.root / "sad.wav")
        self.music_peaceful = _make_wav(self.root / "peaceful.wav")

    def tearDown(self):
        self.tmp.cleanup()

    def _build(self, segments, events, entries, **kwargs):
        return build_cinema_timeline(
            segments, events, entries,
            sfx_resolver=lambda _name: None,
            music_resolver=kwargs.pop(
                "music_resolver",
                lambda name: self.music_sad if "sad" in name else self.music_peaceful,
            ),
            log_fn=lambda _msg: None,
            **kwargs,
        )

    def test_music_bridges_short_gap_and_merges_same_track(self):
        segments = [{"text": "a"}, {"text": "b"}, {"text": "c"}]
        events = [
            {"sounds": [], "music": {"music": "sad", "music_volume": -20}},
            {"sounds": [], "music": None},
            {"sounds": [], "music": {"music": "sad", "music_volume": -20}},
        ]
        entries = [_entry(self.voice, i) for i in range(3)]

        timeline = self._build(segments, events, entries)

        self.assertEqual(len(timeline["music"]), 1)
        span = timeline["music"][0]
        self.assertAlmostEqual(span["start"], 0.0)
        self.assertAlmostEqual(span["end"], 30.0)
        self.assertAlmostEqual(timeline["stats"]["music_seconds"], 30.0)

    def test_long_gap_keeps_the_previous_style(self):
        # 30 s sem cue nenhum, com bridge de 5 s: antes a música parava aos
        # 10 s e voltava aos 30 s. Agora o leito é contínuo — a faixa que está
        # a tocar continua (o exportador repete o ficheiro) e não há mudança
        # de estilo porque a análise não indicou nenhuma.
        segments = [{"text": "a"}, {"text": "b"}, {"text": "c"}, {"text": "d"}]
        events = [
            {"sounds": [], "music": {"music": "sad"}},
            {"sounds": [], "music": None},
            {"sounds": [], "music": None},
            {"sounds": [], "music": {"music": "sad"}},
        ]
        entries = [_entry(self.voice, i) for i in range(4)]

        timeline = self._build(
            segments, events, entries, music_bridge_s=5.0
        )

        self.assertEqual(len(timeline["music"]), 1)
        span = timeline["music"][0]
        self.assertEqual(span["style"], "sad")
        self.assertAlmostEqual(span["start"], 0.0)
        self.assertAlmostEqual(span["end"], 40.0)
        self.assertAlmostEqual(timeline["stats"]["music_coverage"], 1.0)

    def test_continuous_music_can_be_disabled(self):
        # A definição antiga continua a existir: sem leito contínuo, o gap
        # longo volta a separar dois trechos.
        segments = [{"text": "a"}, {"text": "b"}, {"text": "c"}, {"text": "d"}]
        events = [
            {"sounds": [], "music": {"music": "sad"}},
            {"sounds": [], "music": None},
            {"sounds": [], "music": None},
            {"sounds": [], "music": {"music": "sad"}},
        ]
        entries = [_entry(self.voice, i) for i in range(4)]

        timeline = self._build(
            segments, events, entries, music_bridge_s=5.0,
            music_continuous=False,
        )

        self.assertEqual(len(timeline["music"]), 2)
        self.assertAlmostEqual(timeline["music"][0]["end"], 10.0)
        self.assertAlmostEqual(timeline["music"][1]["start"], 30.0)
        self.assertFalse(timeline["stats"]["music_continuous"])

    def test_bed_starts_at_zero_and_ends_with_the_last_word(self):
        # O primeiro cue só aparece no segundo 20 e o último acaba aos 25: a
        # música tem de existir desde o início e até ao último sample.
        segments = [{"text": "a"}, {"text": "b"}, {"text": "c"}]
        events = [
            {"sounds": [], "music": None},
            {"sounds": [], "music": {"music": "sad"}},
            {"sounds": [], "music": {"music": "sad"}},
        ]
        entries = [
            _entry(self.voice, 0, "voice", 10.0),
            _entry(self.voice, 1, "voice", 5.0),
            _entry(self.voice, 2, "voice", 5.0),
        ]
        timeline = self._build(segments, events, entries)

        self.assertEqual(len(timeline["music"]), 1)
        span = timeline["music"][0]
        self.assertAlmostEqual(span["start"], 0.0)
        self.assertAlmostEqual(span["end"], 20.0)
        self.assertAlmostEqual(timeline["stats"]["music_seconds"], 20.0)

    def test_change_only_happens_at_a_cue(self):
        # sad durante 20 s, depois peaceful: uma única mudança, no cue.
        segments = [{"text": "a"}, {"text": "b"}]
        events = [
            {"sounds": [], "music": {"music": "sad"}},
            {"sounds": [], "music": {"music": "peaceful"}},
        ]
        entries = [_entry(self.voice, 0, "voice", 20.0),
                   _entry(self.voice, 1, "voice", 10.0)]
        timeline = self._build(segments, events, entries,
                               music_crossfade_s=4.0)

        self.assertEqual([span["style"] for span in timeline["music"]],
                         ["sad", "peaceful"])
        self.assertAlmostEqual(timeline["music"][1]["start"], 18.0)
        self.assertAlmostEqual(timeline["stats"]["music_coverage"], 1.0)

    def test_silence_cue_stops_the_bed(self):
        # "silence" é a única indicação que cala a música; o cue seguinte
        # volta a levantar o leito.
        segments = [{"text": "a"}, {"text": "b"}, {"text": "c"}]
        events = [
            {"sounds": [], "music": {"music": "sad"}},
            {"sounds": [], "music": {"music": "silence"}},
            {"sounds": [], "music": {"music": "sad"}},
        ]
        entries = [_entry(self.voice, i) for i in range(3)]
        timeline = self._build(segments, events, entries)

        self.assertEqual(len(timeline["music"]), 2)
        self.assertAlmostEqual(timeline["music"][0]["end"], 10.0)
        self.assertAlmostEqual(timeline["music"][1]["start"], 20.0)
        self.assertAlmostEqual(timeline["stats"]["music_silence_seconds"], 10.0)

    def test_no_cues_uses_the_default_style_for_the_whole_book(self):
        segments = [{"text": "a"}, {"text": "b"}]
        events = [{"sounds": [], "music": None}, {"sounds": [], "music": None}]
        entries = [_entry(self.voice, i) for i in range(2)]
        timeline = self._build(segments, events, entries,
                               music_default_style="peaceful")

        self.assertEqual(len(timeline["music"]), 1)
        span = timeline["music"][0]
        self.assertEqual(span["style"], "peaceful")
        self.assertAlmostEqual(span["start"], 0.0)
        self.assertAlmostEqual(span["end"], 20.0)
        self.assertEqual(timeline["stats"]["music_default_style"], "peaceful")

    def test_no_cues_and_no_default_file_says_so(self):
        segments = [{"text": "a"}]
        events = [{"sounds": [], "music": None}]
        timeline = self._build(
            segments, events, [_entry(self.voice, 0)],
            music_resolver=lambda _name: None,
            music_default_style="peaceful",
        )
        self.assertEqual(timeline["music"], [])
        self.assertEqual(timeline["stats"]["missing_music"], ["peaceful"])
        self.assertEqual(timeline["stats"]["music_seconds"], 0.0)

    def test_string_music_cue_is_accepted(self):
        # Formato antigo: `{"music": "sad"}` em vez do objeto.
        segments = [{"text": "a"}]
        events = [{"sounds": [], "music": "sad"}]
        timeline = self._build(segments, events, [_entry(self.voice, 0)])
        self.assertEqual(len(timeline["music"]), 1)
        self.assertEqual(timeline["music"][0]["style"], "sad")

    def test_different_style_crossfades_instead_of_cutting(self):
        segments = [{"text": "a"}, {"text": "b"}]
        events = [
            {"sounds": [], "music": {"music": "sad"}},
            {"sounds": [], "music": {"music": "peaceful"}},
        ]
        entries = [_entry(self.voice, i) for i in range(2)]

        timeline = self._build(
            segments, events, entries, music_crossfade_s=4.0
        )

        self.assertEqual(len(timeline["music"]), 2)
        first, second = timeline["music"]
        self.assertAlmostEqual(first["end"], 12.0)
        self.assertAlmostEqual(second["start"], 8.0)
        self.assertAlmostEqual(first["fade_out_s"], 4.0)
        self.assertAlmostEqual(second["fade_in_s"], 4.0)
        # A cobertura é 20 s; a soma dos spans é 24 s por causa do overlap.
        self.assertAlmostEqual(timeline["stats"]["music_seconds"], 20.0)

    def test_music_spans_respect_voice_and_pause_windows(self):
        segments = [{"text": "a"}, {"text": "b"}]
        events = [
            {"sounds": [], "music": {"music": "sad"}},
            {"sounds": [], "music": {"music": "peaceful"}},
        ]
        entries = [
            _entry(self.voice, 0, "voice", 5.0),
            _entry(self.voice, 0, "pause", 2.0),
            _entry(self.voice, 1, "voice", 5.0),
        ]
        timeline = self._build(
            segments, events, entries, music_crossfade_s=1.0
        )
        self.assertAlmostEqual(timeline["segments"][0]["start"], 0.0)
        self.assertAlmostEqual(timeline["segments"][0]["end"], 7.0)
        self.assertAlmostEqual(timeline["segments"][1]["start"], 7.0)
        self.assertAlmostEqual(timeline["segments"][1]["end"], 12.0)


class TestTimelineSfx(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.voice = _make_wav(self.root / "voice.wav")
        self.sfx = _make_wav(self.root / "sfx.wav")
        # Ficheiro folgado: os testes de fades pedem cues de 3–6 s.
        self.long_sfx = _make_wav(self.root / "long.wav", 10.0)

    def tearDown(self):
        self.tmp.cleanup()

    def test_before_during_and_after_have_absolute_positions(self):
        segments = [{"text": "a"}, {"text": "b"}]
        events = [
            {"sounds": [
                {"sound": "thunder", "duration": 2, "position": "before",
                 "volume": -4},
                {"sound": "rain", "duration": 3, "position": "during",
                 "volume": -8, "offset_ms": 3000},
                {"sound": "door", "duration": 1, "position": "after",
                 "volume": -10},
            ], "music": None},
            {"sounds": [
                {"sound": "steps", "duration": 2, "position": "during",
                 "volume": -12},
            ], "music": None},
        ]
        entries = [
            _entry(self.voice, 0, "voice", 10.0),
            _entry(self.voice, 0, "pause", 2.0),
            _entry(self.voice, 1, "voice", 10.0),
        ]
        timeline = build_cinema_timeline(
            segments, events, entries,
            sfx_resolver=lambda _name: self.sfx,
            music_resolver=lambda _name: None,
            log_fn=lambda _msg: None,
        )

        starts = {(item["sound"], item["position"]): item["start"]
                  for item in timeline["sfx"]}
        self.assertEqual(starts[("thunder", "before")], 0.0)
        self.assertEqual(starts[("rain", "during")], 3.0)
        self.assertEqual(starts[("door", "after")], 10.0)
        self.assertEqual(starts[("steps", "during")], 12.0)
        self.assertAlmostEqual(timeline["timeline_seconds"], 22.0)

    def test_segment_missing_from_audio_is_removed(self):
        segments = [{"text": "a"}, {"text": "b"}, {"text": "c"}]
        events = [
            {"sounds": [], "music": {"music": "sad"}},
            {"sounds": [{"sound": "rain", "duration": 2}],
             "music": {"music": "tense"}},
            {"sounds": [{"sound": "door", "duration": 1}],
             "music": {"music": "sad"}},
        ]
        entries = [
            _entry(self.voice, 0, "voice", 5.0),
            _entry(self.voice, 2, "voice", 5.0),
        ]
        timeline = build_cinema_timeline(
            segments, events, entries,
            sfx_resolver=lambda _name: self.sfx,
            music_resolver=lambda _name: self.sfx,
            log_fn=lambda _msg: None,
        )

        self.assertEqual([s["index"] for s in timeline["segments"]], [0, 2])
        self.assertEqual([s["sound"] for s in timeline["sfx"]], ["door"])
        self.assertAlmostEqual(timeline["segments"][1]["start"], 5.0)
        # O segmento 1 ("tense") não entrou no áudio; os dois "sad" ficam
        # adjacentes e são fundidos num único trecho contínuo.
        self.assertEqual(len(timeline["music"]), 1)
        self.assertEqual(timeline["music"][0]["style"], "sad")

    def test_missing_files_are_reported_but_still_timed(self):
        segments = [{"text": "a"}]
        events = [{
            "sounds": [{"sound": "unicorn", "duration": 1}],
            "music": {"music": "epic"},
        }]
        timeline = build_cinema_timeline(
            segments, events, [_entry(self.voice, 0, "voice", 5.0)],
            sfx_resolver=lambda _name: None,
            music_resolver=lambda _name: None,
            log_fn=lambda _msg: None,
        )
        self.assertEqual(timeline["stats"]["missing_sfx"], ["unicorn"])
        self.assertEqual(timeline["stats"]["missing_music"], ["epic"])
        self.assertEqual(timeline["sfx"][0]["path"], "")
        # Sem ficheiro de música não há span nenhum (um span vazio seria
        # silêncio na mesma) — e o estilo em falta continua reportado.
        self.assertEqual(timeline["music"], [])
        self.assertEqual(timeline["stats"]["music_seconds"], 0.0)

    def test_sfx_fades_fit_the_type_and_duration(self):
        segments = [{"text": "a"}]
        events = [{"sounds": [
            {"sound": "thunder", "duration": 3, "position": "during"},
            {"sound": "rain", "duration": 6, "position": "during"},
            {"sound": "rain", "duration": 1, "position": "during"},
        ], "music": None}]
        timeline = build_cinema_timeline(
            segments, events, [_entry(self.voice, 0, "voice", 10.0)],
            sfx_resolver=lambda _name: self.long_sfx,
            music_resolver=lambda _name: None,
            log_fn=lambda _msg: None,
        )
        by_duration = {item["duration"]: item for item in timeline["sfx"]}

        thunder = by_duration[3.0]
        self.assertFalse(thunder["sustained"])
        self.assertAlmostEqual(thunder["fade_in_s"], 0.05)
        self.assertAlmostEqual(thunder["fade_out_s"], 0.35)

        rain = by_duration[6.0]
        self.assertTrue(rain["sustained"])
        self.assertAlmostEqual(rain["fade_in_s"], 1.2)
        self.assertAlmostEqual(rain["fade_out_s"], 1.8)

        # Um som de 1 s não pode ter 1,2 s de fade: 40% é o limite.
        short = by_duration[1.0]
        self.assertAlmostEqual(short["fade_in_s"], 0.4)
        self.assertAlmostEqual(short["fade_out_s"], 0.4)

    def test_union_seconds_does_not_double_count_overlaps(self):
        spans = [
            {"start": 0, "end": 10},
            {"start": 8, "end": 20},
            {"start": 20, "end": 25},
        ]
        self.assertAlmostEqual(_union_seconds(spans), 25.0)


class TestTimelineSfxSpeed(unittest.TestCase):
    """A velocidade da narração move e estica os cues de som."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.voice = _make_wav(self.root / "voice.wav")
        self.long_sfx = _make_wav(self.root / "long.wav", 10.0)
        self.short_sfx = _make_wav(self.root / "short.wav", 1.0)

    def tearDown(self):
        self.tmp.cleanup()

    def _build(self, segments, events, entries, source=None, **kwargs):
        return build_cinema_timeline(
            segments, events, entries,
            sfx_resolver=lambda _name: (
                self.long_sfx if source is None else source
            ),
            music_resolver=lambda _name: None,
            log_fn=lambda _msg: None,
            **kwargs,
        )

    def _during(self, duration=2, offset_ms=3000):
        return [{"sounds": [{"sound": "thunder", "duration": duration,
                             "position": "during", "offset_ms": offset_ms,
                             "volume": -6}],
                 "music": None}]

    def test_slower_narration_pushes_and_stretches_the_cue(self):
        timeline = self._build(
            [{"text": "a", "pace": 1.0}], self._during(),
            [_entry(self.voice, 0, "voice", 12.5)], narration_speed=0.8,
        )
        cue = timeline["sfx"][0]
        # A 0.8x a voz dura 25% mais: os 3 s caem em 3,75 s e o som ocupa 2,5 s.
        self.assertAlmostEqual(cue["start"], 3.75)
        self.assertAlmostEqual(cue["duration"], 2.5)
        self.assertAlmostEqual(cue["end"], 6.25)
        self.assertAlmostEqual(cue["time_scale"], 1.25)
        self.assertEqual(timeline["narration_speed"], 0.8)

    def test_faster_narration_shortens_the_cue(self):
        timeline = self._build(
            [{"text": "a"}], self._during(duration=4, offset_ms=2000),
            [_entry(self.voice, 0, "voice", 8.0)], narration_speed=1.25,
        )
        cue = timeline["sfx"][0]
        self.assertAlmostEqual(cue["start"], 1.6)
        self.assertAlmostEqual(cue["duration"], 3.2)
        self.assertAlmostEqual(cue["time_scale"], 0.8)

    def test_default_speed_keeps_the_analysis_timing(self):
        timeline = self._build(
            [{"text": "a"}], self._during(),
            [_entry(self.voice, 0, "voice", 10.0)],
        )
        cue = timeline["sfx"][0]
        self.assertAlmostEqual(cue["start"], 3.0)
        self.assertAlmostEqual(cue["duration"], 2.0)
        self.assertAlmostEqual(cue["time_scale"], 1.0)
        self.assertEqual(timeline["narration_speed"], 1.0)

    def test_segment_pace_multiplies_the_global_speed(self):
        timeline = self._build(
            [{"text": "a", "pace": 1.2}],
            self._during(duration=3, offset_ms=3000),
            [_entry(self.voice, 0, "voice", 7.5)], narration_speed=1.25,
        )
        cue = timeline["sfx"][0]
        # 1,2 × 1,25 = 1,5 → dois terços do tempo natural.
        self.assertAlmostEqual(cue["start"], 2.0)
        self.assertAlmostEqual(cue["duration"], 2.0)
        self.assertAlmostEqual(cue["time_scale"], 2.0 / 3.0, places=4)

    def test_effective_pace_is_clamped_like_the_engine(self):
        # Os motores clampam o pace a 0,5–2,0; a timeline tem de fazer o mesmo,
        # senão afasta-se do áudio que foi realmente gerado.
        slower = self._build(
            [{"text": "a", "pace": 0.5}],
            self._during(duration=2, offset_ms=1000),
            [_entry(self.voice, 0, "voice", 10.0)], narration_speed=0.5,
        )["sfx"][0]
        self.assertAlmostEqual(slower["start"], 2.0)
        self.assertAlmostEqual(slower["duration"], 4.0)

        faster = self._build(
            [{"text": "a", "pace": 2.0}],
            self._during(duration=2, offset_ms=2000),
            [_entry(self.voice, 0, "voice", 6.0)], narration_speed=1.3,
        )["sfx"][0]
        self.assertAlmostEqual(faster["start"], 1.0)
        self.assertAlmostEqual(faster["duration"], 1.0)

    def test_impact_never_asks_for_more_audio_than_the_file_has(self):
        timeline = self._build(
            [{"text": "a"}], self._during(duration=3, offset_ms=0),
            [_entry(self.voice, 0, "voice", 5.0)],
            source=self.short_sfx, narration_speed=0.8,
        )
        cue = timeline["sfx"][0]
        # 3 s a 0.8x seriam 3,75 s, mas o ficheiro só tem 1 s: sem silêncio
        # acrescentado e sem esperar áudio que não existe.
        self.assertAlmostEqual(cue["duration"], 1.0)
        self.assertFalse(cue["loop"])

    def test_ambience_loops_when_the_window_is_longer_than_the_file(self):
        events = [{"sounds": [{"sound": "rain", "duration": 6,
                               "position": "during", "volume": -10}],
                   "music": None}]
        timeline = self._build(
            [{"text": "a"}], events, [_entry(self.voice, 0, "voice", 10.0)],
            source=self.short_sfx, narration_speed=0.8,
        )
        cue = timeline["sfx"][0]
        self.assertAlmostEqual(cue["duration"], 7.5)
        self.assertTrue(cue["loop"])
        self.assertTrue(cue["sustained"])

    def test_before_and_after_stay_anchored_to_the_voice(self):
        segments = [{"text": "a"}, {"text": "b"}]
        events = [
            {"sounds": [], "music": None},
            {"sounds": [
                {"sound": "thunder", "duration": 2, "position": "before"},
                {"sound": "door", "duration": 2, "position": "after"},
            ], "music": None},
        ]
        entries = [
            _entry(self.voice, 0, "voice", 5.0),
            _entry(self.voice, 0, "pause", 2.0),
            _entry(self.voice, 1, "voice", 5.0),
        ]
        timeline = self._build(segments, events, entries, narration_speed=0.8)
        by_sound = {item["sound"]: item for item in timeline["sfx"]}
        # O trovão passa a durar 2,5 s e continua a acabar quando a voz começa
        # (7 s, já depois da pausa); a porta continua a entrar no fim da voz.
        self.assertAlmostEqual(by_sound["thunder"]["duration"], 2.5)
        self.assertAlmostEqual(by_sound["thunder"]["end"], 7.0)
        self.assertAlmostEqual(by_sound["door"]["start"], 12.0)

    def test_music_spans_are_not_touched_by_the_speed(self):
        events = [{"sounds": [], "music": {"music": "sad",
                                             "music_volume": -20}}]
        timeline = build_cinema_timeline(
            [{"text": "a"}], events, [_entry(self.voice, 0, "voice", 10.0)],
            sfx_resolver=lambda _name: None,
            music_resolver=lambda _name: self.long_sfx,
            log_fn=lambda _msg: None,
            narration_speed=0.8,
        )
        span = timeline["music"][0]
        self.assertAlmostEqual(span["start"], 0.0)
        self.assertAlmostEqual(span["end"], 10.0)
        self.assertNotIn("time_scale", span)


class TestTimelinePersistence(unittest.TestCase):
    def test_save_and_summary(self):
        with tempfile.TemporaryDirectory() as tmp:
            timeline = {
                "total_seconds": 120,
                "music": [],
                "sfx": [],
                "stats": {
                    "music_spans": 2, "music_seconds": 90,
                    "sfx": 4, "missing_music": [], "missing_sfx": ["x"],
                },
            }
            path = Path(tmp) / "filme.cinema.json"
            self.assertEqual(save_timeline(timeline, path), str(path))
            self.assertEqual(
                json.loads(path.read_text(encoding="utf-8"))["total_seconds"],
                120,
            )
            summary = summarize_timeline(timeline)
            self.assertIn("2 trecho(s)", summary)
            self.assertIn("1.5 min", summary)
            self.assertIn("1 som(ns) em falta", summary)


class TestSoundResolution(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        for folder, name in [
            ("music", "sad"), ("music", "romantic"), ("music", "peaceful"),
            ("ambience", "sad"), ("city", "traffic"),
            ("interior", "clock_ticking"), ("interior", "fire_crackle"),
            ("interior", "footsteps"), ("nature", "rain"),
        ]:
            _make_wav(self.root / folder / f"{name}.wav", 0.1)
        self.patch = mock.patch.object(
            sound_db_module, "SOUNDS_DIR", self.root
        )
        self.patch.start()
        self.db = SoundDB()

    def tearDown(self):
        self.patch.stop()
        self.tmp.cleanup()

    def test_music_aliases_stay_inside_music_folder(self):
        self.assertEqual(self.db.find_music("melancholy").name, "sad.wav")
        self.assertEqual(
            self.db.find_music("melancholy").parent.name, "music"
        )
        self.assertEqual(self.db.find_music("nostalgic").name, "romantic.wav")
        self.assertIsNone(self.db.find_music("pen_scratch"))
        # "traffic" só existe como efeito e nunca pode virar música.
        self.assertIsNone(self.db.find_music("nostalgic traffic"))

    def test_effect_fuzzy_no_longer_matches_unrelated_sound(self):
        self.assertIsNone(self.db.find_effect("pen_scratch"))
        self.assertIsNone(self.db.find_effect("sleep_breathing"))
        self.assertEqual(self.db.find_effect("ticking").name,
                         "clock_ticking.wav")
        self.assertEqual(self.db.find_effect("footsteps").name,
                         "footsteps.wav")
        self.assertIsNone(self.db.find_effect("unicorn"))

    def test_missing_only_returns_unresolved(self):
        missing = self.db.missing([
            ("rain", "sfx"), ("melancholy", "music"),
            ("unicorn", "sfx"), ("pen_scratch", "sfx"),
        ])
        self.assertEqual(missing, [
            ("unicorn", "sfx"), ("pen_scratch", "sfx"),
        ])


@unittest.skipUnless(
    shutil.which("ffmpeg") and shutil.which("ffprobe"),
    "ffmpeg/ffprobe ausente",
)
class TestExporterWithTimeline(unittest.TestCase):
    def test_music_is_continuous_and_ducks_under_voice(self):
        from tts import exporter

        sr = 24000
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            seconds = 12
            t = np.arange(sr * seconds) / sr
            voice = 0.3 * np.sin(2 * np.pi * 300 * t)
            voice[sr * 8:] = 0.0          # últimos 4 s em silêncio
            music = 0.2 * np.sin(2 * np.pi * 1000 * t[:sr * 3])
            sfx = 0.2 * np.sin(2 * np.pi * 2000 * t[:sr])

            voice_path = root / "voice.wav"
            music_path = root / "music.wav"
            sfx_path = root / "sfx.wav"
            sf.write(str(voice_path), voice, sr)
            sf.write(str(music_path), music, sr)
            sf.write(str(sfx_path), sfx, sr)

            timeline = {
                "total_seconds": seconds,
                "music": [{
                    "path": str(music_path), "start": 0.0, "end": 12.0,
                    "duration": 12.0, "volume_db": -20.0,
                    "fade_in_s": 0.0, "fade_out_s": 0.0,
                }],
                "sfx": [{
                    "path": str(sfx_path), "start": 5.0, "duration": 1.0,
                    "volume_db": -6.0,
                }],
            }

            with mock.patch.object(exporter, "OUTPUT_DIR", root):
                ok = exporter.create_m4b(
                    [str(voice_path)], "teste_timeline", "x", "",
                    lambda _msg: None, timeline=timeline,
                )
            self.assertTrue(ok)
            output = root / "teste_timeline.m4b"
            self.assertTrue(output.exists())

            decoded = root / "decoded.wav"
            result = subprocess.run(
                ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
                 "-i", str(output), "-ac", "1", "-ar", str(sr), str(decoded)],
                capture_output=True,
            )
            self.assertEqual(result.returncode, 0, result.stderr.decode())

            audio, _ = sf.read(str(decoded))
            self.assertAlmostEqual(len(audio) / sr, seconds, delta=0.2)

            def amplitude(start: float, frequency: float) -> float:
                chunk = audio[int(start * sr):int(start * sr) + int(0.8 * sr)]
                spectrum = (np.abs(np.fft.rfft(chunk * np.hanning(len(chunk))))
                            / len(chunk))
                freqs = np.fft.rfftfreq(len(chunk), 1 / sr)
                return float(spectrum[np.argmin(np.abs(freqs - frequency))])

            during_music = amplitude(2.0, 1000)
            after_music = amplitude(10.0, 1000)
            self.assertGreater(after_music, 0.0)
            self.assertLess(during_music, after_music * 0.6)
            self.assertGreater(amplitude(5.2, 2000), 0.0)

    def test_loop_unit_removes_baked_fades(self):
        # Os ficheiros de música trazem fade-in/fade-out gravados; repetidos
        # tal e qual abrem um "suspiro" de silêncio a cada volta. O derivado
        # corta as fades e cose a emenda com crossfade.
        from tts import exporter

        sr = 24000
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            seconds = 30
            t = np.arange(sr * seconds) / sr
            music = (0.2 * np.sin(2 * np.pi * 220 * t)).astype(np.float32)
            music[: 2 * sr] *= np.linspace(0.0, 1.0, 2 * sr)
            music[-3 * sr:] *= np.linspace(1.0, 0.0, 3 * sr)
            path = root / "com_fades.wav"
            sf.write(str(path), music, sr)

            with mock.patch.object(exporter, "TEMP_DIR", root):
                unit_path = exporter._music_loop_unit(str(path))
                again = exporter._music_loop_unit(str(path))

            self.assertNotEqual(unit_path, str(path))
            self.assertEqual(unit_path, again)          # cache reutilizado
            unit, unit_sr = sf.read(unit_path)
            self.assertEqual(unit_sr, sr)

            def level(values) -> float:
                return float(np.sqrt(np.mean(np.asarray(values) ** 2)))

            middle = level(unit[len(unit) // 2: len(unit) // 2 + sr // 5])
            head = level(unit[: sr // 5])
            tail = level(unit[-sr // 5:])
            self.assertGreater(middle, 0.05)
            self.assertGreater(head, middle * 0.5)     # já não começa no silêncio
            self.assertGreater(tail, middle * 0.5)     # nem acaba em fade

            doubled = np.concatenate([unit, unit])
            seam = len(unit)
            around = level(doubled[seam - sr // 10: seam + sr // 10])
            self.assertGreater(around, middle * 0.5)
            jump = abs(float(doubled[seam]) - float(doubled[seam - 1]))
            self.assertLess(jump, 0.05, "clique na emenda do loop")

    def test_music_crossfade_has_equal_power_and_union_length(self):
        from tts import exporter

        sr = 24000
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            voice = root / "voice.wav"
            music_a = root / "a.wav"
            music_b = root / "b.wav"
            sf.write(str(voice), np.zeros(sr * 20, dtype=np.float32), sr)
            rng = np.random.default_rng(11)
            sf.write(str(music_a), (rng.standard_normal(sr * 10) * 0.1), sr)
            sf.write(str(music_b), (rng.standard_normal(sr * 16) * 0.1), sr)

            # 10 s + 16 s com 6 s de sobreposição: a união são 20 s.
            timeline = {
                "total_seconds": 20.0,
                "music": [
                    {"path": str(music_a), "start": 0.0, "duration": 10.0,
                     "volume_db": 0.0, "fade_in_s": 3.0,
                     "fade_out_s": 6.0},
                    {"path": str(music_b), "start": 4.0, "duration": 16.0,
                     "volume_db": 0.0, "fade_in_s": 6.0,
                     "fade_out_s": 3.0},
                ],
                "sfx": [],
            }

            with mock.patch.object(exporter, "OUTPUT_DIR", root):
                ok = exporter.create_m4b(
                    [str(voice)], "crossfade", "x", "", lambda _m: None,
                    timeline=timeline,
                )
            self.assertTrue(ok)

            decoded = root / "decoded.wav"
            result = subprocess.run(
                ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
                 "-i", str(root / "crossfade.m4b"), "-ac", "1", "-ar",
                 str(sr), str(decoded)],
                capture_output=True,
            )
            self.assertEqual(result.returncode, 0, result.stderr.decode())

            audio, _ = sf.read(str(decoded))
            self.assertAlmostEqual(len(audio) / sr, 20.0, delta=0.2)

            def rms(start: float) -> float:
                chunk = audio[int(start * sr):int((start + 0.25) * sr)]
                return float(np.sqrt(np.mean(chunk * chunk)))

            solo_a, mid, solo_b = rms(3.2), rms(6.8), rms(11.0)
            self.assertGreater(mid, 0.0)
            # Com fades lineares (amix) o ponto médio cairia ~3 dB (-29%).
            self.assertAlmostEqual(mid, (solo_a + solo_b) / 2, delta=0.2 * solo_a)

    def test_sfx_timeline_fades_are_applied(self):
        from tts import exporter

        sr = 24000
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            voice = root / "voice.wav"
            sfx = root / "sfx.wav"
            sf.write(str(voice), np.zeros(sr * 10, dtype=np.float32), sr)
            t = np.arange(sr * 3) / sr
            sf.write(str(sfx), 0.3 * np.sin(2 * np.pi * 1000 * t), sr)

            timeline = {
                "total_seconds": 10.0,
                "music": [],
                "sfx": [{
                    "path": str(sfx), "start": 2.0, "duration": 3.0,
                    "volume_db": 0.0, "fade_in_s": 0.5,
                    "fade_out_s": 1.0,
                }],
            }
            with mock.patch.object(exporter, "OUTPUT_DIR", root):
                ok = exporter.create_m4b(
                    [str(voice)], "sfx_fade", "x", "", lambda _m: None,
                    timeline=timeline,
                )
            self.assertTrue(ok)

            decoded = root / "decoded.wav"
            result = subprocess.run(
                ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
                 "-i", str(root / "sfx_fade.m4b"), "-ac", "1", "-ar",
                 str(sr), str(decoded)],
                capture_output=True,
            )
            self.assertEqual(result.returncode, 0, result.stderr.decode())
            audio, _ = sf.read(str(decoded))

            def level(start: float) -> float:
                chunk = audio[int(start * sr):int((start + 0.1) * sr)]
                return float(np.sqrt(np.mean(chunk * chunk)))

            start, middle, end = level(2.1), level(3.5), level(4.75)
            self.assertGreater(middle, 0.0)
            self.assertLess(start, middle * 0.5)
            self.assertLess(end, middle * 0.5)

    def test_looped_ambience_fills_the_window_instead_of_silence(self):
        from tts import exporter

        sr = 24000
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            voice = root / "voice.wav"
            ambience = root / "ambience.wav"
            sf.write(str(voice), np.zeros(sr * 6, dtype=np.float32), sr)
            t = np.arange(sr) / sr          # 1 s de tom para um cue de 5 s
            sf.write(str(ambience), 0.3 * np.sin(2 * np.pi * 700 * t), sr)

            timeline = {
                "total_seconds": 6.0,
                "music": [],
                "sfx": [{
                    "path": str(ambience), "start": 0.0, "duration": 5.0,
                    "volume_db": 0.0, "fade_in_s": 0.05,
                    "fade_out_s": 0.05, "sustained": True, "loop": True,
                }],
            }
            with mock.patch.object(exporter, "OUTPUT_DIR", root):
                ok = exporter.create_m4b(
                    [str(voice)], "ambience_loop", "x", "", lambda _m: None,
                    timeline=timeline,
                )
            self.assertTrue(ok)

            decoded = root / "decoded.wav"
            result = subprocess.run(
                ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
                 "-i", str(root / "ambience_loop.m4b"), "-ac", "1", "-ar",
                 str(sr), str(decoded)],
                capture_output=True,
            )
            self.assertEqual(result.returncode, 0, result.stderr.decode())
            audio, _ = sf.read(str(decoded))

            def level(start: float) -> float:
                chunk = audio[int(start * sr):int((start + 0.2) * sr)]
                return float(np.sqrt(np.mean(chunk * chunk)))

            # Sem `-stream_loop` só o primeiro segundo teria som.
            for at in (0.5, 2.5, 4.5):
                self.assertGreater(level(at), 0.0, f"silêncio em {at}s")

    def test_long_timeline_is_split_into_windows_with_short_commands(self):
        # Um livro de 9 h tem ~5600 cues. Numa só passagem a linha de
        # comando do ffmpeg passava dos 32 mil caracteres do Windows
        # (WinError 206) e o `amix` somava milhares de entradas por amostra.
        from tts import exporter

        total = 32994.0
        media = []
        for index in range(4939):
            media.append({
                "kind": "sfx",
                "path": "L:\\laboratorio\\Portugal_Narrator_Qwen3_Pro"
                        "\\sounds\\geral\\sigh.wav",
                "start": total * index / 4939,
                "duration": 2.0,
                "loop": False,
            })
        for index in range(707):
            media.append({
                "kind": "music",
                "path": "L:\\laboratorio\\Portugal_Narrator_Qwen3_Pro"
                        "\\sounds\\music\\sad.wav",
                "start": total * index / 707,
                "duration": 60.0,
                "loop": True,
            })

        plan = exporter._window_plan(media, total)
        self.assertGreater(len(plan), 50)

        def command_chars(selected):
            # `-stream_loop -1 -t 2.050 -i <caminho>` ≈ 60 caracteres + path.
            return sum(len(item["path"]) + 60 for item in selected)

        for t0, t1, selected in plan:
            self.assertLessEqual(len(selected["sfx"]), 250)
            self.assertLess(command_chars(selected["sfx"]), 30000,
                            f"comando longo demais na janela {t0:.0f}s")
            self.assertLess(command_chars(selected["music"]), 30000)

    def test_music_across_window_boundaries_is_seamless(self):
        # As fronteiras de janela não podem cortar o leito musical: o cue é
        # recortado depois das fades, por isso a amostra anterior e a
        # seguinte têm de pertencer à mesma onda, sem degrau nem silêncio.
        from tts import exporter

        sr = 24000
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            voice = root / "voice.wav"
            music = root / "music.wav"
            sf.write(str(voice), np.zeros(sr * 12, dtype=np.float32), sr)
            t = np.arange(sr * 12) / sr
            sf.write(str(music), (0.25 * np.sin(2 * np.pi * 240 * t)), sr)

            timeline = {
                "total_seconds": 12.0,
                "music": [{
                    "path": str(music), "start": 0.0, "duration": 12.0,
                    "volume_db": 0.0, "fade_in_s": 0.0,
                    "fade_out_s": 0.0,
                }],
                "sfx": [],
            }
            messages = []
            with mock.patch.object(exporter, "OUTPUT_DIR", root), \
                    mock.patch.object(exporter, "_WINDOW_S", 3.0):
                ok = exporter.create_m4b(
                    [str(voice)], "janelas", "x", "", messages.append,
                    timeline=timeline,
                )
            self.assertTrue(ok)
            self.assertFalse(
                [m for m in messages if "apenas a voz" in str(m)],
                "a mixagem falhou e caiu para só-voz",
            )

            def decode(name: str):
                decoded = root / f"{name}.dec.wav"
                result = subprocess.run(
                    ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
                     "-i", str(root / f"{name}.m4b"), "-ac", "1", "-ar",
                     str(sr), str(decoded)],
                    capture_output=True,
                )
                self.assertEqual(result.returncode, 0, result.stderr.decode())
                return sf.read(str(decoded))[0]

            audio = decode("janelas")
            self.assertAlmostEqual(len(audio) / sr, 12.0, delta=0.1)
            self.assertGreater(float(np.abs(audio).max()), 0.1,
                               "a fatia ficou em silêncio")

            # A prova mais forte: fatiar não pode mudar um único bit. O mesmo
            # timeline numa janela só tem de dar exatamente o mesmo áudio.
            with mock.patch.object(exporter, "OUTPUT_DIR", root), \
                    mock.patch.object(exporter, "_WINDOW_S", 60.0):
                ok = exporter.create_m4b(
                    [str(voice)], "inteiro", "x", "", lambda _m: None,
                    timeline=timeline,
                )
            self.assertTrue(ok)
            inteiro = decode("inteiro")
            # O corpo tem de ser igual amostra a amostra. O rabo do ficheiro
            # fica de fora: o AAC fecha o stream num enquadramento cuja largura
            # depende do número de entradas concatenadas, pelo que os últimos
            # ~0,4 s divergem sem que nenhuma emenda tenha mudado. A garantia
            # exata (camas bit a bit) é verificada no teste seguinte.
            length = min(len(audio), len(inteiro)) - int(0.5 * sr)
            self.assertGreater(length, int(6.0 * sr))
            self.assertLess(float(np.abs(audio[:length] - inteiro[:length]).max()),
                            1e-6, "as janelas alteraram o áudio")

            def rms(start: float, span: float = 0.1) -> float:
                chunk = audio[int(start * sr):int((start + span) * sr)]
                return float(np.sqrt(np.mean(chunk * chunk)))

            middle = rms(1.5)
            self.assertGreater(middle, 0.0)
            # O corte que motivou este teste aparecia no fim do M4B (o
            # sidechaincompress calava os últimos ~1 s) e a comparação acima
            # exclui 0,5 s do rabo: o fim dos dois ficheiros também tem de ter
            # música, não só as emendas.
            self.assertGreater(rms(11.8), middle * 0.6,
                               "silêncio no fim do M4B em janelas")
            fim_inteiro = float(np.sqrt(np.mean(
                inteiro[int(11.8 * sr):int(11.9 * sr)] ** 2)))
            self.assertGreater(fim_inteiro, middle * 0.6,
                               "silêncio no fim do M4B inteiro")
            for seam in (3.0, 6.0, 9.0):
                self.assertGreater(rms(seam - 0.06), middle * 0.6,
                                   f"silêncio antes da emenda em {seam}s")
                self.assertGreater(rms(seam + 0.02), middle * 0.6,
                                   f"silêncio depois da emenda em {seam}s")

    def test_beds_are_bit_identical_across_window_sizes(self):
        # A garantia que interessa para as emendas: fatiar a linha temporal
        # em janelas não muda uma única amostra da cama renderizada. Aqui
        # compara-se o PCM antes do AAC, onde nada depende do codificador.
        from tts import exporter

        sr = 24000
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            music = root / "music.wav"
            t = np.arange(sr * 12) / sr
            sf.write(str(music), 0.25 * np.sin(2 * np.pi * 240 * t), sr)

            timeline = {
                "total_seconds": 12.0,
                "music": [{
                    "path": str(music), "start": 0.0, "duration": 12.0,
                    "volume_db": 0.0, "fade_in_s": 0.0, "fade_out_s": 0.0,
                }],
                "sfx": [],
            }
            media, _end = exporter._timeline_media(timeline)

            rendered = {}
            for window in (3.0, 60.0):
                with mock.patch.object(exporter, "_WINDOW_S", window):
                    beds = exporter._render_timeline_beds(
                        media, 12.0, lambda _m: None
                    )
                rendered[window] = np.concatenate([
                    sf.read(str(path))[0]
                    for path in beds["slices"]["music"]
                ])

            fatias = rendered[3.0]
            inteiro = rendered[60.0]
            self.assertEqual(len(fatias), int(12.0 * sr))
            self.assertEqual(len(inteiro), int(12.0 * sr))
            self.assertLess(float(np.abs(fatias - inteiro).max()), 1e-6,
                            "as janelas alteraram a cama de música")
            self.assertGreater(float(np.sqrt(np.mean(fatias ** 2))), 0.1)

    def test_cover_stays_attached_with_only_one_bed(self):
        # A capa é o último input: o índice tem de acompanhar o número de
        # camas (voz, música, SFX, capa). Com só SFX são três, não quatro.
        from tts import exporter

        sr = 24000
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            voice = root / "voice.wav"
            sfx = root / "sfx.wav"
            cover = root / "capa.png"
            sf.write(str(voice), np.zeros(sr * 4, dtype=np.float32), sr)
            sf.write(str(sfx), np.zeros(sr * 2, dtype=np.float32), sr)
            result = subprocess.run(
                ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
                 "-f", "lavfi", "-i", "color=c=blue:s=300x300:d=1",
                 "-frames:v", "1", str(cover)],
                capture_output=True,
            )
            self.assertEqual(result.returncode, 0, result.stderr.decode())

            timeline = {
                "total_seconds": 4.0,
                "music": [],
                "sfx": [{"path": str(sfx), "start": 1.0, "duration": 2.0,
                         "volume_db": -6.0}],
            }
            with mock.patch.object(exporter, "OUTPUT_DIR", root):
                ok = exporter.create_m4b(
                    [str(voice)], "com_capa", "x", str(cover),
                    lambda _m: None, timeline=timeline,
                )
            self.assertTrue(ok)

            probe = subprocess.run(
                ["ffprobe", "-v", "error", "-show_streams", "-of", "json",
                 str(root / "com_capa.m4b")],
                capture_output=True,
            )
            self.assertEqual(probe.returncode, 0, probe.stderr.decode())
            streams = json.loads(probe.stdout.decode())["streams"]
            video = [s for s in streams if s.get("codec_type") == "video"]
            self.assertEqual(len(video), 1, streams)
            self.assertEqual(video[0]["codec_name"], "mjpeg")
            self.assertEqual(
                (video[0].get("disposition") or {}).get("attached_pic"), 1,
                "a capa não ficou como imagem anexada",
            )

    def test_filter_file_option_follows_ffmpeg_version(self):
        from tts import exporter

        self.assertEqual(
            exporter._filter_file_option_from_banner(
                "ffmpeg version 6.1.1-3ubuntu5 Copyright (c) 2000-2023"
            ),
            "-filter_complex_script",
        )
        for old_banner in (
            "ffmpeg version n6.1.1 Copyright",
            "ffmpeg version 2023-06-19-git-abc Copyright",
        ):
            self.assertEqual(
                exporter._filter_file_option_from_banner(old_banner),
                "-filter_complex_script",
            )
        for banner in (
            "ffmpeg version 7.1.1-full_build",
            "ffmpeg version 9.0 Copyright",
            "ffmpeg version n8.0-dev",
            "ffmpeg version N-112345-gabc Copyright",
            "",
        ):
            self.assertEqual(
                exporter._filter_file_option_from_banner(banner),
                "-/filter_complex",
            )

    def test_render_bed_uses_new_option_when_old_option_is_removed(self):
        # O FFmpeg 9 removeu `-filter_complex_script`; o render tem de usar
        # `-/filter_complex` e não cair para o aviso de falha da mixagem.
        from tts import exporter

        real_run = subprocess.run

        def fake_run(args, **kwargs):
            if list(args[:2]) == ["ffmpeg", "-version"]:
                return mock.Mock(
                    stdout="ffmpeg version 9.0 Copyright (c) 2000-2026",
                    stderr="",
                )
            if "-filter_complex_script" in args:
                return mock.Mock(
                    returncode=1,
                    stderr=b"Unrecognized option 'filter_complex_script'",
                    stdout=b"",
                )
            return real_run(args, **kwargs)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            sfx = root / "sfx.wav"
            sf.write(str(sfx), np.zeros(24000, dtype=np.float32), 24000)
            items = [{
                "kind": "sfx", "path": str(sfx), "start": 0.0,
                "duration": 0.5, "fade_in": 0.0, "fade_out": 0.0,
                "volume_db": -6.0,
            }]
            with mock.patch.object(exporter, "_FFMPEG_FILTER_FILE_OPTION", None), \
                    mock.patch.object(exporter.subprocess, "run",
                                      side_effect=fake_run):
                out = root / "cama.wav"
                ok = exporter._render_bed(
                    "sfx", items, 0.5, 0.0, out, lambda _m: None
                )
                # Verificar a cache dentro do patch (o patch repõe o valor
                # original ao sair).
                self.assertEqual(exporter._FFMPEG_FILTER_FILE_OPTION,
                                 "-/filter_complex")
                self.assertEqual(exporter._filter_file_args(Path("f.txt")),
                                 ["-/filter_complex", "f.txt"])

            self.assertTrue(ok)
            self.assertTrue(out.exists())

    def test_render_bed_retries_with_other_option_if_first_is_refused(self):
        # Se a deteção falhar (build invulgar), a recusa de uma grafia leva a
        # uma segunda tentativa com a outra, sem cair para só voz.
        from tts import exporter

        real_run = subprocess.run
        seen = []

        def fake_run(args, **kwargs):
            seen.append(list(args))
            if "-filter_complex_script" in args:
                return mock.Mock(
                    returncode=1,
                    stderr=b"Unrecognized option 'filter_complex_script'",
                    stdout=b"",
                )
            return real_run(args, **kwargs)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            sfx = root / "sfx.wav"
            sf.write(str(sfx), np.zeros(24000, dtype=np.float32), 24000)
            items = [{
                "kind": "sfx", "path": str(sfx), "start": 0.0,
                "duration": 0.5, "fade_in": 0.0, "fade_out": 0.0,
                "volume_db": -6.0,
            }]
            with mock.patch.object(
                exporter, "_FFMPEG_FILTER_FILE_OPTION", "-filter_complex_script"
            ), mock.patch.object(exporter.subprocess, "run", side_effect=fake_run):
                out = root / "cama.wav"
                ok = exporter._render_bed(
                    "sfx", items, 0.5, 0.0, out, lambda _m: None
                )
                self.assertEqual(exporter._FFMPEG_FILTER_FILE_OPTION,
                                 "-/filter_complex")

            self.assertTrue(ok)
            self.assertTrue(out.exists())
            self.assertTrue(any("-filter_complex_script" in c for c in seen))
            self.assertTrue(any("-/filter_complex" in c for c in seen))

    def test_mix_crash_still_exports_the_voice(self):
        # O WinError 206 rebentava com toda a exportação: o livro ficava sem
        # M4B. Uma falha da mixagem tem de cair para o ficheiro só-voz.
        from tts import exporter

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            voice = root / "voice.wav"
            sf.write(str(voice), np.zeros(24000, dtype=np.float32), 24000)
            timeline = {
                "total_seconds": 1.0,
                "music": [{"path": str(voice), "start": 0.0,
                           "duration": 1.0}],
                "sfx": [],
            }
            with mock.patch.object(exporter, "OUTPUT_DIR", root), \
                    mock.patch.object(exporter, "_create_m4b_with_timeline",
                                      side_effect=OSError(206, "demasiado longo")):
                ok = exporter.create_m4b(
                    [str(voice)], "so_voz", "x", "", lambda _m: None,
                    timeline=timeline,
                )
            self.assertTrue(ok)
            self.assertTrue((root / "so_voz.m4b").exists())

    def test_timeline_falls_back_to_voice_when_no_media(self):
        from tts import exporter

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            voice = root / "voice.wav"
            sf.write(str(voice), np.zeros(24000, dtype=np.float32), 24000)
            with mock.patch.object(exporter, "OUTPUT_DIR", root):
                ok = exporter.create_m4b(
                    [str(voice)], "fallback", "x", "", lambda _m: None,
                    timeline={"total_seconds": 1, "music": [], "sfx": []},
                )
            self.assertTrue(ok)
            self.assertTrue((root / "fallback.m4b").exists())


class TestUiTimelineIntegration(unittest.TestCase):
    def test_concatenate_and_finish_passes_and_saves_timeline(self):
        import ui.app as appmod

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            voice = _make_wav(root / "voice.wav", 5.0)
            entries = [_entry(voice, 0, "voice", 5.0)]
            events = [{
                "sounds": [{"sound": "rain", "duration": 1, "volume": -8,
                            "position": "during"}],
                "music": {"music": "sad", "music_volume": -20},
            }]
            captured = {}

            class Host:
                segments = [{"text": "a", "pace": 1.0}]
                _gen_sound_events = events
                _production_mode = "cinema"
                _gen_speed = 0.8
                _gen_title = "Teste Timeline"
                _gen_author = "Autor"
                cover_path = ""
                sound_events = events

                def _chapter_titles_for_export(self):
                    return None

                def log(self, _message):
                    pass

                def ui_after(self, _ms, fn):
                    fn()

                def ui_show_info(self, *_args):
                    pass

            def fake_create_m4b(files, title, author, cover, log_fn,
                                timeline=None, **_kwargs):
                captured["timeline"] = timeline
                captured["files"] = files
                return True

            # Isolar de sounds/: o teste só precisa de resolver "sad" e "rain"
            # num SoundDB temporário (sem a pasta real da máquina).
            sounds = root / "sounds_teste"
            _make_wav(sounds / "music" / "sad.wav", 0.1)
            _make_wav(sounds / "nature" / "rain.wav", 0.1)
            old_db = sound_db_module._db
            sound_db_module._db = None
            try:
                with mock.patch.object(sound_db_module, "SOUNDS_DIR", sounds), \
                        mock.patch.object(appmod, "OUTPUT_DIR", root), \
                        mock.patch.object(appmod, "create_m4b", fake_create_m4b):
                    asyncio.run(appmod.AudiobookController._concatenate_and_finish(
                        Host(), 1, 0, [], [voice], entries,
                    ))
            finally:
                sound_db_module._db = old_db

            timeline = captured.get("timeline")
            self.assertIsNotNone(timeline)
            self.assertEqual(timeline["stats"]["music_spans"], 1)
            self.assertEqual(timeline["stats"]["sfx"], 1)
            # O controlador passa a velocidade da geração à timeline.
            self.assertEqual(timeline["narration_speed"], 0.8)
            self.assertAlmostEqual(timeline["sfx"][0]["time_scale"], 1.25)
            saved = root / "Teste Timeline.cinema.json"
            self.assertTrue(saved.exists())
            self.assertEqual(
                json.loads(saved.read_text(encoding="utf-8"))["version"],
                timeline["version"],
            )


if __name__ == "__main__":
    unittest.main(verbosity=2)
