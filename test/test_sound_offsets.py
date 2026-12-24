# test/test_sound_offsets.py
# ─── Offset manual dos efeitos sonoros + instante na narração ────────────────
#
# O modelo não sabe cronometrar: a análise devolve o som e a posição, mas não
# em que segundo da fala ele cai. O painel de sons deixa o utilizador prender
# cada efeito a uma palavra (offset manual) e mostra o instante absoluto em que
# ele vai cair, calculado com a MESMA regra do exportador
# (`cinema.timeline.cue_timing`) — incluindo o escalonamento pela velocidade
# global da narração.

import os
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import soundfile as sf

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

try:
    from PyQt6.QtWidgets import QApplication
except ImportError:  # pragma: no cover - ambiente sem GUI
    QApplication = None

import ui.app as appmod
from cinema.timeline import (
    SFX_OFFSET_MAX_S, audio_duration, build_cinema_timeline, cue_timing,
    set_sfx_offset, sfx_duration_seconds, sfx_offset_seconds,
    wav_header_duration,
)
from ui.sound_panel import _parse_offset, read_sound_panel_values
from ui.sound_preview import (
    format_clock, instant_label, instant_tooltip, preview_summary,
)


def _make_wav(path: Path, seconds: float, sr: int = 24000) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), np.zeros(int(sr * seconds), dtype=np.float32), sr)
    return str(path)


class _FakeTTS:
    """Dublê do motor: só o que a pré-visualização dos instantes usa."""

    cache_tag = "qwen3"
    accepts_legacy_cache = True

    def __init__(self, files: dict[int, str] | None = None,
                 valid: bool = True):
        self.files = dict(files or {})
        self.valid = valid
        self.namespace = None

    def set_book_namespace(self, namespace, sample_texts=None):
        self.namespace = namespace
        return Path(".")

    def segment_cache_path(self, index: int) -> Path:
        return Path(self.files.get(index, "nao_existe.wav"))

    def is_segment_cached(self, index: int, text: str = "",
                          voice_key: str = "") -> bool:
        return bool(self.valid and Path(self.files.get(index, "")).is_file())


def _controller(segments, *, speed: float = 1.0, tts=None):
    """Controlador real sem GUI: só os atributos que a pré-visualização lê."""
    host = appmod.AudiobookController.__new__(appmod.AudiobookController)
    host.segments = segments
    host.sound_events = []
    host.raw_text = "livro de teste para os offsets"
    host.file_path = ""
    host._production_mode = "narrator"
    host.characters = {"narrator": {"description": "Voz de teste"}}
    host.user_settings = {}
    host.tts = tts if tts is not None else _FakeTTS()
    host.ui_get_speed = lambda: speed
    return host


# ─── Campos do offset ────────────────────────────────────────────────────────
class TestOffsetFields(unittest.TestCase):
    def test_writes_seconds_and_milliseconds_together(self):
        item = {"sound": "thunder", "offset_ms": 0}
        set_sfx_offset(item, 3.6)
        self.assertEqual(item["offset_s"], 3.6)
        self.assertEqual(item["offset_ms"], 3600)
        self.assertAlmostEqual(sfx_offset_seconds(item), 3.6)

    def test_manual_offset_beats_stale_analysis_milliseconds(self):
        """A análise escreve ms; o painel escreve os dois campos em sincronia.

        Sem isto, um `offset_ms: 0` gravado pela análise anulava o valor que o
        utilizador acabara de escrever em segundos.
        """
        item = {"sound": "rain", "offset_ms": 0}
        set_sfx_offset(item, 2.5)
        self.assertEqual(item["offset_ms"], 2500)
        item["offset_s"] = 2.5          # só o campo em segundos
        item["offset_ms"] = 0           # ...e o antigo ficou para trás
        self.assertAlmostEqual(sfx_offset_seconds(item), 0.0,
                               msg="`offset_ms` manda quando existe")

    def test_offset_is_clamped_and_never_negative(self):
        item = {}
        set_sfx_offset(item, -4)
        self.assertEqual(item["offset_s"], 0.0)
        self.assertEqual(item["offset_ms"], 0)
        set_sfx_offset(item, 999)
        self.assertEqual(item["offset_s"], SFX_OFFSET_MAX_S)

    def test_analysis_milliseconds_are_read_as_seconds(self):
        self.assertAlmostEqual(
            sfx_offset_seconds({"offset_ms": 3000}), 3.0
        )
        self.assertAlmostEqual(sfx_offset_seconds({"offset_s": 1.25}), 1.25)

    def test_duration_helper_never_crashes_on_old_items(self):
        self.assertGreater(sfx_duration_seconds({"duration_s": 3.0}), 0)
        self.assertGreater(sfx_duration_seconds({}), 0)


# ─── Colocação do cue (regra única) ──────────────────────────────────────────
class TestCuePlacement(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.voice = _make_wav(self.root / "voice.wav", 5.0)
        self.sfx = _make_wav(self.root / "thunder.wav", 1.0)

    def tearDown(self):
        self.tmp.cleanup()

    def _build(self, segments, events, *, speed=1.0):
        entries = [{
            "path": _make_wav(self.root / f"v{index}.wav", 10.0),
            "segment_index": index, "kind": "voice", "duration": 10.0,
        } for index in range(len(segments))]
        return build_cinema_timeline(
            segments, events, entries,
            sfx_resolver=lambda _name: self.sfx,
            music_resolver=lambda _name: None,
            log_fn=lambda _msg: None,
            narration_speed=speed,
        )

    def test_manual_offset_moves_the_cue(self):
        segments = [{"text": "a", "pace": 1.0}]
        events = [{"sounds": [
            {"sound": "thunder", "duration": 1.0, "position": "during",
             "offset_s": 4.0},
        ], "music": None}]
        timeline = self._build(segments, events)
        cue = timeline["sfx"][0]
        self.assertAlmostEqual(cue["start"], 4.0, places=3)
        self.assertAlmostEqual(cue["voice_offset"], 4.0, places=3)
        self.assertEqual(cue["cue"], 0)

    def test_offset_scales_with_narration_speed(self):
        """A 0.8x a mesma palavra cai mais tarde (1,25x) e o som dura mais."""
        segments = [{"text": "a", "pace": 1.0}]
        events = [{"sounds": [
            {"sound": "rain", "duration": 2.0, "position": "during",
             "offset_s": 3.0},
        ], "music": None}]
        timeline = self._build(segments, events, speed=0.8)
        cue = timeline["sfx"][0]
        self.assertAlmostEqual(cue["time_scale"], 1.25, places=4)
        self.assertAlmostEqual(cue["start"], 3.75, places=3)
        self.assertAlmostEqual(cue["duration"], 2.5, places=3)

    def test_cues_keep_their_index_inside_the_segment(self):
        segments = [{"text": "a", "pace": 1.0}, {"text": "b", "pace": 1.0}]
        events = [
            {"sounds": [], "music": None},
            {"sounds": [
                {"sound": "thunder", "duration": 1.0, "position": "before"},
                {"sound": "rain", "duration": 1.0, "position": "after"},
            ], "music": None},
        ]
        timeline = self._build(segments, events)
        by_index = {cue["cue"]: cue for cue in timeline["sfx"]
                    if cue["segment"] == 1}
        self.assertEqual(sorted(by_index), [0, 1])
        # O segmento 1 vai dos 10 s aos 20 s: "before" acaba quando a voz
        # começa, "after" entra quando ela acaba.
        self.assertAlmostEqual(by_index[0]["end"], 10.0, places=3)
        self.assertAlmostEqual(by_index[1]["start"], 20.0, places=3)
        self.assertEqual(by_index[0]["position"], "before")

    def test_voice_offset_is_negative_before_the_speech(self):
        segments = [{"text": "a", "pace": 1.0}, {"text": "b", "pace": 1.0}]
        events = [
            {"sounds": [], "music": None},
            {"sounds": [{"sound": "thunder", "duration": 1.0,
                          "position": "before"}], "music": None},
        ]
        timeline = self._build(segments, events)
        self.assertAlmostEqual(timeline["sfx"][0]["voice_offset"], -1.0,
                               places=3)

    def test_preview_rule_is_the_export_rule(self):
        """`cue_timing` (painel) e a timeline (M4B) não podem divergir."""
        segments = [{"text": "a", "pace": 1.0}, {"text": "b", "pace": 1.0}]
        for position, offset in (("during", 4.0), ("before", 0.0),
                                 ("after", 0.0)):
            with self.subTest(position=position):
                events = [
                    {"sounds": [], "music": None},
                    {"sounds": [{"sound": "thunder", "duration": 1.0,
                                  "position": position,
                                  "offset_s": offset}], "music": None},
                ]
                timeline = self._build(segments, events, speed=0.8)
                cue = timeline["sfx"][0]
                window = next(w for w in timeline["segments"]
                              if w["index"] == cue["segment"])
                preview = cue_timing(
                    window, position=position, offset_s=offset, duration=1.0,
                    scale=cue["time_scale"], source_seconds=1.0,
                    name="thunder",
                )
                self.assertAlmostEqual(preview["start"], cue["start"], places=3)
                self.assertAlmostEqual(preview["duration"], cue["duration"],
                                       places=3)
                self.assertAlmostEqual(preview["in_voice"], cue["voice_offset"],
                                       places=3)


# ─── Pré-visualização no controlador ─────────────────────────────────────────
class TestSoundCuePreview(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_windows_are_estimated_from_the_text(self):
        segments = [{"text": "a" * 150, "pace": 1.0},
                    {"text": "b" * 150, "pace": 1.0}]
        host = _controller(segments)
        context = host.sound_cue_preview()

        self.assertEqual(context["estimated"], 2)
        self.assertEqual(context["measured"], 0)
        self.assertFalse(context["windows"][0]["exact"])
        # 150 caracteres / 15 por segundo = 10 s cada segmento.
        self.assertAlmostEqual(context["total_seconds"], 20.0, places=3)

    def test_instant_follows_the_edited_offset(self):
        segments = [{"text": "a" * 150, "pace": 1.0},
                    {"text": "b" * 150, "pace": 1.0}]
        host = _controller(segments)
        context = host.sound_cue_preview()

        info = host.sound_cue_instant(1, name="thunder", duration=2.0,
                                      position="during", offset_s=3.0,
                                      context=context)
        self.assertAlmostEqual(info["start"], 13.0, places=3)
        self.assertAlmostEqual(info["in_voice"], 3.0, places=3)
        self.assertFalse(info["exact"])

        moved = host.sound_cue_instant(1, name="thunder", duration=2.0,
                                       position="during", offset_s=6.0,
                                       context=context)
        self.assertAlmostEqual(moved["start"], 16.0, places=3)
        # As janelas não dependem dos cues: o resto fica onde estava.
        self.assertAlmostEqual(host.sound_cue_instant(
            1, name="rain", duration=2.0, position="during", offset_s=0.0,
            context=context)["start"], 10.0, places=3)

    def test_offset_scales_with_the_speed_slider(self):
        segments = [{"text": "a" * 150, "pace": 1.0}]
        host = _controller(segments, speed=0.8)
        context = host.sound_cue_preview()
        self.assertAlmostEqual(context["speed"], 0.8, places=3)
        info = host.sound_cue_instant(0, name="thunder", duration=2.0,
                                      position="during", offset_s=3.0,
                                      context=context)
        self.assertAlmostEqual(info["start"], 3.75, places=3)
        self.assertAlmostEqual(info["duration"], 2.5, places=3)

    def test_before_and_after_stay_anchored_to_the_voice(self):
        segments = [{"text": "a" * 150, "pace": 1.0},
                    {"text": "b" * 150, "pace": 1.0}]
        host = _controller(segments)
        context = host.sound_cue_preview()

        before = host.sound_cue_instant(1, name="thunder", duration=2.0,
                                        position="before", offset_s=9.0,
                                        context=context)
        after = host.sound_cue_instant(1, name="thunder", duration=2.0,
                                       position="after", offset_s=9.0,
                                       context=context)
        self.assertAlmostEqual(before["start"], 8.0, places=3)   # acaba na fala
        self.assertAlmostEqual(after["start"], 20.0, places=3)   # começa no fim

    def test_generated_audio_makes_the_instant_exact(self):
        wav = _make_wav(self.root / "seg_00000.wav", 4.0)
        segments = [{"text": "a" * 150, "pace": 1.0},
                    {"text": "b" * 150, "pace": 1.0}]
        host = _controller(segments, tts=_FakeTTS({0: wav}))
        context = host.sound_cue_preview()

        self.assertEqual(context["measured"], 1)
        self.assertEqual(context["estimated"], 1)
        self.assertTrue(context["windows"][0]["exact"])
        # O primeiro segmento é exato; o segundo já vem depois de um estimado.
        self.assertFalse(context["windows"][1]["exact"])
        self.assertAlmostEqual(context["total_seconds"], 14.0, places=3)

        info = host.sound_cue_instant(0, name="thunder", duration=1.0,
                                      position="during", offset_s=1.0,
                                      context=context)
        self.assertTrue(info["exact"])
        self.assertAlmostEqual(info["start"], 1.0, places=3)

    def test_audio_from_another_speed_is_not_measured(self):
        """Um WAV gerado a outra velocidade não pode passar por medição."""
        wav = _make_wav(self.root / "seg_00000.wav", 12.0)
        segments = [{"text": "a" * 150, "pace": 1.0}]
        host = _controller(segments, tts=_FakeTTS({0: wav}, valid=False))
        context = host.sound_cue_preview()
        self.assertEqual(context["measured"], 0)
        self.assertFalse(context["windows"][0]["exact"])
        self.assertAlmostEqual(context["total_seconds"], 10.0, places=3)

    def test_preview_is_cached_and_invalidated(self):
        host = _controller([{"text": "a" * 150, "pace": 1.0}])
        first = host.sound_cue_preview()
        self.assertIs(host.sound_cue_preview(), first)
        host._invalidate_sound_preview()
        second = host.sound_cue_preview()
        self.assertIsNot(second, first)
        self.assertAlmostEqual(second["total_seconds"], 10.0, places=3)

    def test_unknown_segment_has_no_instant(self):
        host = _controller([{"text": "a" * 150, "pace": 1.0}])
        self.assertIsNone(host.sound_cue_instant(7, name="rain", duration=1.0))

    def test_speed_hook_failure_falls_back_to_one(self):
        host = _controller([{"text": "a" * 150, "pace": 1.0}])

        def boom():
            raise RuntimeError("slider sem valor")

        host.ui_get_speed = boom
        self.assertAlmostEqual(host.sound_cue_preview()["speed"], 1.0, places=3)


# ─── Rótulos partilhados ─────────────────────────────────────────────────────
class TestInstantLabels(unittest.TestCase):
    def test_clock_format(self):
        self.assertEqual(format_clock(0), "00:00,0")
        self.assertEqual(format_clock(3.75), "00:03,8")
        self.assertEqual(format_clock(59.96), "01:00,0")
        self.assertEqual(format_clock(3672.45), "1:01:12,4")
        self.assertEqual(format_clock(-5), "00:00,0")

    def test_exact_and_approximate_labels(self):
        self.assertEqual(instant_label({"start": 12.4, "exact": True}),
                         "→ 00:12,4")
        self.assertEqual(instant_label({"start": 724.4, "exact": False}),
                         "→ ≈ 12:04,4")
        self.assertIn("—", instant_label(None))

    def test_tooltip_explains_the_offset_and_the_imprecision(self):
        text = instant_tooltip({"start": 724.4, "duration": 2.5,
                                "position": "during", "in_voice": 3.1,
                                "speed": 0.8, "exact": False, "loop": True})
        self.assertIn("3,1 s depois do início da fala", text)
        self.assertIn("repete-se", text)
        self.assertIn("aproximado", text)

    def test_summary_reports_what_is_still_estimated(self):
        self.assertIn("durações reais", preview_summary(
            {"total_seconds": 60.0, "measured": 5, "estimated": 0}))
        mixed = preview_summary(
            {"total_seconds": 3672.45, "measured": 200, "estimated": 20})
        self.assertIn("200 com duração real", mixed)
        self.assertIn("20 por gerar", mixed)
        self.assertEqual(preview_summary(None), "")


# ─── Leitura rápida das durações ────────────────────────────────────────────
class TestWavHeaderDuration(unittest.TestCase):
    """O painel mede um ficheiro por segmento: o caminho tem de ser o rápido."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_matches_the_audio_for_pcm_and_float(self):
        for subtype, seconds in (("PCM_16", 2.0), ("FLOAT", 3.0)):
            with self.subTest(subtype=subtype):
                path = self.root / f"{subtype}.wav"
                sf.write(str(path), np.zeros(int(24000 * seconds),
                                             dtype=np.float32),
                         24000, subtype=subtype)
                self.assertAlmostEqual(wav_header_duration(path), seconds,
                                       places=6)
                self.assertAlmostEqual(audio_duration(path), seconds, places=6)

    def test_skips_metadata_chunks(self):
        """Um chunk LIST antes do data não pode esconder a duração."""
        source = Path(_make_wav(self.root / "origem.wav", 2.0))
        tagged = self.root / "com_metadados.wav"
        result = subprocess.run(
            ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
             "-i", str(source), "-metadata", "artist=Teste",
             "-c:a", "pcm_s16le", str(tagged)],
            capture_output=True,
        )
        if result.returncode != 0:  # pragma: no cover - sem ffmpeg
            self.skipTest(f"ffmpeg indisponível: {result.stderr.decode()}")
        self.assertIn(b"LIST", tagged.read_bytes()[:256])
        self.assertAlmostEqual(wav_header_duration(tagged), 2.0, places=6)

    def test_non_wav_and_garbage_return_zero(self):
        fake = self.root / "lixo.wav"
        fake.write_bytes(b"isto nao e audio" * 32)
        self.assertEqual(wav_header_duration(fake), 0.0)
        self.assertEqual(audio_duration(fake), 0.0)
        mp3 = self.root / "som.mp3"
        mp3.write_bytes(b"\xff\xfb" + b"\x00" * 64)
        self.assertEqual(wav_header_duration(mp3), 0.0)


# ─── Painel Tk ───────────────────────────────────────────────────────────────
class _Var:
    """Dublê mínimo de StringVar/IntVar (só get/set)."""

    def __init__(self, value):
        self._value = value

    def get(self):
        return self._value

    def set(self, value):
        self._value = value


class TestTkPanelOffset(unittest.TestCase):
    def test_read_exports_the_edited_offset(self):
        ev = {"sound": "thunder", "duration": 2.0, "position": "during",
              "volume": -6, "_name_var": _Var("thunder"),
              "_pos_var": _Var("during"), "_vol_var": _Var(-6),
              "_off_var": _Var("3,4")}
        out = read_sound_panel_values({"sounds": [ev], "music": None})
        item = out["sounds"][0]
        self.assertEqual(item["offset_s"], 3.4)
        self.assertEqual(item["offset_ms"], 3400)

    def test_items_without_the_field_keep_no_offset(self):
        ev = {"sound": "rain", "duration": 1.0}
        out = read_sound_panel_values({"sounds": [ev], "music": None})
        self.assertEqual(out["sounds"][0], ev)
        self.assertNotIn("offset_s", out["sounds"][0])

    def test_parse_accepts_comma_and_clamps(self):
        self.assertAlmostEqual(_parse_offset("3,4"), 3.4, places=3)
        self.assertAlmostEqual(_parse_offset(" 12.5 "), 12.5, places=3)
        self.assertAlmostEqual(_parse_offset("", 2.0), 2.0, places=3)
        self.assertAlmostEqual(_parse_offset("abc", 2.0), 2.0, places=3)
        self.assertEqual(_parse_offset("999"), SFX_OFFSET_MAX_S)
        self.assertEqual(_parse_offset("-3"), 0.0)


# ─── Painel Qt ───────────────────────────────────────────────────────────────
@unittest.skipIf(QApplication is None, "PyQt6 não instalado")
class TestQtSoundRowOffset(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from ui.qt_app import QtAudiobookWindow

        cls.app = QApplication.instance() or QApplication([])
        with mock.patch.object(QtAudiobookWindow, "_post_init",
                               lambda _self: None):
            cls.win = QtAudiobookWindow()

    @classmethod
    def tearDownClass(cls):
        cls.win.close()
        cls.app.processEvents()

    def setUp(self):
        self.win.segments = [{"text": "a" * 150, "pace": 1.0},
                             {"text": "b" * 150, "pace": 1.0}]
        self.win.sound_events = [
            {"sounds": [], "music": None},
            {"sounds": [{"sound": "thunder", "duration": 2.0,
                         "volume": -6, "position": "during",
                         "offset_ms": 2000}], "music": None},
        ]
        context = {
            "speed": 1.0,
            "windows": {
                1: {"index": 1, "start": 10.0, "end": 20.0,
                    "voice_start": 10.0, "voice_end": 20.0,
                    "has_voice": True, "scale": 1.0, "exact": True},
            },
            "total_seconds": 20.0,
            "measured": 2,
            "estimated": 0,
        }
        patcher = mock.patch.object(
            type(self.win), "sound_cue_preview", lambda _self: context
        )
        patcher.start()
        self.addCleanup(patcher.stop)
        self.win.ui_render_sounds()
        self.app.processEvents()

    def _row(self):
        return self.win._sound_ui[1]["sounds"][0]

    def test_row_shows_the_offset_and_the_instant(self):
        row = self._row()
        self.assertAlmostEqual(row["offset"].value(), 2.0, places=3)
        self.assertTrue(row["offset"].isEnabled())
        self.assertEqual(row["instant"].text(), "→ 00:12,0")
        self.assertIn("12", row["instant"].toolTip())

    def test_editing_the_offset_updates_label_and_event(self):
        row = self._row()
        row["offset"].setValue(4.5)
        self.app.processEvents()
        item = self.win.sound_events[1]["sounds"][0]
        self.assertEqual(item["offset_s"], 4.5)
        self.assertEqual(item["offset_ms"], 4500)
        self.assertEqual(row["instant"].text(), "→ 00:14,5")

    def test_read_back_exports_the_offset(self):
        self._row()["offset"].setValue(6.0)
        self.app.processEvents()
        out = self.win.ui_read_sound_values()
        item = out[1]["sounds"][0]
        self.assertEqual(item["offset_s"], 6.0)
        self.assertEqual(item["offset_ms"], 6000)

    def test_offset_field_is_disabled_when_the_cue_is_not_during(self):
        row = self._row()
        row["pos"].setCurrentText("before")
        self.app.processEvents()
        self.assertFalse(row["offset"].isEnabled())
        self.assertEqual(row["instant"].text(), "→ 00:08,0")

    def test_row_stays_compact_enough_for_a_normal_window(self):
        """O campo de offset e o instante não podem esticar a linha.

        A linha já tinha nome, duração, posição e volume; somar dois controlos
        não pode empurrar a descrição (e os botões) para fora de uma janela de
        ~1200 px, que é o tamanho normal de trabalho.
        """
        row, _widgets = self.win._sound_row(
            {"sound": "thunder", "duration": 2.0, "volume": -6,
             "position": "during", "offset_ms": 0,
             "description_pt": "Trovão súbito e seco sobre a serra"},
            1, {"windows": {}},
        )
        self.assertLessEqual(row.sizeHint().width(), 1250)

    def test_bar_effect_shows_a_non_crash_label_without_a_window(self):
        # Segmento que não entrou na narração (falhou): sem instante inventado.
        self.win.sound_events[1]["sounds"][0]["position"] = "during"
        patcher = mock.patch.object(
            type(self.win), "sound_cue_preview", lambda _self: {"windows": {}}
        )
        patcher.start()
        self.addCleanup(patcher.stop)
        self.win.ui_render_sounds()
        self.app.processEvents()
        self.assertEqual(self._row()["instant"].text(), "→ —")


if __name__ == "__main__":
    unittest.main(verbosity=2)
