# test/test_regressions.py
# ─── Testes de regressão das correções (sem GUI, sem Ollama) ─────────────────
#
# Correr com o ambiente da app (precisa de torch/soundfile/pymupdf):
#     D:\Users\filip\miniconda3\envs\qwen3-tts\python.exe -m unittest discover -s test -p "test_*.py" -v
#
# Não requer GPU: nenhum modelo é carregado.

import json
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from config import settings  # noqa: E402
from core import analysis_cache  # noqa: E402
from core.analysis_reviser import find_missing_text  # noqa: E402
from core.extractor import extract_text  # noqa: E402
from core.ollama_analyzer import sanitize_segments, split_into_blocks  # noqa: E402
from core.text_normalizer import normalize_text  # noqa: E402
from tts.engine import TTSEngine  # noqa: E402
from tts.exporter import safe_filename  # noqa: E402


class TestPaths(unittest.TestCase):
    def test_dirs_are_absolute_and_inside_project(self):
        for directory in (settings.ANALYSIS_DIR, settings.TEMP_DIR,
                          settings.SOUNDS_DIR, settings.OUTPUT_DIR):
            self.assertTrue(directory.is_absolute(), directory)
            self.assertTrue(directory == PROJECT_ROOT or PROJECT_ROOT in directory.parents,
                            f"{directory} fora do projeto")


class TestBookHash(unittest.TestCase):
    def test_hash_covers_middle_of_book(self):
        """O hash antigo só olhava para o início/fim: dois livros com o mesmo
        arranque e o mesmo fim colidiam."""
        prefix = "A" * 60000
        suffix = "Z" * 10000
        a = prefix + "meio do livro A" + suffix
        b = prefix + "meio do livro B" + suffix
        self.assertNotEqual(analysis_cache.compute_book_hash(a),
                            analysis_cache.compute_book_hash(b))


class TestAnalysisCacheWrites(unittest.TestCase):
    def test_atomic_save_creates_backup(self):
        original_dir = analysis_cache.ANALYSIS_DIR
        with tempfile.TemporaryDirectory() as tmp:
            analysis_cache.ANALYSIS_DIR = Path(tmp)
            try:
                book = Path(tmp) / "livro.txt"
                book.write_text("texto", encoding="utf-8")
                first = analysis_cache.save_analysis(
                    str(book), "texto", {"narrator": {"name": "N"}}, [], "m1")
                self.assertIsNotNone(first)
                second = analysis_cache.save_analysis(
                    str(book), "texto", {"narrator": {"name": "N2"}}, [], "m2")
                self.assertIsNotNone(second)
                self.assertTrue(Path(second).with_suffix(".json.bak").exists())
                data = json.loads(Path(second).read_text(encoding="utf-8"))
                self.assertEqual(data["characters"]["narrator"]["name"], "N2")
            finally:
                analysis_cache.ANALYSIS_DIR = original_dir


class TestAudioCache(unittest.TestCase):
    def _engine(self, tmp):
        return TTSEngine(Path(tmp), log_fn=lambda _msg: None)

    def test_cache_invalidated_by_text_and_voice(self):
        with tempfile.TemporaryDirectory() as tmp:
            engine = self._engine(tmp)
            engine.set_book_namespace("bookA")
            wav = engine.segment_cache_path(0)
            wav.write_bytes(b"RIFF" + b"\x00" * 4096)
            engine._write_cache_meta(wav, "texto original", "voz A")

            self.assertTrue(engine.is_segment_cached(0, "texto original", "voz A"))
            self.assertFalse(engine.is_segment_cached(0, "texto mudou", "voz A"))
            self.assertFalse(engine.is_segment_cached(0, "texto original", "voz B"))

    def test_cache_is_isolated_per_book(self):
        with tempfile.TemporaryDirectory() as tmp:
            engine = self._engine(tmp)
            engine.set_book_namespace("bookA")
            wav = engine.segment_cache_path(0)
            wav.write_bytes(b"RIFF" + b"\x00" * 4096)
            engine._write_cache_meta(wav, "texto", "voz")
            self.assertTrue(engine.is_segment_cached(0, "texto", "voz"))

            engine.set_book_namespace("bookB")
            self.assertNotEqual(engine.segment_cache_path(0), wav)
            self.assertFalse(engine.is_segment_cached(0, "texto", "voz"))

    def test_anchor_changes_with_description(self):
        with tempfile.TemporaryDirectory() as tmp:
            engine = self._engine(tmp)
            engine.set_book_namespace("bookA")
            a = engine._anchor_path("maria", "voz feminina suave")
            b = engine._anchor_path("maria", "voz feminina idosa")
            self.assertNotEqual(a, b)

    def test_pace_changes_duration(self):
        try:
            import soundfile as sf
            import numpy as np
            import shutil
            if not shutil.which("ffmpeg"):
                self.skipTest("ffmpeg ausente")
        except ImportError:
            self.skipTest("soundfile/numpy ausentes")

        with tempfile.TemporaryDirectory() as tmp:
            engine = self._engine(tmp)
            wav = Path(tmp) / "tone.wav"
            sr = 24000
            t = np.linspace(0, 2.0, sr * 2, endpoint=False)
            sf.write(str(wav), 0.2 * np.sin(2 * np.pi * 220 * t), sr)
            self.assertTrue(engine._apply_pace(str(wav), 2.0))
            audio, _ = sf.read(str(wav))
            self.assertAlmostEqual(len(audio) / sr, 1.0, delta=0.15)

    def test_pitch_shift_keeps_duration_and_rate(self):
        try:
            import soundfile as sf
            import numpy as np
        except ImportError:
            self.skipTest("soundfile/numpy ausentes")

        with tempfile.TemporaryDirectory() as tmp:
            engine = self._engine(tmp)
            src = Path(tmp) / "src.wav"
            out = Path(tmp) / "out.wav"
            sr = 24000
            t = np.linspace(0, 1.0, sr, endpoint=False)
            sf.write(str(src), 0.2 * np.sin(2 * np.pi * 220 * t), sr)

            self.assertTrue(engine._pitch_shift(str(src), str(out), 5))
            info = sf.info(str(out))
            self.assertEqual(info.samplerate, sr)
            self.assertAlmostEqual(info.duration, 1.0, delta=0.15)


class _MotorParagem:
    """Motor falso mínimo: grava WAV + .meta.json e pára a pedido."""

    engine_id = "fake"
    cache_tag = "fake"
    supports_voice_design = False
    accepts_legacy_cache = False

    def __init__(self, cache: Path):
        self.cache = cache
        self.gerados = []
        self.host = None

    @staticmethod
    def needs_base(characters):
        return False

    @staticmethod
    def needs_voicedesign(characters):
        return False

    def release_base(self):
        return None

    def release_voicedesign(self):
        return None

    def set_book_namespace(self, namespace, sample_texts=None):
        return self.cache

    def segment_cache_path(self, index):
        return self.cache / f"seg_{index:05d}.wav"

    def is_segment_cached(self, index, text="", voice_key=""):
        wav = self.segment_cache_path(index)
        return wav.is_file() and wav.with_suffix(".meta.json").is_file()

    def count_cached_segments(self, segments, voice_key_fn=None):
        return 0

    def save_segment_metadata(self, *args, **kwargs):
        return None

    def clone_with_emotion(self, text, ref_audio, emotion, pace, out_path,
                           ref_text="", voice_description="", **kwargs):
        import numpy as np
        import soundfile as sf

        sr = 24000
        t = np.arange(sr // 2) / sr
        sf.write(out_path, 0.2 * np.sin(2 * np.pi * 180.0 * t), sr)
        Path(out_path).with_suffix(".meta.json").write_text(
            json.dumps({"fingerprint": "teste"}), encoding="utf-8"
        )
        self.gerados.append(str(out_path))
        if self.host is not None and len(self.gerados) == 1:
            # O utilizador carrega em Parar durante o 1.º segmento.
            self.host._stop_event.set()
        return True


class TestPararGeracao(unittest.TestCase):
    """Parar a geração não pode exportar M4B parcial nem limpar a cache."""

    def _prepare(self, tmp, segments):
        import threading

        from ui import app as appmod

        root = Path(tmp)
        cache = root / "cache"
        cache.mkdir()
        motor = _MotorParagem(cache)
        host = appmod.AudiobookController.__new__(appmod.AudiobookController)
        host.segments = segments
        host.characters = {"narrator": {"name": "Narrador",
                                        "description": "Voz de teste"}}
        host.sound_events = []
        host.user_settings = {"tts_loudness_enabled": False}
        host._production_mode = "narrator"
        host._gen_speed = 1.0
        host.temp_dir = root
        host.tts = motor
        motor.host = host
        host.model_name = "modelo"
        host.ollama_base_url = "http://localhost:11434"
        host._stop_event = threading.Event()
        host._gen_sound_events = None
        host._gen_title = "Teste"
        host._gen_author = "Autor"
        host._book_namespace = lambda: "teste"
        host._pause_audio = lambda _seg: None
        host.log = lambda *_a, **_k: None
        host.set_progress = lambda *_a, **_k: None
        host.captured = []

        async def fake_finish(*args, **kwargs):
            host.captured.append((args, kwargs))

        host._concatenate_and_finish = fake_finish
        return host, motor

    def _run(self, host):
        import asyncio

        from ui import app as appmod

        with mock.patch("tts.vram_manager.unload_ollama"), \
                mock.patch("tts.vram_manager.log_vram"):
            asyncio.run(appmod.AudiobookController._generate_audiobook(host))

    @staticmethod
    def _segments(n=3):
        return [{"text": f"Fala {k}.", "character_id": "narrator",
                 "emotion": "neutral"} for k in range(n)]

    def test_paragem_no_ciclo_nao_chama_montagem_final(self):
        with tempfile.TemporaryDirectory() as tmp:
            host, motor = self._prepare(tmp, self._segments())
            self._run(host)
            # Só o segmento em curso foi gerado e ficou em cache válida.
            self.assertEqual(len(motor.gerados), 1)
            self.assertTrue(motor.is_segment_cached(0))
            self.assertTrue(
                motor.segment_cache_path(0).with_suffix(".meta.json").is_file()
            )
            self.assertFalse(motor.segment_cache_path(1).is_file())
            self.assertFalse(motor.segment_cache_path(2).is_file())
            # Sem montagem final: nada de M4B parcial nem limpeza do cache.
            self.assertEqual(host.captured, [])

    def test_paragem_com_tudo_em_cache_nao_exporta(self):
        with tempfile.TemporaryDirectory() as tmp:
            host, motor = self._prepare(tmp, self._segments(2))
            for k in range(2):
                wav = motor.segment_cache_path(k)
                wav.write_bytes(b"RIFF" + b"\0" * 2048)
                wav.with_suffix(".meta.json").write_text(
                    json.dumps({"fingerprint": "teste"}), encoding="utf-8"
                )
            host._stop_event.set()
            self._run(host)
            self.assertEqual(host.captured, [])
            self.assertTrue(motor.segment_cache_path(0).is_file())
            self.assertTrue(motor.segment_cache_path(1).is_file())


class TestPdfExtraction(unittest.TestCase):
    def test_extract_pdf_paragraphs(self):
        try:
            import pymupdf
        except ImportError:
            self.skipTest("PyMuPDF ausente")

        with tempfile.TemporaryDirectory() as tmp:
            pdf_path = Path(tmp) / "exemplo.pdf"
            doc = pymupdf.open()
            page = doc.new_page()
            page.insert_textbox(
                pymupdf.Rect(50, 50, 550, 300),
                "Primeiro paragrafo do livro.\n\nSegundo paragrafo do livro.",
                fontsize=12,
            )
            doc.save(str(pdf_path))
            doc.close()

            text = extract_text(str(pdf_path))
            self.assertIn("Primeiro paragrafo", text)
            self.assertIn("Segundo paragrafo", text)


class TestMissingTextPerformance(unittest.TestCase):
    def test_detects_missing_and_is_fast(self):
        paragraphs = [f"Paragrafo numero {i} " + ("palavra " * 20) + "."
                      for i in range(2000)]
        omitted = paragraphs[1234]
        original = "\n\n".join(paragraphs)
        segments = [{"text": p} for i, p in enumerate(paragraphs) if i != 1234]

        start = time.perf_counter()
        missing = find_missing_text(original, segments, log_fn=lambda _m: None)
        elapsed = time.perf_counter() - start

        self.assertEqual(len(missing), 1)
        self.assertIn("1234", missing[0])
        self.assertLess(elapsed, 3.0, f"find_missing_text demorou {elapsed:.1f}s")


class TestTextPipeline(unittest.TestCase):
    def test_dialogue_dash_survives_normalization(self):
        text = normalize_text("— Olá — disse ele.")
        self.assertIn("—", text)

    def test_decimals_and_thousands_are_not_broken(self):
        text = normalize_text("Em 1890 custava 1.000 euros e 3,14 litros.")
        self.assertIn("1.000", text)
        self.assertIn("3,14", text)

    def test_long_dialogue_paragraph_is_split(self):
        paragraph = "— " + ("palavra " * 3000) + "fim."
        blocks = split_into_blocks(paragraph, max_chars=2000)
        self.assertGreater(len(blocks), 1)
        self.assertTrue(all(len(b) <= 2000 for b in blocks), [len(b) for b in blocks])
        joined = " ".join(blocks)
        self.assertEqual(joined.count("palavra"), paragraph.count("palavra"))

    def test_chapter_break_survives_sanitize(self):
        segments = sanitize_segments([
            {"text": "", "is_chapter_break": True, "pause_ms": 3000},
            {"text": "Uma frase normal.", "character_id": "narrator"},
        ])
        self.assertEqual(len(segments), 2)
        self.assertTrue(segments[0].get("is_chapter_break"))
        self.assertEqual(segments[0]["pause_ms"], 3000)


class TestVoiceKey(unittest.TestCase):
    def test_key_stable_before_and_after_anchor(self):
        """A chave não pode mudar quando ensure_anchor() preenche ref_audio
        com uma âncora gerada; senão todo o cache era regenerado a cada run."""
        try:
            from ui.app import AudiobookApp
        except Exception as e:  # ambiente sem Tk/customtkinter
            self.skipTest(f"UI indisponível: {e}")

        app = AudiobookApp.__new__(AudiobookApp)
        app._production_mode = "novela"
        app._gen_speed = 1.0
        app.characters = {"maria": {"description": "voz suave", "ref_audio": None}}
        seg = {"character_id": "maria", "text": "x"}

        before = app._segment_voice_key(seg)
        app.characters["maria"]["ref_audio"] = "C:/tmp/anchor_maria_abcd1234.wav"
        after = app._segment_voice_key(seg)
        self.assertEqual(before, after)

        app.characters["maria"]["ref_audio"] = "C:/tmp/ref_maria_24k.wav"
        self.assertNotEqual(before, app._segment_voice_key(seg))


class TestCinemaMixer(unittest.TestCase):
    def test_music_ducks_under_narration(self):
        try:
            import soundfile as sf
            import numpy as np
            import shutil
            from unittest import mock
            if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
                self.skipTest("ffmpeg/ffprobe ausente")
        except ImportError:
            self.skipTest("soundfile/numpy ausentes")

        import cinema.mixer as mixer

        sr = 24000
        t = np.arange(sr * 2) / sr
        # A voz só existe no primeiro segundo; o segundo fica em silêncio.
        voice = 0.3 * np.sin(2 * np.pi * 300 * t)
        voice[sr:] = 0.0
        music = 0.2 * np.sin(2 * np.pi * 440 * t)

        def music_amplitude(audio: np.ndarray, start: float, end: float) -> float:
            segment = audio[int(start * sr):int(end * sr)]
            if not len(segment):
                return 0.0
            spectrum = (np.abs(np.fft.rfft(segment * np.hanning(len(segment))))
                        / len(segment))
            frequencies = np.fft.rfftfreq(len(segment), 1 / sr)
            return float(spectrum[np.argmin(np.abs(frequencies - 440))])

        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            voice_path = tmp / "voice.wav"
            music_path = tmp / "music.wav"
            sf.write(str(voice_path), voice, sr)
            sf.write(str(music_path), music, sr)

            class FakeDB:
                def find(self, _key):
                    return music_path

            with mock.patch.object(mixer, "get_db", lambda: FakeDB()):
                out = mixer.apply_cinema_mix(
                    str(voice_path),
                    {"sounds": [], "music": {
                        "music": "dramatic", "music_volume": 0,
                        "music_duration": 2.0,
                    }},
                    tmp, 0, lambda _m: None,
                )

            audio, out_sr = sf.read(out, always_2d=True)
            audio = audio.mean(axis=1)
            self.assertGreater(len(audio) / out_sr, 1.95)
            during = music_amplitude(audio, 0.3, 0.9)
            after = music_amplitude(audio, 1.5, 1.9)
            self.assertGreater(after, 0.0)
            self.assertLess(during, after * 0.5)

    def test_sfx_after_extends_output(self):
        try:
            import soundfile as sf
            import numpy as np
            import shutil
            if not shutil.which("ffmpeg"):
                self.skipTest("ffmpeg ausente")
        except ImportError:
            self.skipTest("soundfile/numpy ausentes")

        from cinema.mixer import mix_segment_with_sfx
        from cinema import sound_db as sound_db_module

        with tempfile.TemporaryDirectory() as tmp:
            voice = Path(tmp) / "voice.wav"
            sr = 24000
            sf.write(str(voice), np.zeros(sr, dtype=np.float32), sr)  # 1s
            # Isolar de sounds/: o mixer precisa de encontrar "rain" neste
            # SoundDB temporário, sem depender da pasta real da máquina.
            sounds = Path(tmp) / "sounds"
            (sounds / "nature").mkdir(parents=True)
            sf.write(str(sounds / "nature" / "rain.wav"),
                     np.zeros(sr, dtype=np.float32), sr)
            old_db = sound_db_module._db
            sound_db_module._db = None
            try:
                with mock.patch.object(sound_db_module, "SOUNDS_DIR", sounds):
                    out = mix_segment_with_sfx(
                        str(voice),
                        [{"sound": "rain", "duration": 1.0, "volume": -6,
                          "position": "after"}],
                        Path(tmp), 0, lambda _m: None,
                    )
            finally:
                sound_db_module._db = old_db
            self.assertNotEqual(out, str(voice))
            self.assertTrue(Path(out).exists())
            audio, _ = sf.read(out)
            self.assertGreater(len(audio) / sr, 1.2)


class TestMissingTextFalsePositives(unittest.TestCase):
    def test_dialogue_split_across_segments_is_not_missing(self):
        paragraph = 'Ele disse: "Vou ja." E saiu.'
        segments = [
            {"text": "Ele disse:"},
            {"text": "Vou ja."},
            {"text": "E saiu."},
        ]
        missing = find_missing_text(paragraph, segments,
                                    min_chars=5, log_fn=lambda _m: None)
        self.assertEqual(missing, [])


class TestExporter(unittest.TestCase):
    def test_safe_filename(self):
        self.assertEqual(safe_filename('A: B? "C"'), "A_ B_ _C_")
        self.assertEqual(safe_filename("   "), "Audiobook")
        self.assertNotIn("/", safe_filename("a/b"))


class TestRevisaoExterna(unittest.TestCase):
    """Correções do relatório externo de 23/12/2026."""

    def test_txt_cp1252_preserves_ellipsis_and_dash(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "livro.txt"
            path.write_bytes("Olá… — fim.\n\nSegundo parágrafo.".encode("cp1252"))
            text = extract_text(str(path))
        self.assertIn("…", text)
        self.assertIn("—", text)
        self.assertNotIn("\x85", text)

    def test_txt_utf8_bom_is_stripped(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "livro.txt"
            path.write_bytes("Olá mundo.\n\nAdeus.".encode("utf-8-sig"))
            text = extract_text(str(path))
        self.assertTrue(text.startswith("Olá"))
        self.assertNotIn("\ufeff", text)

    def test_source_coverage_detects_lost_text(self):
        from core.ollama_analyzer import _source_coverage
        full = ("Maria abriu a janela devagar e olhou para a rua deserta. "
                "O vento frio entrava pela sala vazia enquanto pensava no "
                "que tinha acontecido naquela tarde.")
        self.assertEqual(_source_coverage([{"text": full}], full), 1.0)
        partial = [{"text": "Maria abriu a janela devagar."}]
        self.assertLess(_source_coverage(partial, full), 0.75)

    def test_narrator_long_paragraph_is_split_by_sentences(self):
        from ui.app import AudiobookController
        long_para = " ".join(
            f"Esta é a frase número {i} de um capítulo muito comprido."
            for i in range(1, 41))
        parts = AudiobookController._split_narrator_paragraphs(
            "Parágrafo curto.\n\n" + long_para)
        self.assertEqual(parts[0], "Parágrafo curto.")
        self.assertGreater(len(parts), 2)
        self.assertTrue(all(len(p) <= 600 for p in parts[1:]))
        joined = " ".join(parts[1:])
        self.assertIn("frase número 1 ", joined)
        self.assertIn("frase número 40 ", joined)

    _BLOCK = ("Maria abriu a janela devagar e olhou para a rua deserta. "
              "O vento frio entrava pela sala vazia enquanto pensava no "
              "que tinha acontecido naquela tarde.\n\n"
              "João fechou o livro e levantou-se da cadeira sem dizer nada. "
              "Depois saiu para o corredor e fechou a porta atrás de si.")
    _INCOMPLETE = {"segments": [
        {"text": "Maria abriu a janela devagar.", "speaker": "narrator",
         "emotion": "neutral", "type": "narration"},
    ]}
    _COMPLETE = {"segments": [
        {"text": "Maria abriu a janela devagar e olhou para a rua deserta.",
         "speaker": "narrator", "emotion": "neutral",
         "type": "narration"},
        {"text": "O vento frio entrava pela sala vazia enquanto pensava no "
                 "que tinha acontecido naquela tarde.",
         "speaker": "narrator", "emotion": "neutral",
         "type": "narration"},
        {"text": "João fechou o livro e levantou-se da cadeira sem dizer nada.",
         "speaker": "narrator", "emotion": "neutral",
         "type": "narration"},
        {"text": "Depois saiu para o corredor e fechou a porta atrás de si.",
         "speaker": "narrator", "emotion": "neutral",
         "type": "narration"},
    ]}

    @staticmethod
    def _fake_post(responses, checks=None):
        def fake_post(*args, **kwargs):
            if checks is not None:
                checks.append(kwargs.get("json") or {})
            resp = mock.Mock()
            resp.raise_for_status.return_value = None
            item = responses.pop(0)
            resp.json.return_value = {
                "response": item if isinstance(item, str) else json.dumps(item)}
            return resp
        return fake_post

    def _run_analyze(self, responses, max_retries=1):
        import asyncio
        from core import ollama_analyzer as oa
        payloads = []
        with mock.patch.object(oa.requests, "post",
                               side_effect=self._fake_post(responses, payloads)) as post:
            result = asyncio.run(oa.analyze_block(
                "http://localhost:11434/api/generate", "qwen3",
                self._BLOCK, "", {}, None, max_retries=max_retries,
                user_settings={}))
        return result, post.call_count, payloads

    def test_analyze_block_retries_when_text_is_lost(self):
        result, calls, payloads = self._run_analyze([self._INCOMPLETE, self._COMPLETE])
        self.assertEqual(calls, 2)
        self.assertTrue(result.get("_had_retry"))
        self.assertEqual(len(result["segments"]), 4)
        # O modelo tem de copiar o texto; repeat_penalty > 1 abreviava.
        self.assertTrue(all(
            p["options"]["repeat_penalty"] == 1.0 for p in payloads))

    def test_analyze_block_invalid_segments_is_retried(self):
        result, calls, _ = self._run_analyze([{"foo": 1}, self._COMPLETE])
        self.assertEqual(calls, 2)
        self.assertTrue(result.get("_had_retry"))
        self.assertEqual(len(result["segments"]), 4)

    def test_analyze_block_keeps_partial_on_final_error(self):
        result, calls, _ = self._run_analyze([self._INCOMPLETE, "não é json"])
        self.assertEqual(calls, 2)
        self.assertTrue(result.get("_had_retry"))
        self.assertTrue(result.get("_failed"))
        self.assertEqual(result.get("_error"), "JSON inválido")
        self.assertEqual(len(result["segments"]), 1)

    def test_analyze_block_keeps_num_ctx_fixed_on_retry(self):
        result, calls, payloads = self._run_analyze(
            [self._INCOMPLETE, "não é json", "não é json"], max_retries=2
        )
        self.assertEqual(calls, 3)
        self.assertTrue(result.get("_failed"))
        ctxs = [p["options"]["num_ctx"] for p in payloads]
        self.assertEqual(len(set(ctxs)), 1, ctxs)

    def test_analyze_block_splits_on_final_timeout(self):
        import asyncio
        from core import ollama_analyzer as oa
        block = ("Primeira frase do bloco. " * 40 + "\n\n"
                 + "Segunda frase do bloco. " * 40)
        payloads = []
        calls = {"n": 0}

        def fake_post(*args, **kwargs):
            payloads.append(kwargs.get("json") or {})
            calls["n"] += 1
            if calls["n"] == 1:
                raise oa.requests.exceptions.Timeout("timeout")
            resp = mock.Mock()
            resp.raise_for_status.return_value = None
            prompt = (kwargs.get("json") or {}).get("prompt", "")
            marker = 'TEXTO A ANALISAR:\n""" '
            start = prompt.find(marker)
            end = prompt.find(' """\n\nResponde APENAS', start)
            text = (prompt[start + len(marker):end].strip()
                    if start != -1 and end != -1 else "")
            resp.json.return_value = {
                "done_reason": "stop",
                "response": json.dumps({"segments": [{
                    "speaker": "narrator", "type": "narration",
                    "emotion": "neutral", "text": text,
                }]}),
            }
            return resp

        with mock.patch.object(oa.requests, "post", side_effect=fake_post):
            result = asyncio.run(oa.analyze_block(
                "http://localhost:11434/api/generate", "qwen3",
                block, "", {}, None, max_retries=0, user_settings={}))
        self.assertEqual(calls["n"], 3)  # original (timeout) + 2 metades
        self.assertFalse(result.get("_failed"))
        self.assertTrue(result.get("_had_retry"))
        self.assertEqual(len(result["segments"]), 2)
        ctxs = [p["options"]["num_ctx"] for p in payloads]
        self.assertEqual(len(set(ctxs)), 1, ctxs)

    def test_analyze_block_empty_segments_is_failed_for_short_text(self):
        import asyncio
        from core import ollama_analyzer as oa
        with mock.patch.object(
                oa.requests, "post",
                side_effect=self._fake_post([{"segments": []}])):
            result = asyncio.run(oa.analyze_block(
                "http://localhost:11434/api/generate", "qwen3",
                "Fim.", "", {}, None, max_retries=0, user_settings={}))
        self.assertTrue(result.get("_failed"))
        self.assertEqual(result["segments"], [])

    def test_analyze_block_splits_on_length_truncation(self):
        import asyncio
        from core import ollama_analyzer as oa
        block = ("Primeira frase do bloco. " * 40 + "\n\n"
                 + "Segunda frase do bloco. " * 40)
        payloads = []
        calls = {"n": 0}

        def fake_post(*args, **kwargs):
            payloads.append(kwargs.get("json") or {})
            calls["n"] += 1
            resp = mock.Mock()
            resp.raise_for_status.return_value = None
            if calls["n"] == 1:
                resp.json.return_value = {
                    "done_reason": "length",
                    "response": ('{"segments": [{"speaker": "narrator", '
                                 '"type": "narration", "emotion": "neutral", '
                                 '"text": "cortado'),
                }
                return resp
            prompt = (kwargs.get("json") or {}).get("prompt", "")
            marker = 'TEXTO A ANALISAR:\n""" '
            start = prompt.find(marker)
            end = prompt.find(' """\n\nResponde APENAS', start)
            text = (prompt[start + len(marker):end].strip()
                    if start != -1 and end != -1 else "")
            resp.json.return_value = {
                "done_reason": "stop",
                "response": json.dumps({"segments": [{
                    "speaker": "narrator", "type": "narration",
                    "emotion": "neutral", "text": text,
                }]}),
            }
            return resp

        with mock.patch.object(oa.requests, "post", side_effect=fake_post):
            result = asyncio.run(oa.analyze_block(
                "http://localhost:11434/api/generate", "qwen3",
                block, "", {}, None, max_retries=0, user_settings={}))
        self.assertEqual(calls["n"], 3)
        self.assertFalse(result.get("_failed"))
        self.assertTrue(result.get("_had_retry"))
        self.assertEqual(len(result["segments"]), 2)
        ctxs = [p["options"]["num_ctx"] for p in payloads]
        self.assertEqual(len(set(ctxs)), 1, ctxs)

    def test_analyze_block_marks_unreachable_without_retry(self):
        import asyncio
        from core import ollama_analyzer as oa
        with mock.patch.object(
                oa.requests, "post",
                side_effect=oa.requests.exceptions.ConnectionError("recusada"),
        ) as post:
            result = asyncio.run(oa.analyze_block(
                "http://localhost:11434/api/generate", "qwen3",
                "Fim.", "", {}, None, max_retries=2, user_settings={}))
        self.assertEqual(post.call_count, 1)
        self.assertTrue(result.get("_failed"))
        self.assertTrue(result.get("_unreachable"))
        self.assertIn("sem ligação", result.get("_error", ""))

    def test_analyze_block_connect_timeout_is_retried(self):
        import asyncio
        from core import ollama_analyzer as oa
        with mock.patch.object(
                oa.requests, "post",
                side_effect=oa.requests.exceptions.ConnectTimeout("timeout"),
        ) as post:
            result = asyncio.run(oa.analyze_block(
                "http://localhost:11434/api/generate", "qwen3",
                "Fim.", "", {}, None, max_retries=1, user_settings={}))
        self.assertEqual(post.call_count, 2)
        self.assertFalse(result.get("_unreachable"))
        self.assertEqual(result.get("_error"), "timeout do motor")

    def test_analyze_block_http_503_becomes_unreachable(self):
        import asyncio
        from core import ollama_analyzer as oa
        resp = mock.Mock(status_code=503)
        resp.raise_for_status.side_effect = oa.requests.HTTPError(
            "HTTP 503", response=resp)
        with mock.patch.object(oa.requests, "post",
                               return_value=resp) as post:
            result = asyncio.run(oa.analyze_block(
                "http://localhost:11434/api/generate", "qwen3",
                "Fim.", "", {}, None, max_retries=0, user_settings={}))
        self.assertEqual(post.call_count, 1)
        self.assertTrue(result.get("_failed"))
        self.assertTrue(result.get("_unreachable"))
        self.assertIn("HTTP 503", result.get("_error", ""))

    def test_discover_characters_raises_unreachable_on_connection_error(self):
        import asyncio
        from core import ollama_analyzer as oa
        with mock.patch.object(
                oa.requests, "post",
                side_effect=oa.requests.exceptions.ConnectionError("recusada"),
        ) as post:
            with self.assertRaises(oa.LLMUnreachableError):
                asyncio.run(oa.discover_characters(
                    "http://localhost:11434/api/generate", "qwen3",
                    "Maria falou com João durante toda a tarde de ontem. " * 3,
                    max_retries=2, user_settings={}))
        self.assertEqual(post.call_count, 1)


class TestSplitIntoBlocksOrder(unittest.TestCase):
    def test_long_sentence_does_not_jump_before_earlier_text(self):
        text = "Primeira frase. " + ("palavra " * 30) + "Fim da frase."
        blocks = split_into_blocks(text, max_chars=50)
        self.assertTrue(all(len(b) <= 50 for b in blocks), blocks)
        joined = " ".join(blocks)
        self.assertLess(joined.find("Primeira frase."),
                        joined.find("palavra"), joined)


class TestPreviewSpeedClamp(unittest.TestCase):
    def test_preview_speed_uses_engine_limits(self):
        from config.settings import TTS_PACE_MAX, TTS_PACE_MIN
        from ui.app import AudiobookApp
        app = AudiobookApp.__new__(AudiobookApp)
        app.ui_get_speed = lambda: TTS_PACE_MAX * 10
        self.assertEqual(app._preview_speed(), TTS_PACE_MAX)
        app.ui_get_speed = lambda: TTS_PACE_MIN / 10
        self.assertEqual(app._preview_speed(), TTS_PACE_MIN)


class _MotorLotes:
    """Motor falso com a API de lotes do Qwen3; grava WAVs de 3 s."""

    engine_id = "qwen3"
    cache_tag = "qwen3"
    supports_voice_design = True
    supports_batch = True
    accepts_legacy_cache = False
    batch_max_segments = 2
    batch_max_chars = 4000
    model_base = object()
    model_design = object()

    def __init__(self, cache: Path):
        self.cache = cache
        self.lotes = []
        self.individuais = 0
        self.host = None
        self.modo_falha = None
        self.parar_no_lote = False

    @staticmethod
    def needs_base(characters):
        return False

    @staticmethod
    def needs_voicedesign(characters):
        return False

    def release_base(self):
        return None

    def release_voicedesign(self):
        return None

    def set_book_namespace(self, namespace, sample_texts=None):
        return self.cache

    def segment_cache_path(self, index):
        return self.cache / f"seg_{index:05d}.wav"

    def is_segment_cached(self, index, text="", voice_key=""):
        return False

    def save_segment_metadata(self, *args, **kwargs):
        return None

    @staticmethod
    def _gravar(out):
        import numpy as np
        import soundfile as sf

        sr = 24000
        t = np.arange(sr * 3) / sr
        sf.write(str(out), 0.2 * np.sin(2 * np.pi * 120.0 * t), sr)

    def clone_with_emotion(self, *args, **kwargs):
        self.individuais += 1
        out = kwargs.get("out_path") if "out_path" in kwargs else args[4]
        self._gravar(out)
        return True

    def _resultado_lote(self, items):
        if self.modo_falha == "excecao":
            raise RuntimeError("lote falhou")
        if self.modo_falha == "parcial":
            ids = {it.get("character_id") for it in items}
            if "a" in ids:
                return [True] + [False] * (len(items) - 1)
        return [True] * len(items)

    def clone_batch_with_emotion(self, items):
        self.lotes.append([dict(it) for it in items])
        for it in items:
            self._gravar(it["out_path"])
        if self.parar_no_lote and self.host is not None:
            self.host._stop_event.set()
        return self._resultado_lote(items)

    def generate_design_batch(self, items):
        self.lotes.append([dict(it) for it in items])
        for it in items:
            self._gravar(it["out_path"])
        return self._resultado_lote(items)


class TestGeracaoEmLotesUI(unittest.TestCase):
    """A UI agrupa os segmentos por personagem e chama o lote do motor."""

    def _prepare(self, tmp, modo="clone"):
        import threading

        import numpy as np
        import soundfile as sf

        from ui import app as appmod

        raiz = Path(tmp)
        cache = raiz / "cache"
        cache.mkdir()
        motor = _MotorLotes(cache)
        refs = {}
        for cid in ("a", "b"):
            ref = raiz / f"ref_{cid}.wav"
            sr = 24000
            t = np.arange(sr * 3) / sr
            sf.write(str(ref), 0.2 * np.sin(2 * np.pi * 120.0 * t), sr)
            refs[cid] = str(ref)
        host = appmod.AudiobookController.__new__(appmod.AudiobookController)
        host.segments = [
            {"text": "Fala um da personagem A.", "character_id": "a",
             "emotion": "neutral", "pace": 1.0},
            {"text": "Fala um da personagem B.", "character_id": "b",
             "emotion": "neutral", "pace": 1.0},
            {"text": "Fala dois da personagem A.", "character_id": "a",
             "emotion": "neutral", "pace": 1.0},
            {"text": "Fala dois da personagem B.", "character_id": "b",
             "emotion": "neutral", "pace": 1.0},
        ]
        if modo == "design":
            host.characters = {
                cid: {"name": f"Personagem {cid}",
                      "description": "Voz masculina adulta.",
                      "voice_mode": "design"}
                for cid in ("a", "b")
            }
        else:
            host.characters = {
                cid: {"name": f"Personagem {cid}",
                      "description": "Voz masculina adulta.",
                      "voice_mode": "clone", "ref_audio": refs[cid]}
                for cid in ("a", "b")
            }
        host.sound_events = []
        host.user_settings = {"tts_loudness_enabled": False}
        host._production_mode = "cinema"
        host._gen_speed = 1.0
        host.temp_dir = raiz
        host.tts = motor
        motor.host = host
        host.model_name = "modelo"
        host.ollama_base_url = "http://localhost:11434"
        host._stop_event = threading.Event()
        host._gen_sound_events = None
        host._gen_title = "Teste"
        host._gen_author = "Autor"
        host._book_namespace = lambda: "teste"
        host._pause_audio = lambda _seg: None
        host.log = lambda *_a, **_k: None
        host.set_progress = lambda *_a, **_k: None
        host.characters_needing_anchors = lambda chars: ({}, 0)
        host.captured = []

        async def fake_finish(total, n_cached, failed, audio_seq,
                              audio_entries=None):
            host.captured.append((total, n_cached, list(failed),
                                  list(audio_seq), list(audio_entries or [])))

        host._concatenate_and_finish = fake_finish
        return host, motor

    def test_agrupa_por_personagem_e_nao_gera_um_a_um(self):
        import asyncio

        with tempfile.TemporaryDirectory() as tmp:
            host, motor = self._prepare(tmp)
            with mock.patch("tts.vram_manager.unload_ollama"), \
                    mock.patch("tts.vram_manager.log_vram"):
                asyncio.run(host._generate_audiobook())
            self.assertEqual(motor.individuais, 0)
            self.assertEqual(len(motor.lotes), 2)
            for lote in motor.lotes:
                self.assertEqual(len(lote), 2)
                self.assertEqual(len({it["character_id"] for it in lote}), 1)
            self.assertEqual(len(host.captured), 1)
            total, n_cached, failed, seq, entries = host.captured[0]
            self.assertEqual((total, n_cached, failed), (4, 0, []))
            self.assertEqual(len(seq), 4)

    def _run(self, host):
        import asyncio

        with mock.patch("tts.vram_manager.unload_ollama"), \
                mock.patch("tts.vram_manager.log_vram"):
            asyncio.run(host._generate_audiobook())

    def test_motor_sem_supports_batch_nao_usa_lotes(self):
        with tempfile.TemporaryDirectory() as tmp:
            host, motor = self._prepare(tmp)
            motor.supports_batch = False
            self._run(host)
            self.assertEqual(motor.lotes, [])
            self.assertEqual(motor.individuais, 4)
            total, n_cached, failed, seq, entries = host.captured[0]
            self.assertEqual((total, n_cached, failed), (4, 0, []))
            self.assertEqual(len(seq), 4)

    def test_excecao_no_lote_cai_para_individual(self):
        with tempfile.TemporaryDirectory() as tmp:
            host, motor = self._prepare(tmp)
            motor.modo_falha = "excecao"
            self._run(host)
            self.assertEqual(motor.individuais, 4)
            self.assertEqual(len(motor.lotes), 2)
            total, n_cached, failed, seq, entries = host.captured[0]
            self.assertEqual((total, n_cached, failed), (4, 0, []))
            self.assertEqual(len(seq), 4)

    def test_falha_parcial_marca_o_segmento(self):
        with tempfile.TemporaryDirectory() as tmp:
            host, motor = self._prepare(tmp)
            motor.modo_falha = "parcial"
            self._run(host)
            total, n_cached, failed, seq, entries = host.captured[0]
            self.assertEqual(failed, [2])
            self.assertEqual(len(seq), 3)
            self.assertEqual(motor.individuais, 0)
            self.assertFalse(motor.segment_cache_path(2).exists())

    def test_design_usa_lote_por_personagem(self):
        with tempfile.TemporaryDirectory() as tmp:
            host, motor = self._prepare(tmp, modo="design")
            self._run(host)
            self.assertEqual(motor.individuais, 0)
            self.assertEqual(len(motor.lotes), 2)
            for lote in motor.lotes:
                self.assertEqual(len(lote), 2)
                self.assertEqual({it["emotion"] for it in lote}, {"neutral"})
                self.assertTrue(all("description" in it for it in lote))
            total, n_cached, failed, seq, entries = host.captured[0]
            self.assertEqual((total, n_cached, failed), (4, 0, []))
            self.assertEqual(len(seq), 4)

    def test_paragem_durante_lotes_nao_monta(self):
        with tempfile.TemporaryDirectory() as tmp:
            host, motor = self._prepare(tmp)
            motor.parar_no_lote = True
            self._run(host)
            self.assertEqual(host.captured, [])
            self.assertEqual(motor.individuais, 0)
            self.assertTrue(motor.segment_cache_path(0).is_file())
            self.assertTrue(motor.segment_cache_path(2).is_file())
            self.assertFalse(motor.segment_cache_path(1).is_file())
            self.assertFalse(motor.segment_cache_path(3).is_file())

    def test_dialogue_tag_nao_e_gerada_nem_entra_no_audio(self):
        with tempfile.TemporaryDirectory() as tmp:
            host, motor = self._prepare(tmp)
            host.segments = [
                {"text": "Fala um da personagem A.", "character_id": "a",
                 "type": "dialogue", "emotion": "neutral", "pace": 1.0},
                {"text": "murmurou ele.", "character_id": "narrator",
                 "type": "dialogue_tag", "emotion": "neutral", "pace": 1.0},
                {"text": "Fala um da personagem B.", "character_id": "b",
                 "type": "dialogue", "emotion": "neutral", "pace": 1.0},
                {"text": "disse ela.", "character_id": "narrator",
                 "type": "dialogue_tag", "emotion": "neutral", "pace": 1.0},
                {"text": "Fala dois da personagem A.", "character_id": "a",
                 "type": "dialogue", "emotion": "neutral", "pace": 1.0},
                {"text": "Fala dois da personagem B.", "character_id": "b",
                 "type": "dialogue", "emotion": "neutral", "pace": 1.0},
            ]
            self._run(host)
            self.assertEqual(len(host.captured), 1)
            total, n_cached, failed, seq, entries = host.captured[0]
            self.assertEqual((total, n_cached, failed), (6, 2, []))
            self.assertEqual(len(seq), 4)
            indices = [e["segment_index"] for e in entries
                       if e.get("kind") == "voice"]
            self.assertEqual(indices, [0, 2, 4, 5])
            textos = [it["text"] for lote in motor.lotes for it in lote]
            self.assertEqual(textos, [
                "Fala um da personagem A.", "Fala dois da personagem A.",
                "Fala um da personagem B.", "Fala dois da personagem B.",
            ])
            self.assertNotIn("murmurou ele.", textos)
            self.assertNotIn("disse ela.", textos)
            self.assertEqual(motor.individuais, 0)
            self.assertFalse(motor.segment_cache_path(1).exists())
            self.assertFalse(motor.segment_cache_path(3).exists())

    def test_cache_com_tags_ignora_as_tags_mesmo_com_wav_antigo(self):
        with tempfile.TemporaryDirectory() as tmp:
            host, motor = self._prepare(tmp)
            host.segments = [
                {"text": "Fala da personagem A.", "character_id": "a",
                 "type": "dialogue", "emotion": "neutral", "pace": 1.0},
                {"text": "murmurou ele.", "character_id": "narrator",
                 "type": "dialogue_tag", "emotion": "neutral", "pace": 1.0},
                {"text": "Fala da personagem B.", "character_id": "b",
                 "type": "dialogue", "emotion": "neutral", "pace": 1.0},
            ]
            for index in (0, 1, 2):
                motor._gravar(motor.segment_cache_path(index))
            motor.is_segment_cached = (
                lambda index, text="", voice_key="":
                motor.segment_cache_path(index).is_file()
            )
            self._run(host)
            total, n_cached, failed, seq, entries = host.captured[0]
            self.assertEqual((total, n_cached, failed), (3, 3, []))
            self.assertEqual(len(seq), 2)
            self.assertEqual(
                [e["segment_index"] for e in entries
                 if e.get("kind") == "voice"],
                [0, 2],
            )
            self.assertTrue(all("seg_00001" not in str(p) for p in seq))
            self.assertEqual(motor.lotes, [])
            self.assertEqual(motor.individuais, 0)

    def test_preview_sonora_nao_estima_tags(self):
        with tempfile.TemporaryDirectory() as tmp:
            host, motor = self._prepare(tmp)
            host.segments = [
                {"text": "Fala da personagem A.", "character_id": "a",
                 "type": "dialogue", "emotion": "neutral", "pace": 1.0},
                {"text": "murmurou ele.", "character_id": "narrator",
                 "type": "dialogue_tag", "emotion": "neutral", "pace": 1.0},
                {"text": "Fala da personagem B.", "character_id": "b",
                 "type": "dialogue", "emotion": "neutral", "pace": 1.0},
            ]
            preview = host._build_sound_preview(1.0)
            self.assertIn(0, preview["windows"])
            self.assertNotIn(1, preview["windows"])
            self.assertIn(2, preview["windows"])
            self.assertEqual(preview["estimated"], 2)


    def test_dialogue_tag_nao_e_gerada_no_caminho_individual(self):
        with tempfile.TemporaryDirectory() as tmp:
            host, motor = self._prepare(tmp)
            motor.supports_batch = False
            host.segments = [
                {"text": "Fala da personagem A.", "character_id": "a",
                 "type": "dialogue", "emotion": "neutral", "pace": 1.0},
                {"text": "murmurou ele.", "character_id": "narrator",
                 "type": "dialogue_tag", "emotion": "neutral", "pace": 1.0},
                {"text": "Fala da personagem B.", "character_id": "b",
                 "type": "dialogue", "emotion": "neutral", "pace": 1.0},
            ]
            self._run(host)
            total, n_cached, failed, seq, entries = host.captured[0]
            self.assertEqual((total, n_cached, failed), (3, 1, []))
            self.assertEqual(len(seq), 2)
            self.assertEqual(motor.individuais, 2)
            self.assertEqual(motor.lotes, [])
            self.assertFalse(motor.segment_cache_path(1).exists())

    def test_tag_ignorada_nao_emite_pausa_e_fala_anterior_usa_turno(self):
        with tempfile.TemporaryDirectory() as tmp:
            host, motor = self._prepare(tmp)
            host.segments = [
                {"text": "Fala da personagem A.", "character_id": "a",
                 "type": "dialogue", "emotion": "neutral", "pace": 1.0},
                {"text": "murmurou ele.", "character_id": "narrator",
                 "type": "dialogue_tag", "emotion": "neutral", "pace": 1.0},
                {"text": "Fala da personagem B.", "character_id": "b",
                 "type": "dialogue", "emotion": "neutral", "pace": 1.0},
            ]
            chamadas = []
            host._pause_audio = lambda seg: (
                chamadas.append((seg.get("type"), seg.get("pause_kind"),
                                 seg.get("pause_ms"))), None
            )[1]
            self._run(host)
            self.assertTrue(chamadas)
            self.assertFalse(any(t == "dialogue_tag" for t, _k, _m in chamadas))
            self.assertEqual(chamadas[0][1], "turn")
            self.assertGreater(chamadas[0][2], 0)

class TestSupportsBatchDosMotores(unittest.TestCase):
    def test_so_o_qwen3_usa_lotes(self):
        from tts.clone_base import CloneEngine
        from tts.engine import TTSEngine
        from tts.kokoro_engine import KokoroEngine
        from tts.voxcpm_engine import VoxCPMEngine
        from tts.xtts_engine import XTTSEngine

        self.assertTrue(TTSEngine.supports_batch)
        for classe in (CloneEngine, XTTSEngine, VoxCPMEngine, KokoroEngine):
            self.assertFalse(classe.supports_batch, classe.__name__)

if __name__ == "__main__":
    unittest.main(verbosity=2)
