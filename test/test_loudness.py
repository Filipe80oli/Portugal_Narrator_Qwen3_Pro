# test/test_loudness.py
# ─── Nivelamento de volume das vozes (EBU R128) ──────────────────────────────
# O que tem de ficar provado:
#   1. o medidor concorda com o `ebur128` do FFmpeg (a referência);
#   2. dois ficheiros com níveis diferentes saem do nivelamento com a MESMA
#      loudness (é a queixa: "umas vozes saem mais baixas do que outras");
#   3. a nivelação não muda a duração nem o formato (a matriz temporal do modo
#      Cinema e os sidecars dependem disso), não clipa, e é idempotente;
#   4. os limites são do próprio áudio (pico e chiado de fundo), não números
#      arbitrários: um segmento com hiss não é amplificado até ao alvo;
#   5. o fluxo de geração da app nivela tanto os segmentos novos como os que
#      vêm do cache, e respeita a definição que o desliga.

import asyncio
import os
import re
import shutil
import subprocess
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import soundfile as sf

from tts import loudness as loudness_module
from tts.loudness import (
    LevelResult, leveling_limits, loudness_enabled, loudness_lufs, measure_file,
    noise_floor_db, normalize_file, noisy_results, summarize_results,
    target_lufs_from_settings, true_peak_db,
)
from ui import app as appmod

FFMPEG = shutil.which("ffmpeg")
TARGET = -18.0


# ─── Sinais de teste ─────────────────────────────────────────────────────────

def _tone(seconds: float, level: float, rate: int = 24000,
          freq: float = 1000.0) -> np.ndarray:
    t = np.arange(int(rate * seconds)) / rate
    return (level * np.sin(2 * np.pi * freq * t)).astype(np.float32)


def _speechish(seconds: float = 3.0, level: float = 0.2, rate: int = 24000,
               seed: int = 7) -> np.ndarray:
    """Ruído com silabação e pausas, apertado como uma voz de TTS.

    Exercita o gate relativo do BS.1770 (a pausa de 400 ms) e tem um crest
    parecido com o da fala real (~9 dB). O crest é o que decide se o teto de
    pico limita o ganho, por isso um ruído cru (crest ~16 dB) daria testes que
    não representam o áudio que a app produz.
    """
    rng = np.random.default_rng(seed)
    n = int(rate * seconds)
    shaped = np.convolve(rng.standard_normal(n), np.ones(12) / 12, mode="same")
    envelope = 0.5 + 0.5 * np.sin(2 * np.pi * 3.1 * np.arange(n) / rate)
    gaps = np.ones(n)
    gaps[int(rate * 1.0):int(rate * 1.4)] = 0.002
    signal = shaped * envelope * gaps
    peak = float(np.max(np.abs(signal))) or 1.0
    soft = np.tanh(signal / peak * 3.0)       # picos arredondados (crest ↓)
    soft = soft / (float(np.max(np.abs(soft))) or 1.0)
    return (soft * level).astype(np.float32)


def _write(path: Path, signal: np.ndarray, rate: int = 24000,
           subtype: str | None = None) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    if subtype:
        sf.write(str(path), signal, rate, subtype=subtype)
    else:
        sf.write(str(path), signal, rate)
    return path


def _ffmpeg_lufs(path: Path) -> float | None:
    """Loudness integrada medida pelo FFmpeg (referência do teste)."""
    result = subprocess.run(
        ["ffmpeg", "-nostats", "-hide_banner", "-i", str(path),
         "-af", "ebur128=peak=true", "-f", "null", "-"],
        capture_output=True, text=True,
    )
    tail = result.stderr.rsplit("Integrated loudness:", 1)[-1]
    match = re.search(r"I:\s+(-?\d+\.\d+)\s+LUFS", tail)
    return float(match.group(1)) if match else None


class TestMeter(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    @unittest.skipIf(FFMPEG is None, "ffmpeg não está no PATH")
    def test_speech_like_signal_matches_ffmpeg(self):
        for index, level in enumerate((0.05, 0.2, 0.6)):
            path = _write(self.root / f"fala{index}.wav",
                          _speechish(level=level))
            mine, _peak, _floor, _duration = measure_file(path)
            reference = _ffmpeg_lufs(path)
            self.assertIsNotNone(reference)
            self.assertAlmostEqual(mine, reference, delta=0.2,
                                   msg=f"{path.name}: {mine} vs {reference}")

    @unittest.skipIf(FFMPEG is None, "ffmpeg não está no PATH")
    def test_tone_matches_ffmpeg(self):
        path = _write(self.root / "tom.wav", _tone(2.0, 0.3))
        mine, _peak, _floor, _duration = measure_file(path)
        self.assertAlmostEqual(mine, _ffmpeg_lufs(path), delta=0.1)

    def test_short_clip_has_a_usable_measurement(self):
        """Falas curtas (< 400 ms) não têm janelas: mede-se o ficheiro todo.

        O `ebur128` do FFmpeg devolve -70 LUFS (nenhuma janela) nestes casos,
        por isso aqui não há referência externa — o que se verifica é que a
        medição responde à escala (10 dB de diferença = 10 LU) e que o
        nivelamento consegue pôr dois segmentos curtos ao mesmo nível.
        """
        quiet = _write(self.root / "curto_baixo.wav",
                       _speechish(seconds=0.25, level=0.05))
        loud = _write(self.root / "curto_alto.wav",
                      _speechish(seconds=0.25, level=0.5))
        quiet_lufs = measure_file(quiet)[0]
        loud_lufs = measure_file(loud)[0]
        self.assertIsNotNone(quiet_lufs)
        self.assertAlmostEqual(loud_lufs - quiet_lufs, 20.0, delta=0.5)

        normalize_file(quiet, target_lufs=TARGET)
        normalize_file(loud, target_lufs=TARGET)
        self.assertAlmostEqual(measure_file(quiet)[0],
                               measure_file(loud)[0], delta=0.2)

    def test_linear_scaling_moves_loudness_exactly(self):
        """Escalar o sinal em N dB desloca a loudness exatamente N dB."""
        loud = _tone(2.0, 0.4)
        delta = loudness_lufs(loud, 24000) - loudness_lufs(loud * 0.25, 24000)
        self.assertAlmostEqual(delta, 20 * np.log10(4.0), places=3)

    def test_stereo_sums_both_channels(self):
        """BS.1770 soma os canais: o mesmo sinal nos dois lados é +3,01 LU."""
        mono = _tone(2.0, 0.2)
        stereo = np.stack([mono, mono], axis=1)
        self.assertAlmostEqual(loudness_lufs(stereo, 24000)
                               - loudness_lufs(mono, 24000),
                               10 * np.log10(2.0), places=2)

    def test_digital_silence_has_no_loudness(self):
        path = _write(self.root / "silencio.wav",
                      np.zeros(24000 * 2, dtype=np.float32))
        lufs, peak, floor, _duration = measure_file(path)
        self.assertIsNone(lufs)
        self.assertEqual(peak, float("-inf"))
        self.assertEqual(floor, float("-inf"))

    def test_true_peak_of_a_sine_is_its_amplitude(self):
        signal = _tone(1.0, 0.5)
        self.assertAlmostEqual(true_peak_db(signal, 24000),
                               20 * np.log10(0.5), delta=0.05)

    def test_noise_floor_sees_added_hiss(self):
        """O piso mede o chiado de fundo, não o nível da fala."""
        speech = _speechish(seconds=3.0, level=0.3)
        rng = np.random.default_rng(11)
        hiss = (rng.standard_normal(speech.shape[0]) * 0.005).astype(np.float32)
        self.assertGreater(noise_floor_db(speech + hiss, 24000),
                           noise_floor_db(speech, 24000) + 15.0)
        # Um tom contínuo não tem pausas: o piso é o próprio nível RMS.
        self.assertAlmostEqual(noise_floor_db(_tone(1.0, 0.5), 24000),
                               20 * np.log10(0.5 / np.sqrt(2)), delta=0.8)

    def test_empty_signal_is_not_a_number(self):
        self.assertIsNone(loudness_lufs(np.zeros(0, dtype=np.float32), 24000))
        self.assertEqual(noise_floor_db(np.zeros(0, dtype=np.float32), 24000),
                         float("-inf"))


class TestNormalizeFile(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_quiet_file_reaches_the_target(self):
        path = _write(self.root / "baixo.wav", _speechish(level=0.1))
        before = measure_file(path)[0]
        self.assertLess(before, TARGET - 5)

        result = normalize_file(path, target_lufs=TARGET)

        self.assertTrue(result.applied)
        self.assertEqual(result.reason, "nivelado")
        self.assertGreater(result.gain_db, 0)
        after = measure_file(path)[0]
        self.assertAlmostEqual(after, TARGET, delta=0.2)
        self.assertAlmostEqual(after, before + result.gain_db, delta=0.05)

    def test_different_levels_converge_to_the_same_loudness(self):
        """O ponto do pedido: vozes de níveis diferentes, mesma altura."""
        levels = [0.1, 0.15, 0.3, 0.7]
        paths = [_write(self.root / f"v{i}.wav",
                        _speechish(level=level, seed=i))
                 for i, level in enumerate(levels)]

        before = [measure_file(p)[0] for p in paths]
        self.assertGreater(max(before) - min(before), 12.0,
                           "o cenário de teste tem de ser disperso")

        results = [normalize_file(p, target_lufs=TARGET) for p in paths]

        self.assertTrue(all(r.applied for r in results))
        after = [measure_file(p)[0] for p in paths]
        self.assertLess(max(after) - min(after), 0.2,
                        f"dispersão depois de nivelar: {after}")
        for value in after:
            self.assertAlmostEqual(value, TARGET, delta=0.2)

    def test_duration_format_and_channels_are_preserved(self):
        path = _write(self.root / "formato.wav", _speechish(level=0.15))
        info_before = sf.info(str(path))

        normalize_file(path, target_lufs=TARGET)

        info_after = sf.info(str(path))
        self.assertEqual(info_after.frames, info_before.frames)
        self.assertEqual(info_after.samplerate, info_before.samplerate)
        self.assertEqual(info_after.channels, info_before.channels)
        self.assertEqual(info_after.subtype, info_before.subtype)

    def test_peak_ceiling_is_respected(self):
        """Sinal com pico alto e loudness baixa: o teto manda sobre o alvo."""
        burst = _tone(0.05, 0.99)
        signal = np.concatenate([np.zeros(24000, dtype=np.float32), burst,
                                 np.zeros(24000, dtype=np.float32)])
        path = _write(self.root / "pico.wav", signal)

        result = normalize_file(path, target_lufs=TARGET)

        _lufs, peak, _floor, _duration = measure_file(path)
        self.assertLessEqual(peak, loudness_module.TTS_LOUDNESS_PEAK_DB + 0.05)
        self.assertLess(result.gain_db, 0,
                        "o pico obriga a descer em vez de subir para o alvo")

    def test_hissy_segment_is_leveled_and_flagged(self):
        """Um segmento com chiado é nivelado como os outros e SINALIZADO.

        O volume tem de ficar igual ao das outras vozes (era isso que faltava);
        o chiado em si não se corrige com ganho, por isso aparece no aviso —
        a correção é regenerar o segmento.
        """
        rng = np.random.default_rng(11)
        speech = _speechish(seconds=2.0, level=0.05, seed=5)
        hiss = (rng.standard_normal(speech.shape[0]) * 0.0035).astype(np.float32)
        path = _write(self.root / "chiado.wav", speech + hiss)

        result = normalize_file(path, target_lufs=TARGET)

        self.assertTrue(result.applied)
        self.assertAlmostEqual(measure_file(path)[0], TARGET, delta=0.3)
        self.assertIn(result, noisy_results([result], target_lufs=TARGET))

    def test_noisy_results_uses_the_floor_ceiling(self):
        """O aviso dispara quando o fundo fica acima de alvo - margem."""
        ceiling = TARGET - loudness_module.TTS_LOUDNESS_NOISE_FLOOR_MARGIN_DB
        noisy = LevelResult(path="n.wav", floor_db=ceiling + 1.0, gain_db=0.0)
        clean = LevelResult(path="l.wav", floor_db=ceiling - 1.0, gain_db=0.0)
        self.assertEqual(noisy_results([noisy, clean], target_lufs=TARGET),
                         [noisy])
        # Um ganho grande pode empurrar para cima do teto um fundo que estava
        # abaixo dele.
        boosted = LevelResult(path="b.wav", floor_db=ceiling - 5.0,
                              gain_db=6.0)
        self.assertEqual(noisy_results([boosted, clean], target_lufs=TARGET),
                         [boosted])

    def test_clean_segment_is_not_flagged_as_noisy(self):
        path = _write(self.root / "limpo.wav", _speechish(level=0.1))
        result = normalize_file(path, target_lufs=TARGET)
        self.assertEqual(noisy_results([result], target_lufs=TARGET), [])

    def test_short_continuous_clip_still_reaches_the_target(self):
        """Sem pausas, o "piso" é a própria fala: não pode travar o ganho."""
        path = _write(self.root / "curto.wav",
                      _speechish(seconds=0.25, level=0.05))
        before = measure_file(path)[0]
        result = normalize_file(path, target_lufs=TARGET)
        self.assertTrue(result.applied)
        self.assertGreater(result.gain_db, 0)
        self.assertLess(before, TARGET - 5)
        self.assertAlmostEqual(measure_file(path)[0], TARGET, delta=0.5)

    def test_second_pass_does_nothing(self):
        path = _write(self.root / "idempotente.wav", _speechish(level=0.15))
        first = normalize_file(path, target_lufs=TARGET)
        self.assertTrue(first.applied)
        payload = path.read_bytes()

        second = normalize_file(path, target_lufs=TARGET)

        self.assertFalse(second.applied)
        self.assertEqual(second.reason, "no_alvo")
        self.assertEqual(path.read_bytes(), payload)

    def test_cut_is_capped_and_never_overshoots(self):
        """Um segmento muito alto desce no máximo `max_cut` por passagem."""
        path = _write(self.root / "alto.wav", _speechish(level=0.7))
        above = measure_file(path)[0]
        self.assertGreater(above, -15.0)

        # Alvo muito abaixo: o corte era de ~20 dB, mas fica limitado a 6.
        result = normalize_file(path, target_lufs=-30.0, max_cut_db=6.0)

        self.assertAlmostEqual(result.gain_db, -6.0, places=3)
        after = measure_file(path)[0]
        self.assertAlmostEqual(after, above - 6.0, delta=0.05)
        self.assertGreater(after, -30.0, "não pode passar do alvo por baixo")
        self.assertIn("corte", " ".join(
            leveling_limits(result, target_lufs=-30.0)))

    def test_dry_run_reports_without_writing(self):
        path = _write(self.root / "simulado.wav", _speechish(level=0.1))
        payload = path.read_bytes()
        result = normalize_file(path, target_lufs=TARGET, dry_run=True)
        self.assertFalse(result.applied)
        self.assertEqual(result.reason, "simulado")
        self.assertGreater(result.gain_db, 0)
        self.assertEqual(path.read_bytes(), payload)

    def test_silence_is_left_alone(self):
        path = _write(self.root / "nada.wav", np.zeros(24000, dtype=np.float32))
        payload = path.read_bytes()
        result = normalize_file(path, target_lufs=TARGET)
        self.assertFalse(result.applied)
        self.assertEqual(result.reason, "silencio")
        self.assertEqual(path.read_bytes(), payload)

    def test_empty_and_missing_files_do_not_raise(self):
        empty = _write(self.root / "vazio.wav", np.zeros(0, dtype=np.float32))
        result = normalize_file(empty, target_lufs=TARGET)
        self.assertFalse(result.applied)
        self.assertEqual(result.reason, "vazio")

        missing = normalize_file(self.root / "nao_existe.wav")
        self.assertFalse(missing.applied)
        self.assertEqual(missing.reason, "ausente")

    def test_without_scipy_nothing_is_touched(self):
        """Sem scipy (o import é preguiçoso), o ficheiro fica intocado."""
        path = _write(self.root / "sem_scipy.wav", _speechish(level=0.1))
        payload = path.read_bytes()
        with mock.patch.object(loudness_module, "_load_scipy",
                               return_value=False):
            result = normalize_file(path, target_lufs=TARGET)
        self.assertFalse(result.applied)
        self.assertEqual(result.reason, "sem_scipy")
        self.assertEqual(path.read_bytes(), payload)

    def test_default_target_comes_from_settings(self):
        path = _write(self.root / "alvo.wav", _speechish(level=0.15))
        normalize_file(path)
        self.assertAlmostEqual(measure_file(path)[0],
                               loudness_module.TTS_TARGET_LUFS, delta=0.2)


class TestSettingsHelpers(unittest.TestCase):
    def test_switch_defaults_to_on_and_accepts_text(self):
        self.assertTrue(loudness_enabled(None))
        self.assertTrue(loudness_enabled({}))
        self.assertTrue(loudness_enabled({"tts_loudness_enabled": "sim"}))
        self.assertFalse(loudness_enabled({"tts_loudness_enabled": False}))
        self.assertFalse(loudness_enabled({"tts_loudness_enabled": "0"}))

    def test_target_ignores_absurd_values(self):
        self.assertAlmostEqual(target_lufs_from_settings({}), -18.0)
        self.assertAlmostEqual(
            target_lufs_from_settings({"tts_loudness_target_lufs": -21.5}),
            -21.5)
        for bad in ("abc", 0, 12, -90):
            self.assertAlmostEqual(
                target_lufs_from_settings({"tts_loudness_target_lufs": bad}),
                loudness_module.TTS_TARGET_LUFS)


class TestSummary(unittest.TestCase):
    def test_summary_counts_each_outcome(self):
        results = [
            LevelResult(path="a.wav", ok=True, applied=True, reason="nivelado",
                        measured_lufs=-26.0, gain_db=8.0),
            LevelResult(path="b.wav", ok=True, applied=True, reason="nivelado",
                        measured_lufs=-12.0, gain_db=-6.0),
            LevelResult(path="c.wav", ok=True, reason="no_alvo",
                        measured_lufs=-18.0),
            LevelResult(path="d.wav", ok=True, reason="silencio"),
        ]
        text = summarize_results(results)
        self.assertIn("2/4", text)
        self.assertIn("-6.0", text)
        self.assertIn("+8.0", text)
        self.assertIn("1 já no alvo", text)
        self.assertIn("1 sem sinal", text)

    def test_summary_of_nothing_is_explicit(self):
        self.assertIn("nada a nivelar", summarize_results([]))

    def test_leveling_limits_explains_the_binding_cap(self):
        # Ganho limitado pelo pico (ficheiro cujo pico está no teto).
        peak_bound = LevelResult(path="p.wav", ok=True, applied=True,
                                 reason="nivelado", measured_lufs=-30.0,
                                 peak_db=-6.0, gain_db=4.5)
        self.assertIn("pico", " ".join(leveling_limits(peak_bound,
                                                       target_lufs=-18.0)))
        # Corte limitado: ainda acima do alvo.
        cut_bound = LevelResult(path="c.wav", ok=True, applied=True,
                                reason="nivelado", measured_lufs=-2.0,
                                peak_db=-1.6, gain_db=-18.0)
        self.assertIn("corte", " ".join(leveling_limits(cut_bound,
                                                        target_lufs=-30.0)))
        # Resultado no alvo: não há nada a explicar.
        reached = LevelResult(path="r.wav", ok=True, applied=True,
                              reason="nivelado", measured_lufs=-25.0,
                              peak_db=-9.0, gain_db=7.0)
        self.assertEqual(leveling_limits(reached, target_lufs=-18.0), [])


# ─── Integração com a app ────────────────────────────────────────────────────

def _controller(tmp: Path, settings: dict | None = None):
    host = appmod.AudiobookController.__new__(appmod.AudiobookController)
    host.segments = []
    host.sound_events = []
    host.characters = {"narrator": {"name": "Narrador",
                                    "description": "Voz de teste"}}
    host.user_settings = dict(settings or {})
    host._production_mode = "narrator"
    host._gen_speed = 1.0
    host.temp_dir = tmp
    host.log = lambda *_a, **_k: None
    host.set_progress = lambda *_a, **_k: None
    return host


class TestControllerLeveling(unittest.TestCase):
    """`_level_voice` é o único ponto onde o áudio é nivelado na geração."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.host = _controller(self.root, {"tts_loudness_target_lufs": -18.0})

    def tearDown(self):
        self.tmp.cleanup()

    def test_quiet_segment_is_lifted_and_reported(self):
        wav = _write(self.root / "seg_00000.wav", _speechish(level=0.1))
        self.host._level_voice(0, str(wav))
        self.assertAlmostEqual(measure_file(wav)[0], -18.0, delta=0.3)
        self.assertEqual(len(self.host._level_results), 1)
        self.assertTrue(self.host._level_results[0].applied)

    def test_custom_target_is_used(self):
        self.host.user_settings = {"tts_loudness_target_lufs": -21.0}
        wav = _write(self.root / "seg_00001.wav", _speechish(level=0.3))
        self.host._level_voice(1, str(wav))
        self.assertAlmostEqual(measure_file(wav)[0], -21.0, delta=0.3)

    def test_switched_off_leaves_the_audio_alone(self):
        self.host.user_settings = {"tts_loudness_enabled": False}
        wav = _write(self.root / "seg_00002.wav", _speechish(level=0.1))
        payload = wav.read_bytes()
        self.host._level_voice(2, str(wav))
        self.assertEqual(wav.read_bytes(), payload)
        self.assertEqual(getattr(self.host, "_level_results", []), [])

    def test_running_twice_does_not_rewrite(self):
        wav = _write(self.root / "seg_00003.wav", _speechish(level=0.15))
        self.host._level_voice(3, str(wav))
        payload = wav.read_bytes()
        self.host._level_voice(3, str(wav))
        self.assertEqual(wav.read_bytes(), payload)
        self.assertEqual(self.host._level_results[-1].reason, "no_alvo")


class _FakeEngine:
    """Motor mínimo (estilo Kokoro): escreve WAVs com o nível pedido."""

    engine_id = "fake"
    cache_tag = "fake"
    supports_voice_design = False
    accepts_legacy_cache = False

    def __init__(self, root: Path, levels: list[float]):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.levels = levels
        self.generated: list[str] = []

    @staticmethod
    def needs_base(characters):
        return False

    @staticmethod
    def needs_voicedesign(characters):
        return False

    async def load_base(self):
        return None

    async def load_voicedesign(self):
        return None

    def release_base(self):
        return None

    def release_voicedesign(self):
        return None

    def release(self):
        return None

    def set_book_namespace(self, namespace, sample_texts=None):
        return self.root

    def segment_cache_path(self, index: int) -> Path:
        return self.root / f"seg_{index:05d}.wav"

    def is_segment_cached(self, index: int, text: str = "",
                          voice_key: str = "") -> bool:
        return self.segment_cache_path(index).is_file()

    def count_cached_segments(self, segments, voice_key_fn=None) -> int:
        return 0

    def save_segment_metadata(self, *args, **kwargs):
        return None

    def clone_with_emotion(self, text, ref_audio, emotion, pace, out_path,
                           ref_text="", voice_description="", cache_key=None,
                           character_id="", tts_voice="", **_ignored) -> bool:
        index = len(self.generated)
        level = self.levels[min(index, len(self.levels) - 1)]
        _write(Path(out_path), _speechish(seconds=1.6, level=level,
                                          seed=index + 1))
        self.generated.append(str(out_path))
        return True


class TestGenerationLevelsVoices(unittest.TestCase):
    """Corre a geração a sério (com motor falso) e mede o que sai."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def _run(self, host):
        with mock.patch("tts.vram_manager.unload_ollama"), \
                mock.patch("tts.vram_manager.log_vram"):
            asyncio.run(appmod.AudiobookController._generate_audiobook(host))

    def _host(self, engine, segments, settings=None):
        host = _controller(self.root, settings or {
            "tts_loudness_enabled": True, "tts_loudness_target_lufs": -18.0,
        })
        host.segments = segments
        host.tts = engine
        host._gen_sound_events = None
        host._gen_title = "Teste"
        host._gen_author = "Autor"
        host.model_name = "modelo-teste"
        host.ollama_base_url = "http://localhost:11434"
        host._stop_event = threading.Event()
        host._book_namespace = lambda: "teste"
        host._pause_audio = lambda _seg: None
        host.captured = {}

        async def fake_finish(total, n_cached, failed, audio_seq,
                              audio_entries=None):
            host.captured["seq"] = list(audio_seq)
            host.captured["entries"] = list(audio_entries or [])

        host._concatenate_and_finish = fake_finish
        return host

    def test_generated_segments_leave_at_the_same_level(self):
        segments = [
            {"text": "Primeira fala.", "character_id": "narrator",
             "emotion": "neutral"},
            {"text": "Segunda fala.", "character_id": "narrator",
             "emotion": "neutral"},
            {"text": "Terceira fala.", "character_id": "narrator",
             "emotion": "neutral"},
        ]
        engine = _FakeEngine(self.root / "cache", [0.12, 0.3, 0.7])
        host = self._host(engine, segments)

        self._run(host)

        self.assertEqual(len(host.captured["seq"]), 3)
        levels = [measure_file(Path(p))[0] for p in host.captured["seq"]]
        self.assertLess(max(levels) - min(levels), 0.3, f"dispersão: {levels}")
        for value in levels:
            self.assertAlmostEqual(value, -18.0, delta=0.3)
        self.assertEqual(len(host._level_results), 3)
        self.assertTrue(all(r.applied for r in host._level_results))

    def test_cached_segments_are_leveled_too(self):
        """A cache antiga (gerada antes desta funcionalidade) é corrigida."""
        cache = self.root / "cache"
        engine = _FakeEngine(cache, [0.12])
        _write(cache / "seg_00000.wav", _speechish(seconds=1.6, level=0.12))
        host = self._host(
            engine,
            [{"text": "Fala em cache.", "character_id": "narrator",
              "emotion": "neutral"}],
        )
        self.assertFalse(engine.generated, "nada devia ser gerado")

        self._run(host)

        self.assertEqual(len(host.captured["seq"]), 1)
        self.assertAlmostEqual(measure_file(Path(host.captured["seq"][0]))[0],
                               -18.0, delta=0.3)

    def test_switch_off_keeps_the_raw_engine_level(self):
        engine = _FakeEngine(self.root / "cache", [0.12])
        host = self._host(
            engine,
            [{"text": "Fala baixa.", "character_id": "narrator",
              "emotion": "neutral"}],
            settings={"tts_loudness_enabled": False},
        )

        self._run(host)

        raw = measure_file(Path(host.captured["seq"][0]))[0]
        self.assertLess(raw, -24.0)


class TestSettingsPersistence(unittest.TestCase):
    """As duas GUIs guardam as mesmas chaves em user_settings.json."""

    def test_tk_saves_half_lufs_steps(self):
        from ui import settings_window as sw

        saved = {}
        original = sw.save_settings
        sw.save_settings = lambda s: saved.update(s)
        try:
            win = sw.SettingsWindow.__new__(sw.SettingsWindow)
            win.settings = dict(sw.DEFAULT_SETTINGS)
            win.callback = None
            win._on_close = lambda: None
            win._slider_divide = {"tts_loudness_target_lufs": 2}

            class FakeSlider:
                def __init__(self, value):
                    self.value = value

                def get(self):
                    return self.value

            class FakeCheck:
                def __init__(self, value):
                    self.value = value

                def get(self):
                    return self.value

            win._slider_tts_loudness_target_lufs = FakeSlider(-41.0)  # -20,5
            win._check_tts_loudness_enabled = FakeCheck(False)
            win._save()
        finally:
            sw.save_settings = original

        self.assertAlmostEqual(saved["tts_loudness_target_lufs"], -20.5)
        self.assertFalse(saved["tts_loudness_enabled"])

    def test_defaults_match_the_config_constants(self):
        from ui.settings_window import DEFAULT_SETTINGS

        self.assertTrue(DEFAULT_SETTINGS["tts_loudness_enabled"])
        self.assertAlmostEqual(DEFAULT_SETTINGS["tts_loudness_target_lufs"],
                               loudness_module.TTS_TARGET_LUFS)

    def test_qt_dialog_offers_the_same_controls(self):
        """O diálogo Qt expõe o interruptor e o alvo (mesmas chaves do Tk)."""
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        try:
            from PyQt6.QtWidgets import QApplication, QVBoxLayout
        except Exception as exc:  # pragma: no cover - sem PyQt no ambiente
            self.skipTest(f"PyQt6 indisponível: {exc}")
        from ui.qt_settings import QtSettingsDialog

        app = QApplication.instance() or QApplication([])
        dialog = QtSettingsDialog.__new__(QtSettingsDialog)
        dialog.settings = {"tts_loudness_enabled": False,
                           "tts_loudness_target_lufs": -20.0}
        dialog._sliders = {}
        dialog._slider_labels = {}
        dialog._checks = {}
        form = QVBoxLayout()

        QtSettingsDialog._add_checkbox(dialog, form,
                                       "Nivelar o volume das vozes",
                                       "tts_loudness_enabled")
        QtSettingsDialog._add_slider(dialog, form, "Alvo (LUFS)",
                                     "tts_loudness_target_lufs",
                                     -48, -24, 1, 2)

        self.assertFalse(dialog._checks["tts_loudness_enabled"].isChecked())
        self.assertIsNotNone(app)
        slider, _step, divide = dialog._sliders["tts_loudness_target_lufs"]
        self.assertEqual(divide, 2)
        self.assertEqual(slider.value(), -40)          # -20,0 LUFS
        self.assertEqual(dialog._slider_labels[
            "tts_loudness_target_lufs"].text(), "-20.00")


if __name__ == "__main__":
    unittest.main(verbosity=2)
