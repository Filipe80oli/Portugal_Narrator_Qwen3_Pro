# test/test_engines.py
# ─── Motores TTS selecionáveis: fábrica, worker e cache ─────────────────────
#
# Sem GPU e sem Kokoro por omissão. O smoke real do Kokoro corre com:
#     set KOKORO_TEST=1
#     D:\Users\filip\miniconda3\envs\qwen3-tts\python.exe -m unittest test.test_engines -v

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from tts.engines import (  # noqa: E402
    ENGINE_IDS, ENGINE_KOKORO, ENGINE_QWEN, ENGINE_VOXCPM, ENGINE_XTTS,
    create_engine,
)
from tts.engine import TTSEngine  # noqa: E402
from tts.kokoro_engine import KokoroEngine  # noqa: E402
from tts.worker_client import WorkerClient  # noqa: E402
from tts.voxcpm_engine import (  # noqa: E402
    VOXCPM_EMOTION_INSTRUCT, VoxCPMEngine, emotion_instruct,
)
from tts.xtts_engine import XTTSEngine  # noqa: E402


class TestEngineFactory(unittest.TestCase):
    def test_ids_are_stable(self):
        self.assertEqual(ENGINE_IDS, [ENGINE_QWEN, ENGINE_KOKORO, ENGINE_XTTS,
                                      ENGINE_VOXCPM])

    def test_labels_are_unique(self):
        from tts.engines import ENGINE_LABELS
        labels = [ENGINE_LABELS[e][0] for e in ENGINE_IDS]
        self.assertEqual(len(labels), len(set(labels)))

    def test_known_engines(self):
        self.assertIsInstance(create_engine("qwen3", temp_dir=PROJECT_ROOT),
                              TTSEngine)
        self.assertIsInstance(create_engine("kokoro", temp_dir=PROJECT_ROOT),
                              KokoroEngine)
        self.assertIsInstance(create_engine("xtts-v2", temp_dir=PROJECT_ROOT),
                              XTTSEngine)
        self.assertIsInstance(create_engine("voxcpm", temp_dir=PROJECT_ROOT),
                              VoxCPMEngine)
        self.assertIsInstance(create_engine("voxcpm2", temp_dir=PROJECT_ROOT),
                              VoxCPMEngine)

    def test_unknown_falls_back_to_qwen(self):
        engine = create_engine("motor-que-nao-existe", temp_dir=PROJECT_ROOT)
        self.assertIsInstance(engine, TTSEngine)

    def test_cache_tags_are_distinct(self):
        tags = {e.cache_tag for e in (
            create_engine("qwen3", temp_dir=PROJECT_ROOT),
            create_engine("kokoro", temp_dir=PROJECT_ROOT),
            create_engine("xtts", temp_dir=PROJECT_ROOT),
            create_engine("voxcpm", temp_dir=PROJECT_ROOT),
        )}
        self.assertEqual(len(tags), 4, tags)


ECHO_WORKER = r'''
import json, sys
for line in sys.stdin:
    req = json.loads(line)
    if req.get("op") == "quit":
        break
    if req.get("op") == "ping":
        print(json.dumps({"ok": True}), flush=True)
    else:
        print(json.dumps({"ok": True, "echo": req.get("text", "")}), flush=True)
'''


class TestWorkerClient(unittest.TestCase):
    def test_request_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmp:
            script = Path(tmp) / "echo_worker.py"
            script.write_text(ECHO_WORKER, encoding="utf-8")
            client = WorkerClient(sys.executable, script)
            try:
                client.start(timeout=30)
                reply = client.request({"op": "synth", "text": "olá"}, timeout=30)
                self.assertTrue(reply["ok"])
                self.assertEqual(reply["echo"], "olá")
            finally:
                client.close()

    def test_missing_interpreter_is_reported(self):
        client = WorkerClient("C:/nao/existe/python.exe",
                              PROJECT_ROOT / "tts" / "kokoro_worker.py")
        with self.assertRaises(Exception):
            client.start(timeout=5)


class TestVoiceKeyPerEngine(unittest.TestCase):
    def test_engine_tag_changes_cache_key(self):
        """Trocar de motor não pode reutilizar WAVs do motor anterior."""
        from ui.app import AudiobookApp

        app = AudiobookApp.__new__(AudiobookApp)
        app._production_mode = "novela"
        app._gen_speed = 1.0
        app.characters = {"narrator": {"description": "voz", "ref_audio": None}}
        seg = {"character_id": "narrator", "text": "x", "emotion": "neutral",
               "pace": 1.0}

        app.tts = create_engine("qwen3", temp_dir=PROJECT_ROOT)
        qwen_key = app._segment_voice_key(seg)
        app.tts = create_engine("kokoro", temp_dir=PROJECT_ROOT)
        kokoro_key = app._segment_voice_key(seg)
        app.tts = create_engine("xtts", temp_dir=PROJECT_ROOT)
        xtts_key = app._segment_voice_key(seg)
        app.tts = create_engine("voxcpm", temp_dir=PROJECT_ROOT)
        voxcpm_key = app._segment_voice_key(seg)

        self.assertEqual(len({qwen_key, kokoro_key, xtts_key, voxcpm_key}), 4)
        self.assertTrue(qwen_key.startswith("qwen3|"))
        self.assertTrue(kokoro_key.startswith("kokoro|"))
        self.assertTrue(xtts_key.startswith("xtts|"))
        self.assertTrue(voxcpm_key.startswith("voxcpm|"))


class TestEngineSwitch(unittest.TestCase):
    def test_init_engine_switches_and_releases(self):
        from ui.app import AudiobookApp

        app = AudiobookApp.__new__(AudiobookApp)
        app.temp_dir = PROJECT_ROOT / "temp_audio_chunks"
        app.log = lambda *a, **k: None
        app.tts = None
        app.user_settings = {"tts_engine": "qwen3"}
        app._init_tts_engine()
        self.assertIsInstance(app.tts, TTSEngine)

        app.user_settings = {"tts_engine": "kokoro"}
        app._init_tts_engine()
        self.assertIsInstance(app.tts, KokoroEngine)

        app.user_settings = {"tts_engine": "voxcpm"}
        app._init_tts_engine()
        self.assertIsInstance(app.tts, VoxCPMEngine)

        # Repetir com o mesmo motor não recria o objeto.
        same = app.tts
        app._init_tts_engine()
        self.assertIs(app.tts, same)
        app.tts.release()


class TestLegacyCachePerEngine(unittest.TestCase):
    def test_only_qwen_adopts_sidecar_less_wavs(self):
        """Um WAV antigo sem sidecar não sabemos de que motor veio: só o Qwen
        (o motor que os produziu) pode reaproveitá-lo."""
        with tempfile.TemporaryDirectory() as tmp:
            wav = Path(tmp) / "seg_00000.wav"
            wav.write_bytes(b"RIFF" + b"\0" * 4096)

            qwen = create_engine("qwen3", temp_dir=Path(tmp))
            qwen._cache_dir = Path(tmp)
            self.assertTrue(qwen.is_segment_cached(0, "texto", "qwen3|x"))

            for eid in ("kokoro", "xtts", "voxcpm"):
                engine = create_engine(eid, temp_dir=Path(tmp))
                engine._cache_dir = Path(tmp)
                self.assertFalse(
                    engine.is_segment_cached(0, "texto", f"{eid}|x"),
                    f"{eid} não pode reutilizar áudio de outro motor",
                )


class TestKokoroVocab(unittest.TestCase):
    def test_voice_choice_uses_gender_and_narrator(self):
        engine = KokoroEngine(temp_dir=PROJECT_ROOT)
        from config import settings
        self.assertEqual(engine._pick_voice("narrator", "mulher"), 
                         settings.KOKORO_NARRATOR_VOICE)
        self.assertEqual(engine._pick_voice("maria", "voz feminina suave"),
                         settings.KOKORO_VOICES["female"])
        self.assertEqual(engine._pick_voice("joao", "homem idoso"),
                         settings.KOKORO_VOICES["male"])
        self.assertEqual(engine._pick_voice("maria", "", "pf_dora"), "pf_dora")


class TestXttsAnchors(unittest.TestCase):
    def test_anchor_found_outside_cache_dir(self):
        """As âncoras estão na pasta de trabalho da app, não na pasta de cache."""
        from tts.xtts_engine import XTTSEngine

        with tempfile.TemporaryDirectory() as tmp:
            engine = XTTSEngine(temp_dir=Path(tmp))
            anchor = engine._anchor_for("narrator")
            if not (PROJECT_ROOT / "temp_audio_chunks" / "anchor_narrator.wav").exists():
                self.skipTest("sem anchor_narrator.wav")
            self.assertTrue(anchor.endswith("anchor_narrator.wav"), anchor)

    def test_finds_anchor_moved_to_persistent_voices_dir(self):
        from config import settings
        from tts.xtts_engine import XTTSEngine

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            temp_dir = root / "temp"
            temp_dir.mkdir()
            voices = root / "voices"
            anchor = voices / "book123" / "anchor_narrator.wav"
            anchor.parent.mkdir(parents=True)
            anchor.write_bytes(b"anchor")

            engine = XTTSEngine(temp_dir=temp_dir)
            engine._namespace = "book123"
            with mock.patch.object(settings, "TEMP_DIR", root / "cache_vazio"), \
                    mock.patch.object(settings, "VOICES_DIR", voices):
                self.assertEqual(Path(engine._anchor_for("narrator")), anchor)

    def test_prefers_coqui_interpreter(self):
        from tts.xtts_engine import XTTSEngine

        engine = XTTSEngine(temp_dir=PROJECT_ROOT)
        pythons = engine._candidate_pythons()
        flags = [engine._has_package(p) for p in pythons]
        self.assertEqual(flags, sorted(flags, reverse=True), pythons)


class TestXttsAdapter(unittest.TestCase):
    def test_uses_character_anchor_and_writes_meta(self):
        """Sem o pacote TTS instalado, valida a escolha da âncora e o sidecar."""
        from tts.xtts_engine import XTTSEngine

        anchor = PROJECT_ROOT / "temp_audio_chunks" / "anchor_clyde_griffiths.wav"
        if not anchor.exists():
            self.skipTest("sem âncoras no cache antigo")

        requests = []

        class FakeClient:
            def request(self, payload, timeout=0):
                requests.append(payload)
                Path(payload["out"]).write_bytes(b"RIFF" + b"\0" * 4096)
                return {"ok": True, "duration": 1.0}

            def close(self):
                pass

        with tempfile.TemporaryDirectory() as tmp:
            engine = XTTSEngine(temp_dir=PROJECT_ROOT / "temp_audio_chunks")
            engine._client = FakeClient()
            out = Path(tmp) / "teste.wav"
            ok = engine.clone_with_emotion(
                "Bom dia.", None, "neutral", 1.0, str(out),
                character_id="clyde_griffiths", cache_key="xtts|teste",
            )
            self.assertTrue(ok)
            self.assertEqual(requests[0]["speaker_wav"], str(anchor))
            meta = json.loads((Path(tmp) / "teste.meta.json").read_text(encoding="utf-8"))
            self.assertEqual(meta["engine"], "xtts")
            self.assertEqual(meta["speaker_wav"], str(anchor))


@unittest.skipUnless(os.environ.get("XTTS_TEST") == "1",
                     "XTTS_TEST=1 para testar o XTTS-v2 real")
class TestXttsSmoke(unittest.TestCase):
    def test_synthesizes_from_narrator_anchor(self):
        import soundfile as sf
        from tts.xtts_engine import XTTSEngine

        anchor = PROJECT_ROOT / "temp_audio_chunks" / "anchor_narrator.wav"
        if not anchor.exists():
            self.skipTest("sem anchor_narrator.wav")
        with tempfile.TemporaryDirectory() as tmp:
            engine = XTTSEngine(temp_dir=PROJECT_ROOT / "temp_audio_chunks")
            out = Path(tmp) / "amostra_xtts.wav"
            try:
                ok = engine.clone_with_emotion(
                    "Bom dia. Esta é uma amostra do motor XTTS em português europeu.",
                    None, "neutral", 1.0, str(out),
                    character_id="narrator", cache_key="xtts|smoke",
                )
            finally:
                engine.release()
            self.assertTrue(ok, "XTTS não sintetizou")
            info = sf.info(str(out))
            self.assertGreater(info.duration, 1.0)


@unittest.skipUnless(os.environ.get("KOKORO_TEST") == "1",
                     "KOKORO_TEST=1 para testar o Kokoro real")
class TestKokoroSmoke(unittest.TestCase):
    def test_synthesizes_portuguese(self):
        import soundfile as sf
        with tempfile.TemporaryDirectory() as tmp:
            engine = KokoroEngine(temp_dir=Path(tmp))
            out = Path(tmp) / "amostra.wav"
            ok = engine.clone_with_emotion(
                "Bom dia. Esta é uma amostra do motor Kokoro.",
                None, "neutral", 1.0, str(out),
                character_id="narrator", voice_description="voz masculina",
            )
            engine.release()
            self.assertTrue(ok, "Kokoro não sintetizou")
            info = sf.info(str(out))
            self.assertEqual(info.samplerate, 24000)
            self.assertGreater(info.duration, 0.5)


class TestCloneBase(unittest.TestCase):
    def test_xtts_and_voxcpm_share_the_clone_base(self):
        from tts.clone_base import CloneEngine
        self.assertTrue(issubclass(XTTSEngine, CloneEngine))
        self.assertTrue(issubclass(VoxCPMEngine, CloneEngine))
        self.assertIsInstance(XTTSEngine(temp_dir=PROJECT_ROOT), CloneEngine)
        self.assertIsInstance(VoxCPMEngine(temp_dir=PROJECT_ROOT), CloneEngine)


class TestVoxcpmEngine(unittest.TestCase):
    def test_emotion_instructions_are_defined(self):
        for emo in ("neutral", "joyful", "sad", "angry", "fearful",
                    "calm", "tense", "whisper"):
            self.assertIn(emo, VOXCPM_EMOTION_INSTRUCT)
        self.assertEqual(emotion_instruct("neutral"), "")
        self.assertEqual(emotion_instruct(" Joyful "),
                         VOXCPM_EMOTION_INSTRUCT["joyful"])
        self.assertEqual(emotion_instruct("desconhecida"), "")
        # As palavras que subiam o F0 não podem voltar às instruções afinadas.
        self.assertNotIn("cheerful", emotion_instruct("joyful"))
        self.assertNotIn("smiling", emotion_instruct("joyful"))
        self.assertNotIn("trembling", emotion_instruct("fearful"))
        self.assertIn("same pitch", emotion_instruct("fearful"))

    def test_voice_plan_prefers_ref_audio(self):
        with tempfile.TemporaryDirectory() as tmp:
            ref = Path(tmp) / "ref.wav"
            ref.write_bytes(b"RIFF" + b"\0" * 64)
            engine = VoxCPMEngine(temp_dir=Path(tmp), log_fn=lambda _m: None)
            with mock.patch.object(engine, "_own_anchor", return_value=""), \
                    mock.patch("tts.voice_bank.disponivel", return_value=True):
                speaker, da_banco = engine._voice_plan(
                    "maria", "Voz feminina adulta", ref_audio=str(ref))
            self.assertEqual(speaker, str(ref))
            self.assertFalse(da_banco)

    def test_bank_voice_used_when_no_ref(self):
        with tempfile.TemporaryDirectory() as tmp:
            voz = Path(tmp) / "banco.wav"
            voz.write_bytes(b"RIFF" + b"\0" * 64)
            engine = VoxCPMEngine(temp_dir=Path(tmp), log_fn=lambda _m: None)
            with mock.patch.object(engine, "_own_anchor", return_value=""), \
                    mock.patch("tts.voice_bank.disponivel", return_value=True), \
                    mock.patch("tts.voice_bank.escolher",
                               return_value={"id": "v1", "caminho": str(voz)}):
                speaker, da_banco = engine._voice_plan("maria", "Voz feminina adulta")
            self.assertEqual(speaker, str(voz))
            self.assertTrue(da_banco)

    def test_voice_status_uses_bank_label(self):
        with tempfile.TemporaryDirectory() as tmp:
            engine = VoxCPMEngine(temp_dir=Path(tmp), log_fn=lambda _m: None)
            with mock.patch.object(engine, "_own_anchor", return_value=""), \
                    mock.patch("tts.voice_bank.disponivel", return_value=True), \
                    mock.patch("tts.voice_bank.entrada_por_id",
                               return_value={"id": "v1", "categoria": "adulto_f"}), \
                    mock.patch("tts.voice_bank.escolher", return_value=None), \
                    mock.patch("tts.voice_bank.descricao_da_voz",
                               return_value="mulher adulta"), \
                    mock.patch("tts.pt_reference.reference_path", return_value=None):
                status = engine.voice_status("maria", {"bank_voice": "v1"})
            self.assertEqual(status["state"], "pronta")
            self.assertIn("voz do banco", status["label"])

    def test_adapter_sends_instruction_converts_to_24k_and_writes_meta(self):
        import shutil
        import numpy as np
        import soundfile as sf
        if shutil.which("ffmpeg") is None:
            self.skipTest("sem ffmpeg")

        requests = []

        class FakeClient:
            def request(self, payload, timeout=0):
                requests.append(payload)
                sr = 48000
                t = np.linspace(0, 0.5, sr // 2, endpoint=False)
                sf.write(payload["out"],
                         (0.05 * np.sin(2 * np.pi * 180 * t)).astype("float32"), sr)
                return {"ok": True, "duration": 0.5}

            def close(self):
                pass

        with tempfile.TemporaryDirectory() as tmp:
            ref = Path(tmp) / "voz.wav"
            sr = 24000
            t = np.linspace(0, 0.5, sr // 2, endpoint=False)
            sf.write(str(ref), (0.05 * np.sin(2 * np.pi * 180 * t)).astype("float32"), sr)
            engine = VoxCPMEngine(temp_dir=Path(tmp), log_fn=lambda _m: None)
            engine._client = FakeClient()
            out = Path(tmp) / "saida.wav"
            ok = engine.clone_with_emotion(
                "O comboio apitou na curva.", str(ref), "fearful", 1.0, str(out),
                cache_key="voxcpm|teste", character_id="narrator",
            )
            self.assertTrue(ok)
            self.assertTrue(requests[0]["text"].startswith(
                emotion_instruct("fearful")))
            self.assertIn("O comboio apitou na curva.", requests[0]["text"])
            self.assertEqual(requests[0]["reference_wav"], str(ref))
            self.assertEqual(sf.info(str(out)).samplerate, 24000)
            meta = json.loads((Path(tmp) / "saida.meta.json").read_text(encoding="utf-8"))
            self.assertEqual(meta["engine"], "voxcpm")
            self.assertEqual(meta["instrucoes_versao"], 1)
            self.assertEqual(meta["emotion"], "fearful")
            self.assertEqual(meta["reference_wav"], str(ref))
            self.assertFalse((Path(tmp) / "saida.wav.48k.wav").exists())

    def test_current_anchor_is_used(self):
        from tts.engine import anchor_description_hash
        desc = "Voz feminina adulta"
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            atual = root / f"anchor_maria_{anchor_description_hash(desc)}.wav"
            atual.write_bytes(b"RIFF" + b"\0" * 64)
            engine = VoxCPMEngine(temp_dir=root, log_fn=lambda _m: None)
            with mock.patch.object(engine, "_anchor_roots", return_value=[root]):
                status = engine.voice_status(
                    "maria", {"description": desc, "ref_audio": str(atual)})
                self.assertEqual(status["state"], "pronta")
                speaker, _ = engine._voice_plan("maria", desc,
                                                ref_audio=str(atual))
            self.assertEqual(speaker, str(atual))

    def test_stale_anchor_is_not_used_and_reported_obsolete(self):
        from tts.engine import anchor_description_hash
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            velha = root / ("anchor_maria_%s.wav"
                            % anchor_description_hash("Voz antiga"))
            velha.write_bytes(b"RIFF" + b"\0" * 64)
            banco = root / "banco.wav"
            banco.write_bytes(b"RIFF" + b"\0" * 64)
            engine = VoxCPMEngine(temp_dir=root, log_fn=lambda _m: None)
            cdata = {"description": "Voz feminina adulta nova",
                     "ref_audio": str(velha)}
            with mock.patch.object(engine, "_anchor_roots", return_value=[root]), \
                    mock.patch("tts.voice_bank.disponivel", return_value=True), \
                    mock.patch("tts.voice_bank.escolher",
                               return_value={"id": "v1", "caminho": str(banco)}), \
                    mock.patch("tts.pt_reference.reference_path", return_value=None):
                status = engine.voice_status("maria", cdata)
                self.assertEqual(status["state"], "obsoleta")
                speaker, _ = engine._voice_plan(
                    "maria", cdata["description"], ref_audio=str(velha))
                self.assertEqual(speaker, str(banco))
                self.assertTrue(engine.copy_bank_anchor("maria", cdata))
            self.assertEqual(cdata["ref_audio"], str(banco))
            self.assertEqual(cdata["bank_voice"], "v1")

    def test_user_wav_is_preserved(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            minha = root / "minha_voz.wav"
            minha.write_bytes(b"RIFF" + b"\0" * 64)
            banco = root / "banco.wav"
            banco.write_bytes(b"RIFF" + b"\0" * 64)
            engine = VoxCPMEngine(temp_dir=root, log_fn=lambda _m: None)
            cdata = {"description": "Voz feminina adulta",
                     "ref_audio": str(minha)}
            with mock.patch.object(engine, "_anchor_roots", return_value=[root]), \
                    mock.patch("tts.voice_bank.disponivel", return_value=True), \
                    mock.patch("tts.voice_bank.escolher",
                               return_value={"id": "v1", "caminho": str(banco)}):
                self.assertEqual(engine.voice_status("casey", cdata)["state"],
                                 "escolhida")
                self.assertTrue(engine.copy_bank_anchor("casey", cdata))
                self.assertEqual(cdata["ref_audio"], str(minha))
                speaker, da_banco = engine._voice_plan(
                    "casey", cdata["description"], ref_audio=str(minha))
            self.assertEqual(speaker, str(minha))
            self.assertFalse(da_banco)

    def test_prefers_voxcpm_interpreter(self):
        engine = VoxCPMEngine(temp_dir=PROJECT_ROOT)
        flags = [engine._has_package(p) for p in engine._candidate_pythons()]
        self.assertEqual(flags, sorted(flags, reverse=True),
                         engine._candidate_pythons())

    def test_cache_requires_engine_and_instruction_version(self):
        import numpy as np
        import soundfile as sf
        with tempfile.TemporaryDirectory() as tmp:
            engine = VoxCPMEngine(temp_dir=Path(tmp), log_fn=lambda _m: None)
            seg = Path(tmp) / "seg_00000.wav"
            sf.write(str(seg), np.zeros(24000, dtype="float32"), 24000)
            key = "voxcpm|teste"
            engine._write_cache_meta(str(seg), "texto", key,
                                     {"engine": "voxcpm", "instrucoes_versao": 1})
            self.assertTrue(engine.is_segment_cached(0, "texto", key))
            engine._write_cache_meta(str(seg), "texto", key,
                                     {"engine": "voxcpm", "instrucoes_versao": 0})
            self.assertFalse(engine.is_segment_cached(0, "texto", key))
            engine._write_cache_meta(str(seg), "texto", key,
                                     {"engine": "xtts", "instrucoes_versao": 1})
            self.assertFalse(engine.is_segment_cached(0, "texto", key))


@unittest.skipUnless(os.environ.get("VOXCPM_TEST") == "1",
                     "VOXCPM_TEST=1 para testar o VoxCPM2 real")
class TestVoxcpmSmoke(unittest.TestCase):
    def test_synthesizes_from_bank_voice(self):
        import soundfile as sf
        with tempfile.TemporaryDirectory() as tmp:
            engine = VoxCPMEngine(temp_dir=Path(tmp))
            out = Path(tmp) / "amostra_voxcpm.wav"
            try:
                ok = engine.clone_with_emotion(
                    "Bom dia. Esta é uma amostra do motor VoxCPM em português europeu.",
                    None, "neutral", 1.0, str(out),
                    character_id="narrator",
                    voice_description="Voz masculina adulta, português de Portugal.",
                    cache_key="voxcpm|smoke",
                )
            finally:
                engine.release()
            self.assertTrue(ok, "VoxCPM2 não sintetizou")
            info = sf.info(str(out))
            self.assertEqual(info.samplerate, 24000)
            self.assertGreater(info.duration, 1.0)


if __name__ == "__main__":
    unittest.main()
