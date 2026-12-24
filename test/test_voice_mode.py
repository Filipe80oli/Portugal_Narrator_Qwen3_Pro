# test/test_voice_mode.py
# ─── O modo «design» / «clone» tem de valer a sério ──────────────────────────
#
# O painel de vozes mostrava «clone» sempre que existia um `ref_audio` (âncora,
# voz do banco ou WAV) e, pior, a síntese ignorava por completo um «design»
# escolhido pelo utilizador: a caixa era decorativa. Aqui fixa-se o contrato:
# o modo gravado decide o estado do painel, o modelo carregado, o caminho da
# pré-visualização e a chave do cache de áudio.

import asyncio
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import soundfile as sf

from core.voice_profile import (
    character_uses_clone, character_voice_mode,
)
from tts import f0_calibration
from tts.engine import TTSEngine
from tts.voice_guard import f0_do_ficheiro
from ui.app import AudiobookController


def _tom(path, freq: float, seconds: float = 1.5) -> None:
    sr = 24000
    t = np.linspace(0, seconds, int(sr * seconds), endpoint=False)
    sf.write(str(path), (0.2 * np.sin(2 * np.pi * freq * t)).astype("float32"),
             sr)


class _ToneTTS:
    """Motor mínimo de clone: escreve um tom no ficheiro pedido."""

    engine_id = "qwen3"
    supports_voice_design = False

    def __init__(self, freq: float = 180.0):
        self.freq = freq
        self.calls = []

    def is_ready(self):
        return True

    def generate_clone(self, text, ref_audio, out_path, ref_text=""):
        self.calls.append(("clone", ref_audio))
        _tom(out_path, self.freq)
        return True


class _FakeTTS:
    """Motor mínimo: regista o caminho usado e os modelos carregados."""

    engine_id = "qwen3"
    cache_tag = "qwen3"
    supports_voice_design = True

    def __init__(self):
        self.calls = []
        self.loaded = []
        self.model_base = object()
        self.model_design = object()

    def is_ready(self):
        return True

    async def load_base(self):
        self.loaded.append("base")
        self.model_base = object()

    async def load_voicedesign(self):
        self.loaded.append("design")
        self.model_design = object()

    def generate_design(self, text, description, emotion, out_path, gender=""):
        self.calls.append(("design", description))
        return True

    def generate_clone(self, text, ref_audio, out_path, ref_text=""):
        self.calls.append(("clone", ref_audio))
        return True


def _controller(tts):
    app = AudiobookController.__new__(AudiobookController)
    app.tts = tts
    app.characters = {}
    app.current_analysis_file = None
    app._models_loading = False
    app.cover_path = ""
    app.book_title = ""
    app.book_author = ""
    app.file_path = ""
    app.log = lambda *args, **kwargs: None
    app.ui_after = lambda _ms, _fn: None
    app.ui_render_characters = lambda: None
    app.ui_apply_voice_modes = lambda _mode: None
    app.ui_set_cover = lambda _path: None
    app.ui_show_warning = lambda *args, **kwargs: None
    app._play_audio_file = lambda _path: None
    app._preparar_voz_do_banco = lambda _cid, _cdata: ""
    return app


class TestVoiceModeDerivation(unittest.TestCase):
    def test_modo_gravado_manda(self):
        self.assertEqual(character_voice_mode({"voice_mode": "design"}), "design")
        self.assertEqual(character_voice_mode({"voice_mode": "clone"}), "clone")

    def test_sem_modo_deriva_da_referencia(self):
        self.assertEqual(character_voice_mode({"ref_audio": "a.wav"}), "clone")
        self.assertEqual(character_voice_mode({}), "design")
        self.assertFalse(character_uses_clone({}))

    def test_valor_invalido_nao_estoura(self):
        self.assertEqual(character_voice_mode({"voice_mode": "??"}), "design")
        self.assertEqual(character_voice_mode(None), "design")


class TestEngineHonorsMode(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.engine = TTSEngine(temp_dir=Path(self.tmp.name),
                                log_fn=lambda _m: None)

    def test_modelos_carregados_seguem_o_modo(self):
        elenco = {
            "ana": {"voice_mode": "design", "ref_audio": "/tmp/a.wav"},
            "bruno": {"voice_mode": "clone", "ref_audio": "/tmp/b.wav"},
        }
        self.assertTrue(self.engine.needs_base(elenco))
        self.assertTrue(self.engine.needs_voicedesign(elenco))
        # A personagem em design tem referência, mas não precisa do Base.
        self.assertFalse(TTSEngine.needs_base({"ana": elenco["ana"]}))
        self.assertFalse(TTSEngine.needs_base(
            {"ana": {"ref_audio": "x.wav", "voice_mode": "design"}}
        ))

    def test_estado_do_painel_diz_design_mesmo_com_ancora(self):
        cdata = {
            "voice_mode": "design",
            "description": "Voz feminina, adulta.",
            "ref_audio": str(Path(self.tmp.name) / "anchor_ana_deadbeef.wav"),
        }
        estado = self.engine.voice_status("ana", cdata)

        self.assertEqual(estado["state"], "design")
        self.assertIn("descrição", estado["label"])
        self.assertIn("não é usada", estado["detail"])

    def test_sem_modo_o_estado_antigo_mantem_se(self):
        estado = self.engine.voice_status("ana", {"description": "Voz neutra."})
        self.assertEqual(estado["state"], "por_criar")


class TestControllerHonorsMode(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.tts = _FakeTTS()
        self.app = _controller(self.tts)
        self.app.temp_dir = Path(self.tmp.name)

    def test_preview_design_ignora_a_referencia_existente(self):
        ref = Path(self.tmp.name) / "voz.wav"
        ref.write_bytes(b"RIFF")
        self.app.characters = {"ana": {
            "name": "Ana", "description": "Voz feminina, adulta.",
            "voice_mode": "design", "ref_audio": str(ref),
        }}

        self.app.preview_character("ana")

        self.assertEqual(self.tts.calls, [("design", "Voz feminina, adulta.")])

    def test_preview_design_com_voz_manual_usa_o_prompt_do_banco(self):
        """Escolher a Matilde e pôr em design usa o prompt dela, não a descrição."""
        self.app.characters = {"ana": {
            "name": "Ana", "description": "Voz feminina, adulta.",
            "voice_mode": "design", "bank_voice": "gemini_matilde",
            "bank_voice_manual": True,
        }}

        with mock.patch("tts.voice_bank.entrada_por_id", return_value={
            "id": "gemini_matilde", "nome": "Matilde",
            "tts_prompt": "Pronúncia em pt-PT. Menina de 7 anos, doce.",
        }):
            self.app.preview_character("ana")

        self.assertEqual(self.tts.calls, [
            ("design", "Pronúncia em pt-PT. Menina de 7 anos, doce."),
        ])

    def test_preview_clone_usa_a_referencia(self):
        ref = Path(self.tmp.name) / "voz.wav"
        ref.write_bytes(b"RIFF")
        self.app.characters = {"ana": {
            "name": "Ana", "description": "Voz feminina, adulta.",
            "voice_mode": "clone", "ref_audio": str(ref),
        }}

        self.app.preview_character("ana")

        self.assertEqual(self.tts.calls, [("clone", str(ref))])

    def test_preview_clone_calibra_a_amostra(self):
        """O ▶ do painel tem de soar como a voz calibrada do M4B."""
        ref = Path(self.tmp.name) / "voz.wav"
        ref.write_bytes(b"RIFF")
        self.app.characters = {"ana": {
            "name": "Ana", "description": "Voz feminina, adulta.",
            "voice_mode": "clone", "ref_audio": str(ref),
        }}

        with mock.patch("tts.f0_calibration.calibrar_preview") as calibrar:
            self.app.preview_character("ana")

        calibrar.assert_called_once()
        caminho, cdata = calibrar.call_args.args
        self.assertEqual(Path(caminho),
                         Path(self.tmp.name) / "preview_ana.wav")
        self.assertEqual(cdata["voice_mode"], "clone")
        # O motor entra na assinatura: trocar de motor não pode reutilizar o
        # deslocamento medido noutro sintetizador.
        self.assertEqual(calibrar.call_args.kwargs.get("motor"), "qwen3")

    def test_preview_toca_mesmo_se_a_calibracao_falhar(self):
        ref = Path(self.tmp.name) / "voz.wav"
        ref.write_bytes(b"RIFF")
        self.app.characters = {"ana": {
            "name": "Ana", "description": "Voz feminina, adulta.",
            "voice_mode": "clone", "ref_audio": str(ref),
        }}
        tocados = []
        self.app._play_audio_file = tocados.append

        with mock.patch("tts.f0_calibration.calibrar_preview",
                        side_effect=RuntimeError("ffmpeg indisponível")):
            self.app.preview_character("ana")

        self.assertEqual(tocados, [str(Path(self.tmp.name) / "preview_ana.wav")])

    def test_preview_aplica_exatamente_o_deslocamento_final(self):
        """O ▶ real: gera a amostra, lê a análise e aplica o desvio do M4B."""
        ref = Path(self.tmp.name) / "ref.wav"
        final = Path(self.tmp.name) / "final.wav"
        _tom(ref, 220.0)
        _tom(final, 200.0)
        cdata = {"name": "Ana", "voice_mode": "clone",
                 "ref_audio": str(ref)}
        f0_calibration.calibrar_sequencia(
            [str(final)],
            [{"path": str(final), "segment_index": 0, "kind": "voice"}],
            [{"character_id": "ana"}], {"ana": cdata}, motor="qwen3",
        )
        self.tts = _ToneTTS(180.0)
        self.app = _controller(self.tts)
        self.app.temp_dir = Path(self.tmp.name)
        self.app.characters = {"ana": cdata}
        tocados = []
        self.app._play_audio_file = tocados.append

        self.app.preview_character("ana")

        self.assertEqual(tocados, [str(Path(self.tmp.name) / "preview_ana.wav")])
        desvio = float(cdata["f0_calibracao"]["semitons"])
        esperado = 180.0 * (2 ** (desvio / 12.0))
        self.assertAlmostEqual(f0_do_ficheiro(tocados[0]), esperado, delta=4.0)
        self.assertLess(f0_do_ficheiro(tocados[0]), 210.0)

    def test_persist_f0_calibration_grava_o_deslocamento_final(self):
        analysis = Path(self.tmp.name) / "livro.analysis.json"
        analysis.write_text(json.dumps({
            "characters": {"ana": {"name": "Ana"}},
            "segments": [{"text": "Olá."}],
        }, ensure_ascii=False), encoding="utf-8")
        cal = {"semitons": 1.648, "f0_alvo": 220.0,
               "assinatura": "abc", "motor": "qwen3"}
        self.app.current_analysis_file = str(analysis)
        self.app.characters = {"ana": {"name": "Ana", "f0_calibracao": cal}}

        changed = self.app._persist_f0_calibration({"ana": {}})

        self.assertEqual(changed, 1)
        saved = json.loads(analysis.read_text(encoding="utf-8"))
        self.assertEqual(saved["characters"]["ana"]["f0_calibracao"], cal)
        self.assertEqual(saved["segments"], [{"text": "Olá."}])

    def test_preview_design_nao_calibra_a_amostra(self):
        """Em design o M4B não é calibrado; a amostra segue o mesmo caminho."""
        self.app.characters = {"ana": {
            "name": "Ana", "description": "Voz feminina, adulta.",
            "voice_mode": "design",
        }}

        with mock.patch("tts.f0_calibration.calibrar_preview") as calibrar:
            self.app.preview_character("ana")

        calibrar.assert_not_called()

    def test_preview_carrega_o_modelo_do_modo_pedido(self):
        self.tts.model_base = None
        self.tts.model_design = None
        self.app.characters = {"ana": {
            "name": "Ana", "description": "Voz feminina, adulta.",
            "voice_mode": "design",
        }}

        self.app.preview_character("ana")

        self.assertEqual(self.tts.loaded, ["design"])
        self.assertEqual(self.tts.calls[0][0], "design")

    def test_lista_inteira_muda_sem_apagar_referencias(self):
        self.app.characters = {
            "ana": {"name": "Ana", "voice_mode": "design", "ref_audio": "a.wav"},
            "bruno": {"name": "Bruno"},
        }

        alteradas = self.app.set_all_voice_modes("clone")

        self.assertEqual(alteradas, 2)
        self.assertEqual(self.app.characters["ana"]["voice_mode"], "clone")
        self.assertEqual(self.app.characters["bruno"]["voice_mode"], "clone")
        self.assertEqual(self.app.characters["ana"]["ref_audio"], "a.wav")

        self.app.set_all_voice_modes("design")
        self.assertEqual(self.app.characters["ana"]["ref_audio"], "a.wav")

    def test_chave_de_cache_distingue_design_de_clone(self):
        ref = Path(self.tmp.name) / "voz.wav"
        ref.write_bytes(b"RIFF")
        self.app._production_mode = "novela"
        self.app._gen_speed = 1.0
        self.app.characters = {
            "ana": {"description": "Voz feminina.", "ref_audio": str(ref),
                    "voice_mode": "clone"}
        }
        seg = {"text": "Olá.", "character_id": "ana"}

        chave_clone = self.app._segment_voice_key(seg)
        self.app.characters["ana"]["voice_mode"] = "design"
        chave_design = self.app._segment_voice_key(seg)

        self.assertNotEqual(chave_clone, chave_design)
        self.assertIn("voz:design", chave_design)
        self.assertIn(str(ref), chave_clone)

    def test_design_nao_muda_a_chave_por_causa_da_referencia(self):
        self.app._production_mode = "novela"
        self.app._gen_speed = 1.0
        seg = {"text": "Olá.", "character_id": "ana"}
        self.app.characters = {"ana": {
            "description": "Voz feminina.", "voice_mode": "design"}}
        sem_ref = self.app._segment_voice_key(seg)
        self.app.characters["ana"]["ref_audio"] = "anchor_ana_deadbeef.wav"
        self.app.characters["ana"]["bank_voice"] = "adulto_f_0"

        self.assertEqual(sem_ref, self.app._segment_voice_key(seg))

    def test_sem_modo_gravado_continua_a_gerar_ancora(self):
        """Análises antigas não podem perder o banco/referência PT-PT."""
        self.app.characters = {"ana": {"description": "Voz feminina."}}

        precisa, _do_banco = self.app.characters_needing_anchors(
            self.app.characters
        )

        self.assertIn("ana", precisa)

    def test_design_escolhido_nao_gera_ancora(self):
        self.app.characters = {
            "ana": {"description": "Voz feminina.", "voice_mode": "design"}
        }

        precisa, _do_banco = self.app.characters_needing_anchors(
            self.app.characters
        )

        self.assertEqual(precisa, {})

    def test_carregar_modelos_do_painel(self):
        self.app.characters = {
            "ana": {"voice_mode": "design"},
            "bruno": {"voice_mode": "clone", "ref_audio": "b.wav"},
        }

        asyncio.run(self.app._load_voice_models())

        self.assertEqual(sorted(self.tts.loaded), ["base", "design"])

    def test_carregar_modelos_so_design(self):
        self.app.characters = {"ana": {"voice_mode": "design"}}

        asyncio.run(self.app._load_voice_models())

        self.assertEqual(self.tts.loaded, ["design"])


if __name__ == "__main__":
    unittest.main()
