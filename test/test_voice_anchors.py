# test/test_voice_anchors.py
# ─── Âncoras de voz: regerar quando a descrição da voz muda ──────────────────
#
# A âncora é o WAV de referência da voz e é gerada a partir da descrição
# (género, idade, tom). O nome guarda um hash dessa descrição. Se a descrição
# mudar — edição no painel de personagens ou a normalização das vozes para
# PT-PT — a âncora antiga tem de ser substituída; antes, a personagem
# continuava a usar a voz gerada para a descrição antiga (o `ref_audio` do
# JSON bloqueava a regeneração) e o áudio saía com as características velhas.
#
# Um WAV escolhido pelo utilizador (nome que não é `anchor_<id>_<hash>.wav`)
# nunca conta como desatualizado: a escolha dele vale mais que a descrição.

import asyncio
import json
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import soundfile as sf

import tts.engine as tts_engine
from config import settings
from config.settings import ANCHOR_TEXT
from tts import voice_bank
from tts.engine import (
    TTSEngine, anchor_description_hash, anchor_name_hash, is_anchor_filename,
)


def _write_wav(path: Path, seconds: float = 4.0, freq: float = 180.0) -> None:
    """Escreve um WAV que passa a validação de qualidade (tom suave)."""
    sr = 24000
    t = np.linspace(0, seconds, int(sr * seconds), endpoint=False)
    wave = (0.2 * np.sin(2 * np.pi * freq * t)).astype("float32")
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), wave, sr)


class _StubEngine(TTSEngine):
    """Engine sem modelos: só regista se a âncora chegou a ser gerada."""

    def __init__(self, temp_dir: Path):
        super().__init__(temp_dir=temp_dir, log_fn=lambda _m: None)
        self.generated: list[str] = []
        # Evita `load_voicedesign()` (sem GPU nos testes).
        self.model_design = object()

    def _generate_anchor_sync(self, cid, instruct, anchor_path, cdata):
        self.generated.append(cid)
        _write_wav(Path(anchor_path))
        cdata["ref_audio"] = str(anchor_path)
        cdata["ref_text"] = ANCHOR_TEXT
        return True


class TestAnchorNames(unittest.TestCase):
    def test_hash_do_nome_e_o_da_descricao(self):
        expected = anchor_description_hash("Voz feminina, português de Portugal.")
        name = f"anchor_casey_{expected}.wav"
        self.assertTrue(is_anchor_filename(name))
        self.assertEqual(anchor_name_hash(name), expected)

    def test_wav_do_utilizador_nao_e_ancora(self):
        for name in ("ref_casey_24k.wav", "minha_voz.wav", "anchor_casey.wav",
                     "anchor_casey_ZZZZZZZZ.wav"):
            self.assertFalse(is_anchor_filename(name), name)
            self.assertEqual(anchor_name_hash(name), "")


class TestStaleness(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.engine = _StubEngine(Path(self.tmp.name))

    def test_ancora_de_outra_descricao_fica_desatualizada(self):
        old = f"anchor_casey_{anchor_description_hash('Voz neutra, antiga')}.wav"
        cdata = {"ref_audio": old, "description": "Voz feminina, nova"}
        self.assertTrue(self.engine.is_anchor_stale(cdata))

    def test_ancora_da_descricao_atual_nao_esta_desatualizada(self):
        desc = "Voz feminina, nova"
        cdata = {
            "ref_audio": f"anchor_casey_{anchor_description_hash(desc)}.wav",
            "description": desc,
        }
        self.assertFalse(self.engine.is_anchor_stale(cdata))

    def test_wav_escolhido_pelo_utilizador_nunca_fica_desatualizado(self):
        cdata = {"ref_audio": "voices/livro/ref_casey.wav",
                 "description": "Voz feminina, nova"}
        self.assertFalse(self.engine.is_anchor_stale(cdata))

    def test_sem_referencia_nao_esta_desatualizada(self):
        self.assertFalse(self.engine.is_anchor_stale({"description": "Voz"}))


class TestEnsureAnchorRegera(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        # Estes testes são sobre a regeneração de âncoras por descrição; uma
        # referência PT-PT instalada na máquina passaria à frente delas.
        patcher = mock.patch.object(tts_engine.settings, "TTS_PT_REFERENCE", False)
        patcher.start()
        self.addCleanup(patcher.stop)
        # O banco de vozes também passa à frente da descrição (é a ordem das
        # fontes de voz): com um banco cheio na máquina, a âncora vem dele e
        # deixava de haver âncora por descrição para testar. Banco vazio.
        banco = mock.patch.object(settings, "VOICE_BANK_DIR",
                                  Path(self.tmp.name) / "banco-vazio")
        banco.start()
        self.addCleanup(banco.stop)
        self.addCleanup(voice_bank.vozes, True)
        self.engine = _StubEngine(Path(self.tmp.name))

    def _old_anchor(self, cid: str, old_description: str) -> Path:
        path = self.engine._cache_dir / (
            f"anchor_{cid}_{anchor_description_hash(old_description)}.wav"
        )
        _write_wav(path)
        return path

    def test_regenera_quando_a_descricao_muda(self):
        old = self._old_anchor("casey", "Voz neutra, sotaque não especificado.")
        cdata = {
            "description": "Voz feminina, adolescente (17 anos), português de Portugal.",
            "ref_audio": str(old),
            "ref_text": ANCHOR_TEXT,
        }

        asyncio.run(self.engine.ensure_anchor("casey", cdata))

        self.assertEqual(self.engine.generated, ["casey"])
        expected = str(self.engine._anchor_path("casey", cdata["description"]))
        self.assertEqual(cdata["ref_audio"], expected)
        self.assertEqual(cdata["ref_text"], ANCHOR_TEXT)
        self.assertTrue(Path(expected).is_file())

    def test_reutiliza_a_ancora_da_descricao_atual(self):
        desc = "Voz feminina, português de Portugal, tom neutro."
        current = self.engine._anchor_path("casey", desc)
        _write_wav(current)
        cdata = {"description": desc, "ref_audio": str(current),
                 "ref_text": ANCHOR_TEXT}

        asyncio.run(self.engine.ensure_anchor("casey", cdata))

        self.assertEqual(self.engine.generated, [])
        self.assertEqual(cdata["ref_audio"], str(current))

    def test_ancora_recuperada_de_voices_tambem_e_avaliada(self):
        """A cópia persistente com o hash antigo não pode manter a voz velha."""
        with tempfile.TemporaryDirectory() as voices:
            old = f"anchor_casey_{anchor_description_hash('descrição antiga')}.wav"
            persisted = Path(voices) / "book123" / old
            _write_wav(persisted)
            self.engine._namespace = "book123"
            cdata = {
                "description": "Voz feminina, português de Portugal.",
                "ref_audio": str(Path(self.tmp.name) / old),  # já não existe
                "ref_text": ANCHOR_TEXT,
            }

            with mock.patch.object(tts_engine, "VOICES_DIR", Path(voices)):
                asyncio.run(self.engine.ensure_anchor("casey", cdata))

        self.assertEqual(self.engine.generated, ["casey"])
        self.assertEqual(
            cdata["ref_audio"],
            str(self.engine._anchor_path("casey", cdata["description"])),
        )


class TestDiscardStaleAnchor(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.engine = _StubEngine(Path(self.tmp.name))

    def test_remove_a_antiga_e_guarda_a_atual(self):
        voices = tempfile.TemporaryDirectory()
        self.addCleanup(voices.cleanup)
        desc = "Voz feminina, português de Portugal."
        old_name = f"anchor_casey_{anchor_description_hash('descrição velha')}.wav"
        old = self.engine._cache_dir / old_name
        _write_wav(old)
        persisted = Path(voices.name) / "book123" / old_name
        _write_wav(persisted)
        current = self.engine._anchor_path("casey", desc)
        _write_wav(current)

        self.engine._namespace = "book123"
        cdata = {"description": desc, "ref_audio": str(old),
                 "ref_text": ANCHOR_TEXT}

        with mock.patch.object(tts_engine, "VOICES_DIR", Path(voices.name)):
            removed = self.engine.discard_stale_anchor("casey", cdata)

        self.assertFalse(old.exists())
        self.assertFalse(persisted.exists())
        # A cópia persistente sai de circulação mas não se perde.
        self.assertTrue(
            (Path(voices.name) / "book123" / "obsoletas" / old_name).is_file()
        )
        self.assertTrue(current.exists())
        self.assertEqual(len(removed), 2)
        self.assertIsNone(cdata["ref_audio"])
        self.assertIsNone(cdata["ref_text"])

    def test_ancora_da_descricao_atual_sobrevive_a_limpeza(self):
        desc = "Voz feminina, português de Portugal."
        current = self.engine._anchor_path("casey", desc)
        _write_wav(current)
        old = self.engine._cache_dir / (
            f"anchor_casey_{anchor_description_hash('descrição velha')}.wav"
        )
        _write_wav(old)
        cdata = {"description": desc, "ref_audio": str(old),
                 "ref_text": ANCHOR_TEXT}

        removed = self.engine.discard_stale_anchor("casey", cdata)

        self.assertEqual(removed, [str(old)])
        self.assertTrue(current.is_file())
        self.assertIsNone(cdata["ref_audio"])

    def test_nunca_apaga_um_wav_do_utilizador(self):
        escolhido = Path(self.tmp.name) / "ref_casey_24k.wav"
        _write_wav(escolhido)
        cdata = {"description": "Voz feminina", "ref_audio": str(escolhido),
                 "ref_text": ""}

        removed = self.engine.discard_stale_anchor("casey", cdata)

        self.assertEqual(removed, [])
        self.assertTrue(escolhido.is_file())


class _FakeTts:
    """Motor mínimo: só responde à pergunta que a UI faz."""

    engine_id = "qwen3"

    def __init__(self, stale: bool = True, supports_design: bool = True):
        self._stale = stale
        self.supports_voice_design = supports_design
        self.checked: list[dict] = []

    def is_anchor_stale(self, cdata):
        self.checked.append(cdata)
        return self._stale


def _controller(tts, characters):
    from ui.app import AudiobookController

    app = AudiobookController.__new__(AudiobookController)
    app.tts = tts
    app.characters = characters
    app._voices_active = False
    app._analysis_active = False
    app._generation_active = False
    app._correction_active = False
    app._sounds_active = False
    app._stop_event = threading.Event()
    app._set_actions = []
    app.logs = []
    app.log = app.logs.append
    app.ui_show_warning = lambda *a, **k: app.logs.append(("warning",) + a)
    app.ui_read_character_values = lambda: None
    app.ui_set_action_enabled = (
        lambda action, enabled: app._set_actions.append((action, enabled))
    )
    return app


def _character(characters, stale: bool = True):
    tts = _FakeTts(stale=stale)
    return _controller(tts, characters), tts


class _FakeEngineOrdem:
    """Motor falso que registra a ORDEM das perguntas que importam."""

    engine_id = "fake"
    cache_tag = "fake"
    supports_voice_design = False
    accepts_legacy_cache = False

    def __init__(self, root: Path, cached: bool = True):
        self.root = Path(root)
        self.cached = cached
        self.eventos: list[str] = []

    @staticmethod
    def needs_base(characters):
        return False

    @staticmethod
    def needs_voicedesign(characters):
        return False

    def atribuir_vozes(self, characters):
        self.eventos.append("atribuir_vozes")
        return 0

    def is_segment_cached(self, index, text="", voice_key=""):
        self.eventos.append("is_segment_cached")
        return self.cached

    def segment_cache_path(self, index):
        return self.root / f"seg_{index:05d}.wav"

    def count_cached_segments(self, segments, voice_key_fn=None):
        return 0

    def save_segment_metadata(self, *args, **kwargs):
        return None

    def set_book_namespace(self, namespace, sample_texts=None):
        return self.root

    def release(self):
        return None


class TestVozesAntesDoCache(unittest.TestCase):
    """A voz decide-se ANTES de o cache ser consultado.

    A chave do cache inclui a voz da personagem. Com a atribuição depois da
    decisão (como estava), um livro já gerado com o banco vazio continuava a
    ter o áudio das vozes antigas: o atalho «está tudo em cache» nem chegava a
    olhar para o banco, e a voz nova só aparecia depois de apagar o cache.
    """

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.raiz = Path(self.tmp.name)

    def _host(self, engine):
        from ui.app import AudiobookController

        host = AudiobookController.__new__(AudiobookController)
        host.segments = [{"text": "Fala em cache.", "character_id": "narrator",
                          "emotion": "neutral"}]
        host.characters = {"narrator": {"name": "Narrador",
                                         "description": "Voz masculina"}}
        host.sound_events = []
        host.user_settings = {"tts_loudness_enabled": False}
        host._production_mode = "narrator"
        host._gen_speed = 1.0
        host.temp_dir = self.raiz
        host.tts = engine
        host.model_name = "modelo"
        host.ollama_base_url = "http://localhost:11434"
        host._stop_event = threading.Event()
        host._gen_sound_events = None
        host._gen_title = "Título"
        host._gen_author = "Autor"
        host._book_namespace = lambda: "teste"
        host._pause_audio = lambda _seg: None
        host.logs = []
        host.log = host.logs.append
        host.set_progress = lambda *_a, **_k: None
        host.captured = {}

        async def fake_finish(total, n_cached, failed, audio_seq,
                              audio_entries=None):
            host.captured["n_cached"] = n_cached

        host._concatenate_and_finish = fake_finish
        return host

    def _run(self, host):
        with mock.patch("tts.vram_manager.unload_ollama"), \
                mock.patch("tts.vram_manager.log_vram"):
            asyncio.run(host._generate_audiobook())

    def test_atribuicao_das_vozes_corre_antes_do_cache(self):
        engine = _FakeEngineOrdem(self.raiz)
        host = self._host(engine)

        self._run(host)

        self.assertTrue(engine.eventos)
        self.assertEqual(engine.eventos[0], "atribuir_vozes")
        self.assertIn("is_segment_cached", engine.eventos)

    def test_livro_todo_em_cache_continua_a_atribuir_vozes(self):
        """O atalho «tudo em cache» saía cedo e nunca via o banco de vozes."""
        engine = _FakeEngineOrdem(self.raiz, cached=True)
        host = self._host(engine)

        self._run(host)

        self.assertEqual(host.captured.get("n_cached"), 1)
        self.assertEqual(engine.eventos[0], "atribuir_vozes")


class _BancoTemporario(unittest.TestCase):
    """Banco de vozes em pasta temporária (o banco real é dado do utilizador)."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.banco = Path(self.tmp.name) / "banco"
        patcher = mock.patch.object(settings, "VOICE_BANK_DIR", self.banco)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.addCleanup(voice_bank.vozes, True)

    def criar_voz(self, categoria: str = "adulto_f", genero: str = "f",
                  voz_id: str = "teste_0", segundos: float = 8.0) -> dict:
        caminho = self.banco / categoria / f"{voz_id}.wav"
        _write_wav(caminho, seconds=segundos)
        entrada = {
            "id": voz_id, "categoria": categoria, "genero": genero,
            "wav": f"{categoria}/{voz_id}.wav", "texto": "Boa tarde a todos.",
            "fonte": "teste", "duracao_s": segundos, "f0_hz": 180.0,
        }
        (self.banco / "indice.json").write_text(
            json.dumps({"versao": 1, "vozes": [entrada]}, ensure_ascii=False),
            encoding="utf-8",
        )
        voice_bank.vozes(forcar=True)
        return entrada


class TestVozDoBancoNaGeracao(_BancoTemporario):
    """Sem isto, a voz do banco ficava no índice e a âncora antiga no áudio."""

    def _app(self, characters: dict) -> "object":
        from ui.app import AudiobookController

        app = _controller(_FakeTts(stale=False), characters)
        app.temp_dir = Path(self.tmp.name)
        return app

    def _ancora(self, cid: str, descricao: str) -> str:
        """Âncora de voz em disco, gerada por descrição (antes de haver banco)."""
        caminho = (Path(self.tmp.name)
                   / f"anchor_{cid}_{anchor_description_hash(descricao)}.wav")
        _write_wav(caminho)
        return str(caminho)

    def test_ancora_antiga_com_voz_do_banco_fica_pendente(self):
        self.criar_voz()
        descricao = "Voz feminina, adulta"
        app = self._app({
            "ana": {"description": descricao,
                    "ref_audio": self._ancora("ana", descricao)},
        })

        self.assertTrue(app.bank_voice_pending("ana", app.characters["ana"]))
        precisa, do_banco = app.characters_needing_anchors(app.characters)

        self.assertEqual(list(precisa), ["ana"])
        self.assertEqual(do_banco, 1)

    def test_ancora_ja_com_a_voz_do_banco_nao_volta_a_ser_escrita(self):
        entrada = self.criar_voz()
        descricao = "Voz feminina, adulta"
        app = self._app({
            "ana": {"description": descricao,
                    "ref_audio": self._ancora("ana", descricao),
                    "bank_voice": entrada["id"],
                    "bank_stamp": voice_bank.marca(
                        voice_bank.entrada_por_id(entrada["id"])),
                    "voice_source": "bank"},
        })

        precisa, do_banco = app.characters_needing_anchors(app.characters)

        self.assertEqual(precisa, {})
        self.assertEqual(do_banco, 0)

    def test_wav_do_utilizador_nunca_e_trocado_pelo_banco(self):
        self.criar_voz()
        escolhido = Path(self.tmp.name) / "minha_voz.wav"
        _write_wav(escolhido)
        app = self._app({
            "ana": {"description": "Voz feminina, adulta",
                    "ref_audio": str(escolhido)},
        })

        self.assertFalse(app.bank_voice_pending("ana", app.characters["ana"]))


class TestPreviewDoBanco(_BancoTemporario):
    """«Clonar voz» sem .wav escolhido tem de usar a voz do banco, não avisar."""

    def setUp(self):
        super().setUp()
        patcher = mock.patch.object(tts_engine.settings, "TTS_PT_REFERENCE", False)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.chamadas: list[tuple] = []

        engine = TTSEngine(temp_dir=Path(self.tmp.name) / "cache",
                           log_fn=lambda _m: None)
        engine._namespace = "livro"
        engine.is_ready = lambda: True
        # O preview usa generate_clone/_desenhar (mocks); marcar os modelos como
        # presentes evita carregar o Qwen3-TTS real (e depender de torch/qwen_tts).
        engine.model_base = object()
        engine.model_design = object()
        engine.generate_clone = self._clonar
        engine.generate_design = self._desenhar
        self.engine = engine

        self.app = _controller(engine, {
            "ana": {"description": "Voz feminina, adulta",
                    "voice_mode": "clone"},
        })
        self.app.temp_dir = Path(self.tmp.name)
        self.app._play_audio_file = lambda _p: None

    def _clonar(self, text, ref_audio, out_path, ref_text="", **_ignored):
        self.chamadas.append(("clone", str(ref_audio), ref_text))
        _write_wav(Path(out_path), seconds=2.0)
        return True

    def _desenhar(self, text, description, emotion, out_path, **_ignored):
        self.chamadas.append(("design", description))
        _write_wav(Path(out_path), seconds=2.0)
        return True

    def test_preview_clona_a_voz_do_banco(self):
        entrada = self.criar_voz()

        self.app.preview_character("ana")

        self.assertEqual(len(self.chamadas), 1)
        modo, ref, ref_text = self.chamadas[0]
        self.assertEqual(modo, "clone")
        self.assertEqual(ref_text, entrada["texto"])
        self.assertEqual(Path(ref).name,
                         f"anchor_ana_{anchor_description_hash('Voz feminina, adulta')}.wav")
        # A âncora é a cópia da gravação do banco, não uma voz inventada.
        self.assertEqual(
            Path(ref).read_bytes(),
            (self.banco / entrada["wav"]).read_bytes(),
        )
        self.assertEqual(self.app.characters["ana"]["bank_voice"],
                         entrada["id"])
        self.assertEqual(self.app.characters["ana"]["voice_mode"], "clone")

    def test_sem_banco_mantem_o_aviso(self):
        self.app.preview_character("ana")

        self.assertEqual(self.chamadas, [])
        self.assertTrue(any(isinstance(m, tuple) and m[:1] == ("warning",)
                            for m in self.app.logs))


class TestControllerAction(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.escolhido = Path(self.tmp.name) / "ref_casey_24k.wav"
        _write_wav(self.escolhido)

    def test_ancora_em_falta_precisa_de_regeracao(self):
        characters = {"casey": {"description": "Voz", "ref_audio": None}}
        app, _tts = _character(characters)
        self.assertTrue(app.anchor_needs_regeneration(characters["casey"]))

    def test_ancora_desatualizada_precisa_de_regeracao(self):
        characters = {
            "casey": {"description": "Voz nova",
                      "ref_audio": "anchor_casey_deadbeef.wav"},
        }
        app, _tts = _character(characters)
        self.assertTrue(app.anchor_needs_regeneration(characters["casey"]))
        self.assertEqual(app.stale_anchor_characters(), ["casey"])

    def test_wav_do_utilizador_nao_precisa_de_regeracao(self):
        characters = {
            "casey": {"description": "Voz nova",
                      "ref_audio": str(self.escolhido)},
        }
        app, _tts = _character(characters, stale=False)
        self.assertFalse(app.anchor_needs_regeneration(characters["casey"]))

    def test_sem_suporte_do_motor_a_ancora_e_ignorada(self):
        class _NoAnchor:
            pass

        app = _controller(_NoAnchor(), {
            "casey": {"description": "Voz",
                      "ref_audio": "anchor_casey_deadbeef.wav"},
        })
        self.assertFalse(app.anchor_is_stale(app.characters["casey"]))
        self.assertEqual(app.stale_anchor_characters(), [])

    def test_sem_nada_desatualizado_nao_arranca_trabalho(self):
        characters = {
            "casey": {"description": "Voz nova",
                      "ref_audio": "anchor_casey_deadbeef.wav"},
        }
        app, _tts = _character(characters, stale=False)
        with mock.patch("ui.app.threading.Thread") as thread:
            app.regenerate_voice_anchors()
        thread.assert_not_called()
        self.assertTrue(any("Nenhuma âncora desatualizada" in str(m)
                            for m in app.logs))

    def test_arranca_com_as_personagens_desatualizadas(self):
        characters = {
            "casey": {"description": "Voz nova",
                      "ref_audio": "anchor_casey_deadbeef.wav"},
            "narrator": {"description": "Voz", "ref_audio": None},
        }
        app, _tts = _character(characters)
        with mock.patch("ui.app.threading.Thread") as thread:
            app.regenerate_voice_anchors()

        thread.assert_called_once()
        self.assertEqual(thread.call_args.kwargs["args"], (["casey"],))
        self.assertIn(("voices", False), app._set_actions)
        self.assertIn(("stop", True), app._set_actions)
        self.assertTrue(app._voices_active)


if __name__ == "__main__":
    unittest.main()
