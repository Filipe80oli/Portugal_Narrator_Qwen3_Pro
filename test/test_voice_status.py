# test/test_voice_status.py
# ─── Estado da voz no painel de personagens ──────────────────────────────────
#
# O painel mostra, por personagem: âncora pronta, obsoleta, por criar, em falta
# ou voz escolhida — e o motor que a vai sintetizar. Antes, isto só aparecia no
# registo durante a geração, ou seja, já depois de o problema existir.
#
# Cada motor responde por si (`voice_status`): o Qwen3 fala de âncoras, o XTTS
# de âncoras que só clona e o Kokoro de vozes do catálogo. O controlador junta
# o motor ativo e monta o texto do chip usado pelas duas GUIs.

import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import soundfile as sf

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

try:
    from PyQt6.QtWidgets import QApplication, QLineEdit
except ImportError:  # pragma: no cover - ambiente sem GUI
    QApplication = None
    QLineEdit = None

try:
    import customtkinter as ctk
    from ui.app import AudiobookApp, AudiobookController
except Exception:  # pragma: no cover - ambiente sem GUI
    ctk = None


if ctk is not None:
    class _PainelFalso(AudiobookController):
        """Suporte de atributos do painel Tk, sem abrir a janela da aplicação."""

        def __init__(self, tts):
            self.characters = {}
            self.tts = tts
            self.char_widgets = {}
            self.char_group_headers = {}
            self.log = lambda *a, **k: None

        ui_read_character_values = AudiobookApp.ui_read_character_values
        set_character_reference = lambda self, cid, path: path
        preview_character = lambda self, cid: None

from config import settings
from tts import voice_bank
from tts.engine import TTSEngine, anchor_description_hash
from tts.engines import (
    ENGINE_IDS, ENGINE_KOKORO, ENGINE_QWEN, ENGINE_XTTS, VOICE_STATE_ORDER,
    engine_label, engine_short, voice_state_rank,
)
from tts.kokoro_engine import KokoroEngine
from tts.xtts_engine import XTTSEngine

DESC = "Voz feminina, adulta, português de Portugal."


def _write_wav(path: Path, seconds: float = 1.0, freq: float = 180.0) -> Path:
    sr = 24000
    t = np.linspace(0, seconds, int(sr * seconds), endpoint=False)
    wave = (0.05 * np.sin(2 * np.pi * freq * t)).astype("float32")
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), wave, sr)
    return path


def _controller(tts):
    """Controlador sem GUI: só o que `voice_status_for` usa."""
    from ui.app import AudiobookController

    app = AudiobookController.__new__(AudiobookController)
    app.tts = tts
    return app


class TestEngineShortLabels(unittest.TestCase):
    def test_etiquetas_curtas_existem_para_todos_os_motores(self):
        for engine_id in ENGINE_IDS:
            self.assertTrue(engine_short(engine_id), engine_id)

    def test_etiquetas_curtas_sao_distintas(self):
        labels = [engine_short(e) for e in ENGINE_IDS]
        self.assertEqual(len(labels), len(set(labels)))

    def test_motor_desconhecido_cai_para_o_de_omissao(self):
        self.assertEqual(engine_short("motor-que-nao-existe"),
                         engine_short(ENGINE_QWEN))

    def test_etiqueta_curta_e_um_bocado_da_longa(self):
        """O chip é lido de relance: não pode dizer outra voz que não a ativa."""
        for engine_id in ENGINE_IDS:
            self.assertIn(engine_short(engine_id).lower(),
                          engine_label(engine_id).lower())


class TestQwenVoiceStatus(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.engine = TTSEngine(temp_dir=Path(self.tmp.name),
                                log_fn=lambda _m: None)

    def test_sem_ancora_esta_por_criar(self):
        status = self.engine.voice_status("casey", {"description": DESC})
        self.assertEqual(status["state"], "por_criar")
        self.assertIn("por criar", status["label"])
        self.assertIn("Regerar Âncoras", status["detail"])

    def test_ancora_da_descricao_atual_esta_pronta(self):
        anchor = _write_wav(self.engine._anchor_path("casey", DESC))
        cdata = {"description": DESC, "ref_audio": str(anchor)}

        status = self.engine.voice_status("casey", cdata)

        self.assertEqual(status["state"], "pronta")
        self.assertIn("âncora pronta", status["label"])
        self.assertIn(anchor.name, status["detail"])

    def test_ancora_de_outra_descricao_esta_obsoleta(self):
        old = _write_wav(self.engine._anchor_path(
            "casey", "Voz neutra, sotaque não especificado."
        ))
        cdata = {"description": DESC, "ref_audio": str(old)}

        status = self.engine.voice_status("casey", cdata)

        self.assertEqual(status["state"], "obsoleta")
        self.assertIn("obsoleta", status["label"])
        self.assertIn("Regerar Âncoras", status["detail"])

    def test_referencia_apagada_do_disco_fica_em_falta(self):
        missing = self.engine._cache_dir / (
            f"anchor_casey_{anchor_description_hash(DESC)}.wav"
        )
        cdata = {"description": DESC, "ref_audio": str(missing)}

        status = self.engine.voice_status("casey", cdata)

        self.assertEqual(status["state"], "em_falta")
        self.assertIn("em falta", status["label"])
        self.assertIn(missing.name, status["detail"])

    def test_wav_do_utilizador_fica_escolhida(self):
        wav = _write_wav(Path(self.tmp.name) / "voz_do_utilizador.wav")
        cdata = {"description": DESC, "ref_audio": str(wav)}

        status = self.engine.voice_status("casey", cdata)

        self.assertEqual(status["state"], "escolhida")
        self.assertIn("voz escolhida", status["label"])
        self.assertIn("WAV do utilizador", status["detail"])

    def test_estado_aguenta_dados_invalidos(self):
        self.assertEqual(self.engine.voice_status("casey", None)["state"],
                         "por_criar")
        self.assertEqual(self.engine.voice_status("casey", {})["state"],
                         "por_criar")


class TestXtssVoiceStatus(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.engine = XTTSEngine(temp_dir=self.root, log_fn=lambda _m: None)
        # Sem isto, o motor veria as âncoras reais do projeto (TEMP_DIR/VOICES_DIR).
        patcher = mock.patch.object(XTTSEngine, "_anchor_roots",
                                    lambda _self: [self.root])
        patcher.start()
        self.addCleanup(patcher.stop)
        # Banco de vozes vazio: o XTTS clona vozes do banco, e o banco real do
        # projeto daria voz a esta personagem mesmo sem âncoras nenhumas.
        banco = mock.patch.object(settings, "VOICE_BANK_DIR", self.root / "banco")
        banco.start()
        self.addCleanup(banco.stop)
        self.addCleanup(voice_bank.vozes, True)

    def test_sem_ancoras_no_disco_esta_por_criar(self):
        # Sem referência PT-PT instalada: não há vozes nenhumas para clonar.
        with mock.patch.object(settings, "TTS_PT_REFERENCE", False):
            status = self.engine.voice_status("casey", {"description": DESC})
        self.assertEqual(status["state"], "por_criar")
        self.assertIn("não as gera", status["detail"])

    def test_referencia_pt_pt_da_voz_sem_ancoras(self):
        """Com referência instalada o XTTS tem voz, mesmo sem âncoras."""
        referencia = self.root / "referencia.wav"
        sf.write(str(referencia), np.zeros(24000 * 9, dtype="float32"), 24000)
        with mock.patch.multiple(
            settings, TTS_PT_REFERENCE=True, PT_PT_REFERENCE_WAV=referencia
        ):
            status = self.engine.voice_status("casey", {"description": DESC})
        self.assertEqual(status["state"], "pronta")
        self.assertIn("PT-PT", status["label"])

    def test_sem_ancora_propria_usa_a_do_narrador(self):
        _write_wav(self.root / "anchor_narrator.wav")

        # Sem referência PT-PT: a ordem de recurso é a âncora do narrador.
        with mock.patch.object(settings, "TTS_PT_REFERENCE", False):
            status = self.engine.voice_status("casey", {"description": DESC})

        self.assertEqual(status["state"], "narrador")
        self.assertIn("narrador", status["label"])

    def test_ancora_propria_esta_pronta(self):
        own = _write_wav(self.root / "anchor_casey.wav")
        _write_wav(self.root / "anchor_narrator.wav")

        status = self.engine.voice_status("casey", {"description": DESC})

        self.assertEqual(status["state"], "pronta")
        self.assertIn(own.name, status["detail"])


class TestKokoroVoiceStatus(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.engine = KokoroEngine(temp_dir=Path(self.tmp.name),
                                   log_fn=lambda _m: None)

    def test_voz_do_catalogo_aparece_no_estado(self):
        status = self.engine.voice_status("narrator", {"description": DESC})
        self.assertEqual(status["state"], "catalogo")
        self.assertIn("pm_alex", status["label"])
        self.assertIn("catálogo", status["detail"])

    def test_genero_da_descricao_escolhe_a_voz(self):
        female = self.engine.voice_status("mara", {"description": DESC})
        male = self.engine.voice_status(
            "joao", {"description": "Voz masculina, adulta."}
        )
        self.assertIn("pf_dora", female["label"])
        self.assertIn("pm_santa", male["label"])

    def test_voz_explicita_ganha_a_descricao(self):
        status = self.engine.voice_status(
            "mara", {"description": DESC, "tts_voice": "pf_dora"},
        )
        self.assertIn("pf_dora", status["label"])


class TestControllerVoiceStatus(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.engine = TTSEngine(temp_dir=Path(self.tmp.name),
                                log_fn=lambda _m: None)

    def test_chip_junta_estado_e_motor(self):
        app = _controller(self.engine)

        status = app.voice_status_for("casey", {"description": DESC})

        self.assertEqual(status["engine"], ENGINE_QWEN)
        self.assertEqual(status["text"], "🌱 por criar · Qwen3")

    def test_motor_sem_voice_status_nao_rebenta(self):
        class MotorMudo:
            engine_id = "qwen3"
            cache_tag = "qwen3"

        app = _controller(MotorMudo())

        status = app.voice_status_for("casey", {"description": DESC})

        self.assertEqual(status["state"], "desconhecido")
        self.assertEqual(status["text"], "")
        self.assertIn("não reporta", status["detail"])

    def test_voice_status_que_falha_nao_parte_o_painel(self):
        class MotorAvariado:
            engine_id = ENGINE_XTTS
            cache_tag = "xtts"

            def voice_status(self, cid, cdata):
                raise RuntimeError("sem âncoras")

        app = _controller(MotorAvariado())

        with self.assertLogs("ui.app", level="WARNING"):
            status = app.voice_status_for("casey", {"description": DESC})

        self.assertEqual(status["state"], "desconhecido")

    def test_estado_do_kokoro_tambem_mostra_o_motor(self):
        app = _controller(KokoroEngine(temp_dir=Path(self.tmp.name),
                                       log_fn=lambda _m: None))

        status = app.voice_status_for("casey", {"description": DESC})

        self.assertEqual(status["engine"], ENGINE_KOKORO)
        self.assertTrue(status["text"].endswith(" · Kokoro"))


class TestVoiceStatusOrdering(unittest.TestCase):
    """O elenco é ordenado e agrupado pelo estado da voz."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.engine = TTSEngine(temp_dir=Path(self.tmp.name),
                                log_fn=lambda _m: None)

    def _app(self, personagens: dict):
        app = _controller(self.engine)
        app.characters = personagens
        return app

    def _personagem(self, cid: str, description: str = DESC,
                    ancora_de: str | None = None,
                    em_falta: bool = False) -> dict:
        """Personagem com âncora real (da descrição pedida), ou sem âncora."""
        cdata = {"name": cid, "description": description}
        if ancora_de:
            anchor = _write_wav(self.engine._anchor_path(cid, ancora_de))
            cdata["ref_audio"] = str(anchor)
        elif em_falta:
            cdata["ref_audio"] = str(
                self.engine._cache_dir / f"anchor_{cid}_deadbeef.wav"
            )
        return cdata

    def test_problemas_ficam_antes_das_vozes_prontas(self):
        app = self._app({
            "pronta_1": self._personagem("pronta_1", ancora_de=DESC),
            "velha": self._personagem("velha", ancora_de="Voz antiga."),
            "sem_ficheiro": self._personagem("sem_ficheiro", em_falta=True),
            "nova_voz": self._personagem("nova_voz"),
            "pronta_2": self._personagem("pronta_2", ancora_de=DESC),
        })

        rows = app.characters_by_voice_status()

        self.assertEqual([cid for cid, _c, _s in rows], [
            "velha", "sem_ficheiro", "nova_voz", "pronta_1", "pronta_2",
        ])
        self.assertEqual([s["state"] for _c, _d, s in rows], [
            "obsoleta", "em_falta", "por_criar", "pronta", "pronta",
        ])

    def test_dentro_do_mesmo_estado_mantem_a_ordem_do_livro(self):
        """Empatar no estado não pode baralhar a ordem de aparecimento."""
        app = self._app({cid: self._personagem(cid)
                         for cid in ("mara", "joao", "ana")})

        rows = app.characters_by_voice_status()

        self.assertEqual([cid for cid, _c, _s in rows], ["mara", "joao", "ana"])

    def test_todas_prontas_fica_igual_a_ordem_da_analise(self):
        """Depois de gerar, o painel não pode parecer reordenado."""
        original = ("narrator", "casey", "mitch")
        app = self._app({cid: self._personagem(cid, ancora_de=DESC)
                         for cid in original})

        rows = app.characters_by_voice_status()

        self.assertEqual([cid for cid, _c, _s in rows], list(original))

    def test_voz_escolhida_pelo_utilizador_nao_e_tratada_como_problema(self):
        wav = _write_wav(Path(self.tmp.name) / "voz_do_utilizador.wav")
        app = self._app({
            "com_wav": {"description": DESC, "ref_audio": str(wav)},
            "por_criar": self._personagem("por_criar"),
        })

        rows = app.characters_by_voice_status()

        self.assertEqual([s["state"] for _c, _d, s in rows],
                         ["por_criar", "escolhida"])

    def test_estado_desconhecido_fica_antes_das_prontas(self):
        class MotorParcial:
            engine_id = ENGINE_QWEN
            cache_tag = "qwen3"

            def voice_status(self, cid, cdata):
                if cid == "mudo":
                    return {"state": "desconhecido", "label": "", "detail": ""}
                return {"state": "pronta", "label": "✅ âncora pronta",
                        "color": "#2ecc71", "detail": ""}

        app = _controller(MotorParcial())
        app.characters = {"pronta": {"description": DESC},
                          "mudo": {"description": DESC}}

        rows = app.characters_by_voice_status()

        self.assertEqual([cid for cid, _c, _s in rows], ["mudo", "pronta"])

    def test_estado_novo_de_um_motor_fica_depois_dos_conhecidos(self):
        self.assertLess(voice_state_rank("obsoleta"), voice_state_rank("pronta"))
        self.assertLess(voice_state_rank("pronta"),
                        voice_state_rank("estado-novo-de-um-motor"))

    def test_ordem_de_gravidade_e_a_declarada(self):
        gravidade = [voice_state_rank(s) for s in VOICE_STATE_ORDER]
        self.assertEqual(gravidade, sorted(gravidade))

    def test_cabecalho_do_grupo_conta_as_vozes(self):
        app = self._app({cid: self._personagem(cid)
                         for cid in ("a", "b")})

        rows = app.characters_by_voice_status()

        self.assertEqual(app.voice_group_header(rows[0][2], 2),
                         "🌱 por criar — 2")


# Marcadores usados nas descrições dos testes para pedir um estado sem GPU.
# O grupo de cada personagem é escolhido pelo estado que o motor devolve.
_MARCADORES_ESTADO = (
    ("[obsoleta]", "obsoleta", "🔁 obsoleta", "#e67e22", "gerada para outra descrição"),
    ("[em_falta]", "em_falta", "⚠️ ficheiro em falta", "#e74c3c", "desapareceu do disco"),
    ("[por_criar]", "por_criar", "🌱 por criar", "#f39c12", "a criar na geração"),
)


def _stub_status(description: str) -> dict:
    """Estado de voz que o motor de teste devolve para uma descrição."""
    desc = str(description or "")
    for marcador, state, label, color, detail in _MARCADORES_ESTADO:
        if marcador in desc:
            return {"state": state, "label": label, "color": color,
                    "detail": detail}
    if "Nova" in desc:
        return {"state": "obsoleta", "label": "🔁 obsoleta",
                "color": "#e67e22", "detail": "gerada para outra descrição"}
    return {"state": "pronta", "label": "✅ âncora pronta",
            "color": "#2ecc71", "detail": "âncora do disco"}


class _StubEngine:
    """Motor sem GPU: só devolve o chip conforme a descrição recebida."""

    engine_id = ENGINE_QWEN
    cache_tag = "qwen3"

    def voice_status(self, cid, cdata):
        return _stub_status(str((cdata or {}).get("description") or ""))


@unittest.skipIf(QApplication is None, "PyQt6 não instalado")
class TestQtPanelWiring(unittest.TestCase):
    """O chip no painel Qt mostra o estado e reage à edição da descrição."""

    @classmethod
    def setUpClass(cls):
        from ui.qt_app import QtAudiobookWindow

        cls.app = QApplication.instance() or QApplication([])
        with mock.patch.object(QtAudiobookWindow, "_post_init", lambda _self: None):
            cls.win = QtAudiobookWindow()
        cls.win.tts = _StubEngine()

    @classmethod
    def tearDownClass(cls):
        cls.win.close()
        cls.app.processEvents()

    def setUp(self):
        # Estado misturado, de propósito fora de ordem: o painel é que ordena.
        self.win.characters = {
            "casey": {"name": "Casey", "description": DESC,
                      "voice_mode": "design"},
            "velha": {"name": "Velha", "description": "[obsoleta] Voz antiga.",
                      "voice_mode": "design"},
            "sem_ficheiro": {"name": "Sem ficheiro",
                             "description": "[em_falta] Voz masculina.",
                             "voice_mode": "design"},
            "nova_voz": {"name": "Nova", "description": "[por_criar] Voz neutra.",
                         "voice_mode": "design"},
            "pronta_2": {"name": "Dois", "description": DESC,
                         "voice_mode": "design"},
        }
        self.win.ui_render_characters()
        self.app.processEvents()

    def _chip(self):
        return self.win._char_rows["casey"]["voice"]

    def _sequencia_do_painel(self) -> list[tuple[str, str]]:
        """O que está no painel, pela ordem em que aparece: grupos e linhas."""
        sequencia = []
        for i in range(self.win.char_layout.count()):
            widget = self.win.char_layout.itemAt(i).widget()
            if widget is None:
                continue
            if widget.objectName() == "charGroupHeader":
                sequencia.append(("grupo", widget.text()))
                continue
            nome = widget.findChild(QLineEdit)
            sequencia.append(("linha", nome.text() if nome is not None else "?"))
        return sequencia

    def _edit_desc(self, text: str):
        """Edição do utilizador: o campo passa a ter o texto novo."""
        self.win._char_rows["casey"]["desc"].setText(text)
        self.win._on_char_desc_edited("casey", text)

    def test_chip_mostra_estado_e_motor(self):
        self.assertEqual(self._chip().text(), "✅ âncora pronta · Qwen3")
        self.assertEqual(self._chip().toolTip(), "âncora do disco")

    def test_editar_a_descricao_atualiza_o_chip(self):
        self._edit_desc("Nova descrição de voz")

        self.assertEqual(self.win.characters["casey"]["description"],
                         "Nova descrição de voz")
        self.assertEqual(self._chip().text(), "🔁 obsoleta · Qwen3")
        self.assertEqual(self._chip().toolTip(), "gerada para outra descrição")

    def test_renderizar_de_novo_nao_perde_a_descricao_editada(self):
        self._edit_desc("Nova descrição de voz")
        self.win.ui_render_characters()

        self.assertEqual(self.win.characters["casey"]["description"],
                         "Nova descrição de voz")
        self.assertEqual(self._chip().text(), "🔁 obsoleta · Qwen3")

    def test_grupos_por_estado_e_problemas_no_topo(self):
        self.assertEqual(self._sequencia_do_painel(), [
            ("grupo", "🔁 obsoleta — 1"), ("linha", "Velha"),
            ("grupo", "⚠️ ficheiro em falta — 1"), ("linha", "Sem ficheiro"),
            ("grupo", "🌱 por criar — 1"), ("linha", "Nova"),
            ("grupo", "✅ âncora pronta — 2"), ("linha", "Casey"),
            ("linha", "Dois"),
        ])
        self.assertEqual(list(self.win._char_group_headers),
                         ["obsoleta", "em_falta", "por_criar", "pronta"])

    def test_elenco_novo_nao_herda_descricoes_das_linhas_antigas(self):
        """Carregar outro livro não pode trazer o texto do painel anterior.

        As linhas do elenco antigo continuam no painel até ao redesenho; se
        forem lidas depois de trocar o elenco, ids repetidos entre livros
        (narrator, casey…) escreviam descrições do livro errado.
        """
        self._edit_desc("Nova descrição de voz")
        self.win.characters = {
            "casey": {"name": "Casey do outro livro",
                      "description": "Voz do outro livro.",
                      "voice_mode": "design"},
        }

        self.win.ui_read_character_values()

        self.assertEqual(self.win.characters["casey"]["description"],
                         "Voz do outro livro.")
        self.assertEqual(self.win.characters["casey"]["name"],
                         "Casey do outro livro")

    def test_editar_a_descricao_nao_reordena_a_linha_a_escrever(self):
        """Enquanto se escreve, a linha não pode saltar de sítio."""
        antes = list(self.win._char_rows)

        self._edit_desc("Nova descrição de voz")

        self.assertEqual(list(self.win._char_rows), antes)


class TestTkPanelWiring(unittest.TestCase):
    """O painel Tk tem de reavaliar o chip quando a descrição é editada."""

    class _FakeLabel:
        def __init__(self):
            self.options = {}

        def winfo_exists(self):
            return True

        def configure(self, **kwargs):
            self.options.update(kwargs)

    class _FakeEntry:
        def __init__(self, value):
            self.value = value
            self.bound = {}

        def get(self):
            return self.value

        def bind(self, _event, _callback):
            pass

    class _FakeApp:
        def __init__(self, tts):
            self.tts = tts
            self.characters = {}

    def test_editar_a_descricao_marca_a_ancora_obsoleta(self):
        from ui.app import AudiobookController
        from ui.character_panel import _on_desc_edited

        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        engine = TTSEngine(temp_dir=Path(tmp.name), log_fn=lambda _m: None)
        old = _write_wav(engine._anchor_path("casey", "Voz neutra, antiga."))

        app = self._FakeApp(engine)
        app.voice_status_for = AudiobookController.voice_status_for.__get__(app)
        label = self._FakeLabel()
        app.characters["casey"] = {
            "description": "Voz neutra, antiga.",
            "ref_audio": str(old),
            "_desc_entry": self._FakeEntry(DESC),
            "_voice_status": label,
        }

        _on_desc_edited(app, "casey")

        self.assertEqual(app.characters["casey"]["description"], DESC)
        self.assertIn("obsoleta", label.options["text"])
        self.assertIn("Qwen3", label.options["text"])

    def test_sem_descricao_escrita_o_estado_fica_igual(self):
        from ui.app import AudiobookController
        from ui.character_panel import _on_desc_edited

        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        engine = TTSEngine(temp_dir=Path(tmp.name), log_fn=lambda _m: None)

        app = self._FakeApp(engine)
        app.voice_status_for = AudiobookController.voice_status_for.__get__(app)
        label = self._FakeLabel()
        app.characters["casey"] = {
            "description": DESC,
            "_desc_entry": self._FakeEntry("   "),
            "_voice_status": label,
        }

        _on_desc_edited(app, "casey")

        self.assertEqual(app.characters["casey"]["description"], DESC)
        self.assertEqual(label.options["text"], "🌱 por criar · Qwen3")


@unittest.skipIf(ctk is None, "customtkinter não instalado")
class TestTkPanelGrouping(unittest.TestCase):
    """O painel Tk desenha os grupos por estado e põe os problemas no topo."""

    @classmethod
    def setUpClass(cls):
        try:
            cls.root = ctk.CTk()
        except Exception as exc:  # pragma: no cover - sem display
            raise unittest.SkipTest(f"sem display para Tk: {exc}")
        cls.root.withdraw()

    @classmethod
    def tearDownClass(cls):
        cls.root.destroy()

    def _painel(self, personagens: dict):
        from ui.character_panel import display_characters

        app = _PainelFalso(_StubEngine())
        app.characters = personagens
        app.char_scroll = ctk.CTkScrollableFrame(self.root, height=230)
        app.char_placeholder = ctk.CTkLabel(self.root, text="…")
        display_characters(app)
        self.root.update_idletasks()
        return app

    def _personagens(self) -> dict:
        return {
            "casey": {"name": "Casey", "description": DESC},
            "velha": {"name": "Velha", "description": "[obsoleta] Voz antiga."},
            "sem_ficheiro": {"name": "Sem ficheiro",
                             "description": "[em_falta] Voz masculina."},
            "nova_voz": {"name": "Nova", "description": "[por_criar] Voz neutra."},
            "pronta_2": {"name": "Dois", "description": DESC},
        }

    def test_grupos_por_estado_e_problemas_no_topo(self):
        app = self._painel(self._personagens())

        self.assertEqual(list(app.char_widgets),
                         ["velha", "sem_ficheiro", "nova_voz", "casey", "pronta_2"])
        self.assertEqual(
            {state: header.cget("text")
             for state, header in app.char_group_headers.items()},
            {"obsoleta": "🔁 obsoleta — 1",
             "em_falta": "⚠️ ficheiro em falta — 1",
             "por_criar": "🌱 por criar — 1",
             "pronta": "✅ âncora pronta — 2"},
        )

    def test_editar_a_descricao_nao_reordena_o_painel(self):
        """Enquanto se escreve, a linha não pode saltar de sítio."""
        from ui.character_panel import _on_desc_edited

        app = self._painel(self._personagens())
        antes = list(app.char_widgets)
        entry = app.characters["casey"]["_desc_entry"]
        entry.delete(0, "end")
        entry.insert(0, "Nova descrição de voz")

        _on_desc_edited(app, "casey")

        self.assertEqual(list(app.char_widgets), antes)
        self.assertIn("obsoleta",
                      app.characters["casey"]["_voice_status"].cget("text"))

    def test_renderizar_de_novo_escreve_a_descricao_editada(self):
        from ui.character_panel import display_characters

        app = self._painel(self._personagens())
        entry = app.characters["casey"]["_desc_entry"]
        entry.delete(0, "end")
        entry.insert(0, "Nova descrição de voz")

        display_characters(app)
        self.root.update_idletasks()

        self.assertEqual(app.characters["casey"]["description"],
                         "Nova descrição de voz")
        # Casey entra no grupo das obsoletas, à frente de quem já lá estava
        # (empate no estado mantém a ordem do elenco).
        self.assertEqual(list(app.char_widgets)[:2], ["casey", "velha"])
        self.assertEqual(app.char_group_headers["obsoleta"].cget("text"),
                         "🔁 obsoleta — 2")
        self.assertIn("obsoleta",
                      app.characters["casey"]["_voice_status"].cget("text"))


if __name__ == "__main__":
    unittest.main()
