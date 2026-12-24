# test/test_voices_load_path.py
# ─── Ao carregar uma análise, as vozes ficam PT-PT (e gravadas) ───────────────
#
# O utilizador carrega uma análise antiga com "sotaque não especificado",
# "sotaque americano padrão" e "Voz neutra, … (Jovem Boné)" e o elenco tem de
# sair normalizado — sem reanalisar o livro e sem editar à mão. O mesmo teste
# confirma que a normalização fica gravada na análise (com .json.bak), para não
# voltar a aparecer na próxima vez.

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

try:
    from PyQt6.QtWidgets import QApplication
except ImportError:  # pragma: no cover - ambiente sem GUI
    QApplication = None

from config import settings  # noqa: E402
from core.voice_profile import BR_ACCENT, PT_ACCENT  # noqa: E402
from tts import voice_bank  # noqa: E402

ANALYSIS = {
    "version": "1.0",
    "book_file": "",
    "book_hash": "hash-de-teste",
    "ollama_model": "gemma3:27b",
    "characters": {
        "narrator": {
            "name": "Narrador", "type": "narrator",
            "description": "Voz masculina madura, português de Portugal",
        },
        "jovem_bone": {
            "name": "Jovem Boné", "type": "personagem",
            "description": "Voz neutra, português de Portugal, tom neutro. (Jovem Boné)",
        },
        "mulher_do_balcao": {
            "name": "Mulher do Balcão", "type": "personagem",
            "description": "Voz neutra, português de Portugal, tom neutro. (Mulher do Balcão)",
        },
        "donley": {
            "name": "Charlie Donley", "type": "personagem",
            "description": "Voz masculina, idade madura, tom autoritário e político, sotaque não especificado.",
        },
        "tanner_hughes": {
            "name": "Tanner Hughes", "type": "personagem",
            "description": "Voz masculina, tom reflexivo, sotaque americano padrão.",
        },
        "ricardo": {
            "name": "Ricardo", "type": "personagem",
            "description": "Voz masculina, sotaque brasileiro, tom calmo.",
        },
    },
    "segments": [
        {"text": "— Olá. — disse ele.", "character_id": "donley",
         "emotion": "neutral", "type": "dialogue", "pace": 1.0, "pause_ms": 0},
    ],
    "aliases": {},
}


@unittest.skipIf(QApplication is None, "PyQt6 não instalado")
class TestLoadNormalizesVoices(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from ui.qt_app import QtAudiobookWindow

        cls.app = QApplication.instance() or QApplication([])
        with mock.patch.object(QtAudiobookWindow, "_post_init", lambda _self: None):
            cls.win = QtAudiobookWindow()

    @classmethod
    def tearDownClass(cls):
        cls.win.close()
        cls.app.processEvents()

    def _load(self, dados: dict | None = None) -> Path:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        analysis = Path(tmp.name) / "livro.analysis.json"
        analysis.write_text(
            json.dumps(dados or ANALYSIS, ensure_ascii=False), encoding="utf-8")
        self.win.file_path = ""
        self.win._load_analysis_data(str(analysis))
        return analysis

    def _banco(self) -> Path:
        import numpy as np
        import soundfile as sf

        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        banco = Path(tmp.name) / "banco"
        for pasta, nome, freq in (("adulto_f", "nova_f", 210.0),
                                  ("adulto_m", "nova_m", 120.0)):
            destino = banco / pasta
            destino.mkdir(parents=True, exist_ok=True)
            sr = 24000
            t = np.arange(sr * 2) / sr
            sf.write(str(destino / f"{nome}.wav"),
                     (0.2 * np.sin(2 * np.pi * freq * t)).astype("float32"),
                     sr)
        (banco / "indice.json").write_text(json.dumps({
            "versao": 1,
            "vozes": [
                {"id": "nova_f", "categoria": "adulto_f", "genero": "f",
                 "idade": 34, "wav": "adulto_f/nova_f.wav", "texto": "",
                 "f0_hz": 210.0, "duracao_s": 2.0},
                {"id": "nova_m", "categoria": "adulto_m", "genero": "m",
                 "idade": 45, "wav": "adulto_m/nova_m.wav", "texto": "",
                 "f0_hz": 120.0, "duracao_s": 2.0},
            ],
        }, ensure_ascii=False), encoding="utf-8")
        return banco

    def test_vozes_carregadas_ficam_pt_pt(self):
        self._load()
        characters = self.win.characters

        self.assertIn(PT_ACCENT, characters["donley"]["description"])
        self.assertNotIn("não especificado", characters["donley"]["description"])
        self.assertNotIn("(", characters["jovem_bone"]["description"])
        self.assertNotIn("Jovem Boné", characters["jovem_bone"]["description"])
        # Género inferível do nome/ID deixa de ficar "neutra"
        self.assertIn("feminina", characters["mulher_do_balcao"]["description"])
        self.assertIn(PT_ACCENT, characters["tanner_hughes"]["description"])
        self.assertIn(BR_ACCENT, characters["ricardo"]["description"])

    def test_normalizacao_fica_gravada_na_analise(self):
        analysis = self._load()
        saved = json.loads(analysis.read_text(encoding="utf-8"))
        self.assertNotIn("(", saved["characters"]["jovem_bone"]["description"])
        self.assertIn(PT_ACCENT, saved["characters"]["donley"]["description"])
        self.assertIn("voices_normalized_at", saved)
        self.assertTrue(analysis.with_suffix(".json.bak").exists())

    def test_segmentos_nao_sao_tocados(self):
        analysis = self._load()
        saved = json.loads(analysis.read_text(encoding="utf-8"))
        self.assertEqual(len(saved["segments"]), 1)
        self.assertEqual(saved["book_hash"], "hash-de-teste")

    def test_vozes_de_um_banco_antigo_sao_reatribuidas_ao_abrir(self):
        banco = self._banco()
        dados = json.loads(json.dumps(ANALYSIS))
        dados["characters"]["ana"] = {
            "name": "Ana", "type": "personagem",
            "description": "Voz feminina, adulta",
            "bank_voice": "mulher1", "bank_stamp": "antigo",
            "ref_audio": "temp/anchor_ana_antigo.wav", "ref_text": "x",
        }
        dados["characters"]["bruno"] = {
            "name": "Bruno", "type": "personagem",
            "description": "Voz masculina, adulta",
            "bank_voice": "homem1", "bank_voice_manual": True,
        }
        dados["characters"]["carla"] = {
            "name": "Carla", "type": "personagem",
            "description": "Voz feminina, adulta", "bank_voice": "nova_f",
        }

        with mock.patch.object(settings, "VOICE_BANK_DIR", banco):
            voice_bank.vozes(forcar=True)
            self.addCleanup(voice_bank.vozes, True)
            while not self.win._ui_queue.empty():
                self.win._ui_queue.get_nowait()
            analysis = self._load(dados)
            mensagens = []
            while not self.win._ui_queue.empty():
                tipo, payload = self.win._ui_queue.get_nowait()
                if tipo == "log":
                    mensagens.append(payload)

        chars = self.win.characters
        self.assertEqual(chars["ana"]["bank_voice"], "nova_f")
        self.assertEqual(chars["ana"]["bank_stamp"], "")
        self.assertEqual(chars["ana"]["ref_audio"], "")
        # A escolha manual órfã é reatribuída (e continua fixa); a voz válida
        # não é tocada.
        self.assertEqual(chars["bruno"]["bank_voice"], "nova_m")
        self.assertTrue(chars["bruno"]["bank_voice_manual"])
        self.assertEqual(chars["carla"]["bank_voice"], "nova_f")

        saved = json.loads(analysis.read_text(encoding="utf-8"))
        self.assertEqual(saved["characters"]["ana"]["bank_voice"], "nova_f")
        self.assertEqual(saved["characters"]["ana"]["ref_audio"], "")
        self.assertEqual(saved["characters"]["bruno"]["bank_voice"],
                         "nova_m")
        self.assertIn("banco anterior", saved.get("voices_note", ""))
        self.assertTrue(any("reatribuída" in m for m in mensagens))
        self.assertTrue(any("manual" in m for m in mensagens))

    def test_elenco_ja_normalizado_nao_revolve_o_ficheiro(self):
        analysis = self._load()
        before = analysis.stat().st_mtime_ns
        self.win._load_analysis_data(str(analysis))
        after = analysis.stat().st_mtime_ns
        self.assertEqual(before, after)


if __name__ == "__main__":
    unittest.main()
