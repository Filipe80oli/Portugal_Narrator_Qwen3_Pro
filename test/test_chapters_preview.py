# test/test_chapters_preview.py
# ─── Pré-visualização dos capítulos antes de exportar ───────────────────────
# A divisão tem de poder ser revista sem gastar GPU: sem timeline, os títulos
# são os do livro e os tempos são estimados a partir do texto; com uma
# timeline já exportada, os tempos são os reais. Os títulos corrigidos pelo
# utilizador ficam ao lado da análise e são aplicados por posição no M4B.

import json
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import soundfile as sf

from core.book_chapters import (
    apply_titles, estimate_chapter_marks, format_hms, read_chapter_titles,
    titles_path_for, write_chapter_titles,
)
from core.analysis_cache import compute_book_hash

CAPITULOS = "Capítulo 1\n\nO sol nasceu sobre a serra.\n\n" \
            "Capítulo 2\n\nEla atravessou a ponte sem olhar para trás.\n"


class TestEstimativa(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="preview_"))
        self.book = self.tmp / "livro.txt"
        self.book.write_text(CAPITULOS, encoding="utf-8")
        self.paragraphs = [p for p in CAPITULOS.split("\n\n") if p.strip()]
        self.segments = [{"text": text, "type": "narration"}
                         for text in self.paragraphs]

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_titulos_do_livro_com_tempos_estimados(self):
        chapters = estimate_chapter_marks(self.segments, str(self.book))

        self.assertEqual([c["title"] for c in chapters],
                         ["Capítulo 1", "Capítulo 2"])
        self.assertEqual(chapters[0]["start"], 0.0)
        self.assertGreater(chapters[1]["start"], 0.0)
        self.assertLess(chapters[1]["start"], chapters[1]["end"])
        # Contíguos e a fechar no total estimado (cada segmento tem um mínimo
        # de 1 s, para um título curto não valer zero).
        self.assertEqual(chapters[0]["end"], chapters[1]["start"])
        total = sum(max(1.0, len(p) / 17.0) for p in self.paragraphs)
        self.assertAlmostEqual(chapters[-1]["end"], total, delta=0.01)

    def test_velocidade_encurta_a_estimativa(self):
        normal = estimate_chapter_marks(self.segments, str(self.book))
        rapido = estimate_chapter_marks(self.segments, str(self.book), speed=2.0)

        total = sum(max(1.0, len(p) / 34.0) for p in self.paragraphs)
        self.assertAlmostEqual(rapido[-1]["end"], total, delta=0.01)
        self.assertLess(rapido[-1]["end"], normal[-1]["end"])

    def test_etiquetas_dialogue_tag_nao_somam_duracao(self):
        segments = [
            {"text": "Capítulo 1", "type": "narration"},
            {"text": "Boa tarde.", "type": "dialogue"},
            {"text": "disse Inês, muito baixinho.", "type": "dialogue_tag"},
            {"text": "Capítulo 2", "type": "narration"},
            {"text": "Até amanhã.", "type": "dialogue"},
        ]
        chapters = estimate_chapter_marks(segments, "")

        self.assertEqual([c["title"] for c in chapters],
                         ["Capítulo 1", "Capítulo 2"])
        esperado_cap2 = sum(
            max(1.0, len(s["text"]) / 17.0) for s in segments[:3]
            if s["type"] != "dialogue_tag"
        )
        self.assertAlmostEqual(chapters[1]["start"], esperado_cap2, delta=0.01)
        esperado_total = sum(
            max(1.0, len(s["text"]) / 17.0) for s in segments
            if s["type"] != "dialogue_tag"
        )
        self.assertAlmostEqual(chapters[-1]["end"], esperado_total, delta=0.01)

    def test_etiquetas_ignoradas_com_indice_do_livro(self):
        segments = [
            {"text": "Capítulo 1", "type": "narration"},
            {"text": "O sol nasceu sobre a serra.", "type": "narration"},
            {"text": "disse o narrador, baixinho.", "type": "dialogue_tag"},
            {"text": "Capítulo 2", "type": "narration"},
            {"text": "Ela atravessou a ponte sem olhar para trás.",
             "type": "narration"},
        ]
        chapters = estimate_chapter_marks(segments, str(self.book))

        self.assertEqual([c["title"] for c in chapters],
                         ["Capítulo 1", "Capítulo 2"])
        esperado_cap2 = sum(
            max(1.0, len(s["text"]) / 17.0) for s in segments[:3]
            if s["type"] != "dialogue_tag"
        )
        self.assertAlmostEqual(chapters[1]["start"], esperado_cap2, delta=0.01)

    def test_sem_livro_usa_cabecalhos_narrados(self):
        chapters = estimate_chapter_marks(self.segments, "")

        self.assertEqual([c["title"] for c in chapters],
                         ["Capítulo 1", "Capítulo 2"])
        self.assertEqual(chapters[0]["start"], 0.0)

    def test_sem_cabecalhos_nao_inventa_capitulos(self):
        segments = [{"text": p, "type": "narration"}
                    for p in ("Um dia normal.", "Outro dia igual.")]
        self.assertEqual(estimate_chapter_marks(segments, ""), [])

    def test_formatacao_de_tempos(self):
        self.assertEqual(format_hms(0), "0:00")
        self.assertEqual(format_hms(75), "1:15")
        self.assertEqual(format_hms(3725), "1:02:05")
        self.assertEqual(format_hms("lixo"), "0:00")


class TestTitulosCorrigidos(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="titulos_"))

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_aplicar_por_posicao(self):
        chapters = [{"title": "Um", "start": 0.0, "end": 4.0},
                    {"title": "Dois", "start": 4.0, "end": 8.0}]
        result = apply_titles(chapters, ["  Prólogo ", "Parte  Um"])

        self.assertEqual([c["title"] for c in result], ["Prólogo", "Parte Um"])
        self.assertEqual([c["start"] for c in result], [0.0, 4.0])
        # A lista original não é alterada (o cálculo continua reutilizável).
        self.assertEqual(chapters[0]["title"], "Um")

    def test_lista_incompativel_e_ignorada(self):
        chapters = [{"title": "Um", "start": 0.0, "end": 4.0},
                    {"title": "Dois", "start": 4.0, "end": 8.0}]
        self.assertEqual(apply_titles(chapters, ["Só um"]), chapters)
        self.assertEqual(apply_titles(chapters, ["A", ""]), chapters)
        self.assertEqual(apply_titles([], ["A"]), [])

    def test_caminho_ao_lado_da_analise(self):
        path = titles_path_for("analyses/Livro - Autor.analysis.json")
        self.assertEqual(path.name, "Livro - Autor.chapters.json")
        self.assertEqual(path.parent.name, "analyses")
        self.assertIsNone(titles_path_for(""))

    def test_ida_e_volta(self):
        path = self.tmp / "analyses" / "Livro.chapters.json"
        self.assertTrue(write_chapter_titles(path, ["Um", "Dois"]))
        self.assertEqual(read_chapter_titles(path), ["Um", "Dois"])
        self.assertEqual(json.loads(path.read_text(encoding="utf-8")),
                         {"titles": ["Um", "Dois"]})

    def test_ficheiro_ilegivel_ou_vazio(self):
        self.assertEqual(read_chapter_titles(self.tmp / "nao_existe.json"), [])
        broken = self.tmp / "quebrado.json"
        broken.write_text("{", encoding="utf-8")
        self.assertEqual(read_chapter_titles(broken), [])
        self.assertFalse(write_chapter_titles(self.tmp / "x.json", []))
        self.assertFalse(write_chapter_titles(None, ["A"]))


class TestControlador(unittest.TestCase):
    """`preview_chapters` e `save_chapter_titles` no controlador real."""

    def setUp(self):
        from ui import app as app_mod
        from ui.app import AudiobookController

        self.app_mod = app_mod
        self.tmp = Path(tempfile.mkdtemp(prefix="preview_ui_"))
        self.book = self.tmp / "livro.txt"
        self.book.write_text(CAPITULOS, encoding="utf-8")
        self.paragraphs = [p for p in CAPITULOS.split("\n\n") if p.strip()]
        self.segments = [{"text": text, "type": "narration"}
                         for text in self.paragraphs]
        self.timeline = {
            "book_hash": compute_book_hash(self.book.read_text(encoding="utf-8")),
            "total_seconds": 12.0,
            "segments": [
                {"index": index, "start": index * 4.0, "end": (index + 1) * 4.0}
                for index in range(len(self.segments))
            ],
        }

        app = AudiobookController.__new__(AudiobookController)
        app.segments = self.segments
        app.file_path = str(self.book)
        app.raw_text = self.book.read_text(encoding="utf-8")
        app.current_analysis_file = str(self.tmp / "analyses" / "Livro.analysis.json")
        app.messages = []
        app.log = app.messages.append
        app.ui_get_speed = lambda: 1.0
        app.warnings = []
        app.ui_show_warning = lambda title, message: app.warnings.append(
            (title, message)
        )
        app.shown = []
        app.ui_show_chapters = lambda chapters, exact: app.shown.append(
            (chapters, exact)
        )
        self.app = app

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _save_timeline(self):
        patched = self.tmp / "output"
        patched.mkdir(exist_ok=True)
        path = patched / "Livro.cinema.json"
        path.write_text(json.dumps(self.timeline), encoding="utf-8")
        return patched

    def test_timeline_guardada_da_tempos_exatos(self):
        output = self._save_timeline()
        with mock.patch.object(self.app_mod, "OUTPUT_DIR", output):
            chapters, exact = self.app.preview_chapters()

        self.assertTrue(exact)
        self.assertEqual([c["title"] for c in chapters],
                         ["Capítulo 1", "Capítulo 2"])
        # O capítulo começa quando o cabeçalho é narrado: o segundo está no
        # segmento 2 (0 s e 8 s nesta timeline), não no parágrafo seguinte.
        self.assertEqual([c["start"] for c in chapters], [0.0, 8.0])

    def test_sem_timeline_estima(self):
        output = self.tmp / "output"
        output.mkdir()
        with mock.patch.object(self.app_mod, "OUTPUT_DIR", output):
            chapters, exact = self.app.preview_chapters()

        self.assertFalse(exact)
        self.assertEqual([c["title"] for c in chapters],
                         ["Capítulo 1", "Capítulo 2"])
        self.assertGreater(chapters[1]["start"], 0.0)
        self.assertNotEqual(chapters[1]["start"], 4.0)

    def test_prefere_a_exportacao_mais_completa(self):
        output = self._save_timeline()
        ensaio = dict(self.timeline, total_seconds=5.0,
                      segments=[{"index": i, "start": float(i), "end": i + 1.0}
                                for i in range(len(self.segments))])
        (output / "Ensaio.cinema.json").write_text(
            json.dumps(ensaio), encoding="utf-8"
        )
        # O ensaio é mais recente: não pode ganhar ao livro completo.
        with mock.patch.object(self.app_mod, "OUTPUT_DIR", output):
            chapters, exact = self.app.preview_chapters()

        self.assertTrue(exact)
        self.assertEqual(chapters[-1]["end"], 12.0)

    def test_timeline_de_outro_livro_e_ignorada(self):
        output = self._save_timeline()
        self.timeline["book_hash"] = "outro-livro"
        (output / "Livro.cinema.json").write_text(
            json.dumps(self.timeline), encoding="utf-8"
        )
        with mock.patch.object(self.app_mod, "OUTPUT_DIR", output):
            _chapters, exact = self.app.preview_chapters()

        self.assertFalse(exact, "usou a timeline de outro livro")

    def test_show_chapters_sem_livro_avisa(self):
        self.app.segments = []
        self.app.show_chapters()

        self.assertTrue(self.app.warnings)
        self.assertFalse(self.app.shown)

    def test_show_chapters_abre_a_lista(self):
        output = self._save_timeline()
        with mock.patch.object(self.app_mod, "OUTPUT_DIR", output):
            self.app.show_chapters()

        self.assertEqual(len(self.app.shown), 1)
        _chapters, exact = self.app.shown[0]
        self.assertTrue(exact)

    def test_guardar_titulos_e_aplicar_na_exportacao(self):
        self.assertTrue(self.app.save_chapter_titles(["Prólogo", "Parte Dois"]))
        path = titles_path_for(self.app.current_analysis_file)
        self.assertTrue(path.is_file())
        self.assertEqual(read_chapter_titles(path), ["Prólogo", "Parte Dois"])
        self.assertEqual(self.app._chapter_titles_for_export(),
                         ["Prólogo", "Parte Dois"])

        sr = 24000
        voice = self.tmp / "voz.wav"
        sf.write(str(voice), np.zeros(int(12 * sr), dtype=np.float32), sr)
        output = self._save_timeline()
        from tts import exporter

        with mock.patch.object(exporter, "OUTPUT_DIR", output):
            ok = exporter.create_m4b(
                [str(voice)], "com_titulos", "Autor", "", lambda _m: None,
                timeline=self.timeline, segments=self.segments,
                book_file=str(self.book),
                chapter_titles=self.app._chapter_titles_for_export(),
            )
        self.assertTrue(ok)

        probe = subprocess.run(
            ["ffprobe", "-v", "error", "-show_chapters", "-of", "json",
             str(output / "com_titulos.m4b")],
            capture_output=True,
        )
        self.assertEqual(probe.returncode, 0, probe.stderr.decode())
        chapters = json.loads(probe.stdout.decode())["chapters"]
        self.assertEqual([c["tags"]["title"] for c in chapters],
                         ["Prólogo", "Parte Dois"])

    def test_lista_com_contagem_diferente_avisa_e_mantem_titulos(self):
        from tts import exporter

        sr = 24000
        voice = self.tmp / "voz.wav"
        sf.write(str(voice), np.zeros(int(12 * sr), dtype=np.float32), sr)
        output = self._save_timeline()
        messages = []
        with mock.patch.object(exporter, "OUTPUT_DIR", output):
            ok = exporter.create_m4b(
                [str(voice)], "contagem_errada", "Autor", "", messages.append,
                timeline=self.timeline, segments=self.segments,
                book_file=str(self.book), chapter_titles=["A", "B", "C"],
            )
        self.assertTrue(ok)
        self.assertTrue(
            any("Títulos corrigidos ignorados" in str(m) for m in messages),
            "não avisou que a lista foi ignorada",
        )

        probe = subprocess.run(
            ["ffprobe", "-v", "error", "-show_chapters", "-of", "json",
             str(output / "contagem_errada.m4b")],
            capture_output=True,
        )
        chapters = json.loads(probe.stdout.decode())["chapters"]
        self.assertEqual([c["tags"]["title"] for c in chapters],
                         ["Capítulo 1", "Capítulo 2"])

    def test_sem_analise_nao_guarda(self):
        self.app.current_analysis_file = None
        self.assertFalse(self.app.save_chapter_titles(["A"]))
        self.assertTrue(self.app.warnings)


if __name__ == "__main__":
    unittest.main(verbosity=2)
