# test/test_analysis_audit.py
# ─── Auditoria da análise (relatório mostrado na janela de log) ─────────────
# O botão "Auditar Análise" chama core.analysis_audit em segundo plano e
# escreve o texto no log. Estes testes fixam o contrato do relatório (secções,
# contagens, duplicados, órfãos) e o caminho controlador → log.

import json
import os
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from core import analysis_audit  # noqa: E402
from core.analysis_audit import (  # noqa: E402
    analysis_metrics, audit_analysis, audit_history_path, latest_analysis_path,
    load_audit_history, migrate_legacy_histories, record_audit_run,
    summarize_analysis, summarize_and_record,
)
from core.analysis_cache import compute_book_hash  # noqa: E402
from ui.app import AudiobookController  # noqa: E402


def _write_analysis(
    folder: Path, name: str, *, book_file: str = "", book_hash: str = ""
) -> Path:
    data = {
        "book_file": book_file,
        "book_hash": book_hash,
        "ollama_model": "modelo-teste",
        "created_at": "2026-01-01T00:00:00",
        "characters": {
            "narrator": {"name": "Narrador"},
            "ana": {"name": "Ana", "description": "voz feminina, jovem"},
            "bruno": {"name": "Bruno", "description": "voz masculina"},
            "clara": {"name": "Clara", "description": "voz feminina, jovem"},
            "jovem_bone": {"name": "Jovem Boné", "description": "rapaz do boné"},
            "jovem_bone_2": {"name": "Jovem Bone", "description": "rapaz do boné"},
            "mudo": {"name": "Mudo", "description": "homem calado"},
        },
        "aliases": {
            "ana": ["garota"],
            "clara": ["garota"],
            "jovem_bone": ["garoto do boné"],
            "jovem_bone_2": ["garoto do boné"],
        },
        "segments": [
            {"type": "narration", "text": "A manhã nascia.", "character_id": "narrator"},
            {"type": "dialogue", "text": "— Não sei nada.", "character_id": "ana"},
            {"type": "dialogue_tag", "text": "— disse ele, baixinho.", "character_id": "narrator"},
            {"type": "dialogue", "text": "— Eu sei.", "character_id": "bruno"},
            {"type": "dialogue", "text": "— Quem está aí?", "character_id": "narrator"},
            {"type": "dialogue", "text": "— Fui eu.", "character_id": "fantasma"},
            {"type": "dialogue", "text": "— Outra vez.", "character_id": "ana"},
        ],
    }
    path = folder / name
    path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    return path


class _TempDirs:
    """Temporários e histórico isolado para não escrever em analyses/."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self._history_patch = mock.patch.object(
            analysis_audit, "AUDIT_HISTORY_DIR", self.root / "audit_history"
        )
        self._history_patch.start()

    def tearDown(self):
        self._history_patch.stop()
        self.tmp.cleanup()


class TestAnalysisAuditReport(_TempDirs, unittest.TestCase):
    def setUp(self):
        super().setUp()
        self.book = self.root / "livro.txt"
        self.book.write_text(
            "A garota sorriu. O garoto do boné fugiu. A garota voltou.\n",
            encoding="utf-8",
        )
        self.analysis = _write_analysis(
            self.root, "livro.analysis.json", book_file=str(self.book)
        )

    def test_report_has_every_section_and_counts(self):
        code, report = audit_analysis(self.analysis, read_text=False)
        self.assertEqual(code, 0)
        for title in (
            "Falas por personagem",
            "Evolução do narrador",
            "Personagens sem falas",
            "Falas no narrador",
            "Termos partilhados",
            "Papéis na narração",
            "Tags de género em contradição",
            "IDs de segmentos fora do elenco",
            "Possíveis duplicados",
            "Personagens com nome descritivo",
        ):
            self.assertIn(title, report)

        # 5 falas: ana (2), bruno (1), narrador (1) e fantasma (1, ID órfão).
        self.assertRegex(report, r"Ana\s+2\s+40\.0%")
        self.assertRegex(report, r"Narrador\s+1\s+20\.0%\s+← ainda no narrador")
        self.assertIn("Personagens sem falas (4)", report)  # clara + 2 jovens + mudo
        self.assertIn("Tags de género em contradição (1)", report)
        self.assertIn("ana (— Não sei nada.) → «— disse ele, baixinho.»", report)
        self.assertIn("fantasma", report)
        self.assertIn("nome «jovem bone» → jovem_bone, jovem_bone_2", report)
        self.assertIn("garoto de bone", report)
        self.assertIn("AMBÍGUO → jovem_bone, jovem_bone_2", report)
        self.assertIn("Jovem Boné", report)

    def test_without_text_skips_book_rescan(self):
        _code, report = audit_analysis(self.analysis, read_text=False)
        self.assertNotIn("Referências por descrição no livro", report)

    def test_with_text_counts_epithet_references(self):
        code, report = audit_analysis(self.analysis, read_text=True, top=5)
        self.assertEqual(code, 0)
        self.assertIn("Referências por descrição no livro", report)
        self.assertIn("referências do tipo", report)
        # "garota" pertence a duas personagens e "garoto do boné" a duas:
        # o índice descarta ambos e as frases ficam listadas como não resolvidas.
        self.assertIn("Não resolvidas (top):", report)
        self.assertIn("a garota", report)
        self.assertIn("garoto do bon", report)

    def test_missing_book_does_not_break_report(self):
        analysis = _write_analysis(
            self.root, "sem_livro.analysis.json", book_file=str(self.root / "nada.txt")
        )
        code, report = audit_analysis(analysis, read_text=True)
        self.assertEqual(code, 0)
        self.assertIn("Referências por descrição no livro", report)
        self.assertIn("livro não encontrado", report)

    def test_missing_file_and_empty_folder_return_code_2(self):
        code, report = audit_analysis(self.root / "ausente.analysis.json")
        self.assertEqual(code, 2)
        self.assertIn("não encontrado", report)

        with mock.patch.object(analysis_audit, "ANALYSIS_DIR", self.root / "vazio"):
            code, report = audit_analysis(None)
        self.assertEqual(code, 2)
        self.assertIn("Nenhuma análise encontrada", report)

    def test_invalid_json_returns_code_2(self):
        broken = self.root / "estragada.analysis.json"
        broken.write_text("{ isto não é json", encoding="utf-8")
        code, report = audit_analysis(broken)
        self.assertEqual(code, 2)
        self.assertIn("ERRO ao ler", report)

    def test_latest_analysis_picks_newest_file(self):
        folder = self.root / "analyses"
        folder.mkdir()
        old = _write_analysis(folder, "antiga.analysis.json")
        new = _write_analysis(folder, "nova.analysis.json")
        os.utime(old, (1000, 1000))
        os.utime(new, (2000, 2000))
        with mock.patch.object(analysis_audit, "ANALYSIS_DIR", folder):
            self.assertEqual(latest_analysis_path(), new)


class _AuditHost(AudiobookController):
    """Controlador mínimo: só o estado que a auditoria usa."""

    def __init__(self, analysis_file: str):
        self._audit_active = False
        self.current_analysis_file = analysis_file
        self.characters = {}
        self.segments = []
        self.aliases = {}
        self.user_settings = {}
        self.model_name = "modelo-teste"
        self.ollama_base_url = "http://127.0.0.1:11434"
        self.file_path = ""
        self.raw_text = ""
        self._full_text_hash = ""
        self._production_mode = "novela"
        self.logs: list[str] = []
        self.actions: list[tuple[str, bool]] = []
        self.progress: list[tuple[float, str]] = []

    def log(self, text: str):
        self.logs.append(text)

    def set_progress(self, value, label=""):
        self.progress.append((value, label))

    def ui_set_action_enabled(self, action, enabled):
        self.actions.append((action, enabled))

    def ui_set_cache_metrics(self, text):
        pass

    def ui_get_model(self):
        return self.model_name

    def ui_after(self, ms, fn):
        fn()


class TestAuditButtonFlow(_TempDirs, unittest.TestCase):
    def setUp(self):
        super().setUp()
        self.analysis = _write_analysis(self.root, "livro.analysis.json")

    def test_button_runs_audit_and_writes_report_to_log(self):
        host = _AuditHost(str(self.analysis))
        with mock.patch.object(analysis_audit, "ANALYSIS_DIR", self.root):
            host.audit_analysis()

            deadline = time.time() + 5.0
            while host._audit_active and time.time() < deadline:
                time.sleep(0.01)

        self.assertFalse(host._audit_active)
        text = "\n".join(host.logs)
        self.assertIn("A auditar livro.analysis.json", text)
        self.assertIn("AUDITORIA DE ATRIBUIÇÃO DE FALAS", text)
        self.assertIn("✅ Auditoria concluída.", text)
        self.assertEqual(host.actions, [("audit", False), ("audit", True)])

    def test_without_any_analysis_logs_warning_and_does_not_start(self):
        host = _AuditHost("")
        with mock.patch.object(analysis_audit, "ANALYSIS_DIR", self.root / "vazio"):
            host.audit_analysis()
        self.assertFalse(host._audit_active)
        self.assertEqual(host.actions, [])
        self.assertIn("Nenhuma análise encontrada", "\n".join(host.logs))

    def test_second_click_while_running_is_ignored(self):
        host = _AuditHost(str(self.analysis))
        host._audit_active = True
        host.audit_analysis()
        self.assertEqual(host.actions, [])
        self.assertIn("Já há uma auditoria em curso", "\n".join(host.logs))

    def test_finished_analysis_logs_audit_summary_and_tracks_evolution(self):
        host = _AuditHost(str(self.analysis))
        host.file_path = str(self.root / "livro.txt")
        host.raw_text = "Conteúdo completo do livro."
        data = json.loads(self.analysis.read_text(encoding="utf-8"))
        host.characters = data["characters"]
        host.segments = data["segments"]
        host.aliases = data["aliases"]

        host._log_audit_summary()
        host._log_audit_summary()

        logs = "\n".join(host.logs)
        self.assertIn("Auditoria automática", logs)
        self.assertIn("5 falas", logs)
        self.assertIn("20.0% no narrador", logs)
        self.assertIn("1 duplicado", logs)
        self.assertIn("primeira análise registada", logs)
        self.assertIn("(= vs. anterior)", logs)
        self.assertIn("📈 Narrador: 20.0% → 20.0%", logs)
        self.assertEqual(
            len(load_audit_history(
                str(self.root / "livro.txt"), self.analysis,
                book_hash=compute_book_hash(host.raw_text),
            )),
            2,
        )

    def test_summary_failure_does_not_break_analysis(self):
        host = _AuditHost("")
        host.characters = {"narrator": {"name": "Narrador"}}
        host.segments = [{"type": "narration", "text": "Texto."}]
        with mock.patch("ui.app.summarize_and_record",
                        side_effect=RuntimeError("boom")):
            host._log_audit_summary()
        self.assertEqual(host.logs, [])

    def test_narrator_analysis_logs_summary_at_end(self):
        """Modo Narrador: o resumo é escrito quando a análise termina."""
        host = _AuditHost("")
        host._production_mode = "narrator"
        host.file_path = str(self.root / "livro.txt")
        host._full_text_hash = ""

        async def _ready(*_args, **_kwargs):
            return True

        with mock.patch("ui.settings_window.load_settings",
                        return_value={"test_mode": False}), \
                mock.patch("ui.app.extract_text", return_value="Um.\n\nDois."), \
                mock.patch("ui.app.save_analysis", return_value=str(self.analysis)), \
                mock.patch("core.ollama_utils.wait_for_model_async", _ready):
            import asyncio
            asyncio.run(host._analyze_book())

        logs = "\n".join(host.logs)
        self.assertIn("Análise guardada", logs)
        self.assertIn("Auditoria automática", logs)
        self.assertIn("sem falas atribuídas", logs)

    def test_failed_block_becomes_narration_for_review_and_saves(self):
        """Um bloco falhado não impede o livro: texto em narração, marcado."""
        import asyncio
        import threading

        host = _AuditHost("")
        host.file_path = str(self.root / "livro.txt")
        host._full_text_hash = ""
        host.ollama_url = "http://127.0.0.1:11434/api/generate"
        host._stop_event = threading.Event()

        async def _ready(*_args, **_kwargs):
            return True

        async def _failed_block(*_args, **_kwargs):
            return {"segments": [], "_failed": True, "_had_retry": True,
                    "_error": "JSON inválido"}

        texto = (
            "Capítulo 1\n\nBom dia para todos.\n\n"
            "Capítulo 2\n\nBoa noite para todos."
        )
        settings = {"test_mode": False, "max_block_size": 6000,
                    "ollama_batch_size": 1, "auto_revise": False,
                    "context_attribution": False}
        with mock.patch("ui.settings_window.load_settings",
                        return_value=settings), \
                mock.patch("ui.app.extract_text", return_value=texto), \
                mock.patch("core.ollama_utils.wait_for_model_async", _ready), \
                mock.patch("ui.app.load_phase1",
                           return_value={"narrator": {"name": "Narrador"}}), \
                mock.patch("ui.app.load_chapter", return_value=None), \
                mock.patch("ui.app.load_cache_history", return_value=[]), \
                mock.patch("ui.app.analyze_block", _failed_block), \
                mock.patch("ui.app.save_chapter") as save_chapter, \
                mock.patch("ui.app.save_analysis", return_value="") as save_analysis, \
                mock.patch.object(host, "_prune_incremental_cache"), \
                mock.patch.object(host, "_refresh_cache_metrics"), \
                mock.patch.object(host, "_log_audit_summary"), \
                mock.patch.object(host, "_display_characters"), \
                mock.patch.object(host, "_display_sound_events"):
            asyncio.run(host._analyze_book())

        save_chapter.assert_not_called()
        save_analysis.assert_called_once()
        segments = save_analysis.call_args.args[3]
        revisao = [seg for seg in segments if seg.get("needs_review")]
        self.assertTrue(revisao)
        for seg in revisao:
            self.assertEqual(seg.get("character_id"), "narrator")
            self.assertEqual(seg.get("type"), "narration")
        texto_revisao = " ".join(str(seg.get("text", "")) for seg in revisao)
        self.assertIn("Bom dia para todos.", texto_revisao)
        self.assertIn("Boa noite para todos.", texto_revisao)
        logs = "\n".join(host.logs)
        self.assertIn("marcado", logs.lower())
        self.assertIn("JSON inválido", logs)
        self.assertIn("NÃO fica em cache", logs)
        self.assertNotIn("A análise NÃO foi guardada", logs)

    def test_motor_em_baixo_para_a_analise_sem_texto_de_revisao(self):
        """Sem ligação ao motor: parar, não marcar todos os blocos."""
        import asyncio
        import threading

        host = _AuditHost("")
        host.file_path = str(self.root / "livro.txt")
        host._full_text_hash = ""
        host.ollama_url = "http://127.0.0.1:11434/api/generate"
        host._stop_event = threading.Event()

        async def _ready(*_args, **_kwargs):
            return True

        chamadas = []

        async def _unreachable(*args, **kwargs):
            chamadas.append(args)
            return {"segments": [], "_failed": True, "_had_retry": True,
                    "_unreachable": True, "_error": "sem ligação ao motor"}

        texto = (
            "Capítulo 1\n\nBom dia para todos.\n\n"
            "Capítulo 2\n\nBoa noite para todos."
        )
        settings = {"test_mode": False, "max_block_size": 6000,
                    "ollama_batch_size": 1, "auto_revise": False,
                    "context_attribution": False}
        with mock.patch("ui.settings_window.load_settings",
                        return_value=settings), \
                mock.patch("ui.app.extract_text", return_value=texto), \
                mock.patch("core.ollama_utils.wait_for_model_async", _ready), \
                mock.patch("ui.app.load_phase1",
                           return_value={"narrator": {"name": "Narrador"}}), \
                mock.patch("ui.app.load_chapter", return_value=None), \
                mock.patch("ui.app.load_cache_history", return_value=[]), \
                mock.patch("ui.app.analyze_block", _unreachable), \
                mock.patch("ui.app.save_chapter") as save_chapter, \
                mock.patch("ui.app.save_analysis") as save_analysis, \
                mock.patch("ui.app.llm_backend.backend_label",
                           return_value="Basalt"), \
                mock.patch.object(host, "_prune_incremental_cache"), \
                mock.patch.object(host, "_refresh_cache_metrics"), \
                mock.patch.object(host, "_log_audit_summary"), \
                mock.patch.object(host, "_display_characters"), \
                mock.patch.object(host, "_display_sound_events"):
            asyncio.run(host._analyze_book())

        self.assertEqual(len(chamadas), 1)
        save_chapter.assert_not_called()
        save_analysis.assert_not_called()
        logs = "\n".join(host.logs)
        self.assertIn("sem ligação ao motor", logs)
        self.assertIn("Basalt", logs)
        self.assertIn("análise interrompida", logs)
        self.assertNotIn("marcado para revisão", logs)
        self.assertTrue(host._stop_event.is_set())

    def test_fase1_sem_motor_nao_guarda_elenco_parcial_em_cache(self):
        import asyncio
        import threading
        from core import llm_backend

        host = _AuditHost("")
        host.file_path = str(self.root / "livro.txt")
        host._full_text_hash = ""
        host.ollama_url = "http://127.0.0.1:11434/api/generate"
        host._stop_event = threading.Event()

        async def _ready(*_args, **_kwargs):
            return True

        async def _sem_motor(*_args, **_kwargs):
            raise llm_backend.LLMUnreachableError("sem ligação ao motor")

        settings = {"test_mode": False, "max_block_size": 6000,
                    "ollama_batch_size": 1, "auto_revise": False,
                    "context_attribution": False}
        with mock.patch("ui.settings_window.load_settings",
                        return_value=settings), \
                mock.patch("ui.app.extract_text",
                           return_value="Bom dia para todos."), \
                mock.patch("core.ollama_utils.wait_for_model_async", _ready), \
                mock.patch("ui.app.load_phase1", return_value=None), \
                mock.patch("core.ollama_analyzer.discover_characters",
                           _sem_motor), \
                mock.patch("ui.app.load_chapter", return_value=None), \
                mock.patch("ui.app.load_cache_history", return_value=[]), \
                mock.patch("ui.app.save_phase1") as save_phase1, \
                mock.patch("ui.app.save_analysis") as save_analysis, \
                mock.patch("ui.app.llm_backend.backend_label",
                           return_value="Basalt"), \
                mock.patch.object(host, "_prune_incremental_cache"), \
                mock.patch.object(host, "_refresh_cache_metrics"), \
                mock.patch.object(host, "_log_audit_summary"):
            asyncio.run(host._analyze_book())

        self.assertTrue(host._stop_event.is_set())
        save_phase1.assert_not_called()
        save_analysis.assert_not_called()
        logs = "\n".join(host.logs)
        self.assertIn("Fase 1: sem ligação ao servidor Basalt", logs)
        self.assertIn("análise interrompida", logs)

    def test_capitulo_com_bloco_bom_e_bloco_falhado_nao_fica_em_cache(self):
        """O bloco bom fica na análise; o capítulo não vai para a cache."""
        import asyncio
        import threading

        host = _AuditHost("")
        host.file_path = str(self.root / "livro.txt")
        host._full_text_hash = ""
        host.ollama_url = "http://127.0.0.1:11434/api/generate"
        host._stop_event = threading.Event()

        async def _ready(*_args, **_kwargs):
            return True

        async def _block(_url, _model, block, *_args, **_kwargs):
            if "Bom dia" in block:
                return {"segments": [{
                    "text": block.strip(), "character_id": "narrator",
                    "emotion": "neutral", "type": "narration",
                    "pace": 1.0, "pause_ms": 0,
                }]}
            return {"segments": [], "_failed": True, "_had_retry": True}

        texto = ("Bom dia para todos. " * 3 + "\n\n"
                 + "Má notícia para todos. " * 3)
        settings = {"test_mode": False, "max_block_size": 60,
                    "ollama_batch_size": 1, "auto_revise": False,
                    "context_attribution": False}
        with mock.patch("ui.settings_window.load_settings",
                        return_value=settings), \
                mock.patch("ui.app.extract_text", return_value=texto), \
                mock.patch("core.ollama_utils.wait_for_model_async", _ready), \
                mock.patch("ui.app.load_phase1",
                           return_value={"narrator": {"name": "Narrador"}}), \
                mock.patch("ui.app.load_chapter", return_value=None), \
                mock.patch("ui.app.load_cache_history", return_value=[]), \
                mock.patch("ui.app.analyze_block", _block), \
                mock.patch("ui.app.save_chapter") as save_chapter, \
                mock.patch("ui.app.save_analysis", return_value="") as save_analysis, \
                mock.patch.object(host, "_prune_incremental_cache"), \
                mock.patch.object(host, "_refresh_cache_metrics"), \
                mock.patch.object(host, "_log_audit_summary"), \
                mock.patch.object(host, "_display_characters"), \
                mock.patch.object(host, "_display_sound_events"):
            asyncio.run(host._analyze_book())

        save_chapter.assert_not_called()
        save_analysis.assert_called_once()
        segments = save_analysis.call_args.args[3]
        revisao = [seg for seg in segments if seg.get("needs_review")]
        self.assertTrue(revisao)
        self.assertTrue(any("Bom dia" in str(seg.get("text", ""))
                            for seg in segments if not seg.get("needs_review")))
        self.assertTrue(any("Má notícia" in str(seg.get("text", ""))
                            for seg in revisao))


class TestAuditSummary(_TempDirs, unittest.TestCase):
    def setUp(self):
        super().setUp()
        self.analysis = _write_analysis(self.root, "livro.analysis.json")
        data = json.loads(self.analysis.read_text(encoding="utf-8"))
        self.characters = data["characters"]
        self.segments = data["segments"]
        self.aliases = data["aliases"]

    def test_counts_for_the_fixture(self):
        summary = summarize_analysis(
            self.characters, self.segments, self.aliases
        )
        self.assertIn(
            "6 personagens · 5 falas · 20.0% no narrador "
            "(primeira análise registada) · 4 personagens sem falas",
            summary,
        )
        self.assertIn(
            "1 duplicado · 5 termos partilhados · 11 papéis ambíguos · "
            "1 ID órfão · 1 tag de género em contradição",
            summary,
        )

    def test_clean_analysis_reports_no_issues(self):
        summary = summarize_analysis(
            {"narrator": {"name": "Narrador"},
             "ana": {"name": "Ana", "description": "voz feminina"}},
            [{"type": "dialogue", "text": "— Olá.", "character_id": "ana"}],
            {},
        )
        self.assertIn("0.0% no narrador", summary)
        self.assertIn("✅ Sem duplicados", summary)

    def test_without_speeches_states_it_plainly(self):
        summary = summarize_analysis(
            {"narrator": {"name": "Narrador"}},
            [{"type": "narration", "text": "Texto."}],
        )
        self.assertEqual(
            summary,
            "📋 Auditoria automática — sem falas atribuídas em 1 segmento.",
        )


def _speech_segments(narrator: int, ana: int) -> list[dict]:
    segments = [
        {"type": "dialogue", "text": "— Narro.", "character_id": "narrator"}
        for _ in range(narrator)
    ]
    segments += [
        {"type": "dialogue", "text": "— Falo.", "character_id": "ana"}
        for _ in range(ana)
    ]
    return segments


class TestAuditHistory(_TempDirs, unittest.TestCase):
    def setUp(self):
        super().setUp()
        self.book = str(self.root / "livro.epub")
        self.analysis = str(self.root / "livro.analysis.json")
        # MD5 do conteúdo, como o que `save_analysis` grava na análise.
        self.book_hash = "a1b2c3d4e5f60718293a4b5c6d7e8f90"
        self.characters = {
            "narrator": {"name": "Narrador"},
            "ana": {"name": "Ana", "description": "voz feminina"},
        }

    def test_record_and_load_roundtrip(self):
        metrics = analysis_metrics(
            self.characters, _speech_segments(2, 2), {}
        )
        record_audit_run(
            self.book, metrics, analysis_path=self.analysis,
            book_hash=self.book_hash, model="m1",
        )

        path = audit_history_path(
            self.book, self.analysis, self.book_hash
        )
        self.assertTrue(path.is_file())
        self.assertEqual(path.name, f"{self.book_hash}.json")
        history = load_audit_history(
            self.book, self.analysis, self.book_hash
        )
        self.assertEqual(len(history), 1)
        self.assertEqual(history[0]["narrator_pct"], 50.0)
        self.assertEqual(history[0]["speeches"], 4)
        self.assertEqual(history[0]["model"], "m1")
        self.assertEqual(history[0]["analysis"], "livro.analysis.json")

    def test_summary_compares_with_previous_and_shows_evolution(self):
        first = summarize_and_record(
            self.characters, _speech_segments(2, 2), {},
            book_file=self.book, analysis_path=self.analysis,
            book_hash=self.book_hash, model="m1",
        )
        second = summarize_and_record(
            self.characters, _speech_segments(1, 3), {},
            book_file=self.book, analysis_path=self.analysis,
            book_hash=self.book_hash, model="m1",
        )

        self.assertIn("50.0% no narrador (primeira análise registada)", first)
        self.assertNotIn("📈", first)
        self.assertIn("▼ 25.0 pp vs. anterior", second)
        self.assertIn("📈 Narrador: 50.0% → 25.0%", second)
        self.assertEqual(
            len(load_audit_history(
                self.book, self.analysis, self.book_hash
            )),
            2,
        )

    def test_history_follows_content_when_book_is_renamed(self):
        summarize_and_record(
            self.characters, _speech_segments(2, 2), {},
            book_file=self.book, analysis_path=self.analysis,
            book_hash=self.book_hash,
        )

        renamed = str(self.root / "Livro Renomeado.epub")
        self.assertEqual(
            len(load_audit_history(renamed, self.analysis, self.book_hash)),
            1,
        )
        self.assertEqual(
            len(load_audit_history(renamed, self.analysis, "outrohash123")),
            0,
        )

    def test_history_is_per_book(self):
        outro_analysis = str(self.root / "outro.analysis.json")
        outro_hash = "ffeeddccbbaa99887766554433221100"
        summarize_and_record(
            self.characters, _speech_segments(2, 2), {},
            book_file=self.book, analysis_path=self.analysis,
            book_hash=self.book_hash,
        )
        summarize_and_record(
            self.characters, _speech_segments(1, 3), {},
            book_file=str(self.root / "outro.epub"),
            analysis_path=outro_analysis, book_hash=outro_hash,
        )

        self.assertEqual(
            len(load_audit_history(
                self.book, self.analysis, self.book_hash
            )),
            1,
        )
        self.assertEqual(
            len(load_audit_history(
                str(self.root / "outro.epub"), outro_analysis, outro_hash
            )),
            1,
        )

    def test_run_without_speeches_is_not_recorded(self):
        summarize_and_record(
            {"narrator": {"name": "Narrador"}},
            [{"type": "narration", "text": "Texto."}],
            {},
            book_file=self.book, analysis_path=self.analysis,
            book_hash=self.book_hash,
        )
        self.assertEqual(
            load_audit_history(self.book, self.analysis, self.book_hash), []
        )

    def test_report_includes_evolution_section(self):
        analysis = _write_analysis(
            self.root, "livro.analysis.json",
            book_file=self.book, book_hash=self.book_hash,
        )
        summarize_and_record(
            self.characters, _speech_segments(2, 2), {},
            book_file=self.book, analysis_path=analysis,
            book_hash=self.book_hash,
        )
        summarize_and_record(
            self.characters, _speech_segments(1, 3), {},
            book_file=self.book, analysis_path=analysis,
            book_hash=self.book_hash,
        )

        code, report = audit_analysis(analysis, read_text=False)
        self.assertEqual(code, 0)
        self.assertIn("Evolução do narrador (2 análises registadas)", report)
        self.assertIn("50.0%", report)
        self.assertIn("25.0%", report)
        self.assertIn("2/4 falas", report)


class TestLegacyHistoryMigration(_TempDirs, unittest.TestCase):
    """Históricos antigos (nome = chave do caminho) passam a chave do hash."""

    def setUp(self):
        super().setUp()
        self.analyses = self.root / "analyses"
        self.analyses.mkdir()
        self.hist = self.analyses / "_audit_history"
        self.hist.mkdir()
        self.book = str(self.root / "livro.epub")
        self.book_hash = "00112233445566778899aabbccddeeff"
        self.analysis = _write_analysis(
            self.analyses, "livro.analysis.json",
            book_file=self.book, book_hash=self.book_hash,
        )
        data = json.loads(self.analysis.read_text(encoding="utf-8"))
        self.characters = data["characters"]

    @staticmethod
    def _run(ts: str, pct: float = 50.0, analysis: str = "livro.analysis.json"):
        return {
            "ts": ts, "model": "m1", "analysis": analysis,
            "speeches": 4, "narrator_speeches": 2, "narrator_pct": pct,
        }

    def _write_legacy(self, runs: list[dict], book: str | None = None):
        legacy = audit_history_path(self.book, self.analysis)
        legacy.parent.mkdir(parents=True, exist_ok=True)
        legacy.write_text(json.dumps(
            {"book": self.book if book is None else book, "runs": runs},
            ensure_ascii=False,
        ), encoding="utf-8")
        return legacy

    def test_migrates_path_keyed_file(self):
        legacy = self._write_legacy([self._run("2026-01-01T00:00:00")])

        self.assertEqual(
            migrate_legacy_histories(self.hist, self.analyses), 1
        )
        self.assertFalse(legacy.exists())
        target = self.hist / f"{self.book_hash}.json"
        self.assertTrue(target.is_file())
        payload = json.loads(target.read_text(encoding="utf-8"))
        self.assertEqual(payload["book_hash"], self.book_hash)
        history = load_audit_history(
            self.book, self.analysis, self.book_hash
        )
        self.assertEqual(len(history), 1)
        self.assertEqual(history[0]["narrator_pct"], 50.0)

    def test_merges_with_existing_content_history(self):
        record_audit_run(
            self.book,
            analysis_metrics(self.characters, _speech_segments(1, 3), {}),
            analysis_path=self.analysis, book_hash=self.book_hash, model="m2",
        )
        self._write_legacy([self._run("2020-01-01T00:00:00", pct=47.5)])

        self.assertEqual(
            migrate_legacy_histories(self.hist, self.analyses), 1
        )
        history = load_audit_history(
            self.book, self.analysis, self.book_hash
        )
        self.assertEqual(len(history), 2)
        self.assertEqual(history[0]["narrator_pct"], 47.5)
        self.assertEqual(history[1]["model"], "m2")

    def test_is_idempotent(self):
        self._write_legacy([self._run("2026-01-01T00:00:00")])
        self.assertEqual(migrate_legacy_histories(self.hist, self.analyses), 1)
        self.assertEqual(migrate_legacy_histories(self.hist, self.analyses), 0)
        self.assertEqual(
            len(load_audit_history(
                self.book, self.analysis, self.book_hash
            )),
            1,
        )

    def test_uses_analysis_name_when_book_path_is_missing(self):
        legacy = self._write_legacy(
            [self._run("2026-01-01T00:00:00")], book=""
        )
        self.assertEqual(migrate_legacy_histories(self.hist, self.analyses), 1)
        self.assertFalse(legacy.exists())
        self.assertEqual(
            len(load_audit_history(
                self.book, self.analysis, self.book_hash
            )),
            1,
        )

    def test_keeps_legacy_without_matching_analysis(self):
        legacy = self._write_legacy(
            [self._run("2026-01-01T00:00:00", analysis="")],
            book=str(self.root / "desconhecido.epub"),
        )
        self.assertEqual(migrate_legacy_histories(self.hist, self.analyses), 0)
        self.assertTrue(legacy.exists())



def _write_inconsistencias(folder: Path) -> tuple[Path, str]:
    """Análise com os erros de atribuição do teste externo (Ana/Rui/Marta)."""
    livro_texto = (
        "Capítulo 1\n\n"
        "A manhã nascia sobre a cidade. Ana olhou para fora.\n\n"
        "— Que dia bonito\n\n"
        "— Já vou — disse ela.\n\n"
        "— Uma bica, por favor — pediu o Rui.\n\n"
        "— Até logo — disse a Marta.\n\n"
        "— Não.\n\n"
        "Ela disse que voltaria mais tarde.\n\n"
        "Chamavam-lhe o «rei do bairro» e ele gostava.\n"
    )
    book = folder / "inconsistencias.txt"
    book.write_text(livro_texto, encoding="utf-8")
    data = {
        "book_file": str(book),
        "book_hash": "inconsistencias",
        "characters": {
            "narrator": {"name": "Narrador"},
            "ana": {"name": "Ana", "description": "voz feminina, jovem"},
            "rui": {"name": "Rui", "description": "voz masculina"},
            "marta": {"name": "Marta",
                      "description": "Mulher idosa, mãe de Ana"},
        },
        "aliases": {},
        "segments": [
            {"type": "narration", "text": "A manhã nascia sobre a cidade.",
             "character_id": "narrator"},
            {"type": "narration", "text": "Ana olhou para fora.",
             "character_id": "narrator"},
            # 1. fala deixada no narrador
            {"type": "dialogue", "text": "Que dia bonito",
             "character_id": "narrator"},
            # 2. «disse ela» atribuída a um homem (Rui)
            {"type": "dialogue", "text": "Já vou", "character_id": "rui"},
            {"type": "dialogue_tag", "text": "disse ela.",
             "character_id": "narrator"},
            # 3. «pediu o Rui» atribuída à Ana (pos 6 no zip fala/tag)
            {"type": "dialogue", "text": "Uma bica, por favor",
             "character_id": "ana"},
            {"type": "dialogue_tag", "text": "pediu o Rui.",
             "character_id": "narrator"},
            # 4. «disse a Marta» atribuída à Ana (pos 8 no zip fala/tag)
            {"type": "dialogue", "text": "Até logo", "character_id": "ana"},
            {"type": "dialogue_tag", "text": "disse a Marta.",
             "character_id": "narrator"},
            # 5. discurso indirecto marcado como fala
            {"type": "dialogue", "text": "Ela disse que voltaria mais tarde.",
             "character_id": "ana"},
            # 6. aspas de ênfase marcadas como fala
            {"type": "narration", "text": "Chamavam-lhe o",
             "character_id": "narrator"},
            {"type": "dialogue", "text": "rei do bairro",
             "character_id": "ana"},
            {"type": "narration", "text": "e ele gostava.",
             "character_id": "narrator"},
        ],
    }
    path = folder / "inconsistencias.analysis.json"
    path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    return path, livro_texto


class TestInconsistenciasDetetadas(_TempDirs, unittest.TestCase):
    """Um teste para cada erro do teste externo (8 no total)."""

    def setUp(self):
        super().setUp()
        self.analysis, self.livro = _write_inconsistencias(self.root)

    def test_1_fala_deixada_no_narrador(self):
        _code, report = audit_analysis(self.analysis, read_text=False)
        self.assertIn("Falas no narrador (1)", report)
        self.assertIn("Que dia bonito", report)
        self.assertIn("Narrador", report)

    def test_2_disso_ela_em_contradicao_com_o_genero(self):
        _code, report = audit_analysis(self.analysis, read_text=False)
        self.assertIn("Tags de género em contradição (1)", report)
        self.assertIn("rui (Já vou) → «disse ela.»", report)

    def test_3_descricao_mae_de_ana_nao_torna_ana_ambiguo(self):
        from core.speaker_attribution import _CharacterIndex
        data = json.loads(self.analysis.read_text(encoding="utf-8"))
        index = _CharacterIndex(data["characters"])
        self.assertEqual(index.resolve("Ana"), "ana")
        self.assertNotIn("ana", index.ambiguous)
        self.assertEqual(index.resolve("Marta"), "marta")
        _code, report = audit_analysis(self.analysis, read_text=False)
        self.assertIn("Termos partilhados por várias personagens (0)", report)

    def test_4_pediu_o_rui_atribuida_a_ana(self):
        _code, report = audit_analysis(self.analysis, read_text=False)
        self.assertIn("Indicação nomeia outro falante (2)", report)
        self.assertIn("seg 6: fala de ana (Uma bica, por favor)", report)
        self.assertIn("indica rui (proposta: rui)", report)

    def test_5_disso_a_marta_atribuida_a_ana(self):
        _code, report = audit_analysis(self.analysis, read_text=False)
        self.assertIn("seg 8: fala de ana (Até logo)", report)
        self.assertIn("indica marta (proposta: marta)", report)

    def test_6_discurso_indireto_marcado_como_fala(self):
        _code, report = audit_analysis(self.analysis, read_text=True)
        self.assertIn("Falas sem travessão nem aspas no livro (1)", report)
        self.assertIn("Ela disse que voltaria mais tarde.", report)
        self.assertIn("pode ser discurso indirecto", report)

    def test_7_aspas_de_enfase_marcadas_como_fala(self):
        _code, report = audit_analysis(self.analysis, read_text=True)
        self.assertIn("Aspas de ênfase tratadas como fala (1)", report)
        self.assertIn("«rei do bairro» está entre aspas de ênfase", report)

    def test_8_nao_apagado_do_texto(self):
        _code, report = audit_analysis(self.analysis, read_text=True)
        self.assertIn("Texto do livro em falta (1 palavras)", report)
        self.assertIn("«…não…»", report)
        # Títulos de capítulo não contam como texto em falta.
        self.assertNotIn("capítulo", report.lower())

    def test_todas_as_verificacoes_no_mesmo_relatorio(self):
        _code, report = audit_analysis(self.analysis, read_text=True)
        for title in (
            "Falas no narrador (1)",
            "Tags de género em contradição (1)",
            "Indicação nomeia outro falante (2)",
            "Texto do livro em falta (1 palavras)",
            "Aspas de ênfase tratadas como fala (1)",
            "Falas sem travessão nem aspas no livro (1)",
        ):
            self.assertIn(title, report)

    def test_sem_texto_omite_verificacoes_do_livro(self):
        _code, report = audit_analysis(self.analysis, read_text=False)
        self.assertIn("Indicação nomeia outro falante (2)", report)
        self.assertNotIn("Texto do livro em falta", report)
        self.assertNotIn("Aspas de ênfase", report)
        self.assertNotIn("Falas sem travessão nem aspas no livro", report)


class TestMissingTextUnit(_TempDirs, unittest.TestCase):
    def test_exclui_titulos_e_localiza_o_que_falta(self):
        livro = "Capítulo 1\n\nBom dia para todos. — Não. Fim da história."
        segments = [
            {"type": "narration", "text": "Bom dia para todos."},
            {"type": "narration", "text": "Fim da história."},
        ]
        total, samples = analysis_audit._missing_text(livro, segments, 5)
        self.assertEqual(total, 1)
        self.assertEqual(len(samples), 1)
        self.assertIn("não", samples[0])

    def test_texto_completo_nao_acusa_falta(self):
        livro = "Capítulo 1\n\nBom dia para todos."
        segments = [{"type": "narration", "text": "Bom dia para todos."}]
        self.assertEqual(analysis_audit._missing_text(livro, segments, 5), (0, []))



class TestIssueList(_TempDirs, unittest.TestCase):
    """Lista estruturada: número do segmento, tipo de problema e proposta."""

    REQUIRED = (
        "segment", "number", "problem", "label", "detail",
        "proposed_character_id", "proposed_type", "proposed_change",
        "confidence", "priority",
    )

    def setUp(self):
        super().setUp()
        self.analysis, self.livro = _write_inconsistencias(self.root)
        data = json.loads(self.analysis.read_text(encoding="utf-8"))
        self.segments = data["segments"]
        self.characters = data["characters"]
        self.aliases = data["aliases"]

    def _issues(self):
        return analysis_audit.collect_issues(
            self.segments, self.characters, self.aliases,
            book_text=self.livro,
        )

    def test_cada_item_tem_numero_tipo_e_proposta(self):
        issues = self._issues()
        self.assertTrue(issues)
        for item in issues:
            for key in self.REQUIRED:
                self.assertIn(key, item)
            self.assertRegex(item["problem"], r"^[a-z_]+$")
            self.assertTrue(item["label"])
            self.assertTrue(item["proposed_change"])
            if item["segment"] is not None:
                self.assertEqual(item["number"], item["segment"] + 1)

    def test_indicao_nomeia_outro_falante_tem_proposta_firme(self):
        issues = self._issues()
        by_seg = {i["segment"]: i for i in issues if i["segment"] is not None}
        self.assertEqual(by_seg[5]["problem"], "tag_speaker")
        self.assertEqual(by_seg[5]["proposed_character_id"], "rui")
        self.assertEqual(by_seg[5]["proposed_change"], "falante: ana → rui")
        self.assertEqual(by_seg[5]["confidence"], "alta")
        self.assertEqual(by_seg[7]["problem"], "tag_speaker")
        self.assertEqual(by_seg[7]["proposed_character_id"], "marta")

    def test_fala_no_narrador_e_genero_ficam_para_rever(self):
        issues = self._issues()
        by_seg = {i["segment"]: i for i in issues if i["segment"] is not None}
        self.assertEqual(by_seg[2]["problem"], "narrator_speech")
        self.assertIsNone(by_seg[2]["proposed_character_id"])
        self.assertEqual(by_seg[2]["proposed_change"], "rever o falante")
        # «disse ela» atribuída ao Rui: há duas femininas (Ana e Marta), por
        # isso não há proposta; fica para rever.
        self.assertEqual(by_seg[3]["problem"], "gender_clash")
        self.assertIsNone(by_seg[3]["proposed_character_id"])

    def test_enfase_discurso_indireto_e_texto_em_falta(self):
        issues = self._issues()
        by_seg = {i["segment"]: i for i in issues if i["segment"] is not None}
        self.assertEqual(by_seg[11]["problem"], "emphasis_quote")
        self.assertEqual(by_seg[11]["proposed_type"], "narration")
        self.assertEqual(by_seg[11]["proposed_character_id"], "narrator")
        self.assertEqual(by_seg[9]["problem"], "unmarked_speech")
        self.assertEqual(by_seg[9]["proposed_type"], "narration")
        missing = [i for i in issues if i["problem"] == "missing_text"]
        self.assertEqual(len(missing), 1)
        self.assertIsNone(missing[0]["segment"])
        self.assertIn("não", missing[0]["detail"])

    def test_lista_ordenada_por_prioridade(self):
        issues = self._issues()
        keys = [
            (i["priority"], i["segment"] if i["segment"] is not None else 10 ** 9)
            for i in issues
        ]
        self.assertEqual(keys, sorted(keys))
        first_narrator = next(
            i for i in issues if i["problem"] == "narrator_speech"
        )
        last_tag = max((i for i in issues if i["problem"] == "tag_speaker"),
                       key=lambda i: i["segment"])
        self.assertLess(last_tag["priority"], first_narrator["priority"])

    def test_sem_livro_so_verifica_os_segmentos(self):
        issues = analysis_audit.collect_issues(
            self.segments, self.characters, self.aliases,
        )
        problems = {i["problem"] for i in issues}
        self.assertIn("tag_speaker", problems)
        self.assertIn("narrator_speech", problems)
        self.assertNotIn("emphasis_quote", problems)
        self.assertNotIn("unmarked_speech", problems)
        self.assertNotIn("missing_text", problems)

    def test_audit_issues_le_a_analise_guardada(self):
        data = json.loads(self.analysis.read_text(encoding="utf-8"))
        from_file = analysis_audit.audit_issues(data, book_text=self.livro)
        self.assertEqual(from_file, self._issues())

    def test_relatorio_mostra_o_plano_de_correcao(self):
        _code, report = audit_analysis(self.analysis, read_text=True)
        self.assertIn("Plano de correção (", report)
        self.assertRegex(
            report,
            r"seg 6\s+indicação nomeia outro falante: .*→ falante: ana → rui",
        )
        self.assertIn("→ passar a narração", report)

    def test_sem_texto_plano_nao_tem_verificacoes_do_livro(self):
        _code, report = audit_analysis(self.analysis, read_text=False)
        self.assertIn("Plano de correção (", report)
        self.assertNotIn("Aspas de ênfase", report)

    def test_correction_plan_separa_firm_retype_e_prioridade(self):
        plan = analysis_audit.correction_plan(self._issues())
        self.assertEqual(plan["firm"], {5: "rui", 7: "marta"})
        self.assertEqual(plan["retype"], {9: "narration", 11: "narration"})
        # Para rever: primeiro a tag de género em contradição (3), depois a
        # fala no narrador (2), pela ordem de gravidade dos tipos.
        self.assertEqual(plan["priority"], [3, 2])
        self.assertEqual(plan["hints"], {})

    def test_correction_plan_gender_clash_com_unico_candidato(self):
        characters = {
            "narrator": {"name": "Narrador"},
            "ana": {"name": "Ana", "description": "voz feminina"},
            "rui": {"name": "Rui", "description": "voz masculina"},
        }
        segments = [
            {"type": "dialogue", "text": "— Já vou.", "character_id": "rui"},
            {"type": "dialogue_tag", "text": "— disse ela.",
             "character_id": "narrator"},
        ]
        issues = analysis_audit.collect_issues(segments, characters)
        self.assertEqual(issues[0]["problem"], "gender_clash")
        self.assertEqual(issues[0]["proposed_character_id"], "ana")
        self.assertEqual(issues[0]["number"], 1)
        plan = analysis_audit.correction_plan(issues)
        self.assertEqual(plan["firm"], {0: "ana"})
        self.assertEqual(plan["priority"], [])

    def test_indicacao_com_dois_pontos_apresenta_a_fala_seguinte(self):
        characters = {
            "narrator": {"name": "Narrador"},
            "ana": {"name": "Ana", "description": "voz feminina"},
            "rui": {"name": "Rui", "description": "voz masculina"},
        }
        segments = [
            {"type": "dialogue", "text": "— Não — disse o Rui. — Nunca.",
             "character_id": "rui"},
            {"type": "dialogue_tag", "text": "A Ana murmurou:",
             "character_id": "narrator"},
            {"type": "dialogue", "text": "«Não digas nada.»",
             "character_id": "ana"},
        ]
        issues = analysis_audit.collect_issues(segments, characters)
        self.assertNotIn("tag_speaker", {i["problem"] for i in issues})
        self.assertEqual(analysis_audit.correction_plan(issues)["firm"], {})


if __name__ == "__main__":
    unittest.main()
