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

    def test_failed_block_prevents_cache_and_final_analysis(self):
        """Um bloco falhado não guarda o capítulo nem a análise final."""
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
            return {"segments": [], "_failed": True, "_had_retry": True}

        texto = (
            "Capítulo 1\n\nBom dia para todos.\n\n"
            "Capítulo 2\n\nBoa noite para todos."
        )
        with mock.patch("ui.settings_window.load_settings",
                        return_value={"test_mode": False,
                                      "max_block_size": 6000,
                                      "ollama_batch_size": 1}), \
                mock.patch("ui.app.extract_text", return_value=texto), \
                mock.patch("core.ollama_utils.wait_for_model_async", _ready), \
                mock.patch("ui.app.load_phase1",
                           return_value={"narrator": {"name": "Narrador"}}), \
                mock.patch("ui.app.load_chapter", return_value=None), \
                mock.patch("ui.app.load_cache_history", return_value=[]), \
                mock.patch("ui.app.analyze_block", _failed_block), \
                mock.patch("ui.app.save_chapter") as save_chapter, \
                mock.patch("ui.app.save_analysis") as save_analysis, \
                mock.patch.object(host, "_prune_incremental_cache"), \
                mock.patch.object(host, "_refresh_cache_metrics"):
            asyncio.run(host._analyze_book())

        save_chapter.assert_not_called()
        save_analysis.assert_not_called()
        logs = "\n".join(host.logs)
        self.assertIn("A análise NÃO foi guardada", logs)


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


if __name__ == "__main__":
    unittest.main()
