# test/test_incremental_cache.py
# ─── Cache incremental por capítulo ──────────────────────────────────────────

import asyncio
import json
import os
from contextlib import contextmanager
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

import core.analysis_reviser as rev
import core.incremental_cache as inc
import core.ollama_analyzer as oa
import core.ollama_utils as ou
import ui.app as appmod
from core.chapter_splitter import split_chapters
from ui.app import AudiobookController


class TestChapterSplitter(unittest.TestCase):
    def test_detects_headings_and_keeps_all_text(self):
        text = (
            "PREFÁCIO\n\nEste livro é um teste.\n\n"
            "CAPÍTULO I — A chegada\n\nAna entrou na cozinha.\n\n"
            "CAPÍTULO II: A carta\n\nPedro abriu a carta.\n"
        )
        chapters = split_chapters(text, max_chars=10000)
        self.assertEqual(
            [c.title for c in chapters],
            ["PREFÁCIO", "CAPÍTULO I — A chegada", "CAPÍTULO II: A carta"],
        )
        self.assertEqual("".join(c.text for c in chapters), text)
        self.assertEqual([c.index for c in chapters], [0, 1, 2])

    def test_wrapped_line_is_not_a_heading(self):
        # "agradecimentos:" no fim de uma linha do meio de um parágrafo
        # (texto corrido com quebras de linha) não pode abrir um capítulo.
        text = (
            "CAPÍTULO 1\n\nAna entrou.\n\n"
            "Ele balbuciava os\nagradecimentos:\n\nFim.\n"
        )
        chapters = split_chapters(text, max_chars=10000)
        self.assertEqual([c.title for c in chapters], ["CAPÍTULO 1"])
        self.assertEqual("".join(c.text for c in chapters), text)

    def test_standalone_roman_numeral_is_a_chapter(self):
        # Edições clássicas marcam os capítulos apenas com o numeral romano.
        text = "I\n\nAna entrou.\n\nII\n\nPedro saiu.\n"
        chapters = split_chapters(text, max_chars=10000)
        self.assertEqual(
            [c.title for c in chapters], ["Capítulo I", "Capítulo II"]
        )
        self.assertEqual("".join(c.text for c in chapters), text)

    def test_fallback_without_headings_splits_in_parts(self):
        paragraph = "Frase de teste com pontuação suficiente. " * 40
        text = "\n\n".join([paragraph] * 6)
        chapters = split_chapters(text, max_chars=2000)

        self.assertGreater(len(chapters), 1)
        self.assertEqual("".join(c.text for c in chapters), text)
        for chapter in chapters:
            self.assertLessEqual(len(chapter.text), 2000)
        self.assertTrue(all(c.title.startswith("Parte ") for c in chapters))

    def test_oversized_chapter_is_split_without_losing_text(self):
        body = ("Parágrafo longo para forçar a divisão em partes. " * 25 + "\n\n") * 10
        text = f"CAPÍTULO 1\n\n{body}"
        chapters = split_chapters(text, max_chars=2000)

        self.assertGreater(len(chapters), 1)
        self.assertEqual("".join(c.text for c in chapters), text)
        self.assertTrue(chapters[0].title.startswith("CAPÍTULO 1 — parte 1"))
        for chapter in chapters:
            self.assertLessEqual(len(chapter.text), 2000)


class TestPromptFingerprints(unittest.TestCase):
    def test_fingerprints_match_prompt_functions(self):
        self.assertEqual(
            oa.ANALYZE_PROMPT_FINGERPRINT,
            oa._prompt_fingerprint(oa.analyze_block),
        )
        self.assertEqual(
            oa.DISCOVERY_PROMPT_FINGERPRINT,
            oa._prompt_fingerprint(
                oa.discover_characters, oa._consolidate_characters_via_llm),
        )
        self.assertEqual(
            oa.ALIASES_PROMPT_FINGERPRINT,
            oa._prompt_fingerprint(oa.extract_aliases),
        )

    def test_source_edit_changes_fingerprint(self):
        # Simula a edição de uma instrução do prompt: o fingerprint tem de
        # mudar, que é o que invalida o cache sem tocar em CACHE_VERSION.
        real_getsource = oa.inspect.getsource
        real_source = real_getsource(oa.analyze_block)
        edited = real_source.replace(
            "REGRAS DE SEGMENTAÇÃO", "REGRAS DE SEGMENTAÇÃO (v2)")
        self.assertNotEqual(edited, real_source)
        with mock.patch(
            "inspect.getsource",
            side_effect=lambda fn: edited if fn is oa.analyze_block
            else real_getsource(fn),
        ):
            self.assertNotEqual(
                oa._prompt_fingerprint(oa.analyze_block),
                oa.ANALYZE_PROMPT_FINGERPRINT,
            )

    def test_different_prompts_give_different_fingerprints(self):
        first = oa._prompt_fingerprint(oa.analyze_block)
        self.assertEqual(first, oa._prompt_fingerprint(oa.analyze_block))
        self.assertNotEqual(first, oa._prompt_fingerprint(oa.extract_aliases))
        self.assertEqual(len(first), 12)


class TestCacheStorage(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.patch = mock.patch.object(inc, "CACHE_ROOT", self.root / "chapters")
        self.patch.start()
        self.chapter = split_chapters("CAPÍTULO 1\n\nAna entrou.")[0]

    def tearDown(self):
        self.patch.stop()
        self.tmp.cleanup()

    def test_chapter_round_trip(self):
        segments = [{"text": "Ana entrou.", "character_id": "ana"}]
        inc.save_chapter("book123", self.chapter, "gemma3:27b", 8000, segments)

        self.assertEqual(
            inc.load_chapter("book123", self.chapter, "gemma3:27b", 8000), segments
        )
        self.assertEqual(inc.count_cached_chapters(
            "book123", [self.chapter], "gemma3:27b", 8000), 1)

    def test_invalidates_on_model_block_or_text_change(self):
        inc.save_chapter("book123", self.chapter, "gemma3:27b", 8000, [{"text": "a"}])

        self.assertIsNone(inc.load_chapter("book123", self.chapter, "outro:27b", 8000))
        self.assertIsNone(inc.load_chapter("book123", self.chapter, "gemma3:27b", 4000))

        changed = split_chapters("CAPÍTULO 1\n\nAna saiu.")[0]
        self.assertIsNone(inc.load_chapter("book123", changed, "gemma3:27b", 8000))
        self.assertIsNone(inc.load_chapter("outro_livro", self.chapter, "gemma3:27b", 8000))

    def test_phase1_and_aliases_round_trip(self):
        characters = {
            "narrator": {"name": "Narrador", "description": "voz"},
            "ana": {"name": "Ana", "description": "jovem"},
        }
        inc.save_phase1("book123", "m1", characters)
        self.assertEqual(inc.load_phase1("book123", "m1"), characters)
        self.assertIsNone(inc.load_phase1("book123", "m2"))

        inc.save_aliases("book123", characters, "m1", {"ana": ["ela"]})
        self.assertEqual(inc.load_aliases("book123", characters, "m1"), {"ana": ["ela"]})

    def test_phase1_is_scoped_to_the_text_sent_to_discovery(self):
        characters = {
            "narrator": {"name": "Narrador", "description": "voz"},
            "ana": {"name": "Ana", "description": "jovem"},
        }
        inc.save_phase1("book123", "m1", characters, scope="tres_capitulos")
        self.assertEqual(
            inc.load_phase1("book123", "m1", scope="tres_capitulos"), characters
        )
        # A análise completa não pode reutilizar o elenco de um excerto (foi
        # assim que personagens do resto do livro ficaram de fora).
        self.assertIsNone(inc.load_phase1("book123", "m1", scope="livro_todo"))
        # Sem scope continua a ser um espaço de cache próprio.
        self.assertIsNone(inc.load_phase1("book123", "m1"))

    def test_fingerprint_ignores_gui_widgets(self):
        base = {"ana": {"name": "Ana", "description": "jovem", "ref_audio": "a.wav"}}
        with_widgets = {
            "ana": {
                "name": "Ana", "description": "jovem", "ref_audio": "a.wav",
                "_name_entry": object(), "_voice_mode": object(),
            }
        }
        self.assertEqual(
            inc.characters_fingerprint(base),
            inc.characters_fingerprint(with_widgets),
        )

    def _set_last_used(self, path: Path, when: float) -> None:
        inc._index_set_last_used(path, when)

    def _last_used(self, path: Path) -> float:
        conn = inc._connect()
        try:
            row = conn.execute(
                "SELECT last_used_at FROM cache_entries WHERE path = ?",
                (inc._rel(path),),
            ).fetchone()
            return float(row[0])
        finally:
            conn.close()

    def test_loads_use_lru_batch(self):
        path = inc.save_chapter(
            "book123", self.chapter, "m", 8000, [{"text": "a"}])
        self._set_last_used(path, 1.0)
        real_connect = inc._connect
        calls = []

        def counting_connect():
            calls.append(1)
            return real_connect()

        with mock.patch.object(inc, "_connect", counting_connect):
            self.assertIsNotNone(
                inc.load_chapter("book123", self.chapter, "m", 8000))
            self.assertEqual(calls, [])       # leitura ainda não escreveu
            self.assertEqual(inc.flush_lru(), 1)
            self.assertEqual(len(calls), 1)   # um único write em lote

        self.assertGreater(self._last_used(path), 1.0)

    def test_metrics_count_hits_and_sqlite_writes(self):
        inc.flush_lru()
        inc.reset_cache_metrics()
        inc.save_chapter("book123", self.chapter, "m", 8000, [])
        self.assertEqual(inc.get_cache_metrics()["sqlite_writes"], 1)

        self.assertIsNotNone(
            inc.load_chapter("book123", self.chapter, "m", 8000))
        metrics = inc.get_cache_metrics()
        self.assertEqual(metrics["chapter_hits"], 1)
        self.assertEqual(metrics["hits"], 1)
        self.assertEqual(metrics["sqlite_writes"], 1)   # LRU ainda pendente

        self.assertEqual(inc.flush_lru(), 1)
        metrics = inc.get_cache_metrics()
        self.assertEqual(metrics["sqlite_writes"], 2)
        self.assertEqual(metrics["sqlite_rows"], 2)

    def test_metrics_count_phase1_and_alias_hits(self):
        characters = {"narrator": {"name": "Narrador"}}
        inc.save_phase1("book123", "m", characters)
        inc.save_aliases("book123", characters, "m", {"x": ["y"]})
        inc.flush_lru()
        inc.reset_cache_metrics()

        self.assertEqual(inc.load_phase1("book123", "m"), characters)
        self.assertEqual(
            inc.load_aliases("book123", characters, "m"), {"x": ["y"]})

        metrics = inc.get_cache_metrics()
        self.assertEqual(metrics["phase1_hits"], 1)
        self.assertEqual(metrics["alias_hits"], 1)
        self.assertEqual(metrics["hits"], 2)
        self.assertEqual(metrics["sqlite_writes"], 0)

    def test_cache_size_without_flush_keeps_lru_batched(self):
        path = inc.save_chapter("book123", self.chapter, "m", 8000, [])
        self._set_last_used(path, 1.0)
        inc.load_chapter("book123", self.chapter, "m", 8000)

        files, size = inc.cache_size("book123", flush=False)
        self.assertEqual(files, 1)
        self.assertGreater(size, 0)
        self.assertEqual(self._last_used(path), 1.0)   # ainda pendente

        self.assertEqual(inc.flush_lru(), 1)
        self.assertGreater(self._last_used(path), 1.0)

    def test_metrics_text_reports_hits_bytes_and_writes(self):
        inc.flush_lru()
        inc.reset_cache_metrics()
        inc.save_chapter("book123", self.chapter, "m", 8000, [])
        inc.load_chapter("book123", self.chapter, "m", 8000)
        inc.flush_lru()

        class _MetricsHost:
            raw_text = ""
            _format_cache_bytes = staticmethod(
                AudiobookController._format_cache_bytes)
            _format_saved_seconds = staticmethod(
                AudiobookController._format_saved_seconds)
            _cache_saved_seconds = staticmethod(
                AudiobookController._cache_saved_seconds)
            _cache_metrics_text = AudiobookController._cache_metrics_text

        text = _MetricsHost()._cache_metrics_text("book123", 1)
        self.assertIn("Cache: 1 hit (1/1 capítulos)", text)
        self.assertIn("1 ficheiro", text)
        self.assertIn("2 escritas SQLite", text)
        self.assertIn("(2 linhas)", text)
        self.assertIn("Tempo de Ollama poupado", text)

    def test_metrics_use_recorded_analysis_duration(self):
        characters = {"narrator": {"name": "Narrador"}}
        inc.save_chapter(
            "book123", self.chapter, "m", 8000, [], duration_seconds=90.5)
        inc.save_phase1(
            "book123", "m", characters, duration_seconds=120)
        inc.save_aliases(
            "book123", characters, "m", {"x": ["y"]}, duration_seconds=4.25)
        inc.flush_lru()
        inc.reset_cache_metrics()

        self.assertIsNotNone(
            inc.load_chapter("book123", self.chapter, "m", 8000))
        self.assertIsNotNone(inc.load_phase1("book123", "m"))
        self.assertIsNotNone(inc.load_aliases("book123", characters, "m"))

        metrics = inc.get_cache_metrics()
        self.assertEqual(metrics["saved_ms"], 214_750)
        self.assertEqual(metrics["unmeasured_chapter_chars"], 0)
        self.assertEqual(metrics["unmeasured_phase1_hits"], 0)
        self.assertEqual(metrics["unmeasured_alias_hits"], 0)

    def test_old_cache_hits_fall_back_to_text_volume(self):
        characters = {"narrator": {"name": "Narrador"}}
        inc.save_chapter("book123", self.chapter, "m", 8000, [])
        inc.save_phase1("book123", "m", characters)
        inc.save_aliases("book123", characters, "m", {"x": ["y"]})
        inc.flush_lru()
        inc.reset_cache_metrics()

        inc.load_chapter("book123", self.chapter, "m", 8000)
        inc.load_phase1("book123", "m")
        inc.load_aliases("book123", characters, "m")

        metrics = inc.get_cache_metrics()
        self.assertEqual(metrics["saved_ms"], 0)
        self.assertEqual(
            metrics["unmeasured_chapter_chars"], len(self.chapter.text))
        self.assertEqual(metrics["unmeasured_phase1_hits"], 1)
        self.assertEqual(metrics["unmeasured_alias_hits"], 1)

    def test_metrics_text_formats_measured_savings(self):
        inc.flush_lru()
        inc.reset_cache_metrics()
        inc.save_chapter(
            "book123", self.chapter, "m", 8000, [], duration_seconds=125)
        inc.load_chapter("book123", self.chapter, "m", 8000)

        class _MetricsHost:
            raw_text = ""
            _format_cache_bytes = staticmethod(
                AudiobookController._format_cache_bytes)
            _format_saved_seconds = staticmethod(
                AudiobookController._format_saved_seconds)
            _cache_saved_seconds = staticmethod(
                AudiobookController._cache_saved_seconds)
            _cache_metrics_text = AudiobookController._cache_metrics_text

        text = _MetricsHost()._cache_metrics_text("book123", 1)
        self.assertIn("Tempo de Ollama poupado: ≈ 2 min", text)

    def test_saved_time_formatter_scales_units(self):
        fmt = AudiobookController._format_saved_seconds
        self.assertEqual(fmt(0.4), "≈ menos de 1 s")
        self.assertEqual(fmt(45), "≈ 45 s")
        self.assertEqual(fmt(125), "≈ 2 min")
        self.assertEqual(fmt(5400), "≈ 1.5 h")

    def test_history_round_trip_and_limit(self):
        metrics = {
            "hits": 1,
            "chapter_hits": 1,
            "phase1_hits": 0,
            "alias_hits": 0,
            "sqlite_writes": 2,
            "sqlite_rows": 2,
            "saved_ms": 125_000,
            "unmeasured_chapter_chars": 0,
            "unmeasured_phase1_hits": 0,
            "unmeasured_alias_hits": 0,
        }
        entry = inc.record_cache_history(
            "book123", metrics,
            total_chapters=3,
            cache_files=1,
            cache_bytes=42,
            model_name="m",
            status="stopped",
            duration_seconds=12.5,
            saved_seconds=3.5,
        )
        self.assertIsNotNone(entry)
        self.assertEqual(entry["hits"], 1)
        self.assertEqual(entry["saved_seconds"], 3.5)
        self.assertEqual(entry["duration_seconds"], 12.5)
        self.assertEqual(entry["total_chapters"], 3)
        self.assertEqual(entry["cache_bytes"], 42)

        history = inc.load_cache_history("book123")
        self.assertEqual(len(history), 1)
        self.assertEqual(history[0]["status"], "stopped")
        self.assertEqual(inc.latest_cache_history("book123")["hits"], 1)

        with mock.patch.object(inc, "CACHE_HISTORY_LIMIT", 3):
            for i in range(4):
                inc.record_cache_history(
                    "book123", metrics, status="completed",
                    saved_seconds=i,
                )
            limited = inc.load_cache_history("book123")
        self.assertEqual(len(limited), 3)
        self.assertEqual(limited[-1]["saved_seconds"], 3.0)

    def test_history_ignores_malformed_lines(self):
        path = inc._history_path("book123")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            "{bad json}\n"
            '{"hits": 2, "saved_seconds": 5.0}\n',
            encoding="utf-8",
        )
        history = inc.load_cache_history("book123")
        self.assertEqual(len(history), 1)
        self.assertEqual(history[0]["hits"], 2)

    def test_metrics_text_compares_with_previous_run(self):
        inc.reset_cache_metrics()
        inc.save_chapter("book123", self.chapter, "m", 8000, [])
        inc.load_chapter("book123", self.chapter, "m", 8000)

        class _MetricsHost:
            raw_text = ""
            _cache_previous_run = {
                "hits": 0,
                "saved_seconds": 0.0,
                "status": "stopped",
            }
            _format_cache_bytes = staticmethod(
                AudiobookController._format_cache_bytes)
            _format_saved_seconds = staticmethod(
                AudiobookController._format_saved_seconds)
            _cache_saved_seconds = staticmethod(
                AudiobookController._cache_saved_seconds)
            _format_signed_hits = staticmethod(
                AudiobookController._format_signed_hits)
            _format_signed_seconds = staticmethod(
                AudiobookController._format_signed_seconds)
            _cache_previous_text = AudiobookController._cache_previous_text
            _cache_metrics_text = AudiobookController._cache_metrics_text

        text = _MetricsHost()._cache_metrics_text("book123", 1)
        self.assertIn("Retoma anterior (interrompida): 0 hits", text)
        self.assertIn("Δ +1 hit", text)

    def test_batch_flushes_automatically_every_sixteen_reads(self):
        chapters = [
            split_chapters(f"CAPÍTULO {i}\n\nTexto {i}.")[0]
            for i in range(inc._LRU_FLUSH_EVERY)
        ]
        for chapter in chapters:
            inc.save_chapter("book123", chapter, "m", 8000, [])

        real_connect = inc._connect
        calls = []

        def counting_connect():
            calls.append(1)
            return real_connect()

        with mock.patch.object(inc, "_connect", counting_connect):
            for chapter in chapters:
                self.assertIsNotNone(
                    inc.load_chapter("book123", chapter, "m", 8000))
            self.assertEqual(len(calls), 1)   # um lote ao atingir o limiar
            self.assertEqual(inc.flush_lru(), 0)

    def test_periodic_flush_writes_pending_in_background(self):
        path = inc.save_chapter("book123", self.chapter, "m", 8000, [])
        self._set_last_used(path, 1.0)

        with mock.patch.object(inc, "_LRU_PERIODIC_FLUSH_SECONDS", 0.02):
            with inc.periodic_lru_flush():
                self.assertIsNotNone(
                    inc.load_chapter("book123", self.chapter, "m", 8000))
                deadline = time.time() + 1.0
                while self._last_used(path) <= 1.0 and time.time() < deadline:
                    time.sleep(0.01)
                self.assertGreater(self._last_used(path), 1.0)

    def test_zero_interval_disables_periodic_but_keeps_final_flush(self):
        path = inc.save_chapter("book123", self.chapter, "m", 8000, [])
        self._set_last_used(path, 1.0)

        with inc.periodic_lru_flush(interval=0):
            inc.load_chapter("book123", self.chapter, "m", 8000)
            self.assertEqual(self._last_used(path), 1.0)   # sem flush periódico

        self.assertGreater(self._last_used(path), 1.0)      # flush final

    def test_periodic_flush_writes_final_pending_on_exception(self):
        path = inc.save_chapter("book123", self.chapter, "m", 8000, [])
        self._set_last_used(path, 1.0)

        with self.assertRaises(RuntimeError):
            with inc.periodic_lru_flush(interval=60):
                inc.load_chapter("book123", self.chapter, "m", 8000)
                raise RuntimeError("falha simulada")

        self.assertGreater(self._last_used(path), 1.0)

    def test_periodic_flush_stops_the_background_thread(self):
        for _ in range(3):
            with inc.periodic_lru_flush(interval=0.01):
                time.sleep(0.02)

        alive = [
            thread for thread in threading.enumerate()
            if thread.name == "lru-periodic-flush" and thread.is_alive()
        ]
        self.assertEqual(alive, [])

    def test_prune_flushes_pending_lru_before_age_check(self):
        path = inc.save_chapter("book123", self.chapter, "m", 8000, [])
        old = time.time() - 40 * 86400
        self._set_last_used(path, old)
        self.assertIsNotNone(
            inc.load_chapter("book123", self.chapter, "m", 8000))

        # Sem o flush dentro do prune, esta entrada seria removida por idade.
        result = inc.prune_cache(max_age_days=30)

        self.assertTrue(path.exists())
        self.assertEqual(result["files"], 0)
        self.assertGreater(self._last_used(path), old + 86400)

    def test_clear_book_cache_does_not_resurrect_pending_lru(self):
        path = inc.save_chapter("book123", self.chapter, "m", 8000, [])
        inc.load_chapter("book123", self.chapter, "m", 8000)   # fica pendente

        self.assertEqual(inc.clear_book_cache("book123"), 1)
        self.assertFalse(path.exists())
        inc.flush_lru()
        self.assertEqual(inc.cache_size("book123"), (0, 0))

    def test_lru_order_is_preserved_when_flushed_in_batch(self):
        second = split_chapters("CAPÍTULO 2\n\nPedro saiu.")[0]
        first_path = inc.save_chapter("book123", self.chapter, "m", 8000, [])
        second_path = inc.save_chapter("book123", second, "m", 8000, [])
        for path in (first_path, second_path):
            self._set_last_used(path, 0.0)

        inc.load_chapter("book123", self.chapter, "m", 8000)
        time.sleep(0.02)
        inc.load_chapter("book123", second, "m", 8000)
        inc.flush_lru()

        self.assertLess(self._last_used(first_path),
                        self._last_used(second_path))

    def test_prompt_change_invalidates_only_that_cache(self):
        characters = {"narrator": {"name": "N"}}
        inc.save_chapter("book123", self.chapter, "m", 8000, [{"text": "a"}])
        inc.save_phase1("book123", "m", characters)
        inc.save_aliases("book123", characters, "m", {"narrator": ["narrador"]})

        with mock.patch.object(inc, "ANALYZE_PROMPT_FINGERPRINT", "prompt-novo"):
            self.assertIsNone(inc.load_chapter(
                "book123", self.chapter, "m", 8000))
            # Os outros caches não dependem do prompt de segmentação.
            self.assertEqual(inc.load_phase1("book123", "m"), characters)
            self.assertEqual(
                inc.load_aliases("book123", characters, "m"),
                {"narrator": ["narrador"]},
            )

        with mock.patch.object(inc, "DISCOVERY_PROMPT_FINGERPRINT", "prompt-novo"):
            self.assertIsNone(inc.load_phase1("book123", "m"))

        with mock.patch.object(inc, "ALIASES_PROMPT_FINGERPRINT", "prompt-novo"):
            self.assertIsNone(inc.load_aliases("book123", characters, "m"))

    def test_cache_write_failure_does_not_break_analysis(self):
        with mock.patch.object(inc, "_write_json", side_effect=OSError("disco cheio")):
            self.assertIsNone(inc.save_chapter(
                "book123", self.chapter, "m", 8000, []))
            self.assertIsNone(inc.save_phase1("book123", "m", {"narrator": {}}))
            self.assertIsNone(inc.save_aliases(
                "book123", {"narrator": {}}, "m", {}))

    def test_clear_book_cache(self):
        inc.save_chapter("book123", self.chapter, "m", 8000, [])
        inc.save_phase1("book123", "m", {"narrator": {"name": "N"}})

        files, size = inc.cache_size("book123")
        self.assertEqual(files, 2)
        self.assertGreater(size, 0)

        removed = inc.clear_book_cache("book123")
        self.assertEqual(removed, 2)
        self.assertEqual(inc.cache_size("book123"), (0, 0))
        self.assertEqual(inc.clear_book_cache("book123"), 0)


class TestPruneCache(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.patch = mock.patch.object(inc, "CACHE_ROOT", self.root / "chapters")
        self.patch.start()
        self.chapter = split_chapters("CAPÍTULO 1\n\nAna entrou.")[0]

    def tearDown(self):
        self.patch.stop()
        self.tmp.cleanup()

    def _age(self, path: Path, days: float) -> None:
        old = time.time() - days * 86400
        os.utime(path, (old, old))

    def _mark_used(self, path: Path, when: float) -> None:
        inc._index_set_last_used(path, when)

    def test_removes_old_prompt_variants_and_keeps_current(self):
        chapter = inc.save_chapter("livro", self.chapter, "m", 8000, [])
        characters = {"narrator": {"name": "N"}}
        phase1 = inc.save_phase1("livro", "m", characters)
        scoped_phase1 = inc.save_phase1("livro", "m", characters, scope="excerto")
        aliases = inc.save_aliases("livro", characters, "m", {})

        stale = inc._book_dir("livro") / "9999_deadbeef00_aaaaaaaa.json"
        inc._write_json(stale, {
            "version": inc.CACHE_VERSION, "prompt": "antigo", "segments": [],
        })
        inc._index_upsert(
            stale, "chapter", "livro", "m", 8000, "antigo")

        result = inc.prune_cache(max_age_days=30)

        self.assertFalse(stale.exists())
        # O phase1 com scope não pode ser confundido com uma variante antiga
        # (o scope não está nos metadados do índice).
        for path in (chapter, phase1, scoped_phase1, aliases):
            self.assertTrue(path.exists())
        self.assertEqual(result["files"], 1)

    def test_file_without_metadata_is_kept_until_age(self):
        book = inc._book_dir("livro")
        unknown = book / "0000_deadbeef00_aaaaaaaa.json"
        inc._write_json(unknown, {"version": inc.CACHE_VERSION, "segments": []})

        self.assertEqual(inc.prune_cache(max_age_days=30)["files"], 0)
        self.assertTrue(unknown.exists())

    def test_old_variant_name_is_removed_even_without_prompt_field(self):
        # Formato antigo: mesmo modelo/bloco, mas variante calculada sem o
        # fingerprint do prompt — o load atual nunca a encontra.
        book = inc._book_dir("livro")
        legacy = book / "0000_deadbeef00_aaaaaaaa.json"
        inc._write_json(legacy, {
            "version": inc.CACHE_VERSION,
            "model": "m",
            "block_size": 8000,
            "segments": [],
        })

        self.assertEqual(inc.prune_cache(max_age_days=30)["files"], 1)
        self.assertFalse(legacy.exists())

    def test_current_variant_without_prompt_field_is_kept(self):
        # Ficheiros escritos entre a introdução do fingerprint e a do campo
        # `prompt` continuam a ser válidos: o nome já tem a variante atual.
        backend = "m"
        variant = inc._variant(
            backend, 8000, inc.ANALYZE_PROMPT_FINGERPRINT)
        book = inc._book_dir("livro")
        current = book / f"0000_deadbeef00_{variant}.json"
        inc._write_json(current, {
            "version": inc.CACHE_VERSION,
            "model": backend,
            "block_size": 8000,
            "segments": [],
        })

        self.assertEqual(inc.prune_cache(max_age_days=30)["files"], 0)
        self.assertTrue(current.exists())

    def test_removes_by_age_and_load_touches_the_cache(self):
        path = inc.save_chapter("livro", self.chapter, "m", 8000, [])
        self._mark_used(path, time.time() - 40 * 86400)
        self.assertEqual(inc.prune_cache(max_age_days=30)["files"], 1)
        self.assertFalse(path.exists())

        path = inc.save_chapter("livro", self.chapter, "m", 8000, [])
        self._mark_used(path, time.time() - 40 * 86400)
        self.assertIsNotNone(inc.load_chapter("livro", self.chapter, "m", 8000))
        self.assertEqual(inc.prune_cache(max_age_days=30)["files"], 0)
        self.assertTrue(path.exists())

    def test_age_zero_disables_age_pruning(self):
        path = inc.save_chapter("livro", self.chapter, "m", 8000, [])
        self._mark_used(path, time.time() - 400 * 86400)
        self.assertEqual(inc.prune_cache(max_age_days=0)["files"], 0)
        self.assertTrue(path.exists())

    def test_removes_stale_tmp_but_keeps_fresh(self):
        book = inc._book_dir("livro")
        book.mkdir(parents=True)
        old_tmp = book / "velho.json.tmp"
        fresh_tmp = book / "novo.json.tmp"
        old_tmp.write_text("{}", encoding="utf-8")
        fresh_tmp.write_text("{}", encoding="utf-8")
        self._age(old_tmp, 2 / 24)

        inc.prune_cache(max_age_days=30)

        self.assertFalse(old_tmp.exists())
        self.assertTrue(fresh_tmp.exists())

    def test_keeps_other_models_with_current_prompt(self):
        path = inc.save_chapter("livro", self.chapter, "outro-modelo", 4000, [])
        self.assertEqual(inc.prune_cache(max_age_days=30)["files"], 0)
        self.assertTrue(path.exists())

    def test_existing_files_are_imported_into_a_new_index(self):
        book = inc._book_dir("livro")
        chapter = inc._chapter_path("livro", self.chapter, "m", 8000)
        inc._write_json(chapter, {
            "version": inc.CACHE_VERSION,
            "book_hash": "livro",
            "chapter_hash": inc._md5(self.chapter.text),
            "model": "m",
            "block_size": 8000,
            "prompt": inc.ANALYZE_PROMPT_FINGERPRINT,
            "segments": [],
        })
        self.assertTrue(book.is_dir())
        self.assertFalse(inc._index_path().exists())

        files, size = inc.cache_size("livro")

        self.assertEqual(files, 1)
        self.assertGreater(size, 0)
        self.assertTrue(inc._index_path().exists())

    def test_quota_evicts_least_recently_used_entries(self):
        now = time.time()
        paths = []
        for index, offset in enumerate((300, 200, 100)):
            chapter = split_chapters(
                f"CAPÍTULO {index + 1}\n\n" + "Ana entrou na cozinha. " * 20
            )[0]
            path = inc.save_chapter("livro", chapter, "m", 8000,
                                    [{"text": "x" * 200}])
            self._mark_used(path, now - offset)
            paths.append(path)

        result = inc.prune_cache(max_age_days=0, max_size_mb=0.0008)

        self.assertGreaterEqual(result["evicted"], 1)
        self.assertFalse(paths[0].exists())
        self.assertTrue(paths[-1].exists())
        files, size = inc.cache_size("livro")
        self.assertLessEqual(size, int(0.0008 * 1024 * 1024))

    def test_quota_zero_disables_eviction(self):
        path = inc.save_chapter("livro", self.chapter, "m", 8000, [])
        self._mark_used(path, time.time() - 400 * 86400)

        result = inc.prune_cache(max_age_days=0, max_size_mb=0)

        self.assertEqual(result["evicted"], 0)
        self.assertTrue(path.exists())

    def test_removes_empty_book_directory(self):
        book = inc._book_dir("livro")
        book.mkdir(parents=True)
        stale = book / "velho.json"
        inc._write_json(stale, {"version": 0, "segments": []})

        result = inc.prune_cache(max_age_days=30)

        self.assertFalse(book.exists())
        self.assertEqual(result["dirs"], 1)


class _DummyController(AudiobookController):
    """Controlador sem GUI, para exercitar `_analyze_book` em teste."""

    def __init__(self):
        super().__init__()
        self.progress = []
        self.cache_metrics = []

    def ui_after(self, ms, fn):
        fn()

    def ui_set_progress(self, value, label=""):
        self.progress.append((value, label))

    def ui_set_cache_metrics(self, text):
        self.cache_metrics.append(text)

    def ui_set_action_enabled(self, action, enabled):
        pass

    def ui_set_speed_label(self, text):
        pass

    def ui_set_mode_description(self, text):
        pass

    def ui_show_character_panel(self, visible):
        pass

    def ui_show_sound_panel(self, visible):
        pass

    def ui_set_models(self, models):
        pass

    def ui_set_model(self, model):
        pass

    def ui_get_model(self):
        return "fake-model"

    def ui_get_speed(self):
        return 1.0

    def ui_set_title(self, title):
        pass

    def ui_get_title(self):
        return "Teste"

    def ui_get_author(self):
        return "Autor"

    def ui_set_file_info(self, text):
        pass

    def ui_set_sounds_db(self, text):
        pass

    def ui_render_characters(self):
        pass

    def ui_render_sounds(self):
        pass

    def ui_ask_yes_no(self, *args):
        return True

    def ui_show_warning(self, *args):
        pass

    def ui_show_error(self, *args):
        pass

    def ui_show_info(self, *args):
        pass

    def ui_choose_book(self):
        return ""

    def ui_choose_cover(self):
        return ""

    def ui_choose_analysis(self):
        return ""


class TestCacheMetricsTicker(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.patch = mock.patch.object(
            inc, "CACHE_ROOT", self.root / "chapters"
        )
        self.patch.start()
        self.chapter = split_chapters("CAPÍTULO 1\n\nAna entrou.")[0]

    def tearDown(self):
        self.patch.stop()
        self.tmp.cleanup()

    def test_ticker_refreshes_and_stops(self):
        app = _DummyController()
        calls = []
        app._refresh_cache_metrics = lambda h, n: calls.append((h, n))
        app._cache_metrics_book_hash = "book"
        app._cache_metrics_total_chapters = 3

        app._start_cache_metrics_ticker(interval=0.02)
        try:
            deadline = time.time() + 1.0
            while not calls and time.time() < deadline:
                time.sleep(0.01)
        finally:
            app._stop_cache_metrics_ticker()

        self.assertTrue(calls)
        count = len(calls)
        time.sleep(0.05)
        self.assertEqual(len(calls), count)
        self.assertEqual(calls[0], ("book", 3))

    def test_ticker_shows_lru_flush_writes(self):
        inc.flush_lru()
        inc.save_chapter("book123", self.chapter, "m", 8000, [])
        inc.reset_cache_metrics()
        self.assertIsNotNone(
            inc.load_chapter("book123", self.chapter, "m", 8000))

        app = _DummyController()
        app._cache_metrics_book_hash = "book123"
        app._cache_metrics_total_chapters = 1
        app._start_cache_metrics_ticker(interval=0.02)
        try:
            inc.flush_lru()   # simula o flush periódico em background
            deadline = time.time() + 1.0
            while (not any("1 escrita SQLite" in text
                            for text in app.cache_metrics)
                   and time.time() < deadline):
                time.sleep(0.01)
        finally:
            app._stop_cache_metrics_ticker()

        self.assertTrue(any("1 escrita SQLite" in text
                            for text in app.cache_metrics))
        self.assertTrue(any("1 hit" in text for text in app.cache_metrics))


class TestResumeAnalysis(unittest.TestCase):
    BOOK = (
        "CAPÍTULO 1 — A chegada\n\n"
        "Ana entrou na cozinha e olhou para o irmão.\n\n"
        "— Já chegaste? — perguntou ela.\n\n"
        "CAPÍTULO 2 — A carta\n\n"
        "Pedro abriu a carta devagar e leu duas vezes.\n\n"
        "— Não pode ser — murmurou ele.\n\n"
        "CAPÍTULO 3 — A partida\n\n"
        "Ao amanhecer, os dois partiram sem olhar para trás.\n"
    )

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.book = self.root / "livro.txt"
        self.book.write_text(self.BOOK, encoding="utf-8")

        self.calls = []
        self.state = {"discover": 0}
        # Permite a um teste pedir a paragem depois do N-ésimo bloco.
        self.stop_after = None
        self.controller = None

        async def fake_wait(*args, **kwargs):
            return True

        async def fake_discover(*args, **kwargs):
            self.state["discover"] += 1
            return {"narrator": {"name": "Narrador", "type": "narrator",
                                 "description": "voz"}}

        async def fake_analyze(url, model, block, context, characters, aliases,
                               user_settings=None):
            self.calls.append(block)
            if (self.stop_after is not None and self.controller is not None
                    and len(self.calls) >= self.stop_after):
                self.controller._stop_event.set()
            return {"segments": [{
                "text": block[:80], "character_id": "narrator",
                "emotion": "neutral", "type": "narration",
                "pace": 1.0, "pause_ms": 0,
            }]}

        async def fake_aliases(*args, **kwargs):
            return {}

        def fake_revise(segments, characters, *args, **kwargs):
            return segments, {}, []

        def fake_save(book_path, raw_text, characters, segments, model_name):
            path = self.root / "analysis.json"
            path.write_text(json.dumps({
                "book_file": str(Path(book_path).resolve()),
                "book_hash": inc._md5(raw_text),
                "characters": characters,
                "segments": segments,
            }, ensure_ascii=False), encoding="utf-8")
            return str(path)

        self.patches = [
            mock.patch.object(inc, "CACHE_ROOT", self.root / "chapters"),
            mock.patch.object(ou, "wait_for_model_async", fake_wait),
            mock.patch.object(oa, "discover_characters", fake_discover),
            mock.patch.object(appmod, "analyze_block", fake_analyze),
            mock.patch.object(appmod, "extract_aliases", fake_aliases),
            mock.patch.object(appmod, "save_analysis", fake_save),
            mock.patch.object(rev, "revise_analysis", fake_revise),
        ]
        for patch in self.patches:
            patch.start()

    def tearDown(self):
        for patch in reversed(self.patches):
            patch.stop()
        self.tmp.cleanup()

    def _run(self, app):
        asyncio.run(app._analyze_book())

    def test_run_analysis_activates_periodic_flush(self):
        app = _DummyController()
        events = []

        intervals = []

        @contextmanager
        def fake_flush(interval=None):
            intervals.append(interval)
            events.append("enter")
            try:
                yield
            finally:
                events.append("exit")

        async def fake_analyze():
            events.append("analyze")

        started, stopped = [], []
        app._start_cache_metrics_ticker = lambda: started.append(1)
        app._stop_cache_metrics_ticker = lambda: stopped.append(1)
        app._cache_metrics_book_hash = "book123"
        app._cache_metrics_total_chapters = 1
        app.user_settings = {"cache_lru_flush_interval": 0}
        app._analyze_book = fake_analyze
        with mock.patch.object(appmod, "periodic_lru_flush", fake_flush):
            app._run_analysis()

        self.assertEqual(events, ["enter", "analyze", "exit"])
        self.assertEqual(intervals, [0])   # 0 = desativar o periódico
        self.assertEqual(started, [1])
        self.assertEqual(stopped, [1])
        history = inc.load_cache_history("book123")
        self.assertEqual(len(history), 1)
        self.assertEqual(history[0]["status"], "completed")

    def test_second_run_reuses_every_chapter(self):
        app = _DummyController()
        app.file_path = str(self.book)
        app._production_mode = "novela"

        self._run(app)
        first_calls = len(self.calls)
        first_segments = len(app.segments)
        self.assertGreaterEqual(first_calls, 2)   # 2 capítulos, >= 1 bloco cada
        self.assertGreaterEqual(first_segments, 2)
        self.assertIn("narrator", app.characters)

        # Segunda execução: nada de segmentação volta ao Ollama.
        self.calls.clear()
        app2 = _DummyController()
        app2.file_path = str(self.book)
        app2._production_mode = "novela"
        self._run(app2)

        self.assertEqual(self.calls, [])
        self.assertEqual(self.state["discover"], 1)   # Fase 1 também veio do cache
        self.assertEqual(len(app2.segments), first_segments)

        self.assertTrue(app2.cache_metrics)
        self.assertRegex(app2.cache_metrics[-1], r"\d+ (?:escrita|escritas) SQLite")
        self.assertRegex(app2.cache_metrics[-1], r"Cache: [1-9]\d* hits?")
        self.assertIn("Tempo de Ollama poupado", app2.cache_metrics[-1])

    def test_basalt_troca_o_id_do_ficheiro_pelo_id_do_servidor(self):
        from core import llm_backend as lb

        app = _DummyController()
        app.file_path = str(self.book)
        app._production_mode = "novela"
        app.ui_get_model = lambda: "Muse-Glimmer-1.5-30B-NVFP4.basalt"
        try:
            with mock.patch.object(lb, "active_backend", return_value=lb.BASALT), \
                    mock.patch.object(lb, "basalt_health",
                                      return_value={"max_context": 16384}), \
                    mock.patch.object(lb, "settle_basalt_model_name",
                                      return_value="Muse Glimmer 1.5 30B NVFP4") as settle:
                self._run(app)
        finally:
            lb.reset_configuration()
        settle.assert_called_once_with("Muse-Glimmer-1.5-30B-NVFP4.basalt")
        self.assertEqual(app.model_name, "Muse Glimmer 1.5 30B NVFP4")

    def test_resume_after_interruption_only_reanalyzes_missing_chapters(self):
        app = _DummyController()
        app.file_path = str(self.book)
        app._production_mode = "novela"
        self.controller = app
        self.stop_after = 1   # primeiro capítulo analisado; paragem a seguir

        self._run(app)

        self.assertEqual(len(self.calls), 1)
        self.assertEqual(app.segments, [])   # análise interrompida não é final
        from core.extractor import extract_text
        cached = inc.count_cached_chapters(
            app._incremental_book_hash(),
            split_chapters(extract_text(str(self.book))),
            "fake-model", app.user_settings.get("max_block_size", 6000))
        self.assertEqual(cached, 1)

        # Retomar noutra execução: só os capítulos 2 e 3 vão ao Ollama.
        self.calls.clear()
        self.stop_after = None
        app2 = _DummyController()
        app2.file_path = str(self.book)
        app2._production_mode = "novela"
        self.controller = app2
        self._run(app2)

        self.assertEqual(len(self.calls), 2)
        self.assertGreaterEqual(len(app2.segments), 3)   # 1 cap. do cache + 2 novos
        texts = " ".join(str(seg.get("text", "")) for seg in app2.segments)
        self.assertIn("Ana entrou na cozinha", texts)      # veio do cache
        self.assertIn("Pedro abriu a carta", texts)
        self.assertIn("Ao amanhecer", texts)
        self.assertEqual(self.state["discover"], 1)   # Fase 1 veio do cache

    def test_stop_before_phase2_keeps_completed_chapters(self):
        app = _DummyController()
        app.file_path = str(self.book)
        app._production_mode = "novela"

        self._run(app)  # aquece o cache
        self.calls.clear()

        app2 = _DummyController()
        app2.file_path = str(self.book)
        app2._production_mode = "novela"
        app2._stop_event.set()   # parado logo à entrada
        self._run(app2)

        self.assertEqual(self.calls, [])
        self.assertEqual(app2.segments, [])

    def test_analysis_prunes_stale_cache_files(self):
        stale = inc._book_dir("outro_livro") / "velho.json"
        inc._write_json(stale, {"version": 0, "segments": []})

        app = _DummyController()
        app.file_path = str(self.book)
        app._production_mode = "novela"
        self._run(app)

        self.assertFalse(stale.exists())

    def test_cache_hash_ignores_test_mode_truncation(self):
        app = _DummyController()
        app.file_path = str(self.book)
        app.raw_text = self.BOOK[:60]          # simula o texto truncado
        app._full_text_hash = "hash-do-livro-inteiro"
        self.assertEqual(app._incremental_book_hash(), "hash-do-livro-inteiro")

    def test_cache_hash_falls_back_to_the_file(self):
        from core.analysis_cache import compute_book_hash
        from core.extractor import extract_text

        app = _DummyController()
        app.file_path = str(self.book)
        expected = compute_book_hash(extract_text(str(self.book)))
        self.assertEqual(app._incremental_book_hash(), expected)

    def test_changing_model_reanalyzes(self):
        app = _DummyController()
        app.file_path = str(self.book)
        app._production_mode = "novela"
        self._run(app)
        self.calls.clear()

        app2 = _DummyController()
        app2.file_path = str(self.book)
        app2._production_mode = "novela"
        app2.ui_get_model = lambda: "outro-modelo"
        self._run(app2)

        self.assertGreaterEqual(len(self.calls), 2)


if __name__ == "__main__":
    unittest.main()
