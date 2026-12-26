# test/test_gemini_audit.py
# ─── Auditoria da análise com a API Gemini (sem rede) ───────────────────────
# Fixa o contrato do cliente REST, do checklist, da validação das respostas,
# do CLI (--motor gemini / auto) e da integração no controlador da GUI.
# Todas as chamadas à API são simuladas: nenhum teste gasta quota.

import argparse
import contextlib
import io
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

from core import analysis_audit, analysis_reviser  # noqa: E402
from core import gemini_audit  # noqa: E402
from core.gemini_audit import (  # noqa: E402
    GEMINI_CHECKLIST, RESPONSE_SCHEMA, GeminiAuditResult, GeminiError,
    audit_with_gemini, candidate_indexes, format_gemini_result,
    gemini_generate_json, load_gemini_settings,
)
from tools import auditar_analise as cli  # noqa: E402
from ui.app import AudiobookController  # noqa: E402


CHARACTERS = {
    "narrator": {"name": "Narrador"},
    "ana": {"name": "Ana", "description": "voz feminina"},
    "bruno": {"name": "Bruno", "description": "voz masculina"},
}

SEGMENTS = [
    {"type": "narration", "text": "A manhã nascia devagar.", "character_id": "narrator"},
    {"type": "dialogue", "text": "— Não sei nada.", "character_id": "narrator"},
    {"type": "dialogue_tag", "text": "— disse ele, baixinho.", "character_id": "narrator"},
    {"type": "dialogue", "text": "— Eu sei tudo.", "character_id": "ana"},
    {"type": "narration", "text": "O silêncio encheu a sala.", "character_id": "narrator"},
    {"type": "dialogue", "text": "— Vem cá.", "character_id": "narrator"},
    {"type": "dialogue", "text": "— Obrigado.", "character_id": "bruno"},
]

GEMINI_CFG = {
    "enabled": True, "all_speakers": True, "api_key": "chave-teste",
    "api_key_source": "definições", "model": "gemini-teste",
}


def _result(corrections=None, details=None, scope="todos", **extra):
    data = dict(
        corrections=corrections or {},
        details=details or [],
        checklist=list(GEMINI_CHECKLIST),
        scope=scope,
        candidates=1,
        batches=1,
        calls_ok=1,
        calls_failed=0,
        errors=[],
        model="gemini-teste",
    )
    data.update(extra)
    return GeminiAuditResult(**data)


def _write_analysis(folder: Path, segments=None, name="livro.analysis.json") -> Path:
    data = {
        "version": "1.0",
        "book_file": str(folder / "livro.epub"),
        "book_hash": "a1b2c3d4e5f60718293a4b5c6d7e8f90",
        "created_at": "2026-01-01T00:00:00",
        "ollama_model": "modelo-teste",
        "characters": json.loads(json.dumps(CHARACTERS)),
        "segments": json.loads(json.dumps(segments or SEGMENTS)),
        "aliases": {"ana": ["garota"]},
        "sound_events": [{"sounds": [], "music": None}],
    }
    path = folder / name
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


# ─── Cliente REST ───────────────────────────────────────────────────────────

class _FakeResponse:
    def __init__(self, status_code=200, payload=None, text=""):
        self.status_code = status_code
        self._payload = payload
        self.text = text

    def json(self):
        if isinstance(self._payload, Exception):
            raise self._payload
        return self._payload


class TestGeminiClient(unittest.TestCase):
    def test_missing_key_raises_clear_error(self):
        with self.assertRaises(GeminiError) as ctx:
            gemini_generate_json("olá", api_key="")
        self.assertIn("GEMINI_API_KEY", str(ctx.exception))

    def test_request_shape_and_parse(self):
        captured = {}

        def fake_post(url, headers=None, json=None, timeout=None):
            captured.update(url=url, headers=headers, body=json, timeout=timeout)
            return _FakeResponse(payload={
                "candidates": [{"content": {"parts": [
                    {"text": '{"correcoes": []}'}
                ]}}]
            })

        with mock.patch("core.gemini_audit.requests.post", fake_post):
            data = gemini_generate_json(
                "prompt de teste", api_key="segredo", model="gemini-teste",
                schema=RESPONSE_SCHEMA, timeout=5,
            )

        self.assertEqual(data, {"correcoes": []})
        self.assertNotIn("segredo", captured["url"])
        self.assertEqual(captured["headers"]["x-goog-api-key"], "segredo")
        self.assertTrue(captured["url"].endswith(
            "/models/gemini-teste:generateContent"
        ))
        self.assertEqual(
            captured["body"]["generationConfig"]["responseMimeType"],
            "application/json",
        )
        self.assertIn("responseJsonSchema", captured["body"]["generationConfig"])
        self.assertNotIn("responseSchema", captured["body"]["generationConfig"])
        self.assertEqual(captured["timeout"], 5)

    def test_accepts_fenced_json_and_reports_bad_json(self):
        fenced = _FakeResponse(payload={
            "candidates": [{"content": {"parts": [
                {"text": '```json\n{"correcoes": []}\n```'}
            ]}}]
        })
        with mock.patch("core.gemini_audit.requests.post", lambda *a, **k: fenced):
            data = gemini_generate_json("p", api_key="k")
        self.assertEqual(data, {"correcoes": []})

        broken = _FakeResponse(payload={
            "candidates": [{"content": {"parts": [{"text": "não é json"}]}}]
        })
        with mock.patch("core.gemini_audit.requests.post", lambda *a, **k: broken):
            with self.assertRaises(GeminiError) as ctx:
                gemini_generate_json("p", api_key="k")
        self.assertTrue(ctx.exception.retryable)

    def test_accepts_json_with_unescaped_quotes_and_newlines(self):
        texto = (
            '{"correcoes": [{"id": 1, "falante": "Ana", "confianca": "alta", '
            '"motivo": "Ela disse "olá"\ne saiu."}]}'
        )
        resp = _FakeResponse(payload={
            "candidates": [{"content": {"parts": [{"text": texto}]}}]
        })
        with mock.patch("core.gemini_audit.requests.post", lambda *a, **k: resp):
            data = gemini_generate_json("p", api_key="k")
        self.assertEqual(data["correcoes"][0]["motivo"],
                         'Ela disse "olá"\ne saiu.')

    def test_blocked_prompt_raises(self):
        blocked = _FakeResponse(payload={"promptFeedback": {"blockReason": "SAFETY"}})
        with mock.patch("core.gemini_audit.requests.post", lambda *a, **k: blocked):
            with self.assertRaises(GeminiError) as ctx:
                gemini_generate_json("p", api_key="k", fallback_models=())
        self.assertIn("SAFETY", str(ctx.exception))

    def test_fallback_when_model_is_overloaded_or_retired(self):
        calls = []

        def fake_post(url, headers=None, json=None, timeout=None):
            calls.append(url)
            if "/models/gemini-3.5-flash:" in url:
                return _FakeResponse(
                    status_code=503,
                    payload={"error": {"status": "UNAVAILABLE",
                                       "message": "high demand"}},
                )
            return _FakeResponse(payload={
                "candidates": [{"content": {"parts": [{"text": '{"ok": true}'}]}}]
            })

        with mock.patch("core.gemini_audit.requests.post", fake_post):
            data = gemini_generate_json(
                "p", api_key="k", model="gemini-3.5-flash",
                fallback_models=("gemini-3.5-flash-lite", "gemini-3.8-flash"),
            )
        self.assertEqual(data, {"ok": True})
        self.assertEqual(len(calls), 2)
        self.assertTrue(calls[0].endswith("/models/gemini-3.5-flash:generateContent"))
        self.assertTrue(calls[1].endswith("/models/gemini-3.5-flash-lite:generateContent"))

    def test_no_fallback_for_bad_request(self):
        calls = []

        def fake_post(url, headers=None, json=None, timeout=None):
            calls.append(url)
            return _FakeResponse(
                status_code=400,
                payload={"error": {"status": "INVALID_ARGUMENT",
                                   "message": "schema inválido"}},
            )

        with mock.patch("core.gemini_audit.requests.post", fake_post):
            with self.assertRaises(GeminiError) as ctx:
                gemini_generate_json(
                    "p", api_key="k", model="gemini-3.5-flash",
                    fallback_models=("gemini-3.5-flash-lite",),
                )
        self.assertEqual(len(calls), 1)
        self.assertIn("HTTP 400", str(ctx.exception))

    def test_all_models_failing_reports_what_was_tried(self):
        def fake_post(url, headers=None, json=None, timeout=None):
            return _FakeResponse(
                status_code=503,
                payload={"error": {"status": "UNAVAILABLE", "message": "high demand"}},
            )

        with mock.patch("core.gemini_audit.requests.post", fake_post):
            with self.assertRaises(GeminiError) as ctx:
                gemini_generate_json(
                    "p", api_key="k", model="gemini-3.5-flash",
                    fallback_models=("gemini-3.5-flash-lite",),
                )
        msg = str(ctx.exception)
        self.assertIn("Nenhum modelo Gemini respondeu", msg)
        self.assertIn("gemini-3.5-flash-lite", msg)

    def test_http_error_mentions_status_without_leaking_key(self):
        resp = _FakeResponse(
            status_code=429,
            payload={"error": {"status": "RESOURCE_EXHAUSTED",
                               "message": "quota excedida"}},
        )
        with mock.patch("core.gemini_audit.requests.post", lambda *a, **k: resp):
            with self.assertRaises(GeminiError) as ctx:
                gemini_generate_json("p", api_key="segredo", fallback_models=())
        msg = str(ctx.exception)
        self.assertIn("HTTP 429", msg)
        self.assertIn("quota excedida", msg)
        self.assertNotIn("segredo", msg)


# ─── Checklist / definições ─────────────────────────────────────────────────

class TestGeminiSettings(unittest.TestCase):
    def test_reads_from_user_settings(self):
        cfg = load_gemini_settings({
            "usar_gemini_auditoria": True,
            "gemini_auditar_todas": False,
            "gemini_model": "outro-modelo",
            "gemini_api_key": "xyz",
        })
        self.assertTrue(cfg["enabled"])
        self.assertFalse(cfg["all_speakers"])
        self.assertEqual(cfg["model"], "outro-modelo")
        self.assertEqual(cfg["api_key"], "xyz")
        self.assertEqual(cfg["api_key_source"], "definições")

    def test_defaults_and_environment_fallback(self):
        with mock.patch.object(gemini_audit, "USER_SETTINGS_FILE",
                               Path("/nao/existe/user_settings.json")), \
                mock.patch.dict(os.environ, {"GEMINI_API_KEY": "do-ambiente"},
                                clear=False):
            os.environ.pop("GOOGLE_API_KEY", None)
            cfg = load_gemini_settings({})
        self.assertFalse(cfg["enabled"])
        self.assertTrue(cfg["all_speakers"])
        self.assertEqual(cfg["api_key"], "do-ambiente")
        self.assertEqual(cfg["api_key_source"], "ambiente")
        self.assertTrue(cfg["model"])

    def test_checklist_has_ten_criteria(self):
        self.assertEqual(len(GEMINI_CHECKLIST), 10)

    def test_default_model_is_the_working_fallback(self):
        from config.settings import GEMINI_FALLBACK_MODELS, GEMINI_MODEL_DEFAULT

        self.assertEqual(GEMINI_MODEL_DEFAULT, "gemini-3.5-flash-lite")
        self.assertIn(GEMINI_MODEL_DEFAULT, GEMINI_FALLBACK_MODELS)
        self.assertEqual(load_gemini_settings({})["model"], GEMINI_MODEL_DEFAULT)


# ─── Prompt e validação ─────────────────────────────────────────────────────

class TestGeminiAudit(unittest.TestCase):
    def test_candidates_by_scope_and_uniform_limit(self):
        self.assertEqual(candidate_indexes(SEGMENTS, CHARACTERS, "narrador"), [1, 5])
        self.assertEqual(candidate_indexes(SEGMENTS, CHARACTERS, "todos"), [1, 3, 5, 6])
        self.assertEqual(len(candidate_indexes(SEGMENTS, CHARACTERS, "todos", 2)), 2)
        # Prioridade da auditoria: o segmento indicado entra sempre, e a
        # ordem final continua a ser a do livro.
        prior = candidate_indexes(SEGMENTS, CHARACTERS, "todos", 2, priority=[6])
        self.assertEqual(len(prior), 2)
        self.assertIn(6, prior)
        self.assertEqual(prior, sorted(prior))
        nenhum = candidate_indexes(SEGMENTS, CHARACTERS, "todos", 2, priority=[99])
        self.assertEqual(len(nenhum), 2)
        sem_um = candidate_indexes(SEGMENTS, CHARACTERS, "todos", 100, exclude=[1])
        self.assertEqual(len(sem_um), 3)
        self.assertNotIn(1, sem_um)

    def test_prompt_has_checklist_cast_window_and_marks(self):
        prompts = []

        def ask(prompt):
            prompts.append(prompt)
            return {"correcoes": []}

        res = audit_with_gemini(
            SEGMENTS, CHARACTERS, scope="narrador", lote=2, ask_fn=ask,
        )
        self.assertEqual(res.candidates, 2)
        prompt = prompts[0]
        self.assertIn("CHECKLIST DE AUDITORIA", prompt)
        self.assertIn("Tag nominal", prompt)
        self.assertIn("Ana (id: ana; género: feminino", prompt)
        self.assertIn("[[1]] FALA A AVALIAR (falante atual: Narrador)", prompt)
        self.assertIn("— Não sei nada.", prompt)
        # A janela inclui a narração anterior e a fala da Ana (contexto).
        self.assertIn("A manhã nascia devagar.", prompt)
        self.assertIn("Fala de Ana: «— Eu sei tudo.»", prompt)
        # A tag aparece como voz narrativa, não como fala a avaliar.
        self.assertIn("Tag (voz narrativa)", prompt)

    def test_validates_cast_names_and_confidence(self):
        def ask(_prompt):
            return {"correcoes": [
                {"id": 1, "falante": "Ana", "confianca": "alta",
                 "motivo": "A tag anterior nomeia-a"},
                {"id": 2, "falante": "Inventado", "confianca": "alta", "motivo": "x"},
                {"id": 3, "falante": "Bruno", "confianca": "baixa", "motivo": "x"},
            ]}

        res = audit_with_gemini(
            SEGMENTS, CHARACTERS, scope="narrador", lote=8, ask_fn=ask,
        )
        self.assertEqual(res.corrections, {1: "ana"})
        self.assertEqual(len(res.details), 1)
        self.assertEqual(res.details[0]["de"], "narrator")
        self.assertEqual(res.details[0]["para"], "ana")
        self.assertEqual(res.details[0]["confianca"], "alta")
        self.assertEqual(res.calls_ok, 1)

    def test_scope_all_fixes_assigned_speakers_and_requires_high_for_narrator(self):
        segments = json.loads(json.dumps(SEGMENTS)) + [
            {"type": "dialogue", "text": "— Claro.", "character_id": "ana"},
            {"type": "dialogue", "text": "— Espera.", "character_id": "ana"},
        ]

        def ask(_prompt):
            # ids 1..6 = segmentos 1 (narrator), 3 (ana), 5 (narrator),
            # 6 (bruno), 7 (ana) e 8 (ana).
            return {"correcoes": [
                {"id": 1, "falante": "Bruno", "confianca": "alta", "motivo": "tag"},
                {"id": 2, "falante": "Bruno", "confianca": "media", "motivo": "contexto"},
                {"id": 3, "falante": "narrator", "confianca": "alta", "motivo": "já lá está"},
                {"id": 4, "falante": "narrator", "confianca": "media", "motivo": "parece narração"},
                {"id": 5, "falante": "narrator", "confianca": "alta", "motivo": "tag pura"},
                {"id": 6, "falante": "narrator", "confianca": "alta", "motivo": "parece melhor"},
            ]}

        res = audit_with_gemini(
            segments, CHARACTERS, scope="todos", lote=8, ask_fn=ask,
        )
        # 1: narrator→bruno (alta); 3: ana→bruno (média); 5: já era narrator
        # (ignorado); 6: bruno→narrator com confiança média (rejeitado);
        # 7: ana→narrator (alta, motivo cita «tag», aceite); 8: ana→narrator
        # com confiança alta mas sem pista no motivo (rejeitado).
        self.assertEqual(res.corrections, {1: "bruno", 3: "bruno", 7: "narrator"})
        self.assertEqual(res.scope, "todos")

    def test_result_with_failed_batches_is_not_optimistic(self):
        res = _result(
            corrections={}, calls_ok=1, calls_failed=1,
            errors=["lote 2/2: timeout"],
        )
        text = format_gemini_result(res)
        self.assertIn("lotes falhados", text)
        self.assertNotIn("Nenhuma voz mal atribuída encontrada", text)

    def test_first_call_failure_raises(self):
        def ask(_prompt):
            raise GeminiError("quota excedida")

        with self.assertRaises(GeminiError):
            audit_with_gemini(SEGMENTS, CHARACTERS, scope="todos", ask_fn=ask)

    def test_audit_reports_the_model_used_after_fallback(self):
        with mock.patch(
            "core.gemini_audit.gemini_generate_json_with_model",
            return_value=({"correcoes": []}, "gemini-3.5-flash-lite"),
        ):
            res = audit_with_gemini(
                SEGMENTS, CHARACTERS, scope="narrador", api_key="k",
                model="gemini-3.5-flash",
            )
        self.assertEqual(res.model, "gemini-3.5-flash-lite")
        self.assertEqual(res.calls_ok, 1)

    def test_fallback_model_is_remembered_for_the_next_batches(self):
        calls = []

        def fake_generate(prompt, *, api_key, model, timeout, schema):
            calls.append(model)
            return {"correcoes": []}, "gemini-3.5-flash-lite"

        with mock.patch(
            "core.gemini_audit.gemini_generate_json_with_model", fake_generate,
        ):
            res = audit_with_gemini(
                SEGMENTS, CHARACTERS, scope="narrador", lote=1,
                api_key="k", model="gemini-3.5-flash",
            )
        self.assertEqual(calls, ["gemini-3.5-flash", "gemini-3.5-flash-lite"])
        self.assertEqual(res.model, "gemini-3.5-flash-lite")
        self.assertEqual(res.calls_ok, 2)

    def test_later_batch_failure_is_accumulated(self):
        calls = {"n": 0}

        def ask(_prompt):
            calls["n"] += 1
            if calls["n"] == 2:
                raise GeminiError("timeout")
            return {"correcoes": [
                {"id": 1, "falante": "Ana", "confianca": "alta", "motivo": "tag"},
            ]}

        res = audit_with_gemini(
            SEGMENTS, CHARACTERS, scope="todos", lote=2, ask_fn=ask,
        )
        self.assertEqual(res.calls_ok, 1)
        self.assertEqual(res.calls_failed, 1)
        self.assertEqual(len(res.errors), 1)
        self.assertIn("lote 2/2", res.errors[0])
        self.assertIn(1, res.corrections)
        self.assertIn("falha", format_gemini_result(res).lower())

    def test_without_key_and_without_ask_fn_raises_before_calling(self):
        with mock.patch.object(gemini_audit, "USER_SETTINGS_FILE",
                               Path("/nao/existe/user_settings.json")), \
                mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("GEMINI_API_KEY", None)
            os.environ.pop("GOOGLE_API_KEY", None)
            with self.assertRaises(GeminiError) as ctx:
                audit_with_gemini(SEGMENTS, CHARACTERS, scope="narrador")
        self.assertIn("GEMINI_API_KEY", str(ctx.exception))

    def test_engine_changes_report_title(self):
        for engine, title in (
            ("gemini", "AUDITORIA GEMINI"),
            ("cloudflare", "AUDITORIA CLOUDFLARE"),
            ("openrouter", "AUDITORIA OPENROUTER"),
            ("multi", "AUDITORIA IA"),
        ):
            text = format_gemini_result(_result(engine=engine), characters=CHARACTERS)
            self.assertIn(title, text)

    def test_temporary_error_is_retried_with_backoff(self):
        prompts = []

        def ask(prompt):
            prompts.append(prompt)
            if len(prompts) < 3:
                raise GeminiError("Gemini respondeu HTTP 503.", status_code=503)
            return {"correcoes": []}

        logs = []
        res = audit_with_gemini(
            SEGMENTS, CHARACTERS, api_key="chave-teste", model="gemini-teste",
            ask_fn=ask, log_fn=logs.append, lote_pausa=0.0, lote_espera=0.0,
            lote_tentativas=3,
        )
        self.assertEqual(res.calls_ok, 1)
        self.assertEqual(res.errors, [])
        self.assertEqual(len(prompts), 3)
        self.assertTrue(any("nova tentativa" in line for line in logs))

    def test_permanent_error_is_not_retried(self):
        calls = []

        def ask(prompt):
            calls.append(prompt)
            raise GeminiError("A API Gemini devolveu uma resposta vazia.")

        with self.assertRaises(GeminiError):
            audit_with_gemini(
                SEGMENTS, CHARACTERS, api_key="chave-teste", model="gemini-teste",
                ask_fn=ask, lote_pausa=0.0, lote_espera=0.0,
            )
        self.assertEqual(len(calls), 1)

    def test_invalid_json_is_retried_as_temporary(self):
        prompts = []

        def ask(prompt):
            prompts.append(prompt)
            if len(prompts) < 2:
                raise GeminiError(
                    "A resposta da API Gemini não é JSON válido.", retryable=True,
                )
            return {"correcoes": []}

        res = audit_with_gemini(
            SEGMENTS, CHARACTERS, api_key="chave-teste", model="gemini-teste",
            ask_fn=ask, lote_pausa=0.0, lote_espera=0.0, lote_tentativas=2,
        )
        self.assertEqual(res.calls_ok, 1)
        self.assertEqual(res.errors, [])
        self.assertEqual(len(prompts), 2)

    def test_pause_between_batches_only_for_real_asks(self):
        many = [
            {"type": "dialogue", "text": f"— Fala {n}.", "character_id": "narrator"}
            for n in range(10)
        ]

        def ask(prompt):
            return {"correcoes": []}

        with mock.patch("core.gemini_audit.time.sleep") as sleep:
            audit_with_gemini(
                many, CHARACTERS, api_key="chave-teste", model="gemini-teste",
                ask_fn=ask, lote_pausa=5.0,
            )
        sleep.assert_not_called()
        ask.real = True
        with mock.patch("core.gemini_audit.time.sleep") as sleep:
            audit_with_gemini(
                many, CHARACTERS, api_key="chave-teste", model="gemini-teste",
                ask_fn=ask, lote_pausa=5.0,
            )
        self.assertTrue(sleep.called)
        self.assertEqual(sleep.call_args_list[0].args[0], 5.0)


# ─── CLI ────────────────────────────────────────────────────────────────────

class TestGeminiCli(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.path = _write_analysis(self.root)
        self._patches = [
            mock.patch.object(analysis_audit, "AUDIT_HISTORY_DIR",
                              self.root / "audit_history"),
            mock.patch.object(cli, "migrate_legacy_histories", lambda: None),
            mock.patch.object(cli, "load_gemini_settings", lambda *a, **k: dict(GEMINI_CFG)),
            mock.patch.object(gemini_audit, "load_gemini_settings",
                              lambda *a, **k: dict(GEMINI_CFG)),
        ]
        for patch in self._patches:
            patch.start()

    def tearDown(self):
        for patch in reversed(self._patches):
            patch.stop()
        self.tmp.cleanup()

    def _run(self, *extra):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            code = cli.main([str(self.path), "--sem-texto", "--top", "3", *extra])
        return code, out.getvalue()

    def test_report_only_shows_gemini_proposals_and_does_not_write(self):
        before = self.path.read_text(encoding="utf-8")
        res = _result(
            corrections={0: "ana"},
            details=[{"id": 0, "de": "narrator", "para": "ana",
                      "confianca": "alta", "motivo": "A tag nomeia Ana",
                      "texto": "— Não sei nada."}],
            scope="todos",
        )
        with mock.patch.object(cli, "audit_with_gemini", return_value=res) as called:
            code, out = self._run("--motor", "gemini")

        self.assertEqual(code, 0)
        self.assertEqual(self.path.read_text(encoding="utf-8"), before)
        self.assertFalse(self.path.with_suffix(".json.bak").exists())
        self.assertIn("AUDITORIA GEMINI", out)
        self.assertIn("Narrador → Ana", out)
        self.assertIn("A tag nomeia Ana", out)
        self.assertEqual(called.call_args.kwargs["scope"], "todos")

    def test_corrigir_gemini_applies_with_backup_and_history(self):
        res = _result(
            corrections={1: "ana"},
            details=[{"id": 1, "de": "narrator", "para": "ana",
                      "confianca": "alta", "motivo": "A tag nomeia Ana",
                      "texto": "— Não sei nada."}],
        )
        with mock.patch.object(cli, "audit_with_gemini", return_value=res) as called:
            code, out = self._run("--corrigir", "--motor", "gemini", "--sem-confirmar")

        data = json.loads(self.path.read_text(encoding="utf-8"))
        self.assertEqual(code, 0)
        self.assertEqual(data["segments"][1]["character_id"], "ana")
        self.assertEqual(data["aliases"], {"ana": ["garota"]})
        self.assertIn("Gemini CLI", data["correction_note"])
        self.assertIn("A tag nomeia Ana", out)
        self.assertTrue(self.path.with_suffix(".json.bak").is_file())
        self.assertEqual(called.call_args.kwargs["scope"], "todos")
        runs = analysis_audit.load_audit_history(
            data["book_file"], str(self.path), data["book_hash"],
        )
        self.assertEqual(runs[-1]["model"], "gemini-teste (correção Gemini CLI)")

    def test_corrigir_gemini_so_narrador_uses_narrator_scope(self):
        res = _result(corrections={}, scope="narrador")
        with mock.patch.object(cli, "audit_with_gemini", return_value=res) as called:
            code, _out = self._run(
                "--corrigir", "--motor", "gemini", "--so-narrador", "--sem-confirmar",
            )
        self.assertEqual(code, 0)
        self.assertEqual(called.call_args.kwargs["scope"], "narrador")
        self.assertEqual(called.call_args.kwargs["max_segmentos"], 300)

    def test_corrigir_gemini_without_key_returns_error_and_keeps_file(self):
        before = self.path.read_text(encoding="utf-8")
        with mock.patch.object(cli, "audit_with_gemini",
                                side_effect=GeminiError("Falta a chave da API Gemini.")):
            code, _out = self._run("--corrigir", "--motor", "gemini", "--sem-confirmar")
        self.assertEqual(code, 1)
        self.assertEqual(self.path.read_text(encoding="utf-8"), before)
        self.assertFalse(self.path.with_suffix(".json.bak").exists())

    def test_report_only_without_key_keeps_rule_report(self):
        with mock.patch.object(cli, "audit_with_gemini",
                                side_effect=GeminiError("Falta a chave da API Gemini.")):
            code, out = self._run("--motor", "gemini")
        self.assertEqual(code, 0)
        self.assertIn("AUDITORIA DE ATRIBUIÇÃO DE FALAS", out)
        self.assertIn("Auditoria Gemini não disponível", out)

    def _cloud_cfg(self, engine):
        return {
            "engine": engine,
            "cloudflare_account_id": "conta-teste",
            "cloudflare_api_token": "token-teste",
            "cloudflare_model": "@cf/zai-org/glm-4.7-flash",
            "cloudflare_ready": engine == "cloudflare",
            "openrouter_api_key": "sk-or-teste",
            "openrouter_ready": engine == "openrouter",
            "openrouter_model": "z-ai/glm-5.3:free",
        }

    def test_report_only_cloudflare_uses_audit_with_ai(self):
        res = _result(
            corrections={}, engine="cloudflare", model="@cf/zai-org/glm-4.7-flash",
        )
        fake_ask = lambda prompt: ({}, "x")  # noqa: E731
        with mock.patch.object(cli, "audit_with_gemini", return_value=res) as called, \
                mock.patch("core.cloud_audit.load_cloud_settings",
                           return_value=self._cloud_cfg("cloudflare")), \
                mock.patch("core.cloud_audit.make_ai_ask",
                           return_value=(fake_ask, "Cloudflare Workers AI")) as made:
            code, out = self._run("--motor", "cloudflare")
        self.assertEqual(code, 0)
        self.assertIn("AUDITORIA CLOUDFLARE", out)
        made.assert_called_once()
        kwargs = called.call_args.kwargs
        self.assertEqual(kwargs["engine"], "cloudflare")
        self.assertIs(kwargs["ask_fn"], fake_ask)

    def test_corrigir_cloudflare_uses_ai_instead_of_ollama(self):
        res = _result(
            corrections={1: "ana"},
            details=[{"id": 1, "de": "narrator", "para": "ana",
                      "confianca": "alta", "motivo": "A tag nomeia Ana",
                      "texto": "— Não sei nada."}],
            engine="cloudflare", model="@cf/zai-org/glm-4.7-flash",
        )
        fake_ask = lambda prompt: ({}, "x")  # noqa: E731
        with mock.patch.object(cli, "audit_with_gemini", return_value=res) as called, \
                mock.patch.object(cli, "_corrigir_ollama") as ollama, \
                mock.patch("core.cloud_audit.load_cloud_settings",
                           return_value=self._cloud_cfg("cloudflare")), \
                mock.patch("core.cloud_audit.make_ai_ask",
                           return_value=(fake_ask, "Cloudflare Workers AI @cf/zai-org/glm-4.7-flash")):
            code, _out = self._run(
                "--corrigir", "--motor", "cloudflare", "--sem-confirmar",
            )
        data = json.loads(self.path.read_text(encoding="utf-8"))
        self.assertEqual(code, 0)
        ollama.assert_not_called()
        self.assertEqual(data["segments"][1]["character_id"], "ana")
        self.assertIn("correção assistida IA CLI", data["correction_note"])
        self.assertEqual(called.call_args.kwargs["engine"], "cloudflare")
        self.assertIs(called.call_args.kwargs["ask_fn"], fake_ask)
        runs = analysis_audit.load_audit_history(
            data["book_file"], str(self.path), data["book_hash"],
        )
        self.assertEqual(
            runs[-1]["model"],
            "Cloudflare Workers AI @cf/zai-org/glm-4.7-flash (correção IA CLI)",
        )

    def test_report_only_openrouter_uses_engine_openrouter(self):
        res = _result(corrections={}, engine="openrouter", model="z-ai/glm-5.3:free")
        fake_ask = lambda prompt: ({}, "x")  # noqa: E731
        with mock.patch.object(cli, "audit_with_gemini", return_value=res) as called, \
                mock.patch("core.cloud_audit.load_cloud_settings",
                           return_value=self._cloud_cfg("openrouter")), \
                mock.patch("core.cloud_audit.make_ai_ask",
                           return_value=(fake_ask, "OpenRouter z-ai/glm-5.3:free")) as made:
            code, out = self._run("--motor", "openrouter")
        self.assertEqual(code, 0)
        self.assertIn("AUDITORIA OPENROUTER", out)
        made.assert_called_once()
        self.assertEqual(called.call_args.kwargs["engine"], "openrouter")
        self.assertIs(called.call_args.kwargs["ask_fn"], fake_ask)

    def test_auto_follows_the_checklist(self):
        with mock.patch.object(cli, "load_gemini_settings",
                               lambda *a, **k: {"enabled": True}):
            self.assertEqual(cli._motor_escolhido(argparse.Namespace(motor="auto")), "gemini")
        with mock.patch.object(cli, "load_gemini_settings",
                               lambda *a, **k: {"enabled": False}):
            self.assertEqual(cli._motor_escolhido(argparse.Namespace(motor="auto")), "ollama")
        self.assertEqual(cli._motor_escolhido(argparse.Namespace(motor="ollama")), "ollama")
        with mock.patch.object(cli, "load_gemini_settings",
                               lambda *a, **k: {"enabled": False, "all_speakers": False}):
            self.assertEqual(
                cli._gemini_scope(argparse.Namespace(todas=False, so_narrador=False)),
                "narrador",
            )
        self.assertEqual(
            cli._gemini_scope(argparse.Namespace(todas=True, so_narrador=False)),
            "todos",
        )


# ─── Controlador da GUI ─────────────────────────────────────────────────────

class _GeminiHost(AudiobookController):
    """Controlador mínimo para os botões «Auditar análise» e «Corrigir falas»."""

    def __init__(self, analysis_file: str, user_settings=None):
        self._audit_active = False
        self._correction_active = False
        self._analysis_active = False
        self._generation_active = False
        self._production_mode = "novela"
        self.current_analysis_file = analysis_file
        self.file_path = str(Path(analysis_file).parent / "livro.epub")
        self.raw_text = ""
        self._full_text_hash = ""
        self.characters = {}
        self.segments = []
        self.aliases = {}
        self.user_settings = dict(user_settings or {})
        self.model_name = "modelo-teste"
        self.ollama_base_url = "http://127.0.0.1:11434"
        self.answer = True
        self.logs: list[str] = []
        self.actions: list[tuple[str, bool]] = []
        self.progress: list[tuple[float, str]] = []
        self.dialogs: list[tuple[str, str]] = []
        self.rendered = 0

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

    def ui_ask_yes_no(self, title, message):
        self.dialogs.append((title, message))
        return self.answer

    def ui_render_characters(self):
        self.rendered += 1

    def ui_show_warning(self, *args):
        self.logs.append("WARN: " + " | ".join(str(a) for a in args))

    def ui_show_info(self, *args):
        pass


class TestGeminiController(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.path = _write_analysis(self.root)
        self._history = mock.patch.object(
            analysis_audit, "AUDIT_HISTORY_DIR", self.root / "audit_history"
        )
        self._history.start()

    def tearDown(self):
        self._history.stop()
        self.tmp.cleanup()

    def _host(self, user_settings=None):
        settings = {
            "usar_gemini_auditoria": True,
            "gemini_auditar_todas": True,
            "gemini_model": "gemini-teste",
            "gemini_api_key": "chave-teste",
        }
        if user_settings is not None:
            settings.update(user_settings)
        return _GeminiHost(str(self.path), settings)

    def test_run_gemini_corrections_applies_after_confirmation(self):
        host = self._host()
        res = _result(
            corrections={1: "bruno", 3: "bruno"},
            details=[
                {"id": 1, "de": "narrator", "para": "bruno",
                 "confianca": "alta", "motivo": "tag", "texto": "— Não sei nada."},
                {"id": 3, "de": "ana", "para": "bruno",
                 "confianca": "media", "motivo": "contexto", "texto": "— Eu sei tudo."},
            ],
        )
        with mock.patch("core.gemini_audit.audit_with_gemini",
                        return_value=res) as called:
            host._run_speaker_corrections(str(self.path))

        data = json.loads(self.path.read_text(encoding="utf-8"))
        self.assertEqual(data["segments"][1]["character_id"], "bruno")
        self.assertEqual(data["segments"][3]["character_id"], "bruno")
        self.assertEqual(host.segments[1]["character_id"], "bruno")
        self.assertIn("IA", data["correction_note"])
        self.assertTrue(self.path.with_suffix(".json.bak").is_file())
        logs = "\n".join(host.logs)
        self.assertIn("com IA (Gemini → Cloudflare → OpenRouter, todas as falas)", logs)
        self.assertIn("Narrador → Bruno", logs)
        self.assertIn("Ana → Bruno", logs)
        self.assertIn("2 fala(s) corrigida(s) e guardada(s)", logs)
        self.assertTrue(host.dialogs)
        self.assertEqual(host.rendered, 1)
        self.assertEqual(called.call_args.kwargs["scope"], "todos")
        # Falas no narrador (1 e 5) indicadas pela auditoria para rever primeiro.
        self.assertEqual(called.call_args.kwargs["priority_indexes"], [1, 5])
        runs = analysis_audit.load_audit_history(
            data["book_file"], str(self.path), data["book_hash"],
        )
        self.assertEqual(runs[-1]["model"], "gemini-teste (correção IA)")

    def test_zero_speeches_reports_clearly_and_skips_api(self):
        self.path = _write_analysis(self.root, segments=[
            {"type": "narration", "text": "A manhã nascia devagar.",
             "character_id": "narrator"},
        ])
        host = self._host()
        with mock.patch("core.gemini_audit.audit_with_gemini") as called:
            host._run_speaker_corrections(str(self.path))
        called.assert_not_called()
        self.assertIn("Não há falas para corrigir", "\n".join(host.logs))
        self.assertFalse(host._correction_active)

    def test_cancel_keeps_the_analysis_untouched(self):
        host = self._host()
        host.answer = False
        before = self.path.read_text(encoding="utf-8")
        res = _result(
            corrections={1: "bruno"},
            details=[{"id": 1, "de": "narrator", "para": "bruno",
                      "confianca": "alta", "motivo": "tag", "texto": "— Não sei nada."}],
        )
        with mock.patch("core.gemini_audit.audit_with_gemini", return_value=res):
            host._run_speaker_corrections(str(self.path))
        self.assertEqual(self.path.read_text(encoding="utf-8"), before)
        self.assertFalse(self.path.with_suffix(".json.bak").exists())
        self.assertIn("descartadas", "\n".join(host.logs))

    def test_missing_key_logs_a_clear_error(self):
        host = self._host()
        with mock.patch("core.gemini_audit.audit_with_gemini",
                        side_effect=GeminiError("Falta a chave da API Gemini.")):
            host._run_speaker_corrections(str(self.path))
        logs = "\n".join(host.logs)
        self.assertIn("Auditoria IA não disponível", logs)
        self.assertIn("Falta a chave", logs)
        self.assertFalse(host._correction_active)

    def test_public_correct_allows_gemini_all_without_narrator_candidates(self):
        # Só há falas já atribuídas: com o âmbito «todas», a correção não pode
        # parar no aviso «Não há falas no narrador».
        segments = [
            {"type": "dialogue", "text": "— Eu sei tudo.", "character_id": "ana"},
            {"type": "dialogue", "text": "— Obrigado.", "character_id": "bruno"},
        ]
        self.path = _write_analysis(self.root, segments=segments)
        host = self._host()
        res = _result(corrections={}, scope="todos", candidates=2)
        with mock.patch("core.gemini_audit.audit_with_gemini", return_value=res):
            host.correct_speaker_attribution()
            deadline = time.time() + 5.0
            while host._correction_active and time.time() < deadline:
                time.sleep(0.01)
        logs = "\n".join(host.logs)
        self.assertNotIn("Não há falas no narrador", logs)
        self.assertIn("A IA não propôs alterações", logs)
        self.assertIn(("correct", False), host.actions)
        self.assertIn(("correct", True), host.actions)

    def test_audit_button_adds_gemini_proposals_when_checklist_is_on(self):
        host = self._host()
        res = _result(
            corrections={1: "ana"},
            details=[{"id": 1, "de": "narrator", "para": "ana",
                      "confianca": "alta", "motivo": "A tag nomeia Ana",
                      "texto": "— Não sei nada."}],
        )
        with mock.patch("core.gemini_audit.audit_with_gemini",
                        return_value=res) as called:
            host.audit_analysis()
            deadline = time.time() + 5.0
            while host._audit_active and time.time() < deadline:
                time.sleep(0.01)
        logs = "\n".join(host.logs)
        self.assertIn("AUDITORIA GEMINI", logs)
        self.assertIn("Narrador → Ana", logs)
        self.assertIn("A tag nomeia Ana", logs)
        self.assertEqual(called.call_args.kwargs["scope"], "todos")
        self.assertFalse(host._audit_active)

    def test_audit_button_skips_gemini_when_checklist_is_off(self):
        host = _GeminiHost(str(self.path), {})
        with mock.patch("core.gemini_audit.audit_with_gemini") as called:
            host.audit_analysis()
            deadline = time.time() + 5.0
            while host._audit_active and time.time() < deadline:
                time.sleep(0.01)
        called.assert_not_called()
        logs = "\n".join(host.logs)
        self.assertIn("AUDITORIA DE ATRIBUIÇÃO DE FALAS", logs)
        self.assertNotIn("AUDITORIA GEMINI", logs)

    def test_ollama_path_is_used_when_checklist_is_off(self):
        host = _GeminiHost(str(self.path), {})
        revised = json.loads(json.dumps(SEGMENTS))
        revised[1]["character_id"] = "ana"

        with mock.patch(
            "core.analysis_reviser.revise_analysis",
            return_value=(revised, {1: "ana"}, []),
        ), mock.patch("core.gemini_audit.audit_with_gemini") as called:
            host._run_speaker_corrections(str(self.path))

        called.assert_not_called()
        data = json.loads(self.path.read_text(encoding="utf-8"))
        self.assertEqual(data["segments"][1]["character_id"], "ana")
        runs = analysis_audit.load_audit_history(
            data["book_file"], str(self.path), data["book_hash"],
        )
        self.assertEqual(runs[-1]["model"], "modelo-teste (correção)")


    def test_gemini_nao_reve_enfase_e_passa_a_narracao(self):
        segments = [
            {"type": "narration", "text": "Chamavam-lhe o",
             "character_id": "narrator"},
            {"type": "dialogue", "text": "rei do bairro",
             "character_id": "narrator"},
            {"type": "narration", "text": "e ele gostava.",
             "character_id": "narrator"},
        ]
        self.path = _write_analysis(self.root, segments=segments)
        host = self._host()
        host.raw_text = "Chamavam-lhe o «rei do bairro» e ele gostava."
        res = _result(corrections={}, scope="todos", candidates=0)
        with mock.patch(
            "core.gemini_audit.audit_with_gemini", return_value=res
        ) as called:
            host._run_speaker_corrections(str(self.path))

        data = json.loads(self.path.read_text(encoding="utf-8"))
        self.assertEqual(data["segments"][1]["type"], "narration")
        self.assertEqual(data["segments"][1]["character_id"], "narrator")
        self.assertEqual(called.call_args.kwargs["exclude_indexes"], [1])
        self.assertEqual(called.call_args.kwargs["priority_indexes"], [])
        logs = "\n".join(host.logs)
        self.assertIn("Correções propostas: 1", logs)
        self.assertIn("→ narration (deixa de ser fala)", logs)
        self.assertIn("1 fala(s) corrigida(s)", logs)

    def test_hint_when_key_exists_but_checklist_is_off(self):
        host = _GeminiHost(str(self.path), {
            "usar_gemini_auditoria": False,
            "gemini_api_key": "chave-teste",
        })
        host._hint_gemini_off()
        self.assertIn("A chave Gemini está guardada", "\n".join(host.logs))
        silent = _GeminiHost(str(self.path), {"gemini_api_key": ""})
        silent._hint_gemini_off()
        self.assertEqual(silent.logs, [])
        with mock.patch.dict(os.environ, {"GEMINI_API_KEY": "do-ambiente"}):
            env_host = _GeminiHost(
                str(self.path), {"usar_gemini_auditoria": False},
            )
            env_host._hint_gemini_off()
        self.assertIn("A chave Gemini está no ambiente", "\n".join(env_host.logs))

    def test_hint_when_only_a_cloud_key_exists_but_checklist_is_off(self):
        host = _GeminiHost(str(self.path), {
            "usar_gemini_auditoria": False,
            "cloudflare_account_id": "conta-teste",
            "cloudflare_api_token": "token-teste",
        })
        with mock.patch.dict(os.environ, {"GEMINI_API_KEY": ""}):
            host._hint_gemini_off()
        self.assertIn(
            "chave Cloudflare/OpenRouter guardada", "\n".join(host.logs)
        )
        openrouter_host = _GeminiHost(str(self.path), {
            "usar_gemini_auditoria": False,
            "openrouter_api_key": "sk-or-teste",
        })
        with mock.patch.dict(os.environ, {"GEMINI_API_KEY": ""}):
            openrouter_host._hint_gemini_off()
        self.assertIn(
            "chave Cloudflare/OpenRouter guardada", "\n".join(openrouter_host.logs)
        )


class TestGeminiSettingsUi(unittest.TestCase):
    """O checklist e os campos Gemini existem nas duas GUIs e são guardados."""

    def test_defaults_are_off_and_safe(self):
        from ui.settings_window import DEFAULT_SETTINGS

        self.assertFalse(DEFAULT_SETTINGS["usar_gemini_auditoria"])
        self.assertTrue(DEFAULT_SETTINGS["gemini_auditar_todas"])
        self.assertEqual(DEFAULT_SETTINGS["gemini_api_key"], "")
        self.assertTrue(DEFAULT_SETTINGS["gemini_model"])

    def test_tk_new_key_turns_the_gemini_checklist_on(self):
        from ui import settings_window as sw

        saved = {}
        original = sw.save_settings
        sw.save_settings = lambda s: saved.update(s)
        try:
            win = sw.SettingsWindow.__new__(sw.SettingsWindow)
            win.settings = dict(sw.DEFAULT_SETTINGS)
            win.callback = None
            win._on_close = lambda: None

            class FakeCheck:
                def __init__(self, value):
                    self.value = value

                def get(self):
                    return self.value

            class FakeVar:
                def __init__(self, value):
                    self.value = value

                def get(self):
                    return self.value

            win._check_usar_gemini_auditoria = FakeCheck(False)
            win._check_gemini_auditar_todas = FakeCheck(True)
            win._entry_var_gemini_api_key = FakeVar("chave-nova")
            win._entry_var_gemini_model = FakeVar("gemini-3.5-flash-lite")
            win._save()
        finally:
            sw.save_settings = original

        self.assertTrue(saved["usar_gemini_auditoria"])
        self.assertEqual(saved["gemini_api_key"], "chave-nova")

    def test_tk_existing_key_keeps_the_checklist_off_if_user_unchecked_it(self):
        from ui import settings_window as sw

        saved = {}
        original = sw.save_settings
        sw.save_settings = lambda s: saved.update(s)
        try:
            win = sw.SettingsWindow.__new__(sw.SettingsWindow)
            win.settings = dict(sw.DEFAULT_SETTINGS)
            win.settings["gemini_api_key"] = "chave-antiga"
            win.settings["usar_gemini_auditoria"] = False
            win.callback = None
            win._on_close = lambda: None

            class FakeCheck:
                def __init__(self, value):
                    self.value = value

                def get(self):
                    return self.value

            class FakeVar:
                def __init__(self, value):
                    self.value = value

                def get(self):
                    return self.value

            win._check_usar_gemini_auditoria = FakeCheck(False)
            win._check_gemini_auditar_todas = FakeCheck(True)
            win._entry_var_gemini_api_key = FakeVar("chave-antiga")
            win._entry_var_gemini_model = FakeVar("gemini-3.5-flash-lite")
            win._save()
        finally:
            sw.save_settings = original

        self.assertFalse(saved["usar_gemini_auditoria"])

    def test_qt_save_new_key_turns_the_gemini_checklist_on(self):
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        try:
            from PyQt6.QtWidgets import QApplication
        except Exception as exc:  # pragma: no cover - sem PyQt no ambiente
            self.skipTest(f"PyQt6 indisponível: {exc}")
        from ui import qt_settings as qs
        from ui.settings_window import DEFAULT_SETTINGS

        app = QApplication.instance() or QApplication([])
        self.assertIsNotNone(app)

        class FakeCheck:
            def __init__(self, value):
                self.value = value

            def isChecked(self):
                return self.value

        class FakeText:
            def __init__(self, value):
                self.value = value

            def text(self):
                return self.value

            def currentText(self):
                return self.value

        dialog = qs.QtSettingsDialog.__new__(qs.QtSettingsDialog)
        dialog.settings = dict(DEFAULT_SETTINGS)
        dialog._sliders = {}
        dialog._pause_sliders = {}
        dialog._checks = {"usar_gemini_auditoria": FakeCheck(False)}
        dialog._entries = {
            "gemini_api_key": FakeText("chave-nova"),
            "gemini_model": FakeText("gemini-3.5-flash-lite"),
        }
        dialog._current_model = "gemma4:26b"
        dialog.model_combo = FakeText("gemma4:26b")
        dialog.engine_combo = FakeText("Qwen3")
        dialog._engine_by_label = {"Qwen3": "qwen3"}
        dialog._remember_current_profile = lambda: None
        dialog.accept = lambda: None
        saved = {}
        with mock.patch.object(qs, "save_settings", lambda s: saved.update(s)):
            dialog._save()
        self.assertTrue(dialog.settings["usar_gemini_auditoria"])
        self.assertEqual(dialog.settings["gemini_api_key"], "chave-nova")

    def test_tk_save_persists_gemini_checklist_and_fields(self):
        from ui import settings_window as sw

        saved = {}
        original = sw.save_settings
        sw.save_settings = lambda s: saved.update(s)
        try:
            win = sw.SettingsWindow.__new__(sw.SettingsWindow)
            win.settings = dict(sw.DEFAULT_SETTINGS)
            win.callback = None
            win._on_close = lambda: None

            class FakeCheck:
                def __init__(self, value):
                    self.value = value

                def get(self):
                    return self.value

            class FakeVar:
                def __init__(self, value):
                    self.value = value

                def get(self):
                    return self.value

            win._check_usar_gemini_auditoria = FakeCheck(True)
            win._check_gemini_auditar_todas = FakeCheck(False)
            win._entry_var_gemini_api_key = FakeVar(" chave-nova ")
            win._entry_var_gemini_model = FakeVar("gemini-outro")
            win._save()
        finally:
            sw.save_settings = original

        self.assertTrue(saved["usar_gemini_auditoria"])
        self.assertFalse(saved["gemini_auditar_todas"])
        self.assertEqual(saved["gemini_api_key"], "chave-nova")
        self.assertEqual(saved["gemini_model"], "gemini-outro")

    def test_qt_exposes_checklist_and_fields(self):
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        try:
            from PyQt6.QtWidgets import QApplication, QLineEdit, QVBoxLayout
        except Exception as exc:  # pragma: no cover - sem PyQt no ambiente
            self.skipTest(f"PyQt6 indisponível: {exc}")
        from ui.qt_settings import QtSettingsDialog
        from ui.settings_window import DEFAULT_SETTINGS

        app = QApplication.instance() or QApplication([])
        dialog = QtSettingsDialog.__new__(QtSettingsDialog)
        dialog.settings = dict(DEFAULT_SETTINGS)
        dialog._checks = {}
        dialog._entries = {}
        form = QVBoxLayout()
        for label, key in (
            ("Usar API Gemini", "usar_gemini_auditoria"),
            ("Auditar todas", "gemini_auditar_todas"),
        ):
            QtSettingsDialog._add_checkbox(dialog, form, label, key)
        QtSettingsDialog._add_entry(
            dialog, form, "Chave", "gemini_api_key", password=True,
        )
        QtSettingsDialog._add_entry(dialog, form, "Modelo", "gemini_model")

        self.assertIsNotNone(app)
        self.assertFalse(dialog._checks["usar_gemini_auditoria"].isChecked())
        self.assertTrue(dialog._checks["gemini_auditar_todas"].isChecked())
        self.assertEqual(
            dialog._entries["gemini_model"].text(),
            DEFAULT_SETTINGS["gemini_model"],
        )
        self.assertEqual(
            dialog._entries["gemini_api_key"].echoMode(),
            QLineEdit.EchoMode.Password,
        )

    def test_tk_save_persists_ai_engine_and_cloud_keys(self):
        from ui import settings_window as sw

        saved = {}
        original = sw.save_settings
        sw.save_settings = lambda s: saved.update(s)
        try:
            win = sw.SettingsWindow.__new__(sw.SettingsWindow)
            win.settings = dict(sw.DEFAULT_SETTINGS)
            win.callback = None
            win._on_close = lambda: None

            class FakeCheck:
                def __init__(self, value):
                    self.value = value

                def get(self):
                    return self.value

            class FakeVar:
                def __init__(self, value):
                    self.value = value

                def get(self):
                    return self.value

            win._check_usar_gemini_auditoria = FakeCheck(False)
            win._check_gemini_auditar_todas = FakeCheck(True)
            win.motor_ai_var = FakeVar("Cloudflare Workers AI (GLM-4.7-Flash)")
            win._motor_ai_by_label = {
                "Cloudflare Workers AI (GLM-4.7-Flash)": "cloudflare",
            }
            win._entry_var_gemini_api_key = FakeVar("")
            win._entry_var_gemini_model = FakeVar("gemini-3.5-flash-lite")
            win._entry_var_cloudflare_account_id = FakeVar(" conta-1 ")
            win._entry_var_cloudflare_api_token = FakeVar(" token-1 ")
            win._entry_var_openrouter_api_key = FakeVar("")
            win._save()
        finally:
            sw.save_settings = original

        self.assertEqual(saved["motor_auditoria"], "cloudflare")
        self.assertEqual(saved["cloudflare_account_id"], "conta-1")
        self.assertEqual(saved["cloudflare_api_token"], "token-1")
        self.assertEqual(saved["openrouter_api_key"], "")
        # Pôr uma chave Cloudflare também liga o checklist de auditoria com IA.
        self.assertTrue(saved["usar_gemini_auditoria"])

    def test_qt_save_persists_ai_engine_and_cloud_keys(self):
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        try:
            from PyQt6.QtWidgets import QApplication
        except Exception as exc:  # pragma: no cover - sem PyQt no ambiente
            self.skipTest(f"PyQt6 indisponível: {exc}")
        from ui import qt_settings as qs
        from ui.settings_window import DEFAULT_SETTINGS

        app = QApplication.instance() or QApplication([])
        self.assertIsNotNone(app)

        class FakeCheck:
            def __init__(self, value):
                self.value = value

            def isChecked(self):
                return self.value

        class FakeText:
            def __init__(self, value):
                self.value = value

            def text(self):
                return self.value

            def currentText(self):
                return self.value

        dialog = qs.QtSettingsDialog.__new__(qs.QtSettingsDialog)
        dialog.settings = dict(DEFAULT_SETTINGS)
        dialog._sliders = {}
        dialog._pause_sliders = {}
        dialog._checks = {"usar_gemini_auditoria": FakeCheck(False)}
        dialog._entries = {
            "cloudflare_account_id": FakeText("conta-1"),
            "cloudflare_api_token": FakeText("token-1"),
            "openrouter_api_key": FakeText(""),
        }
        dialog.ai_engine_combo = FakeText("OpenRouter (GLM-5.3:free)")
        dialog._ai_engine_by_label = {
            "OpenRouter (GLM-5.3:free)": "openrouter",
        }
        dialog._current_model = "gemma4:26b"
        dialog.model_combo = FakeText("gemma4:26b")
        dialog.engine_combo = FakeText("Qwen3")
        dialog._engine_by_label = {"Qwen3": "qwen3"}
        dialog._remember_current_profile = lambda: None
        dialog.accept = lambda: None
        saved = {}
        with mock.patch.object(qs, "save_settings", lambda s: saved.update(s)):
            dialog._save()
        self.assertEqual(dialog.settings["motor_auditoria"], "openrouter")
        self.assertEqual(dialog.settings["cloudflare_account_id"], "conta-1")
        self.assertEqual(dialog.settings["cloudflare_api_token"], "token-1")
        self.assertTrue(dialog.settings["usar_gemini_auditoria"])


if __name__ == "__main__":
    unittest.main()
