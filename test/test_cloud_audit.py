# test/test_cloud_audit.py
# Testes do motor alternativo da auditoria: Cloudflare Workers AI
# (GLM-4.7-Flash) e OpenRouter (GLM-5.3:free), com o mesmo checklist e janela
# de cena do Gemini. Sem rede: `requests.post` é substituído.

import json
import os
import unittest
from unittest import mock

import requests

from core import cloud_audit, gemini_audit
from core.cloud_audit import (
    audit_with_ai, cloudflare_generate_json, describe_engine,
    load_cloud_settings, make_ai_ask, openrouter_generate_json,
)
from core.gemini_audit import GeminiError

CHARACTERS = {
    "narrator": {"name": "Narrador", "description": "narra a história"},
    "ana": {"name": "Ana", "description": "voz feminina"},
    "bruno": {"name": "Bruno", "description": "voz masculina"},
}
SEGMENTS = [
    {"type": "narration", "text": "A manhã nascia devagar.", "character_id": "narrator"},
    {"type": "dialogue", "text": "— Não sei nada.", "character_id": "narrator"},
    {"type": "narration", "text": "O silêncio encheu a sala.", "character_id": "narrator"},
    {"type": "dialogue", "text": "— Eu sei tudo.", "character_id": "ana"},
    {"type": "narration", "text": "Ana sorriu.", "character_id": "narrator"},
]

CF_MODEL = "@cf/zai-org/glm-4.7-flash"
OR_MODEL = "z-ai/glm-5.3:free"


class _FakeResponse:
    def __init__(self, status_code=200, payload=None, text=""):
        self.status_code = status_code
        self._payload = payload
        self.text = text if text else json.dumps(payload or {})

    def json(self):
        if self._payload is None:
            raise ValueError("sem JSON")
        return self._payload


def _gem_cfg(model="gemini-teste", key="chave-gemini"):
    return {
        "enabled": True, "all_speakers": True, "api_key": key, "model": model,
    }


def _cloud_cfg(engine="auto", cf=True, orr=False):
    return {
        "engine": engine,
        "cloudflare_ready": cf,
        "cloudflare_account_id": "conta" if cf else "",
        "cloudflare_api_token": "token" if cf else "",
        "cloudflare_model": CF_MODEL,
        "openrouter_ready": orr,
        "openrouter_api_key": "sk-or" if orr else "",
        "openrouter_model": OR_MODEL,
    }


class TestCloudflareClient(unittest.TestCase):
    def test_request_shape_and_parse_choices(self):
        payload = {
            "success": True,
            "result": {"choices": [{"message": {"content": '{"correcoes": []}'}}]},
        }
        with mock.patch(
            "core.cloud_audit.requests.post",
            return_value=_FakeResponse(200, payload),
        ) as post:
            data, used = cloudflare_generate_json(
                "olá", account_id="conta-1", api_token="tok-1",
                schema=gemini_audit.RESPONSE_SCHEMA, timeout=30,
            )
        self.assertEqual(data, {"correcoes": []})
        self.assertEqual(used, CF_MODEL)
        args, kwargs = post.call_args
        self.assertEqual(
            args[0],
            "https://api.cloudflare.com/client/v4/accounts/conta-1/ai/run/"
            + CF_MODEL,
        )
        self.assertNotIn("tok-1", args[0])
        self.assertEqual(kwargs["headers"]["Authorization"], "Bearer tok-1")
        self.assertEqual(kwargs["timeout"], 30)
        body = kwargs["json"]
        self.assertEqual(body["messages"][-1]["content"], "olá")
        self.assertEqual(body["temperature"], 0.0)
        self.assertFalse(body["stream"])
        self.assertFalse(body["chat_template_kwargs"]["enable_thinking"])
        self.assertEqual(body["max_completion_tokens"], 8192)
        fmt = body["response_format"]
        self.assertEqual(fmt["type"], "json_schema")
        self.assertEqual(fmt["json_schema"]["name"], "auditoria_vozes")
        self.assertTrue(fmt["json_schema"]["strict"])
        self.assertEqual(fmt["json_schema"]["schema"], gemini_audit.RESPONSE_SCHEMA)

    def test_accepts_result_response_text(self):
        payload = {
            "success": True,
            "result": {"response": '```json\n{"correcoes": []}\n```'},
        }
        with mock.patch(
            "core.cloud_audit.requests.post",
            return_value=_FakeResponse(200, payload),
        ):
            data, _ = cloudflare_generate_json("olá", account_id="c", api_token="t")
        self.assertEqual(data, {"correcoes": []})

    def test_http_error_keeps_status_code(self):
        resp = _FakeResponse(503, {
            "success": False,
            "errors": [{"message": "Capacity exceeded"}],
        })
        with mock.patch("core.cloud_audit.requests.post", return_value=resp):
            with self.assertRaises(GeminiError) as ctx:
                cloudflare_generate_json("olá", account_id="c", api_token="t")
        self.assertEqual(ctx.exception.status_code, 503)
        self.assertIn("503", str(ctx.exception))

    def test_success_false_is_an_error(self):
        payload = {"success": False, "errors": [{"message": "Invalid token"}]}
        with mock.patch(
            "core.cloud_audit.requests.post",
            return_value=_FakeResponse(200, payload),
        ):
            with self.assertRaises(GeminiError) as ctx:
                cloudflare_generate_json("olá", account_id="c", api_token="t")
        self.assertIn("Invalid token", str(ctx.exception))

    def test_empty_answer_is_an_error(self):
        payload = {"success": True, "result": {"choices": [{"message": {"content": ""}}]}}
        with mock.patch(
            "core.cloud_audit.requests.post",
            return_value=_FakeResponse(200, payload),
        ):
            with self.assertRaises(GeminiError) as ctx:
                cloudflare_generate_json("olá", account_id="c", api_token="t")
        self.assertIn("vazia", str(ctx.exception))

    def test_invalid_json_text_is_an_error(self):
        payload = {"success": True, "result": {"response": "não sei responder"}}
        with mock.patch(
            "core.cloud_audit.requests.post",
            return_value=_FakeResponse(200, payload),
        ):
            with self.assertRaises(GeminiError) as ctx:
                cloudflare_generate_json("olá", account_id="c", api_token="t")
        self.assertIn("Cloudflare", str(ctx.exception))
        # Um JSON inválido (o GLM às vezes devolve um) pode passar numa nova
        # tentativa; o lote tem de ser repetido em vez de falhar logo.
        self.assertTrue(ctx.exception.retryable)
        self.assertTrue(gemini_audit._is_retryable(ctx.exception))

    def _responder_texto(self, texto, finish_reason="stop"):
        payload = {"success": True, "result": {"choices": [
            {"message": {"content": texto},
             "finish_reason": finish_reason}]}}
        with mock.patch(
            "core.cloud_audit.requests.post",
            return_value=_FakeResponse(200, payload),
        ):
            return cloudflare_generate_json(
                "olá", account_id="c", api_token="t")

    def test_aspas_internas_no_motivo_sao_reparadas(self):
        texto = (
            '{"correcoes": [{"id": 1, "falante": "Ana", "confianca": "alta", '
            '"motivo": "Ela disse "olá" e saiu."}]}'
        )

        data, _ = self._responder_texto(texto)

        self.assertEqual(data["correcoes"][0]["motivo"],
                         'Ela disse "olá" e saiu.')

    def test_quebras_de_linha_no_motivo_sao_reparadas(self):
        texto = (
            '{"correcoes": [{"id": 1, "falante": "Ana", "confianca": "alta", '
            '"motivo": "primeira linha\nsegunda"}]}'
        )

        data, _ = self._responder_texto(texto)

        self.assertEqual(data["correcoes"][0]["motivo"],
                         "primeira linha\nsegunda")

    def test_resposta_cortada_no_limite_de_tokens_nao_passa_por_completa(self):
        texto = (
            '{"correcoes": [{"id": 1, "falante": "Ana", '
            '"confianca": "alta", "motivo": "ok"}, '
            '{"id": 2, "falante": "Bru'
        )

        with self.assertRaises(GeminiError) as ctx:
            self._responder_texto(texto, finish_reason="length")

        self.assertIn("limite de tokens", str(ctx.exception))
        self.assertTrue(ctx.exception.retryable)

    def test_json_incompleto_nao_e_fechado_a_forca(self):
        texto = (
            '{"correcoes": [{"id": 1, "falante": "Ana", '
            '"confianca": "alta", "motivo": "ok"}, '
            '{"id": 2, "falante": "Bru'
        )

        with self.assertRaises(GeminiError) as ctx:
            self._responder_texto(texto, finish_reason="stop")

        self.assertTrue(ctx.exception.retryable)
        self.assertIn("JSON válido", str(ctx.exception))

    def test_aspas_internas_seguidas_de_dois_pontos_sao_reparadas(self):
        texto = (
            '{"correcoes": [{"id": 1, "falante": "Ana", "confianca": "alta", '
            '"motivo": "Ela disse "olá": sim."}]}'
        )

        data, _ = self._responder_texto(texto)

        self.assertEqual(data["correcoes"][0]["motivo"],
                         'Ela disse "olá": sim.')

    def test_resposta_cortada_sem_json_util_diz_limite_de_tokens(self):
        with mock.patch(
            "core.cloud_audit.requests.post",
            return_value=_FakeResponse(200, {"success": True, "result": {
                "choices": [{"message": {"content": "não é json"},
                             "finish_reason": "length"}]}}),
        ):
            with self.assertRaises(GeminiError) as ctx:
                cloudflare_generate_json("olá", account_id="c", api_token="t")
        self.assertIn("limite de tokens", str(ctx.exception))
        self.assertTrue(ctx.exception.retryable)

    def test_missing_token_raises_before_the_request(self):
        with mock.patch("core.cloud_audit.requests.post") as post:
            with self.assertRaises(GeminiError) as ctx:
                cloudflare_generate_json("olá", account_id="", api_token="")
        post.assert_not_called()
        self.assertIn("Cloudflare", str(ctx.exception))

    def test_network_error_is_wrapped(self):
        with mock.patch(
            "core.cloud_audit.requests.post",
            side_effect=requests.ConnectionError("sem rede"),
        ):
            with self.assertRaises(GeminiError) as ctx:
                cloudflare_generate_json("olá", account_id="c", api_token="t")
        self.assertIsInstance(ctx.exception.__cause__, requests.ConnectionError)
        self.assertIsNone(ctx.exception.status_code)


class TestOpenRouterClient(unittest.TestCase):
    def test_request_shape_and_parse(self):
        payload = {"choices": [{"message": {"content": '{"correcoes": []}'}}]}
        with mock.patch(
            "core.cloud_audit.requests.post",
            return_value=_FakeResponse(200, payload),
        ) as post:
            data, used = openrouter_generate_json(
                "olá", api_key="sk-or-1", schema=gemini_audit.RESPONSE_SCHEMA,
            )
        self.assertEqual(data, {"correcoes": []})
        self.assertEqual(used, OR_MODEL)
        args, kwargs = post.call_args
        self.assertEqual(args[0], "https://openrouter.ai/api/v1/chat/completions")
        self.assertEqual(kwargs["headers"]["Authorization"], "Bearer sk-or-1")
        self.assertEqual(
            kwargs["headers"]["HTTP-Referer"],
            "https://localhost/portugal-narrator-pro",
        )
        self.assertEqual(
            kwargs["headers"]["X-Title"], "Portugal Narrator Pro",
        )
        body = kwargs["json"]
        self.assertEqual(body["model"], OR_MODEL)
        self.assertEqual(body["messages"][-1]["content"], "olá")
        self.assertEqual(body["temperature"], 0.0)
        self.assertEqual(body["max_tokens"], 8192)
        self.assertEqual(
            body["response_format"]["json_schema"]["schema"],
            gemini_audit.RESPONSE_SCHEMA,
        )

    def test_error_in_json_payload_is_an_error(self):
        payload = {"error": {"message": "Rate limit exceeded"}}
        with mock.patch(
            "core.cloud_audit.requests.post",
            return_value=_FakeResponse(200, payload),
        ):
            with self.assertRaises(GeminiError) as ctx:
                openrouter_generate_json("olá", api_key="sk-or-1")
        self.assertIn("Rate limit exceeded", str(ctx.exception))

    def test_error_with_empty_message_is_still_an_error(self):
        payload = {"error": {"message": ""}}
        with mock.patch(
            "core.cloud_audit.requests.post",
            return_value=_FakeResponse(200, payload),
        ):
            with self.assertRaises(GeminiError) as ctx:
                openrouter_generate_json("olá", api_key="sk-or-1")
        self.assertIn("recusou o pedido", str(ctx.exception))

    def test_http_error_keeps_status_code(self):
        resp = _FakeResponse(429, {"error": {"message": "Too many requests"}})
        with mock.patch("core.cloud_audit.requests.post", return_value=resp):
            with self.assertRaises(GeminiError) as ctx:
                openrouter_generate_json("olá", api_key="sk-or-1")
        self.assertEqual(ctx.exception.status_code, 429)

    def test_missing_key_raises_before_the_request(self):
        with mock.patch("core.cloud_audit.requests.post") as post:
            with self.assertRaises(GeminiError) as ctx:
                openrouter_generate_json("olá", api_key="")
        post.assert_not_called()
        self.assertIn("OpenRouter", str(ctx.exception))


class TestCloudSettings(unittest.TestCase):
    def test_reads_settings_and_falls_back_to_env(self):
        env = {
            "CLOUDFLARE_ACCOUNT_ID": "conta-env",
            "CLOUDFLARE_API_TOKEN": "token-env",
            "OPENROUTER_API_KEY": "sk-env",
        }
        with mock.patch.dict(os.environ, env):
            cfg = load_cloud_settings({
                "motor_auditoria": "cloudflare",
                "cloudflare_account_id": "conta-def",
                "cloudflare_api_token": "",
                "openrouter_api_key": "sk-or-def",
            })
        self.assertEqual(cfg["engine"], "cloudflare")
        self.assertEqual(cfg["cloudflare_account_id"], "conta-def")
        self.assertEqual(cfg["cloudflare_api_token"], "token-env")
        self.assertEqual(cfg["cloudflare_api_token_source"], "ambiente")
        self.assertTrue(cfg["cloudflare_ready"])
        self.assertEqual(cfg["openrouter_api_key"], "sk-or-def")
        self.assertEqual(cfg["openrouter_api_key_source"], "definições")
        self.assertEqual(cfg["cloudflare_model"], CF_MODEL)
        self.assertEqual(cfg["openrouter_model"], OR_MODEL)

    def test_unknown_engine_falls_back_to_auto(self):
        cfg = load_cloud_settings({"motor_auditoria": "outro"})
        self.assertEqual(cfg["engine"], "auto")
        self.assertFalse(cfg["cloudflare_ready"])

    def test_cloudflare_needs_account_and_token(self):
        with mock.patch.dict(os.environ, {"CLOUDFLARE_ACCOUNT_ID": "",
                                          "CLOUDFLARE_API_TOKEN": "",
                                          "OPENROUTER_API_KEY": ""}):
            cfg = load_cloud_settings({"cloudflare_account_id": "conta"})
        self.assertFalse(cfg["cloudflare_ready"])


class TestMakeAiAsk(unittest.TestCase):
    def test_label_marks_real_calls(self):
        ask, label = make_ai_ask(
            gemini_cfg=_gem_cfg(), cloud_cfg=_cloud_cfg("auto", cf=True),
        )
        self.assertTrue(getattr(ask, "real", False))
        self.assertEqual(label, "Gemini → Cloudflare → OpenRouter")

    def test_auto_falls_back_from_gemini_to_cloudflare_and_keeps_it(self):
        logs = []
        ask, _ = make_ai_ask(
            gemini_cfg=_gem_cfg(), cloud_cfg=_cloud_cfg("auto", cf=True),
            log_fn=logs.append,
        )
        with mock.patch.object(
            gemini_audit, "gemini_generate_json_with_model",
            side_effect=GeminiError("Gemini respondeu HTTP 503.", status_code=503),
        ) as gem, mock.patch.object(
            cloud_audit, "cloudflare_generate_json",
            return_value=({"correcoes": []}, CF_MODEL),
        ) as cf, mock.patch.object(
            cloud_audit, "openrouter_generate_json",
        ) as orr:
            data, used = ask("prompt 1")
            data2, used2 = ask("prompt 2")
        self.assertEqual(data, {"correcoes": []})
        self.assertEqual(used, CF_MODEL)
        self.assertEqual(used2, CF_MODEL)
        # O 2.º lote já começa no Cloudflare (não repete o 503 do Gemini).
        self.assertEqual(gem.call_count, 1)
        self.assertEqual(cf.call_count, 2)
        orr.assert_not_called()
        self.assertTrue(any(
            "falhou" in line and "a usar Cloudflare Workers AI" in line
            for line in logs
        ))
        kwargs = gem.call_args.kwargs
        self.assertEqual(kwargs["schema"], gemini_audit.RESPONSE_SCHEMA)

    def test_cloudflare_failure_uses_openrouter(self):
        ask, label = make_ai_ask(
            gemini_cfg=_gem_cfg(key=""),
            cloud_cfg=_cloud_cfg("cloudflare", cf=True, orr=True),
        )
        self.assertIn("Cloudflare Workers AI", label)
        with mock.patch.object(
            gemini_audit, "gemini_generate_json_with_model",
        ) as gem, mock.patch.object(
            cloud_audit, "cloudflare_generate_json",
            side_effect=GeminiError("HTTP 503", status_code=503),
        ) as cf, mock.patch.object(
            cloud_audit, "openrouter_generate_json",
            return_value=({"correcoes": []}, OR_MODEL),
        ) as orr:
            data, used = ask("prompt")
        self.assertEqual(data, {"correcoes": []})
        self.assertEqual(used, OR_MODEL)
        cf.assert_called_once()
        orr.assert_called_once()
        gem.assert_not_called()

    def test_gemini_engine_does_not_try_cloudflare(self):
        ask, _ = make_ai_ask(
            gemini_cfg=_gem_cfg(),
            cloud_cfg=_cloud_cfg("gemini", cf=True, orr=True),
        )
        with mock.patch.object(
            gemini_audit, "gemini_generate_json_with_model",
            side_effect=GeminiError("HTTP 503", status_code=503),
        ), mock.patch.object(cloud_audit, "cloudflare_generate_json") as cf, \
                mock.patch.object(cloud_audit, "openrouter_generate_json") as orr:
            with self.assertRaises(GeminiError):
                ask("prompt")
        cf.assert_not_called()
        orr.assert_not_called()

    def test_openrouter_engine_only_uses_openrouter(self):
        ask, label = make_ai_ask(
            gemini_cfg=_gem_cfg(),
            cloud_cfg=_cloud_cfg("openrouter", cf=True, orr=True),
        )
        self.assertIn("OpenRouter", label)
        with mock.patch.object(
            gemini_audit, "gemini_generate_json_with_model",
        ) as gem, mock.patch.object(
            cloud_audit, "cloudflare_generate_json",
        ) as cf, mock.patch.object(
            cloud_audit, "openrouter_generate_json",
            return_value=({"correcoes": []}, OR_MODEL),
        ) as orr:
            _, used = ask("prompt")
        self.assertEqual(used, OR_MODEL)
        orr.assert_called_once()
        gem.assert_not_called()
        cf.assert_not_called()

    def test_without_any_key_raises_a_clear_error(self):
        ask, _ = make_ai_ask(
            gemini_cfg=_gem_cfg(key=""),
            cloud_cfg=_cloud_cfg("auto", cf=False, orr=False),
        )
        with self.assertRaises(GeminiError) as ctx:
            ask("prompt")
        self.assertIn("Nenhum motor de IA tem chave", str(ctx.exception))

        ask_cf, _ = make_ai_ask(
            gemini_cfg=_gem_cfg(key=""),
            cloud_cfg=_cloud_cfg("cloudflare", cf=False, orr=False),
        )
        with self.assertRaises(GeminiError) as ctx:
            ask_cf("prompt")
        self.assertIn("Cloudflare", str(ctx.exception))

        ask_or, _ = make_ai_ask(
            gemini_cfg=_gem_cfg(key=""),
            cloud_cfg=_cloud_cfg("openrouter", cf=True, orr=False),
        )
        with self.assertRaises(GeminiError) as ctx:
            ask_or("prompt")
        self.assertIn("OpenRouter", str(ctx.exception))

    def test_all_engines_failing_raises_a_summary(self):
        ask, _ = make_ai_ask(
            gemini_cfg=_gem_cfg(),
            cloud_cfg=_cloud_cfg("auto", cf=True, orr=True),
        )
        with mock.patch.object(
            gemini_audit, "gemini_generate_json_with_model",
            side_effect=GeminiError("Gemini HTTP 503", status_code=503),
        ), mock.patch.object(
            cloud_audit, "cloudflare_generate_json",
            side_effect=GeminiError("Cloudflare HTTP 503", status_code=503),
        ), mock.patch.object(
            cloud_audit, "openrouter_generate_json",
            side_effect=GeminiError("OpenRouter HTTP 429", status_code=429),
        ):
            with self.assertRaises(GeminiError) as ctx:
                ask("prompt")
        msg = str(ctx.exception)
        self.assertIn("Nenhum motor de IA respondeu", msg)
        self.assertIn("Cloudflare", msg)
        self.assertIn("OpenRouter", msg)
        self.assertTrue(gemini_audit._is_retryable(ctx.exception))

    def test_json_invalido_do_unico_motor_marca_retryable(self):
        ask, _ = make_ai_ask(
            gemini_cfg=_gem_cfg(key=""),
            cloud_cfg=_cloud_cfg("cloudflare", cf=True, orr=False),
        )
        with mock.patch.object(
            cloud_audit, "cloudflare_generate_json",
            side_effect=GeminiError(
                "O Cloudflare Workers AI devolveu uma resposta que não é "
                "JSON válido: …", retryable=True,
            ),
        ):
            with self.assertRaises(GeminiError) as ctx:
                ask("prompt")
        self.assertTrue(gemini_audit._is_retryable(ctx.exception))


class TestAuditWithAi(unittest.TestCase):
    def test_uses_same_checklist_scene_window_and_engine(self):
        seen = []

        def ask(prompt):
            seen.append(prompt)
            return {"correcoes": []}, "modelo-respondido"

        with mock.patch.object(
            cloud_audit, "make_ai_ask",
            return_value=(ask, f"Cloudflare Workers AI {CF_MODEL}"),
        ) as made, mock.patch.object(
            cloud_audit, "load_cloud_settings",
            return_value=load_cloud_settings({"motor_auditoria": "cloudflare"}),
        ):
            res = audit_with_ai(
                SEGMENTS, CHARACTERS, {"ana": ["garota"]}, scope="todos",
                engine="cloudflare",
                user_settings={
                    "usar_gemini_auditoria": True, "gemini_api_key": "k",
                    "gemini_model": "gemini-teste",
                },
            )
        self.assertEqual(res.engine, "cloudflare")
        self.assertEqual(res.model, "modelo-respondido")
        self.assertEqual(res.calls_ok, 1)
        self.assertEqual(res.scope, "todos")
        made.assert_called_once()
        prompt = seen[0]
        self.assertIn("CHECKLIST DE AUDITORIA", prompt)
        for rule in gemini_audit.GEMINI_CHECKLIST:
            self.assertIn(rule, prompt)
        self.assertIn("JANELA DA CENA", prompt)
        self.assertIn("A manhã nascia devagar.", prompt)
        self.assertIn("Ana", prompt)

    def test_delegates_to_gemini_audit_with_ask_fn(self):
        sentinel = object()
        ask = lambda prompt: ({"correcoes": []}, "x")  # noqa: E731
        with mock.patch.object(
            gemini_audit, "audit_with_gemini", return_value=sentinel,
        ) as called, mock.patch.object(
            cloud_audit, "make_ai_ask", return_value=(ask, "rótulo"),
        ), mock.patch.object(
            cloud_audit, "load_cloud_settings",
            return_value=load_cloud_settings({"motor_auditoria": "auto"}),
        ):
            res = audit_with_ai(
                SEGMENTS, CHARACTERS,
                user_settings={"gemini_api_key": "k", "gemini_model": "gemini-x"},
            )
        self.assertIs(res, sentinel)
        kwargs = called.call_args.kwargs
        self.assertIs(kwargs["ask_fn"], ask)
        self.assertEqual(kwargs["engine"], "multi")
        self.assertEqual(kwargs["scope"], "todos")
        self.assertEqual(called.call_args.args[0], SEGMENTS)

    def test_repete_o_lote_quando_o_json_do_cloudflare_falha(self):
        chamadas = []

        def gerar(prompt, **_kwargs):
            chamadas.append(prompt)
            if len(chamadas) == 1:
                raise GeminiError(
                    "O Cloudflare Workers AI devolveu uma resposta que não é "
                    "JSON válido: …", retryable=True,
                )
            return {"correcoes": []}, CF_MODEL

        cfg = _cloud_cfg("cloudflare", cf=True, orr=False)
        with mock.patch.object(
            cloud_audit, "load_cloud_settings", return_value=cfg,
        ), mock.patch.object(
            gemini_audit, "load_gemini_settings", return_value=_gem_cfg(key=""),
        ), mock.patch.object(
            cloud_audit, "cloudflare_generate_json", side_effect=gerar,
        ):
            res = audit_with_ai(
                SEGMENTS, CHARACTERS, scope="todos", user_settings={},
                lote_tentativas=2, lote_espera=0.0, lote_pausa=0.0,
            )
        self.assertEqual(res.calls_ok, 1)
        self.assertEqual(res.errors, [])
        self.assertEqual(len(chamadas), 2)

    def test_cloudflare_engine_reports_its_own_title(self):
        fake_res = gemini_audit.GeminiAuditResult(
            candidates=1, scope="todos", model=CF_MODEL, engine="cloudflare",
        )
        with mock.patch.object(
            gemini_audit, "audit_with_gemini", return_value=fake_res,
        ):
            res = audit_with_ai(
                SEGMENTS, CHARACTERS, engine="cloudflare",
                user_settings={"usar_gemini_auditoria": True, "cloudflare_account_id": "c",
                               "cloudflare_api_token": "t"},
            )
        self.assertIn("AUDITORIA CLOUDFLARE", gemini_audit.format_gemini_result(res))


class TestDescribeEngine(unittest.TestCase):
    def test_labels(self):
        self.assertIn(
            "Gemini gemini-3.5-flash-lite",
            describe_engine("gemini", gemini_model="gemini-3.5-flash-lite"),
        )
        self.assertIn(
            f"Cloudflare Workers AI {CF_MODEL}",
            describe_engine("cloudflare", gemini_model="x"),
        )
        self.assertIn(
            f"OpenRouter {OR_MODEL}",
            describe_engine("openrouter", gemini_model="x"),
        )
        self.assertIn(
            "Gemini → Cloudflare → OpenRouter",
            describe_engine("auto", gemini_model="x"),
        )
        # Valor desconhecido cai no modo automático.
        self.assertIn(
            "Gemini → Cloudflare → OpenRouter",
            describe_engine("??", gemini_model="x"),
        )


if __name__ == "__main__":
    unittest.main()
