# test/test_llm_backend.py
# ─── Motor de análise local: escolha Ollama / Basalt (core/llm_backend.py) ───
import asyncio
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import requests

from core import llm_backend as lb


class _Resp:
    """Resposta falsa de requests (o mínimo que o projeto usa)."""

    def __init__(self, status=200, payload=None, text=""):
        self.status_code = status
        self._payload = payload
        self.text = text

    def json(self):
        if self._payload is None:
            raise ValueError("sem JSON")
        return self._payload

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(f"HTTP {self.status_code}")


class TestEscolhaDoMotor(unittest.TestCase):
    def setUp(self):
        lb.reset_configuration()
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.install = Path(tmp.name)
        (self.install / "models").mkdir()

    def tearDown(self):
        lb.reset_configuration()

    def test_por_omissao_e_ollama(self):
        self.assertEqual(lb.active_backend(), "ollama")
        self.assertEqual(lb.configuration()["basalt_install_dir"], "")
        self.assertEqual(lb.backend_label(), "Ollama")
        self.assertEqual(lb.model_from_settings({}), "gemma4:26b")
        self.assertEqual(lb.fallback_model(), "gemma4:26b")

    def test_configure_basalt(self):
        cfg = lb.configure({
            "llm_backend": "Basalt",
            "basalt_base_url": "http://127.0.0.1:9999/",
            "basalt_model": "qwen4",
            "basalt_api_key": "segredo",
        })
        self.assertEqual(lb.active_backend(), "basalt")
        self.assertEqual(lb.backend_label(), "Basalt")
        self.assertEqual(cfg["basalt_base_url"], "http://127.0.0.1:9999")
        self.assertEqual(cfg["basalt_api_key"], "segredo")
        self.assertEqual(
            lb.model_from_settings({"llm_backend": "basalt", "basalt_model": "x"}), "x"
        )
        self.assertEqual(
            lb.model_from_settings({"llm_backend": "basalt", "basalt_model": ""}), ""
        )
        self.assertEqual(lb.fallback_model(), "qwen4")

    def test_backend_desconhecido_vira_ollama(self):
        lb.configure({"llm_backend": "outro"})
        self.assertEqual(lb.active_backend(), "ollama")

    def test_valores_em_falta_ficam_nos_defaults(self):
        cfg = lb.configure({"llm_backend": "basalt",
                            "basalt_install_dir": str(self.install)})
        self.assertEqual(cfg["basalt_base_url"], "http://127.0.0.1:8080")
        self.assertEqual(cfg["basalt_model"], "")     # automático
        self.assertEqual(lb.fallback_model(), "qwen4")
        self.assertEqual(cfg["basalt_install_dir"], str(self.install))

        self.assertEqual(cfg["basalt_config"], "basalt_config.json")
        self.assertTrue(cfg["basalt_auto_start"])


    def test_sem_modelo_guardado_fica_automatico(self):
        (self.install / "models" / "Muse-Glimmer-1.5-30B-NVFP4.basalt").write_text("x")
        cfg = lb.configure({"llm_backend": "basalt",
                            "basalt_install_dir": str(self.install)})
        self.assertEqual(cfg["basalt_model"], "")
        self.assertEqual(lb.fallback_model(), "qwen4")
        self.assertEqual(
            lb.model_from_settings({"llm_backend": "basalt",
                                    "basalt_install_dir": str(self.install)}),
            "",
        )
        # O nome do ficheiro é só a pista para `serve models/NOME.basalt`.
        self.assertEqual(lb.discover_basalt_model(str(self.install)),
                         "Muse-Glimmer-1.5-30B-NVFP4.basalt")
        # Sem id guardado, o pedido leva um nome que o servidor com um só
        # modelo carregado aceita.
        self.assertEqual(
            lb.translate_payload({"model": "", "prompt": "oi"})["model"], "qwen4"
        )
        self.assertEqual(
            lb.translate_payload({"model": "qwen4", "prompt": "oi"})["model"], "qwen4"
        )

    def test_varios_modelos_instalados_nao_dao_pista(self):
        (self.install / "models" / "a.basalt").write_text("x")
        (self.install / "models" / "b.basalt").write_text("x")
        self.assertEqual(lb.discover_basalt_model(str(self.install)), "")
        cfg = lb.configure({"llm_backend": "basalt",
                            "basalt_install_dir": str(self.install)})
        self.assertEqual(cfg["basalt_model"], "")


class TestLlmPostOllama(unittest.TestCase):
    def setUp(self):
        lb.reset_configuration()

    def tearDown(self):
        lb.reset_configuration()

    def test_ollama_faz_o_post_de_sempre(self):
        resposta = _Resp(200, {"response": "olá"})
        payload = {
            "model": "gemma4:26b", "prompt": "oi", "stream": False,
            "options": {"temperature": 0.1, "num_predict": 10},
        }
        with mock.patch.object(lb.requests, "post", return_value=resposta) as post:
            r = lb.llm_post("http://localhost:11434/api/generate", payload, timeout=42)
        self.assertIs(r, resposta)
        post.assert_called_once_with(
            "http://localhost:11434/api/generate", json=payload, timeout=42
        )

    def test_get_ollama_models_ollama_usa_tags(self):
        from core import ollama_analyzer as oa

        resposta = _Resp(200, {"models": [{"name": "gemma4:26b"}]})
        with mock.patch.object(lb.requests, "get", return_value=resposta) as get:
            models = oa.get_ollama_models("http://localhost:11434")
        self.assertEqual(models, ["gemma4:26b"])
        self.assertEqual(get.call_args.args[0], "http://localhost:11434/api/tags")


class TestTraducaoBasalt(unittest.TestCase):
    def setUp(self):
        lb.configure({
            "llm_backend": "basalt",
            "basalt_base_url": "http://127.0.0.1:8080",
            "basalt_model": "qwen4",
        })

    def tearDown(self):
        lb.reset_configuration()

    def test_pedido_ollama_vira_chat_completions(self):
        payload = {
            "model": "gemma4:26b",
            "prompt": "Analisa isto",
            "format": {
                "type": "object",
                "properties": {"segments": {"type": "array"}},
                "required": ["segments"],
            },
            "stream": False,
            "think": False,
            "keep_alive": -1,
            "options": {
                "temperature": 0.1, "top_k": 20, "repeat_penalty": 1.1,
                "num_predict": 4096, "num_ctx": 16384, "mirostat": 0,
            },
        }
        req = lb.translate_payload(payload)
        self.assertEqual(req["model"], "qwen4")
        self.assertEqual(req["messages"], [{"role": "user", "content": "Analisa isto"}])
        self.assertFalse(req["stream"])
        self.assertEqual(req["reasoning_effort"], "none")
        self.assertEqual(req["temperature"], 0.1)
        self.assertEqual(req["top_k"], 20)
        self.assertEqual(req["repetition_penalty"], 1.1)
        self.assertEqual(req["max_tokens"], 4096)
        self.assertEqual(req["response_format"]["type"], "json_schema")
        self.assertEqual(req["response_format"]["json_schema"]["name"], "resposta")
        self.assertEqual(
            req["response_format"]["json_schema"]["schema"]["required"], ["segments"]
        )
        for fora in ("keep_alive", "options", "num_ctx", "mirostat",
                     "format", "prompt", "think"):
            self.assertNotIn(fora, req)

    def test_alias_valido_do_payload_prevalece(self):
        req = lb.translate_payload({"model": "outroModelo", "prompt": "oi"})
        self.assertEqual(req["model"], "outroModelo")

    def test_tag_do_ollama_no_payload_usa_modelo_das_definicoes(self):
        req = lb.translate_payload({"model": "qwen3:14b", "prompt": "oi"})
        self.assertEqual(req["model"], "qwen4")

    def test_system_e_schema_so_com_additional_properties(self):
        schema = {
            "type": "object",
            "additionalProperties": {"type": "array", "items": {"type": "string"}},
        }
        req = lb.translate_payload({
            "model": "qwen4", "system": "Sê breve", "prompt": "oi", "format": schema,
        })
        self.assertEqual(req["messages"][0], {"role": "system", "content": "Sê breve"})
        self.assertEqual(req["messages"][1], {"role": "user", "content": "oi"})
        self.assertEqual(req["response_format"], {"type": "json_object"})
        self.assertNotIn("reasoning_effort", req)

    def test_num_predict_zero_nao_vai(self):
        req = lb.translate_payload({
            "model": "qwen4", "prompt": "oi", "options": {"num_predict": 0},
        })
        self.assertNotIn("max_tokens", req)

    def test_resposta_openai_convertida(self):
        resposta = _Resp(200, {
            "model": "qwen4",
            "choices": [{"message": {"content": "abc"}, "finish_reason": "length"}],
        })
        with mock.patch.object(lb.requests, "post", return_value=resposta) as post:
            r = lb.llm_post(
                "http://localhost:11434/api/generate",
                {"model": "qwen4", "prompt": "oi", "think": False},
            )
        self.assertEqual(post.call_args.args[0], "http://127.0.0.1:8080/v1/chat/completions")
        enviado = post.call_args.kwargs["json"]
        self.assertEqual(enviado["model"], "qwen4")
        self.assertEqual(enviado["reasoning_effort"], "none")
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.json()["response"], "abc")
        self.assertEqual(r.json()["done_reason"], "length")
        self.assertEqual(r.json()["message"]["content"], "abc")
        r.raise_for_status()

    def test_resposta_vazia_usa_campo_de_raciocinio(self):
        resposta = _Resp(200, {
            "model": "muse-glimmer",
            "choices": [{
                "message": {"content": "", "reasoning_content": "{\"segments\": []}"},
                "finish_reason": "stop",
            }],
        })
        with mock.patch.object(lb.requests, "post", return_value=resposta):
            r = lb.llm_post(
                "http://localhost:11434/api/generate",
                {"model": "muse-glimmer", "prompt": "oi"},
            )
        self.assertEqual(r.json()["response"], '{"segments": []}')

    def test_usage_e_diagnostico_basalt(self):
        lb.reset_basalt_stats()
        resposta = _Resp(200, {
            "model": "muse-glimmer",
            "choices": [{
                "message": {"content": "{\"ok\": true}"},
                "finish_reason": "stop",
            }],
            "usage": {
                "prompt_tokens": 120,
                "completion_tokens": 45,
                "completion_tokens_details": {"reasoning_tokens": 30},
            },
        })
        with mock.patch.object(lb.requests, "post", return_value=resposta):
            r = lb.llm_post(
                "http://localhost:11434/api/generate",
                {"model": "muse-glimmer", "prompt": "oi"},
            )
        dados = r.json()
        self.assertEqual(dados["usage"]["prompt_tokens"], 120)
        self.assertEqual(dados["usage"]["completion_tokens"], 45)
        self.assertEqual(dados["usage"]["reasoning_tokens"], 30)
        self.assertEqual(dados["done_reason"], "stop")
        depois = lb.basalt_stats()
        self.assertEqual(depois["requests"], 1)
        self.assertEqual(depois["ok"], 1)
        self.assertEqual(depois["errors"], 0)
        self.assertEqual(depois["reasoning_tokens"], 30)
        self.assertEqual(depois["json_valid"], 1)
        self.assertEqual(depois["json_valid_rate"], 1.0)
        self.assertEqual(depois["last_finish_reason"], "stop")
        modelo = depois["by_model"]["muse-glimmer"]
        self.assertEqual(modelo["reasoning_tokens"], 30)
        self.assertEqual(modelo["requests"], 1)

    def test_erro_http_conta_nas_estatisticas_basalt(self):
        lb.reset_basalt_stats()
        resposta = _Resp(500, {"error": {"message": "falha"}}, text="falha")
        with mock.patch.object(lb.requests, "post", return_value=resposta):
            r = lb.llm_post(
                "http://localhost:11434/api/generate",
                {"model": "muse-glimmer", "prompt": "oi"},
            )
        self.assertEqual(r.status_code, 500)
        dados = lb.basalt_stats()
        self.assertEqual(dados["requests"], 1)
        self.assertEqual(dados["errors"], 1)
        self.assertEqual(dados["ok"], 0)
        self.assertEqual(dados["last_finish_reason"], "error")
        self.assertIn("muse-glimmer", dados["by_model"])

    def test_falta_de_memoria_no_basalt_fica_registada_com_aviso(self):
        lb.reset_basalt_stats()
        mensagem = (
            "RAM ran out loading (763 MiB free); use --resident-experts or "
            "--mmap-experts; the next request restarts it"
        )
        resposta = _Resp(
            503,
            {"error": {"type": "server_error", "message": mensagem}},
            text=json.dumps({"error": {"type": "server_error", "message": mensagem}}),
        )
        with mock.patch.object(lb.requests, "post", return_value=resposta):
            r = lb.llm_post(
                "http://localhost:11434/api/generate",
                {"model": "muse-glimmer", "prompt": "oi"},
            )
        self.assertEqual(r.status_code, 503)
        self.assertEqual(lb.basalt_memory_error_count(), 1)
        dados = lb.basalt_stats()
        self.assertEqual(dados["errors"], 1)
        self.assertEqual(dados["memory_errors"], 1)
        aviso = lb.basalt_memory_warning()
        self.assertIn("Basalt", aviso)
        self.assertIn("falta de memória", aviso)
        self.assertIn("Os pedidos que falharam", aviso)
        self.assertNotIn("não há propostas", aviso)
        self.assertIn("não é que não haja correções", aviso)
        self.assertIn("--mmap-experts", aviso)
        lb.reset_basalt_stats()
        self.assertEqual(lb.basalt_memory_error_count(), 0)

    def test_erro_cuda_que_nao_e_memoria_nao_conta(self):
        lb.reset_basalt_stats()
        resposta = _Resp(
            500,
            {"error": {"message": "cudaErrorNoDevice: no CUDA-capable device"}},
            text="cudaErrorNoDevice",
        )
        with mock.patch.object(lb.requests, "post", return_value=resposta):
            lb.llm_post(
                "http://localhost:11434/api/generate",
                {"model": "muse-glimmer", "prompt": "oi"},
            )
        self.assertEqual(lb.basalt_memory_error_count(), 0)

    def test_erro_http_normal_nao_conta_como_falta_de_memoria(self):
        lb.reset_basalt_stats()
        resposta = _Resp(500, {"error": {"message": "falha"}}, text="falha")
        with mock.patch.object(lb.requests, "post", return_value=resposta):
            lb.llm_post(
                "http://localhost:11434/api/generate",
                {"model": "muse-glimmer", "prompt": "oi"},
            )
        self.assertEqual(lb.basalt_memory_error_count(), 0)
        self.assertEqual(lb.basalt_stats()["memory_errors"], 0)

    def test_config_sem_caminhos_pessoais(self):
        raiz = Path(__file__).resolve().parent.parent
        for nome in ("config/settings.py", "README_MOTORES_TTS.md"):
            texto = (raiz / nome).read_text(encoding="utf-8")
            self.assertNotIn("Users\\filip", texto, nome)
            self.assertNotIn("Users/filip", texto, nome)
            self.assertNotIn("L:\\laboratorio", texto, nome)

    def test_erro_http_fica_com_estado_e_texto(self):
        texto = '{"error": {"message": "modelo inválido"}}'
        resposta = _Resp(400, {"error": {"message": "modelo inválido"}}, text=texto)
        with mock.patch.object(lb.requests, "post", return_value=resposta):
            r = lb.llm_post(
                "http://localhost:11434/api/generate", {"model": "qwen4", "prompt": "oi"}
            )
        self.assertEqual(r.status_code, 400)
        self.assertIn("modelo inválido", r.json()["error"]["message"])
        with self.assertRaises(requests.HTTPError):
            r.raise_for_status()

    def test_chave_api_vai_no_header(self):
        lb.configure({"llm_backend": "basalt", "basalt_api_key": "segredo"})
        resposta = _Resp(200, {"choices": [{"message": {"content": "ok"}}]})
        with mock.patch.object(lb.requests, "post", return_value=resposta) as post:
            lb.llm_post("http://x/api/generate", {"model": "qwen4", "prompt": "oi"})
        self.assertEqual(post.call_args.kwargs["headers"], {"Authorization": "Bearer segredo"})

    def test_unload_vai_para_v1_unload(self):
        resposta = _Resp(200, {"status": "unloaded"})
        with mock.patch.object(lb.requests, "post", return_value=resposta) as post:
            r = lb.llm_post(
                "http://localhost:11434/api/generate",
                {"model": "qwen4", "keep_alive": 0},
                timeout=30,
            )
        post.assert_called_once()
        self.assertEqual(post.call_args.args[0], "http://127.0.0.1:8080/v1/unload")
        self.assertEqual(post.call_args.kwargs["json"], {"model": "qwen4"})
        self.assertEqual(r.status_code, 200)


    def test_400_por_contexto_repete_com_o_max_tokens_que_cabe(self):
        texto = ('{"error": {"type": "invalid_request_error", "message": '
                 '"request exceeds the context window: prompt (2096 tokens) + max '
                 'tokens (7936) exceeds the context (8192); requests are never truncated. '
                 'Send a smaller max_tokens (at most 6088 here)"}}')
        erro = _Resp(400, {"error": {"message": "x"}}, text=texto)
        ok = _Resp(200, {"choices": [{"message": {"content": "abc"}}]})
        with mock.patch.object(lb.requests, "post", side_effect=[erro, ok]) as post:
            r = lb.llm_post(
                "http://localhost:11434/api/generate",
                {"model": "qwen4", "prompt": "oi", "options": {"num_predict": 7936}},
            )
        self.assertEqual(post.call_count, 2)
        self.assertEqual(post.call_args_list[0].kwargs["json"]["max_tokens"], 7936)
        self.assertEqual(post.call_args_list[1].kwargs["json"]["max_tokens"], 6088)
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.json()["response"], "abc")

    def test_400_por_contexto_sem_at_most_calcula_pelo_contexto(self):
        texto = ('{"error": {"message": "request exceeds the context window: '
                 'prompt (2096 tokens) + max tokens (7936) exceeds the context (8192)"}}')
        erro = _Resp(400, {"error": {"message": "x"}}, text=texto)
        ok = _Resp(200, {"choices": [{"message": {"content": "abc"}}]})
        with mock.patch.object(lb.requests, "post", side_effect=[erro, ok]) as post:
            r = lb.llm_post(
                "http://localhost:11434/api/generate",
                {"model": "qwen4", "prompt": "oi", "options": {"num_predict": 7936}},
            )
        self.assertEqual(post.call_count, 2)
        self.assertEqual(post.call_args_list[1].kwargs["json"]["max_tokens"], 6096)
        self.assertEqual(r.status_code, 200)

    def test_400_de_outro_tipo_nao_repete(self):
        texto = '{"error": {"message": "modelo inválido"}}'
        erro = _Resp(400, {"error": {"message": "modelo inválido"}}, text=texto)
        with mock.patch.object(lb.requests, "post", return_value=erro) as post:
            r = lb.llm_post(
                "http://localhost:11434/api/generate",
                {"model": "qwen4", "prompt": "oi", "options": {"num_predict": 7936}},
            )
        post.assert_called_once()
        self.assertEqual(r.status_code, 400)

    def test_400_com_max_tokens_ja_dentro_do_limite_nao_repete(self):
        texto = '{"error": {"message": "... (at most 9000 here)"}}'
        erro = _Resp(400, {"error": {"message": "x"}}, text=texto)
        with mock.patch.object(lb.requests, "post", return_value=erro) as post:
            r = lb.llm_post(
                "http://localhost:11434/api/generate",
                {"model": "qwen4", "prompt": "oi", "options": {"num_predict": 7936}},
            )
        post.assert_called_once()
        self.assertEqual(r.status_code, 400)

    def test_400_por_contexto_sem_max_tokens_nao_repete(self):
        texto = '{"error": {"message": "... (at most 6088 here)"}}'
        erro = _Resp(400, {"error": {"message": "x"}}, text=texto)
        with mock.patch.object(lb.requests, "post", return_value=erro) as post:
            r = lb.llm_post("http://localhost:11434/api/generate", {"model": "qwen4", "prompt": "oi"})
        post.assert_called_once()
        self.assertEqual(r.status_code, 400)


class TestModelosESaude(unittest.TestCase):
    def setUp(self):
        lb.reset_configuration()

    def tearDown(self):
        lb.reset_configuration()

    def test_lista_modelos_basalt(self):
        lb.configure({"llm_backend": "basalt"})
        resposta = _Resp(200, {"data": [{"id": "qwen4"}, {"id": "gemma4"}]})
        with mock.patch.object(lb.requests, "get", return_value=resposta) as get:
            models = lb.list_models("http://localhost:11434")
        self.assertEqual(models, ["qwen4", "gemma4"])
        self.assertEqual(get.call_args.args[0], "http://127.0.0.1:8080/v1/models")

    def test_settle_troca_id_do_ficheiro_pelo_id_do_servidor(self):
        lb.configure({"llm_backend": "basalt"})
        with mock.patch.object(lb, "basalt_list_models",
                               return_value=["Muse Glimmer 1.5 30B NVFP4"]):
            self.assertEqual(
                lb.settle_basalt_model_name("Muse-Glimmer-1.5-30B-NVFP4.basalt"),
                "Muse Glimmer 1.5 30B NVFP4",
            )

    def test_settle_mantem_id_que_o_servidor_lista(self):
        lb.configure({"llm_backend": "basalt"})
        with mock.patch.object(lb, "basalt_list_models", return_value=["qwen4", "outro"]):
            self.assertEqual(lb.settle_basalt_model_name("outro"), "outro")

    def test_settle_nao_muda_com_varios_modelos(self):
        lb.configure({"llm_backend": "basalt"})
        with mock.patch.object(lb, "basalt_list_models", return_value=["a", "b"]):
            self.assertEqual(lb.settle_basalt_model_name("x"), "x")

    def test_settle_sem_servidor_mantem_o_id(self):
        lb.configure({"llm_backend": "basalt"})
        with mock.patch.object(lb, "basalt_list_models",
                               side_effect=requests.ConnectionError("x")):
            self.assertEqual(lb.settle_basalt_model_name("Muse.basalt"), "Muse.basalt")

    def test_settle_com_ollama_nao_consulta_o_basalt(self):
        with mock.patch.object(lb, "basalt_list_models") as lista:
            self.assertEqual(lb.settle_basalt_model_name("gemma4:26b"), "gemma4:26b")
        lista.assert_not_called()

    def test_settle_espera_pelo_id_estavel_do_servidor(self):
        lb.configure({"llm_backend": "basalt"})
        listas = [
            ["Muse-Glimmer-1.5-30B-NVFP4.basalt"],
            ["Muse-Glimmer-1.5-30B-NVFP4.basalt"],
            ["Muse Glimmer 1.5 30B NVFP4"],
        ]
        with mock.patch.object(lb, "basalt_list_models", side_effect=listas) as lista:
            settled = lb.settle_basalt_model_name(
                "Muse-Glimmer-1.5-30B-NVFP4.basalt", wait=1.0, interval=0.0,
            )
        self.assertEqual(settled, "Muse Glimmer 1.5 30B NVFP4")
        self.assertEqual(lista.call_count, 3)

    def test_settle_sem_espera_mantem_id_transitorio(self):
        lb.configure({"llm_backend": "basalt"})
        with mock.patch.object(lb, "basalt_list_models",
                               return_value=["Muse-Glimmer-1.5-30B-NVFP4.basalt"]):
            settled = lb.settle_basalt_model_name(
                "Muse-Glimmer-1.5-30B-NVFP4.basalt")
        self.assertEqual(settled, "Muse-Glimmer-1.5-30B-NVFP4.basalt")

    def test_settle_nao_adota_id_transitorio_para_nome_estavel(self):
        lb.configure({"llm_backend": "basalt"})
        with mock.patch.object(lb, "basalt_list_models",
                               return_value=["Muse-Glimmer-1.5-30B-NVFP4.basalt"]):
            settled = lb.settle_basalt_model_name("Muse Glimmer 1.5 30B NVFP4")
        self.assertEqual(settled, "Muse Glimmer 1.5 30B NVFP4")

    def test_settle_com_id_transitorio_desiste_no_fim_da_espera(self):
        lb.configure({"llm_backend": "basalt"})
        with mock.patch.object(
            lb, "basalt_list_models",
            return_value=["Muse-Glimmer-1.5-30B-NVFP4.basalt"],
        ) as lista:
            settled = lb.settle_basalt_model_name(
                "Muse-Glimmer-1.5-30B-NVFP4.basalt", wait=0.03, interval=0.01,
            )
        self.assertEqual(settled, "Muse-Glimmer-1.5-30B-NVFP4.basalt")
        self.assertGreater(lista.call_count, 1)

    def test_id_transitorio_basalt(self):
        self.assertTrue(lb.is_transient_basalt_id(
            "Muse-Glimmer-1.5-30B-NVFP4.basalt"))
        self.assertTrue(lb.is_transient_basalt_id("MUSE.BASALT"))
        self.assertFalse(lb.is_transient_basalt_id("Muse Glimmer 1.5 30B NVFP4"))
        self.assertFalse(lb.is_transient_basalt_id("qwen4"))
        self.assertFalse(lb.is_transient_basalt_id(""))
        self.assertFalse(lb.is_transient_basalt_id(None))

    def test_confirmed_nao_devolve_nome_que_o_servidor_nao_lista(self):
        lb.configure({"llm_backend": "basalt"})
        with mock.patch.object(
            lb, "basalt_list_models",
            return_value=["Muse-Glimmer-1.5-30B-NVFP4.basalt"],
        ):
            self.assertIsNone(lb.confirmed_basalt_model_id("outro"))

    def test_confirmed_adota_o_unico_id_estavel(self):
        lb.configure({"llm_backend": "basalt"})
        ids = ["Muse-Glimmer-1.5-30B-NVFP4.basalt", "Muse Glimmer 1.5 30B NVFP4"]
        with mock.patch.object(lb, "basalt_list_models", return_value=ids):
            self.assertEqual(
                lb.confirmed_basalt_model_id("Muse-Glimmer-1.5-30B-NVFP4.basalt"),
                "Muse Glimmer 1.5 30B NVFP4",
            )
            self.assertEqual(
                lb.confirmed_basalt_model_id("Muse Glimmer 1.5 30B NVFP4"),
                "Muse Glimmer 1.5 30B NVFP4",
            )

    def test_confirmed_espera_pelo_id_estavel(self):
        lb.configure({"llm_backend": "basalt"})
        listas = [["Muse-Glimmer-1.5-30B-NVFP4.basalt"],
                  ["Muse Glimmer 1.5 30B NVFP4"]]
        with mock.patch.object(lb, "basalt_list_models", side_effect=listas):
            self.assertEqual(
                lb.confirmed_basalt_model_id(
                    "Muse-Glimmer-1.5-30B-NVFP4.basalt", wait=1.0, interval=0.0),
                "Muse Glimmer 1.5 30B NVFP4",
            )

    def test_confirmed_sem_servidor_devolve_none(self):
        lb.configure({"llm_backend": "basalt"})
        with mock.patch.object(lb, "basalt_list_models",
                               side_effect=requests.ConnectionError("x")):
            self.assertIsNone(lb.confirmed_basalt_model_id("Muse.basalt"))

    def test_confirmed_com_varios_modelos_nao_adota(self):
        lb.configure({"llm_backend": "basalt"})
        with mock.patch.object(lb, "basalt_list_models",
                               return_value=["a", "b"]):
            self.assertIsNone(lb.confirmed_basalt_model_id("x"))

    def test_confirmed_com_ollama_nao_consulta(self):
        with mock.patch.object(lb, "basalt_list_models") as lista:
            self.assertIsNone(lb.confirmed_basalt_model_id("gemma4:26b"))
        lista.assert_not_called()

    def test_get_ollama_models_basalt_usa_v1_models(self):
        from core import ollama_analyzer as oa

        lb.configure({"llm_backend": "basalt", "basalt_model": "qwen4"})
        resposta = _Resp(200, {"data": [{"id": "qwen4"}, {"id": "outro"}]})
        with mock.patch.object(lb.requests, "get", return_value=resposta) as get:
            models = oa.get_ollama_models("http://localhost:11434")
        self.assertEqual(models, ["qwen4", "outro"])
        self.assertEqual(get.call_args.args[0], "http://127.0.0.1:8080/v1/models")

    def test_get_ollama_models_basalt_em_falha_devolve_guardado(self):
        from core import ollama_analyzer as oa

        lb.configure({"llm_backend": "basalt", "basalt_model": "meu_alias"})
        with mock.patch.object(lb.requests, "get", side_effect=requests.ConnectionError("x")):
            self.assertEqual(oa.get_ollama_models("http://localhost:11434"), ["meu_alias"])

    def test_list_ollama_models_ignora_basalt_ativo(self):
        # O seletor "Modelo Ollama" das definições continua a ver o Ollama
        # mesmo com o Basalt escolhido para a análise.
        lb.configure({"llm_backend": "basalt"})
        resposta = _Resp(200, {"models": [{"name": "gemma4:26b"}]})
        with mock.patch.object(lb.requests, "get", return_value=resposta) as get:
            models = lb.list_ollama_models("http://localhost:11434")
        self.assertEqual(models, ["gemma4:26b"])
        self.assertEqual(get.call_args.args[0], "http://localhost:11434/api/tags")

    def test_health(self):
        lb.configure({"llm_backend": "basalt"})
        resp = _Resp(200, {"status": "ok", "loaded": True, "service": "basalt"})
        with mock.patch.object(lb.requests, "get", return_value=resp) as get:
            health = lb.basalt_health()
        self.assertTrue(health["loaded"])
        self.assertEqual(get.call_args.args[0], "http://127.0.0.1:8080/health")

    def test_health_em_baixo_devolve_none(self):
        lb.configure({"llm_backend": "basalt"})
        with mock.patch.object(lb.requests, "get", side_effect=requests.ConnectionError("x")):
            self.assertIsNone(lb.basalt_health())

    def test_aviso_contexto_basalt_pequeno(self):
        aviso = lb.basalt_context_warning({"max_context": 8192}, 8000)
        self.assertIn("8192", aviso)
        self.assertIn("revisão", aviso)
        self.assertEqual(
            lb.basalt_context_warning({"max_context": 16384}, 8000), ""
        )
        self.assertEqual(
            lb.basalt_context_warning({"max_context": 8192}, 4000), ""
        )
        self.assertEqual(
            lb.basalt_context_warning({"max_context": 0}, 8000), ""
        )
        self.assertEqual(lb.basalt_context_warning(None, 8000), "")


class TestArranqueBasalt(unittest.TestCase):
    def setUp(self):
        lb.reset_configuration()
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.install = Path(tmp.name)
        (self.install / "bin").mkdir()
        self.exe = self.install / "bin" / ("basalt.exe" if os.name == "nt" else "basalt")
        self.exe.write_text("x", encoding="utf-8")
        (self.install / "basalt_config.json").write_text("{}", encoding="utf-8")
        log_patch = mock.patch.object(
            lb, "BASALT_LOG_FILE", self.install / "logs" / "basalt.log"
        )
        log_patch.start()
        self.addCleanup(log_patch.stop)

    def tearDown(self):
        lb.reset_configuration()

    def test_ja_a_correr(self):
        lb.configure({"llm_backend": "basalt", "basalt_install_dir": str(self.install)})
        with mock.patch.object(lb.requests, "get", return_value=_Resp(200, {"status": "ok"})):
            self.assertTrue(lb.ensure_basalt_server())

    def test_503_a_arrancar_conta_como_vivo(self):
        lb.configure({"llm_backend": "basalt",
                      "basalt_install_dir": str(self.install)})
        with mock.patch.object(lb.requests, "get",
                               return_value=_Resp(503,
                                                  {"status": "starting"})), \
             mock.patch.object(lb.subprocess, "Popen") as popen:
            self.assertTrue(lb.ensure_basalt_server())
        popen.assert_not_called()

    def test_falha_ao_abrir_log_nao_impede_arranque(self):
        lb.configure({"llm_backend": "basalt",
                      "basalt_install_dir": str(self.install)})
        respostas = [requests.ConnectionError("em baixo"),
                     _Resp(200, {"status": "ok"})]

        def fake_get(*_a, **_k):
            r = respostas.pop(0)
            if isinstance(r, Exception):
                raise r
            return r

        mensagens = []
        with mock.patch.object(lb.requests, "get", side_effect=fake_get), \
             mock.patch("builtins.open",
                        side_effect=OSError("sem permissão")), \
             mock.patch.object(lb.subprocess, "Popen") as popen, \
             mock.patch.object(lb.time, "sleep"):
            self.assertTrue(lb.ensure_basalt_server(
                timeout=1, log_fn=mensagens.append
            ))
        popen.assert_called_once()
        self.assertEqual(popen.call_args.kwargs["stdout"], lb.subprocess.DEVNULL)
        self.assertTrue(any("registo do Basalt" in m for m in mensagens))

    def test_servidor_vivo_so_aceita_200_ou_503(self):
        lb.configure({"llm_backend": "basalt"})
        for code, esperado in (
            (200, True), (503, True), (204, False),
            (404, False), (500, False), (599, False),
        ):
            with self.subTest(code=code), mock.patch.object(
                lb.requests, "get", return_value=_Resp(code, {}),
            ):
                self.assertEqual(lb._basalt_alive(), esperado)

    def test_sem_pasta_pede_nas_definicoes(self):
        lb.configure({"llm_backend": "basalt", "basalt_install_dir": ""})
        mensagens = []
        with mock.patch.object(lb.requests, "get",
                               side_effect=requests.ConnectionError("x")), \
             mock.patch.object(lb.subprocess, "Popen") as popen:
            self.assertFalse(lb.ensure_basalt_server(log_fn=mensagens.append))
        popen.assert_not_called()
        self.assertTrue(any(
            "Pasta do Basalt" in m and "Definições" in m for m in mensagens
        ))

    def test_resposta_404_nao_conta_como_basalt_e_tenta_arrancar(self):
        lb.configure({"llm_backend": "basalt",
                      "basalt_install_dir": str(self.install)})
        with mock.patch.object(lb.requests, "get", return_value=_Resp(404, {})), \
             mock.patch.object(lb.subprocess, "Popen") as popen, \
             mock.patch.object(lb.time, "sleep"):
            self.assertFalse(lb.ensure_basalt_server(
                timeout=1, log_fn=lambda _m: None
            ))
        popen.assert_called_once()

    def test_arranca_exe_serve_com_config(self):
        lb.configure({"llm_backend": "basalt", "basalt_install_dir": str(self.install)})
        respostas = [requests.ConnectionError("em baixo"), _Resp(200, {"status": "ok"})]

        def fake_get(*_a, **_k):
            r = respostas.pop(0)
            if isinstance(r, Exception):
                raise r
            return r

        with mock.patch.object(lb.requests, "get", side_effect=fake_get), \
             mock.patch.object(lb.subprocess, "Popen") as popen, \
             mock.patch.object(lb.time, "sleep"):
            self.assertTrue(lb.ensure_basalt_server())
        args = popen.call_args.args[0]
        self.assertEqual(args, [
            str(self.exe), "serve", "--config",
            str(self.install / "basalt_config.json"),
        ])
        self.assertEqual(popen.call_args.kwargs["cwd"], str(self.install))
        log_file = self.install / "logs" / "basalt.log"
        self.assertTrue(log_file.exists())
        self.assertEqual(Path(popen.call_args.kwargs["stdout"].name), log_file)
        self.assertEqual(popen.call_args.kwargs["stderr"], lb.subprocess.STDOUT)

    def test_sem_exe_nao_arranca(self):
        lb.configure({
            "llm_backend": "basalt",
            "basalt_install_dir": str(self.install / "nao_existe"),
        })
        with mock.patch.object(lb.requests, "get", side_effect=requests.ConnectionError("x")), \
             mock.patch.object(lb.subprocess, "Popen") as popen:
            self.assertFalse(lb.ensure_basalt_server(log_fn=lambda _m: None))
        popen.assert_not_called()

    def test_sem_config_nem_modelo_nao_arranca(self):
        (self.install / "basalt_config.json").unlink()
        lb.configure({"llm_backend": "basalt", "basalt_install_dir": str(self.install)})
        with mock.patch.object(lb.requests, "get", side_effect=requests.ConnectionError("x")), \
             mock.patch.object(lb.subprocess, "Popen") as popen:
            self.assertFalse(lb.ensure_basalt_server(log_fn=lambda _m: None))
        popen.assert_not_called()

    def test_sem_config_serve_o_unico_modelo_instalado(self):
        (self.install / "basalt_config.json").unlink()
        model = self.install / "models" / "Muse-Glimmer-1.5-30B-NVFP4.basalt"
        model.parent.mkdir()
        model.write_text("x", encoding="utf-8")
        lb.configure({"llm_backend": "basalt", "basalt_install_dir": str(self.install)})
        respostas = [requests.ConnectionError("em baixo"), _Resp(200, {"status": "ok"})]

        def fake_get(*_a, **_k):
            r = respostas.pop(0)
            if isinstance(r, Exception):
                raise r
            return r

        with mock.patch.object(lb.requests, "get", side_effect=fake_get), \
             mock.patch.object(lb.subprocess, "Popen") as popen, \
             mock.patch.object(lb.time, "sleep"):
            self.assertTrue(lb.ensure_basalt_server())
        self.assertEqual(popen.call_args.args[0], [str(self.exe), "serve", str(model)])

    def test_sem_config_com_varios_modelos_nao_arranca(self):
        (self.install / "basalt_config.json").unlink()
        (self.install / "models").mkdir()
        (self.install / "models" / "a.basalt").write_text("x", encoding="utf-8")
        (self.install / "models" / "b.basalt").write_text("x", encoding="utf-8")
        lb.configure({"llm_backend": "basalt", "basalt_install_dir": str(self.install)})
        with mock.patch.object(lb.requests, "get", side_effect=requests.ConnectionError("x")), \
             mock.patch.object(lb.subprocess, "Popen") as popen:
            self.assertFalse(lb.ensure_basalt_server(log_fn=lambda _m: None))
        popen.assert_not_called()

    def test_timeout_curto_nao_conta_como_servidor_vivo(self):
        # Porta fechada no Windows: o 1.º pedido expira, o 2.º (mais tempo)
        # e recusado -> nao esta vivo e o arranque segue.
        lb.configure({"llm_backend": "basalt", "basalt_install_dir": str(self.install)})
        calls = []

        def fake_get(*_a, **k):
            calls.append(k.get("timeout"))
            if len(calls) == 1:
                raise requests.Timeout("ligacao lenta")
            raise requests.ConnectionError("recusada")

        with mock.patch.object(lb.requests, "get", side_effect=fake_get), \
             mock.patch.object(lb.subprocess, "Popen") as popen, \
             mock.patch.object(lb.time, "sleep"):
            self.assertFalse(lb.ensure_basalt_server(timeout=1))
        popen.assert_called_once()
        self.assertEqual(calls[0], 2)
        self.assertEqual(calls[1], 10.0)

    def test_auto_start_desligado(self):
        lb.configure({
            "llm_backend": "basalt",
            "basalt_auto_start": False,
            "basalt_install_dir": str(self.install),
        })
        with mock.patch.object(lb.requests, "get", side_effect=requests.ConnectionError("x")), \
             mock.patch.object(lb.subprocess, "Popen") as popen:
            self.assertFalse(lb.ensure_basalt_server())
        popen.assert_not_called()


class TestOllamaUtilsComBasalt(unittest.TestCase):
    def setUp(self):
        lb.reset_configuration()

    def tearDown(self):
        lb.reset_configuration()

    def test_ensure_ollama_server_delega_no_basalt(self):
        from core import ollama_utils as ou

        lb.configure({"llm_backend": "basalt"})
        with mock.patch.object(lb, "ensure_basalt_server", return_value=True) as ens:
            self.assertTrue(ou.ensure_ollama_server("http://localhost:11434"))
        ens.assert_called_once_with()

    def test_wait_for_model_basalt_espera_loaded(self):
        from core import ollama_utils as ou

        lb.configure({"llm_backend": "basalt", "basalt_model": "qwen4"})
        healths = [{"loaded": False, "loading": True}, {"loaded": True}]

        def fake_health():
            return healths.pop(0) if healths else {"loaded": True}

        with mock.patch.object(lb, "basalt_health", side_effect=fake_health), \
             mock.patch.object(lb, "basalt_warmup", return_value=True):
            ok = asyncio.run(ou.wait_for_model_async(
                "http://localhost:11434", "qwen4", max_wait=5, check_interval=0,
            ))
        self.assertTrue(ok)

    def test_wait_for_model_basalt_sem_tempo_devolve_false(self):
        from core import ollama_utils as ou

        lb.configure({"llm_backend": "basalt", "basalt_model": "qwen4"})
        with mock.patch.object(lb, "basalt_health", return_value={"loaded": False}), \
             mock.patch.object(lb, "basalt_warmup", return_value=False):
            ok = asyncio.run(ou.wait_for_model_async(
                "http://localhost:11434", "qwen4", max_wait=0, check_interval=0,
            ))
        self.assertFalse(ok)


class TestIntegracaoNosModulos(unittest.TestCase):
    def setUp(self):
        lb.reset_configuration()
        lb.configure({"llm_backend": "basalt", "basalt_model": "qwen4"})

    def tearDown(self):
        lb.reset_configuration()

    def test_revisao_em_lote_usa_v1_chat_completions(self):
        from core import analysis_reviser as ar

        conteudo = '{"respostas": [{"id": 0, "falante": "Ana"}]}'
        resposta = _Resp(200, {"choices": [{"message": {"content": conteudo}}]})
        with mock.patch.object(lb.requests, "post", return_value=resposta) as post:
            res = ar.get_ollama_response_batch(
                "prompt", "http://127.0.0.1:11434", "gemma4:26b", n_items=1
            )
        self.assertEqual(res, {0: "Ana"})
        self.assertEqual(post.call_args.args[0], "http://127.0.0.1:8080/v1/chat/completions")
        enviado = post.call_args.kwargs["json"]
        self.assertEqual(enviado["model"], "qwen4")
        self.assertEqual(enviado["response_format"]["type"], "json_schema")
        self.assertEqual(enviado["reasoning_effort"], "none")

    def test_unload_pelo_basalt(self):
        from tts import vram_manager

        resposta = _Resp(200, {"status": "unloaded"})
        with mock.patch.object(lb.requests, "post", return_value=resposta) as post:
            ok = vram_manager.unload_ollama(
                "http://localhost:11434", "gemma4:26b", log_fn=lambda _m: None
            )
        self.assertTrue(ok)
        self.assertEqual(post.call_args.args[0], "http://127.0.0.1:8080/v1/unload")
        self.assertEqual(post.call_args.kwargs["json"], {"model": "qwen4"})

    def test_analise_de_sons_pelo_basalt(self):
        from cinema import sound_analyzer as sa

        conteudo = '{"sounds": [], "music": null}'
        resposta = _Resp(200, {"choices": [{"message": {"content": conteudo}}]})
        with mock.patch.object(lb.requests, "post", return_value=resposta) as post:
            data = sa._request_json(
                "http://localhost:11434/api/generate", "gemma4:26b", "prompt",
                {"type": "object", "properties": {"sounds": {"type": "array"}}},
            )
        self.assertEqual(data, {"sounds": [], "music": None})
        self.assertEqual(post.call_args.args[0], "http://127.0.0.1:8080/v1/chat/completions")


class TestDefinicoesBasalt(unittest.TestCase):
    def tearDown(self):
        lb.reset_configuration()

    def test_defaults_das_definicoes(self):
        from ui import settings_window as sw

        for key in ("llm_backend", "basalt_base_url", "basalt_model",
                    "basalt_install_dir", "basalt_config", "basalt_auto_start",
                    "basalt_api_key"):
            self.assertIn(key, sw.DEFAULT_SETTINGS)
        self.assertEqual(sw.DEFAULT_SETTINGS["llm_backend"], "ollama")
        self.assertEqual(sw.DEFAULT_SETTINGS["basalt_model"], "")
        self.assertEqual(sw.DEFAULT_SETTINGS["basalt_install_dir"], "")

    def test_pasta_obrigatoria_com_basalt_e_auto_start(self):
        self.assertTrue(lb.basalt_install_dir_missing({
            "llm_backend": "basalt", "basalt_auto_start": True,
            "basalt_install_dir": "",
        }))
        self.assertFalse(lb.basalt_install_dir_missing({
            "llm_backend": "basalt", "basalt_auto_start": False,
            "basalt_install_dir": "",
        }))
        self.assertFalse(lb.basalt_install_dir_missing({
            "llm_backend": "basalt", "basalt_auto_start": True,
            "basalt_install_dir": r"F:\Basalt",
        }))
        self.assertFalse(lb.basalt_install_dir_missing({
            "llm_backend": "ollama", "basalt_auto_start": True,
            "basalt_install_dir": "",
        }))

    def test_tk_nao_guarda_basalt_sem_pasta_com_auto_start(self):
        from ui import settings_window as sw

        saved = {}
        original = sw.save_settings
        sw.save_settings = lambda s: saved.update(s)
        try:
            win = sw.SettingsWindow.__new__(sw.SettingsWindow)
            win.settings = dict(sw.DEFAULT_SETTINGS)
            win.settings.update({
                "llm_backend": "basalt", "basalt_auto_start": True,
                "basalt_install_dir": "",
            })
            win.callback = None
            win._on_close = lambda: None
            with mock.patch.object(sw.messagebox, "showwarning") as warn:
                win._save()
        finally:
            sw.save_settings = original
        self.assertEqual(saved, {})
        warn.assert_called_once()
        self.assertIn("Pasta do Basalt", warn.call_args.args[1])

    def test_qt_nao_guarda_basalt_sem_pasta_com_auto_start(self):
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
        dialog._checks = {"basalt_auto_start": FakeCheck(True)}
        dialog._entries = {"basalt_install_dir": FakeText("")}
        dialog.backend_combo = FakeText("Basalt")
        dialog._backend_by_label = {"Ollama": "ollama", "Basalt": "basalt"}
        saved = {}
        with mock.patch.object(qs.QMessageBox, "warning") as warn, \
             mock.patch.object(qs, "save_settings",
                               lambda s: saved.update(s)):
            dialog._save()
        self.assertEqual(saved, {})
        warn.assert_called_once()
        self.assertIn("Pasta do Basalt", warn.call_args.args[2])

    def _controller(self):
        from ui import app as app_mod

        app = app_mod.AudiobookController.__new__(app_mod.AudiobookController)
        app.ollama_base_url = "http://localhost:11434"
        app.user_settings = {}
        app.messages = []
        app.log = lambda m: app.messages.append(m)
        app._init_tts_engine = lambda: None
        app.available_models = []
        app.segments = []
        app.ui_set_models = lambda models: setattr(app, "available_models", list(models))
        app.ui_set_model = lambda model: setattr(app, "model_name", model)
        app.ui_after = lambda _delay, fn: fn()
        app.ui_show_error = lambda *_a, **_k: None
        app._start_ollama_probe = mock.Mock()
        return app, app_mod

    def test_apply_settings_liga_o_basalt(self):
        app, app_mod = self._controller()
        new = {
            "llm_backend": "basalt",
            "basalt_model": "qwen4",
            "basalt_base_url": "http://127.0.0.1:8080",
            "max_block_size": 8000,
        }
        with mock.patch.object(app_mod, "get_ollama_models") as get_models:
            app._apply_settings(new)
        self.assertEqual(lb.active_backend(), "basalt")
        self.assertEqual(app.model_name, "qwen4")
        self.assertEqual(app.available_models, ["qwen4"])
        get_models.assert_not_called()      # não bloqueia a GUI no HTTP
        app._start_ollama_probe.assert_called_once_with()

    def test_apply_settings_sem_probe_usa_modelo_basalt(self):
        app, _app_mod = self._controller()
        app._apply_settings({
            "llm_backend": "basalt",
            "basalt_model": "qwen4",
            "max_block_size": 8000,
        }, probe_ollama=False)
        self.assertEqual(lb.active_backend(), "basalt")
        self.assertEqual(app.model_name, "qwen4")
        self.assertEqual(app.available_models, ["qwen4"])
        app._start_ollama_probe.assert_not_called()

    def test_apply_settings_ollama_por_omissao(self):
        app, app_mod = self._controller()
        with mock.patch.object(app_mod, "get_ollama_models",
                               return_value=["gemma4:26b", "gemma3:27b"]):
            app._apply_settings({
                "ollama_model": "gemma3:27b", "max_block_size": 8000,
            })
        self.assertEqual(lb.active_backend(), "ollama")
        self.assertEqual(app.model_name, "gemma3:27b")
        app._start_ollama_probe.assert_not_called()

    def test_apply_settings_basalt_automatico(self):
        app, app_mod = self._controller()
        with mock.patch.object(app_mod, "get_ollama_models") as get_models:
            app._apply_settings({
                "llm_backend": "basalt",
                "basalt_model": "",
                "max_block_size": 8000,
            })
        self.assertEqual(app.model_name, "qwen4")
        self.assertEqual(app.available_models, ["qwen4"])
        get_models.assert_not_called()
        app._start_ollama_probe.assert_called_once_with()

    def test_apply_settings_sem_probe_basalt_automatico(self):
        app, _app_mod = self._controller()
        app._apply_settings({
            "llm_backend": "basalt",
            "basalt_model": "",
            "max_block_size": 8000,
        }, probe_ollama=False)
        self.assertEqual(app.model_name, "qwen4")
        self.assertEqual(app.available_models, ["qwen4"])
        app._start_ollama_probe.assert_not_called()

    def test_ensure_saved_model_available_basalt_automatico(self):
        app, _app_mod = self._controller()
        app.user_settings = {"llm_backend": "basalt", "basalt_model": ""}
        app.available_models = ["Muse Glimmer 1.5 30B NVFP4"]
        app.model_name = "qwen4"
        app._ensure_saved_model_available()
        self.assertEqual(app.model_name, "Muse Glimmer 1.5 30B NVFP4")
        self.assertEqual(app.messages, [])      # sem aviso de modelo em falta

    def test_ensure_saved_model_available_modelo_guardado_em_falta(self):
        app, _app_mod = self._controller()
        app.user_settings = {"llm_backend": "basalt", "basalt_model": "outro"}
        app.available_models = ["Muse Glimmer 1.5 30B NVFP4"]
        app.model_name = "outro"
        app._ensure_saved_model_available()
        self.assertEqual(app.model_name, "Muse Glimmer 1.5 30B NVFP4")
        self.assertTrue(any("não disponível" in m for m in app.messages))

    def test_ensure_saved_model_available_resolve_id_transitorio_basalt(self):
        app, _app_mod = self._controller()
        app.user_settings = {"llm_backend": "basalt", "basalt_model": ""}
        lb.configure(app.user_settings)
        app.available_models = ["Muse-Glimmer-1.5-30B-NVFP4.basalt"]
        app.model_name = "Muse-Glimmer-1.5-30B-NVFP4.basalt"
        with mock.patch.object(
            lb, "confirmed_basalt_model_id",
            return_value="Muse Glimmer 1.5 30B NVFP4",
        ) as confirm:
            app._ensure_saved_model_available()
        confirm.assert_called_once_with(
            "Muse-Glimmer-1.5-30B-NVFP4.basalt", wait=lb.BASALT_ID_WAIT,
        )
        self.assertEqual(app.model_name, "Muse Glimmer 1.5 30B NVFP4")
        self.assertEqual(app.available_models, ["Muse Glimmer 1.5 30B NVFP4"])
        self.assertFalse(any("não disponível" in m for m in app.messages))
        self.assertTrue(any("Muse-Glimmer-1.5-30B-NVFP4.basalt" in m and
                            "Muse Glimmer 1.5 30B NVFP4" in m
                            for m in app.messages))

    def test_ensure_saved_model_available_guardado_estavel_lista_transitoria(self):
        app, _app_mod = self._controller()
        app.user_settings = {"llm_backend": "basalt",
                             "basalt_model": "Muse Glimmer 1.5 30B NVFP4"}
        lb.configure(app.user_settings)
        app.available_models = ["Muse-Glimmer-1.5-30B-NVFP4.basalt"]
        app.model_name = "Muse-Glimmer-1.5-30B-NVFP4.basalt"
        with mock.patch.object(
            lb, "confirmed_basalt_model_id",
            return_value="Muse Glimmer 1.5 30B NVFP4",
        ) as confirm:
            app._ensure_saved_model_available()
        confirm.assert_called_once_with(
            "Muse Glimmer 1.5 30B NVFP4", wait=lb.BASALT_ID_WAIT,
        )
        self.assertEqual(app.model_name, "Muse Glimmer 1.5 30B NVFP4")
        self.assertEqual(app.available_models, ["Muse Glimmer 1.5 30B NVFP4"])
        self.assertFalse(any("não disponível" in m for m in app.messages))

    def test_ensure_saved_model_available_guardado_com_id_transitorio(self):
        app, _app_mod = self._controller()
        app.user_settings = {"llm_backend": "basalt",
                             "basalt_model": "Muse-Glimmer-1.5-30B-NVFP4.basalt"}
        lb.configure(app.user_settings)
        app.available_models = ["Muse-Glimmer-1.5-30B-NVFP4.basalt"]
        app.model_name = "Muse-Glimmer-1.5-30B-NVFP4.basalt"
        with mock.patch.object(
            lb, "confirmed_basalt_model_id",
            return_value="Muse Glimmer 1.5 30B NVFP4",
        ) as confirm:
            app._ensure_saved_model_available()
        confirm.assert_called_once_with(
            "Muse-Glimmer-1.5-30B-NVFP4.basalt", wait=lb.BASALT_ID_WAIT,
        )
        self.assertEqual(app.model_name, "Muse Glimmer 1.5 30B NVFP4")
        self.assertEqual(app.available_models, ["Muse Glimmer 1.5 30B NVFP4"])
        self.assertFalse(any("não disponível" in m for m in app.messages))

    def test_ensure_saved_model_available_guardado_transitorio_lista_estavel(self):
        # O id do ficheiro ficou guardado nas definições e o servidor já lista
        # o id estável: troca-se sem o aviso falso de «não disponível».
        app, _app_mod = self._controller()
        app.user_settings = {"llm_backend": "basalt",
                             "basalt_model": "Muse-Glimmer-1.5-30B-NVFP4.basalt"}
        lb.configure(app.user_settings)
        app.available_models = ["Muse Glimmer 1.5 30B NVFP4"]
        app.model_name = "qwen4"
        with mock.patch.object(
            lb, "confirmed_basalt_model_id",
            return_value="Muse Glimmer 1.5 30B NVFP4",
        ) as confirm:
            app._ensure_saved_model_available()
        confirm.assert_called_once_with(
            "Muse-Glimmer-1.5-30B-NVFP4.basalt", wait=lb.BASALT_ID_WAIT,
        )
        self.assertEqual(app.model_name, "Muse Glimmer 1.5 30B NVFP4")
        self.assertEqual(app.available_models, ["Muse Glimmer 1.5 30B NVFP4"])
        self.assertFalse(any("não disponível" in m for m in app.messages))
        self.assertTrue(any("Muse-Glimmer-1.5-30B-NVFP4.basalt" in m and
                            "Muse Glimmer 1.5 30B NVFP4" in m
                            for m in app.messages))

    def test_ensure_saved_model_available_basalt_espera_pelo_id_estavel(self):
        # Integração com a espera real: `/v1/models` lista o ficheiro e só
        # depois o id estável; o probe fica com o id estável.
        app, _app_mod = self._controller()
        app.user_settings = {"llm_backend": "basalt", "basalt_model": ""}
        lb.configure(app.user_settings)
        app.available_models = ["Muse-Glimmer-1.5-30B-NVFP4.basalt"]
        app.model_name = "qwen4"
        listas = [["Muse-Glimmer-1.5-30B-NVFP4.basalt"],
                  ["Muse Glimmer 1.5 30B NVFP4"]]
        with mock.patch.object(lb, "basalt_list_models", side_effect=listas), \
             mock.patch.object(lb, "BASALT_ID_WAIT", 0.05):
            app._ensure_saved_model_available()
        self.assertEqual(app.model_name, "Muse Glimmer 1.5 30B NVFP4")
        self.assertEqual(app.available_models, ["Muse Glimmer 1.5 30B NVFP4"])
        self.assertFalse(any("não disponível" in m for m in app.messages))

    def test_ensure_saved_model_available_sem_confirmacao_nao_fabrica_id(self):
        # Sem id estável confirmado pelo servidor (espera esgotada), um
        # guardado obsoleto não substitui o id transitório.
        app, _app_mod = self._controller()
        app.user_settings = {"llm_backend": "basalt", "basalt_model": "outro"}
        lb.configure(app.user_settings)
        app.available_models = ["Muse-Glimmer-1.5-30B-NVFP4.basalt"]
        app.model_name = "Muse-Glimmer-1.5-30B-NVFP4.basalt"
        with mock.patch.object(lb, "confirmed_basalt_model_id",
                               return_value=None) as confirm:
            app._ensure_saved_model_available()
        confirm.assert_called_once_with("outro", wait=lb.BASALT_ID_WAIT)
        self.assertEqual(app.available_models,
                         ["Muse-Glimmer-1.5-30B-NVFP4.basalt"])
        self.assertEqual(app.model_name, "Muse-Glimmer-1.5-30B-NVFP4.basalt")
        self.assertTrue(any("não disponível" in m for m in app.messages))
        self.assertFalse(any("🔁" in m for m in app.messages))

    def test_ensure_saved_model_available_basalt_estavel_nao_consulta(self):
        app, _app_mod = self._controller()
        app.user_settings = {"llm_backend": "basalt", "basalt_model": ""}
        lb.configure(app.user_settings)
        app.available_models = ["Muse Glimmer 1.5 30B NVFP4"]
        app.model_name = "qwen4"
        with mock.patch.object(lb, "confirmed_basalt_model_id") as confirm:
            app._ensure_saved_model_available()
        confirm.assert_not_called()
        self.assertEqual(app.model_name, "Muse Glimmer 1.5 30B NVFP4")
        self.assertEqual(app.messages, [])

    def test_refresh_models_resolve_id_transitorio_basalt(self):
        app, app_mod = self._controller()
        app.user_settings = {"llm_backend": "basalt", "basalt_model": ""}
        lb.configure(app.user_settings)
        app.model_name = "qwen4"
        with mock.patch.object(
            app_mod, "get_ollama_models",
            return_value=["Muse-Glimmer-1.5-30B-NVFP4.basalt"],
        ), mock.patch.object(
            lb, "confirmed_basalt_model_id",
            return_value="Muse Glimmer 1.5 30B NVFP4",
        ) as confirm:
            app.refresh_models()
        confirm.assert_called_once_with(
            "Muse-Glimmer-1.5-30B-NVFP4.basalt", wait=lb.BASALT_ID_WAIT,
        )
        self.assertEqual(app.available_models, ["Muse Glimmer 1.5 30B NVFP4"])
        self.assertTrue(any("🔁" in m for m in app.messages))

    def test_refresh_models_basalt_estavel_nao_consulta(self):
        app, app_mod = self._controller()
        app.user_settings = {"llm_backend": "basalt", "basalt_model": ""}
        lb.configure(app.user_settings)
        with mock.patch.object(
            app_mod, "get_ollama_models",
            return_value=["Muse Glimmer 1.5 30B NVFP4"],
        ), mock.patch.object(lb, "confirmed_basalt_model_id") as confirm:
            app.refresh_models()
        confirm.assert_not_called()
        self.assertEqual(app.available_models, ["Muse Glimmer 1.5 30B NVFP4"])

    def test_probe_do_basalt_resolve_o_id_transitorio(self):
        app, app_mod = self._controller()
        app.user_settings = {"llm_backend": "basalt", "basalt_model": ""}
        lb.configure(app.user_settings)
        app.model_name = "qwen4"
        app._ollama_probe_again = False
        app._ollama_probe_thread = None
        with mock.patch("core.ollama_utils.ensure_ollama_server",
                        return_value=True), \
             mock.patch.object(
                 app_mod, "get_ollama_models",
                 return_value=["Muse-Glimmer-1.5-30B-NVFP4.basalt"],
             ), \
             mock.patch.object(
                 lb, "basalt_health",
                 return_value={"loaded": True, "max_context": 16384},
             ), \
             mock.patch.object(
                 lb, "confirmed_basalt_model_id",
                 return_value="Muse Glimmer 1.5 30B NVFP4",
             ) as confirm:
            app._ollama_probe_worker()
        confirm.assert_called_once_with(
            "Muse-Glimmer-1.5-30B-NVFP4.basalt", wait=lb.BASALT_ID_WAIT,
        )
        self.assertEqual(app.model_name, "Muse Glimmer 1.5 30B NVFP4")
        self.assertEqual(app.available_models, ["Muse Glimmer 1.5 30B NVFP4"])
        self.assertFalse(any("não disponível" in m for m in app.messages))

    def test_load_settings_basalt_sem_modelo_fica_automatico(self):
        import tempfile as _tf
        from ui import settings_window as sw
        tmp = _tf.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        path = Path(tmp.name) / "user_settings.json"
        path.write_text('{"llm_backend": "basalt", "basalt_model": ""}',
                        encoding="utf-8")
        with mock.patch.object(sw, "SETTINGS_FILE", path):
            data = sw.load_settings()
        self.assertEqual(data["llm_backend"], "basalt")
        self.assertEqual(data["basalt_model"], "")
        self.assertEqual(data["basalt_install_dir"], "")

    def test_probe_avisa_contexto_basalt_pequeno_uma_vez(self):
        app, app_mod = self._controller()
        app.user_settings = {"llm_backend": "basalt", "basalt_model": "",
                             "max_block_size": 8000}
        lb.configure(app.user_settings)
        app.model_name = "qwen4"
        app._ollama_probe_again = False
        app._ollama_probe_thread = None
        with mock.patch("core.ollama_utils.ensure_ollama_server",
                        return_value=True), \
             mock.patch.object(app_mod, "get_ollama_models",
                               return_value=["qwen4"]), \
             mock.patch.object(
                 lb, "basalt_health",
                 return_value={"loaded": True, "max_context": 8192},
             ):
            app._ollama_probe_worker()
            app._warn_basalt_context()
        avisos = [m for m in app.messages if "Contexto do Basalt" in m]
        self.assertEqual(len(avisos), 1)

    def test_probe_sem_pasta_basalt_pede_nas_definicoes(self):
        app, _app_mod = self._controller()
        app.user_settings = {"llm_backend": "basalt", "basalt_install_dir": ""}
        lb.configure(app.user_settings)
        app._ollama_probe_again = False
        app._ollama_probe_thread = None
        erros = []
        app.ui_show_error = lambda titulo, msg: erros.append((titulo, msg))
        with mock.patch("core.ollama_utils.ensure_ollama_server",
                        return_value=False):
            app._ollama_probe_worker()
        self.assertTrue(erros)
        self.assertIn("Pasta do Basalt", erros[0][1])
        self.assertIn("Definições", erros[0][1])

    def test_start_probe_durante_probe_marca_para_repetir(self):
        app, app_mod = self._controller()

        class _Alive:
            def is_alive(self):
                return True

        app._ollama_probe_thread = _Alive()
        app._ollama_probe_again = False
        app._start_ollama_probe = (
            app_mod.AudiobookController._start_ollama_probe.__get__(app)
        )
        app._start_ollama_probe()
        self.assertTrue(app._ollama_probe_again)


if __name__ == "__main__":
    unittest.main(verbosity=2)
