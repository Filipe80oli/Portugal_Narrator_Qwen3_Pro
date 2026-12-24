# test/test_model_profiles.py
# ─── Perfis de definições por modelo Ollama ─────────────────────────────────
# Os valores de bloco/contexto/tokens/timeouts têm de acompanhar o modelo
# escolhido e ficar guardados separadamente. Estes testes cobrem a derivação
# a partir dos parâmetros da tag, a migração das chaves planas antigas e a
# garantia de que um perfil não contamina outro modelo.

import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import ui.settings_window as sw
from core.model_profiles import (
    PROFILE_KEYS,
    defaults_for_model,
    model_family,
    profile_for,
    remember_profile,
)


class TestModelDefaults(unittest.TestCase):
    def test_gemma3_27b_uses_the_measured_profile(self):
        profile = defaults_for_model("gemma3:27b")

        # 17,4 GB de pesos + ~4,2 GB de KV a 16k cabem nos 24 GB da 3090;
        # 32k obrigaria a offload de CPU.
        self.assertEqual(profile["ollama_num_ctx"], 16384)
        self.assertEqual(profile["max_block_size"], 8000)
        self.assertEqual(profile["phase1_chunk_size"], 12000)
        self.assertEqual(profile["ollama_num_predict"], 8192)
        self.assertEqual(profile["ollama_temperature"], 0.1)
        self.assertEqual(profile["ollama_batch_size"], 1)

    def test_large_dense_model_gets_a_smaller_context(self):
        # 32B em Q4 já ocupa ~20 GB; 16k de KV não caberia sem offload.
        self.assertEqual(defaults_for_model("qwen3:32b")["ollama_num_ctx"], 12288)
        # Um MoE do mesmo tamanho tem outro orçamento; mantém 16k.
        self.assertEqual(defaults_for_model("gemma4:26b")["ollama_num_ctx"], 16384)

    def test_unknown_model_falls_back_to_generic_profile(self):
        profile = defaults_for_model("modelo-novo:7b")
        self.assertEqual(profile["ollama_num_ctx"], 16384)
        self.assertEqual(profile["phase1_chunk_size"], 12000)
        self.assertEqual(profile["ollama_temperature"], 0.1)
        self.assertEqual(model_family("modelo-novo:7b"), "default")

    def test_families_are_recognised(self):
        self.assertEqual(model_family("gemma3:27b"), "gemma3")
        self.assertEqual(model_family("Qwen3.8:27b"), "qwen3")
        self.assertEqual(model_family("mistral-small3.2:latest"), "mistral")


class TestStoredProfiles(unittest.TestCase):
    def test_profile_override_does_not_leak_to_another_model(self):
        settings = {"model_profiles": {"gemma3:27b": {"ollama_num_ctx": 8192}}}

        self.assertEqual(profile_for(settings, "gemma3:27b")["ollama_num_ctx"], 8192)
        self.assertEqual(
            profile_for(settings, "mistral-small3.2:latest")["ollama_num_ctx"],
            16384,
        )

    def test_remember_profile_keeps_only_profile_keys(self):
        settings = {}
        values = {key: 1 for key in PROFILE_KEYS}
        values.update({"tts_engine": "kokoro", "test_mode": True})

        remember_profile(settings, "gemma3:27b", values)

        stored = settings["model_profiles"]["gemma3:27b"]
        self.assertEqual(set(stored), set(PROFILE_KEYS))
        self.assertNotIn("tts_engine", stored)
        self.assertNotIn("test_mode", stored)


class TestLoadSettingsPerModel(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.path = Path(self.tmp.name) / "user_settings.json"
        self.patch = mock.patch.object(sw, "SETTINGS_FILE", self.path)
        self.patch.start()

    def tearDown(self):
        self.patch.stop()
        self.tmp.cleanup()

    def _write(self, data):
        self.path.write_text(json.dumps(data), encoding="utf-8")

    def test_migrates_flat_values_into_the_configured_model_profile(self):
        # Ficheiro antigo: só chaves planas, sem model_profiles.
        self._write({
            "ollama_model": "gemma3:27b",
            "max_block_size": 7000,
            "ollama_num_ctx": 12288,
        })

        data = sw.load_settings()

        stored = data["model_profiles"]["gemma3:27b"]
        self.assertEqual(stored["max_block_size"], 7000)
        self.assertEqual(stored["ollama_num_ctx"], 12288)
        # Nada muda no que a análise vê enquanto não se trocar de modelo.
        self.assertEqual(data["max_block_size"], 7000)
        self.assertEqual(data["ollama_num_ctx"], 12288)

    def test_loading_another_model_applies_its_own_profile(self):
        self._write({
            "ollama_model": "gemma3:27b",
            "max_block_size": 8000,
            "ollama_num_ctx": 16384,
            "model_profiles": {
                "qwen3:14b": {"max_block_size": 6000, "ollama_num_ctx": 8192},
            },
        })

        qwen = sw.load_settings("qwen3:14b")
        self.assertEqual(qwen["max_block_size"], 6000)
        self.assertEqual(qwen["ollama_num_ctx"], 8192)
        # A janela de definições tem de abrir no modelo que está a correr.
        self.assertEqual(qwen["ollama_model"], "qwen3:14b")

        # O perfil do gemma3 ficou intacto e volta a ser aplicado.
        self.assertEqual(
            qwen["model_profiles"]["gemma3:27b"]["ollama_num_ctx"], 16384
        )
        gemma = sw.load_settings("gemma3:27b")
        self.assertEqual(gemma["ollama_num_ctx"], 16384)
        self.assertEqual(gemma["max_block_size"], 8000)

    def test_corrupt_file_falls_back_to_defaults(self):
        self.path.write_text("{ isto não é json", encoding="utf-8")

        data = sw.load_settings()

        self.assertEqual(data["max_block_size"], sw.DEFAULT_SETTINGS["max_block_size"])
        self.assertIn("model_profiles", data)


if __name__ == "__main__":
    unittest.main()
