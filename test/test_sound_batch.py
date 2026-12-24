# test/test_sound_batch.py
# ─── Análise de sons em lote, checkpoint e retoma ───────────────────────────
# A fase de sons corria um pedido ao Ollama por segmento (~3 s cada; 2 958
# segmentos ≈ 2h30) e só gravava no fim. Estes testes fixam o contrato novo:
# vários segmentos por pedido, fallback individual quando o lote falha, e
# checkpoint que permite retomar sem repetir trabalho.

import asyncio
import json
import re
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from cinema import sound_analyzer


class _Response:
    def __init__(self, payload: str):
        self._payload = payload

    def raise_for_status(self):
        return None

    def json(self):
        return {"response": self._payload}


def _batch_prompt_indices(prompt: str) -> list[int]:
    """Índices do bloco JSON de trechos (não os do exemplo do prompt)."""
    body = prompt.split("TREXOS A ANALISAR", 1)[1]
    body = body.split("REGRAS", 1)[0]
    start, end = body.index("["), body.rindex("]") + 1
    return [item["idx"] for item in json.loads(body[start:end])]


def _batch_response(entries: dict[int, dict]) -> str:
    return json.dumps({"results": [
        {"idx": idx, **payload} for idx, payload in entries.items()
    ]})


def _segment(text: str, emotion: str = "neutral") -> dict:
    return {
        "text": text,
        "character_id": "narrator",
        "emotion": emotion,
        "type": "narration",
    }


class _FakeOllama:
    """Responde a lotes e a pedidos individuais, contando o que foi pedido."""

    def __init__(self, batch_results=None, fail_batches=False,
                 single_sound="rain", omit_missing=False):
        self.calls: list[list[int]] = []       # índices vistos em cada lote
        self.single_calls = 0
        self.batch_results = batch_results or {}
        self.fail_batches = fail_batches
        self.single_sound = single_sound
        self.omit_missing = omit_missing

    def __call__(self, url, **kwargs):
        prompt = kwargs["json"]["prompt"]
        if "TREXOS A ANALISAR" in prompt:
            indices = sorted(set(_batch_prompt_indices(prompt)))
            self.calls.append(indices)
            if self.fail_batches:
                return _Response("isto não é JSON")
            entries = {}
            for idx in indices:
                payload = self.batch_results.get(idx)
                if payload is None:
                    if self.omit_missing:
                        continue
                    payload = {"sounds": [], "voice_effects": [], "music": None}
                entries[idx] = payload
            return _Response(_batch_response(entries))

        self.single_calls += 1
        return _Response(json.dumps({
            "sounds": [{"sound": self.single_sound, "duration": 2.0,
                        "volume": -8, "position": "during",
                        "description_pt": "som individual"}],
            "voice_effects": [],
            "music": None,
        }))

    def install(self):
        return mock.patch.object(sound_analyzer.requests, "post", self)


class TestBatchAnalysis(unittest.TestCase):
    def _run(self, segments, fake, **kwargs):
        kwargs.setdefault("batch_size", 4)
        with fake.install():
            return asyncio.run(sound_analyzer.analyze_sounds_batch(
                "http://ollama", "modelo", segments, **kwargs
            ))

    def test_batch_maps_results_by_index(self):
        segments = [
            _segment("Chovia torrencialmente sobre a cidade, sem parar, e as ruas "
                     "transformaram-se em rios de lama.", "sad"),
            _segment("—Vamos embora — disse ela, a voz a tremer."),
            _segment("O trovão ribombou ao longe, atrás das colinas, e o céu "
                     "iluminou-se por um instante."),
        ]
        fake = _FakeOllama(batch_results={
            0: {"sounds": [{"sound": "rain"}, {"sound": "inventado"}],
                "voice_effects": [], "music": {"music": "sad"}},
            2: {"sounds": [{"sound": "thunder"}], "voice_effects": [],
                "music": None},
        })

        results = self._run(segments, fake)

        self.assertEqual(len(results), 3)
        self.assertEqual([s["sound"] for s in results[0]["sounds"]], ["rain"])
        self.assertEqual(results[0]["music"]["music"], "sad")
        self.assertEqual([s["sound"] for s in results[2]["sounds"]],
                         ["thunder"])
        # Um só pedido para o lote inteiro.
        self.assertEqual(fake.calls, [[0, 1, 2]])
        self.assertEqual(fake.single_calls, 0)

    def test_missing_index_falls_back_to_single_segment(self):
        segments = [
            _segment("A chuva caía sem parar sobre os telhados da aldeia."),
            _segment("Ela abriu a porta devagar, com medo do que encontraria do "
                     "outro lado, e ficou parada no corredor."),
        ]
        fake = _FakeOllama(batch_results={
            0: {"sounds": [{"sound": "rain"}], "voice_effects": [],
                "music": None},
            # idx 1 em falta: o modelo saltou o trecho.
        }, omit_missing=True)

        results = self._run(segments, fake)

        self.assertEqual(fake.single_calls, 1)
        self.assertEqual([s["sound"] for s in results[1]["sounds"]], ["rain"])

    def test_invalid_batch_json_falls_back_for_every_segment(self):
        segments = [
            _segment("O vento uivava por entre as árvores do bosque escuro, "
                     "enquanto as folhas rodopiavam pelo caminho."),
            _segment("Um carro travou bruscamente à porta do hospital e os "
                     "pneus deixaram marcas no alcatrão molhado."),
        ]
        fake = _FakeOllama(fail_batches=True, single_sound="wind")

        results = self._run(segments, fake)

        self.assertEqual(fake.calls, [[0, 1]])
        self.assertEqual(fake.single_calls, 2)
        for result in results:
            self.assertEqual([s["sound"] for s in result["sounds"]],
                             ["wind"])

    def test_short_neutral_segments_are_not_sent(self):
        segments = [
            _segment("Sim."),
            _segment("Não."),
            _segment("Ele caminhava devagar pela estrada de terra batida, com as "
                     "mãos nos bolsos e o olhar perdido no horizonte."),
        ]
        fake = _FakeOllama()

        results = self._run(segments, fake)

        # Só o terceiro segmento vai ao modelo (e sozinho usa o prompt
        # individual, não o de lote).
        self.assertEqual(fake.calls, [])
        self.assertEqual(fake.single_calls, 1)
        self.assertEqual(results[0]["sounds"], [])
        self.assertEqual(results[1]["music"], None)
        self.assertEqual([s["sound"] for s in results[2]["sounds"]],
                         ["rain"])


class TestCheckpoint(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.checkpoint = Path(self.tmp.name) / "livro.analysis.json.sounds.partial.json"
        self.segments = [
            _segment(f"Parágrafo {i}: a chuva continuava a cair sobre a cidade "
                     f"e ninguém se atrevia a sair à rua naquela noite.")
            for i in range(5)
        ]

    def tearDown(self):
        self.tmp.cleanup()

    def test_stop_saves_checkpoint_and_resume_skips_done_work(self):
        fake = _FakeOllama()
        stop_after = {"calls": 0}

        def should_stop():
            # Falso na primeira verificação, verdadeiro na segunda.
            stop_after["calls"] += 1
            return stop_after["calls"] > 1

        with fake.install():
            with self.assertRaises(sound_analyzer.SoundAnalysisStopped) as ctx:
                asyncio.run(sound_analyzer.analyze_sounds_batch(
                    "http://ollama", "modelo", self.segments,
                    batch_size=2, checkpoint_path=self.checkpoint,
                    should_stop=should_stop,
                ))

        self.assertEqual(ctx.exception.done, 2)
        self.assertEqual(ctx.exception.total, 5)
        self.assertTrue(self.checkpoint.exists())
        saved = json.loads(self.checkpoint.read_text(encoding="utf-8"))
        self.assertEqual(len(saved["results"]), 2)
        self.assertEqual(saved["model"], "modelo")

        resumed = _FakeOllama()
        with resumed.install():
            results = asyncio.run(sound_analyzer.analyze_sounds_batch(
                "http://ollama", "modelo", self.segments,
                batch_size=2, checkpoint_path=self.checkpoint,
            ))

        # Só os três segmentos que faltavam voltaram ao modelo (2+3 em lote,
        # o último sozinho com o prompt individual).
        self.assertEqual(resumed.calls, [[2, 3]])
        self.assertEqual(resumed.single_calls, 1)
        self.assertEqual(len(results), 5)
        self.assertFalse(self.checkpoint.exists())

    def test_checkpoint_from_another_model_is_ignored(self):
        self.checkpoint.write_text(json.dumps({
            "version": 1,
            "model": "outro-modelo",
            "total": len(self.segments),
            "indices": list(range(len(self.segments))),
            "results": [{"sounds": [], "voice_effects": [], "music": None}] * 3,
        }), encoding="utf-8")

        fake = _FakeOllama()
        with fake.install():
            asyncio.run(sound_analyzer.analyze_sounds_batch(
                "http://ollama", "modelo", self.segments,
                batch_size=2, checkpoint_path=self.checkpoint,
            ))

        self.assertEqual(fake.calls, [[0, 1], [2, 3]])
        self.assertEqual(fake.single_calls, 1)

    def test_default_production_path_uses_single_prompt_and_keeps_checkpoint(self):
        # Produção: SOUND_BATCH_SIZE=1 -> prompt individual por segmento e
        # checkpoint final retido até o .analysis.json estar gravado.
        fake = _FakeOllama(single_sound="rain")
        with fake.install():
            results = asyncio.run(sound_analyzer.analyze_sounds_batch(
                "http://ollama", "modelo", self.segments[:2],
                checkpoint_path=self.checkpoint, keep_checkpoint=True,
            ))

        self.assertEqual(fake.calls, [])
        self.assertEqual(fake.single_calls, 2)
        self.assertEqual([s["sound"] for s in results[0]["sounds"]],
                         ["rain"])
        saved = json.loads(self.checkpoint.read_text(encoding="utf-8"))
        self.assertEqual(len(saved["results"]), 2)

    def test_keep_checkpoint_leaves_file_for_the_caller(self):
        fake = _FakeOllama()
        with fake.install():
            asyncio.run(sound_analyzer.analyze_sounds_batch(
                "http://ollama", "modelo", self.segments[:2],
                batch_size=2, checkpoint_path=self.checkpoint,
                keep_checkpoint=True,
            ))

        self.assertTrue(self.checkpoint.exists())

    def test_progress_and_log_include_eta(self):
        fake = _FakeOllama()
        progress, logs = [], []

        with fake.install():
            asyncio.run(sound_analyzer.analyze_sounds_batch(
                "http://ollama", "modelo", self.segments[:2],
                batch_size=2, progress_fn=lambda f, m: progress.append(f),
                log_fn=logs.append,
            ))

        self.assertEqual(progress[-1], 1.0)
        self.assertTrue(any("ETA" in line for line in logs))
        self.assertTrue(any("Sons:" in line for line in logs))


if __name__ == "__main__":
    unittest.main()
