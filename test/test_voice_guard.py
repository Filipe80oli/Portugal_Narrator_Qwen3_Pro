# test/test_voice_guard.py
# ─── Voz gerada vs voz pedida ─────────────────────────────────────────────────
#
# Cobre as três peças da correção das "vozes aleatórias":
#   * tts/voice_guard.py  — medição da altura e comparação com a referência;
#   * tts/engine.py       — repetição quando o falante sai trocado;
#   * tools/verificar_vozes.py — encontrar e retirar do cache os já gravados.

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from tts import voice_guard  # noqa: E402
from tts.engine import TTSEngine, TENTATIVAS_VOZ_MAX  # noqa: E402


def _tom(frequencia: float, segundos: float = 3.0, sr: int = 24000,
         amplitude: float = 0.3) -> np.ndarray:
    t = np.arange(int(sr * segundos)) / sr
    return (amplitude * np.sin(2 * np.pi * frequencia * t)).astype("float32")


def _gravar(path: Path, audio: np.ndarray, sr: int = 24000) -> None:
    import soundfile as sf

    sf.write(str(path), audio, sr)


class TestMedicaoDeAltura(unittest.TestCase):
    def test_tom_grave_de_homem(self):
        f0 = voice_guard.f0_mediano(_tom(115.0), 24000)
        self.assertAlmostEqual(f0, 115.0, delta=5.0)

    def test_tom_agudo_de_mulher(self):
        f0 = voice_guard.f0_mediano(_tom(200.0), 24000)
        self.assertAlmostEqual(f0, 200.0, delta=8.0)

    def test_silencio_nao_da_medida(self):
        self.assertEqual(
            voice_guard.f0_mediano(np.zeros(24000, dtype="float32"), 24000), 0.0
        )

    def test_audio_curto_nao_da_medida(self):
        self.assertEqual(voice_guard.f0_mediano(_tom(120.0, 0.1), 24000), 0.0)

    def test_ficheiro_medido_e_ilegivel(self):
        with tempfile.TemporaryDirectory() as tmp:
            bom = Path(tmp) / "bom.wav"
            _gravar(bom, _tom(120.0))
            self.assertAlmostEqual(voice_guard.f0_do_ficheiro(bom), 120.0,
                                   delta=5.0)
            self.assertEqual(voice_guard.f0_do_ficheiro(Path(tmp) / "nao.wav"),
                             0.0)


class TestComparacaoDeRegisto(unittest.TestCase):
    def test_emocao_e_velocidade_cabem_na_tolerancia(self):
        # +3 semitons de uma fala exaltada continua a ser a mesma voz.
        excitado = 118.6 * 2 ** (3 / 12)
        self.assertTrue(voice_guard.registo_compativel(excitado, 118.6))

    def test_voz_de_crianca_nao_e_rejeitada(self):
        # Referência infantil (322 Hz) com uma leitura um pouco mais grave.
        self.assertTrue(voice_guard.registo_compativel(270.0, 322.0))

    def test_falante_trocado_e_rejeitado(self):
        # O erro observado: homem de 118 Hz a sair com voz de mulher a 198 Hz.
        self.assertFalse(voice_guard.registo_compativel(198.0, 118.6))
        self.assertAlmostEqual(
            voice_guard.desvio_semitons(198.0, 118.6), 8.9, delta=0.2
        )

    def test_sem_medida_nao_rejeita(self):
        self.assertTrue(voice_guard.registo_compativel(0.0, 118.6))
        self.assertTrue(voice_guard.registo_compativel(120.0, 0.0))


class _ModeloFalso:
    """Devolve os tons pedidos, um por chamada (o último repete-se)."""

    def __init__(self, frequencias):
        self.frequencias = list(frequencias)
        self.chamadas = 0

    def generate_voice_clone(self, **_kwargs):
        indice = min(self.chamadas, len(self.frequencias) - 1)
        self.chamadas += 1
        return [_tom(self.frequencias[indice], 3.0)], 24000


class TestRepeticaoNaGeracao(unittest.TestCase):
    def _motor(self, tmp: str, frequencias) -> tuple[TTSEngine, Path, Path]:
        pasta = Path(tmp)
        referencia = pasta / "ref_120.wav"
        _gravar(referencia, _tom(120.0, 4.0))
        engine = TTSEngine(temp_dir=pasta)
        engine.model_base = _ModeloFalso(frequencias)
        return engine, referencia, pasta / "saida.wav"

    def test_voz_certa_na_primeira(self):
        with tempfile.TemporaryDirectory() as tmp:
            engine, ref, saida = self._motor(tmp, [125.0])
            self.assertTrue(engine.clone_with_emotion(
                "Um texto de teste suficientemente longo.", str(ref),
                "neutral", 1.0, str(saida), cache_key="k|1",
            ))
            self.assertEqual(engine.model_base.chamadas, 1)
            meta = json.loads(
                saida.with_name(saida.name.replace(".wav", ".meta.json"))
                .read_text(encoding="utf-8")
            )
            self.assertNotIn("voice_check", meta)

    def test_clone_usa_temperatura_0_05(self):
        """A temperatura do clone é 0,05 desde 2026-12-23 (ver engine)."""
        with tempfile.TemporaryDirectory() as tmp:
            engine, ref, saida = self._motor(tmp, [125.0])
            temperaturas = []

            def gerar(**kwargs):
                temperaturas.append(kwargs.get("temperature"))
                return [_tom(125.0, 3.0)], 24000

            engine.model_base.generate_voice_clone = gerar
            self.assertTrue(engine.clone_with_emotion(
                "Um texto de teste suficientemente longo.", str(ref),
                "neutral", 1.0, str(saida), cache_key="k|1",
            ))
            self.assertEqual(temperaturas, [0.05])

    def test_falante_trocado_repete_e_aceita_a_certa(self):
        with tempfile.TemporaryDirectory() as tmp:
            # primeira tentativa sai mulher (210 Hz), a segunda sai o homem certo
            engine, ref, saida = self._motor(tmp, [210.0, 121.0])
            self.assertTrue(engine.clone_with_emotion(
                "Um texto de teste suficientemente longo.", str(ref),
                "neutral", 1.0, str(saida), cache_key="k|1",
            ))
            self.assertEqual(engine.model_base.chamadas, 2)
            meta = json.loads(
                saida.with_name(saida.name.replace(".wav", ".meta.json"))
                .read_text(encoding="utf-8")
            )
            self.assertNotIn("voice_check", meta)
            self.assertAlmostEqual(voice_guard.f0_do_ficheiro(saida), 121.0,
                                   delta=5.0)

    def test_falante_sempre_errado_fica_marcado(self):
        with tempfile.TemporaryDirectory() as tmp:
            engine, ref, saida = self._motor(tmp, [210.0])
            self.assertTrue(
                engine.clone_with_emotion(
                    "Um texto de teste suficientemente longo.", str(ref),
                    "neutral", 1.0, str(saida), cache_key="k|1",
                ),
                "o segmento tem de ser aceite para não deixar um buraco no livro",
            )
            self.assertEqual(engine.model_base.chamadas, 1 + TENTATIVAS_VOZ_MAX)
            meta = json.loads(
                saida.with_name(saida.name.replace(".wav", ".meta.json"))
                .read_text(encoding="utf-8")
            )
            self.assertIn("voice_check", meta)
            self.assertIn("semitons", meta["voice_check"])


class TestFerramentaDeVerificacao(unittest.TestCase):
    def _cache(self, pasta: Path, banco: dict) -> None:
        meta = {"voice_key": "qwen3|cinema|narrator|Voz|banco:homem1|neutral|1.00|1.00"}
        _gravar(pasta / "seg_00000.wav", _tom(120.0))
        (pasta / "seg_00000.meta.json").write_text(
            json.dumps(meta), encoding="utf-8"
        )
        _gravar(pasta / "seg_00001.wav", _tom(210.0))
        (pasta / "seg_00001.meta.json").write_text(
            json.dumps(meta), encoding="utf-8"
        )
        # sem WAV: não pode contar como problema
        (pasta / "seg_00002.meta.json").write_text(json.dumps(meta),
                                                   encoding="utf-8")

    def test_encontra_so_o_falante_trocado(self):
        from tools.verificar_vozes import analisar_pasta

        with tempfile.TemporaryDirectory() as tmp:
            pasta = Path(tmp)
            banco = {"homem1": {"id": "homem1", "f0_hz": 120.0}}
            self._cache(pasta, banco)
            problemas = analisar_pasta(pasta, banco=banco)
            self.assertEqual([p["indice"] for p in problemas], [1])
            self.assertEqual(problemas[0]["voz"], "narrator · banco:homem1")
            self.assertGreater(problemas[0]["semitons"], 8.0)

    def test_apagar_tira_do_cache(self):
        from tools.verificar_vozes import analisar_pasta, mover_para_rejeitados

        with tempfile.TemporaryDirectory() as tmp:
            pasta = Path(tmp)
            banco = {"homem1": {"id": "homem1", "f0_hz": 120.0}}
            self._cache(pasta, banco)
            problemas = analisar_pasta(pasta, banco=banco)
            self.assertEqual(mover_para_rejeitados(problemas, pasta), 1)
            self.assertFalse((pasta / "seg_00001.wav").exists())
            self.assertFalse((pasta / "seg_00001.meta.json").exists())
            self.assertTrue((pasta / "rejeitados" / "seg_00001.wav").is_file())
            self.assertTrue((pasta / "seg_00000.wav").is_file())
            self.assertEqual(analisar_pasta(pasta, banco=banco), [])

    def test_sem_referencia_nao_acusa(self):
        from tools.verificar_vozes import analisar_pasta

        with tempfile.TemporaryDirectory() as tmp:
            pasta = Path(tmp)
            meta = {"voice_key": "qwen3|cinema|narrator|Voz|neutral|1.00|1.00"}
            _gravar(pasta / "seg_00000.wav", _tom(210.0))
            (pasta / "seg_00000.meta.json").write_text(json.dumps(meta),
                                                       encoding="utf-8")
            self.assertEqual(analisar_pasta(pasta, banco={}), [])


if __name__ == "__main__":
    unittest.main()
