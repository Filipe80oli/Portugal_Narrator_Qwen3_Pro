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


class _ModeloLote:
    """Modelo falso com a API real: prompt reutilizável e geração em lote."""

    def __init__(self, tons_lote=None, tons_individuais=None):
        self.tons_lote = dict(tons_lote or {})
        self.tons_individuais = list(tons_individuais or [])
        self.prompts_criados = 0
        self.chamadas = []
        self.design_chamadas = []

    def create_voice_clone_prompt(self, **kwargs):
        self.prompts_criados += 1
        return [object()]

    def generate_voice_clone(self, **kwargs):
        self.chamadas.append(kwargs)
        texto = kwargs.get("text")
        if isinstance(texto, list):
            return [
                _tom(self.tons_lote.get(t, 120.0), 3.0) for t in texto
            ], 24000
        if self.tons_individuais:
            freq = self.tons_individuais.pop(0)
        else:
            freq = self.tons_lote.get(texto, 120.0)
        return [_tom(freq, 3.0)], 24000

    def generate_voice_design(self, **kwargs):
        self.design_chamadas.append(kwargs)
        texto = kwargs.get("text")
        n = len(texto) if isinstance(texto, list) else 1
        return [_tom(140.0, 3.0) for _ in range(n)], 24000


class _ModeloLoteCurto(_ModeloLote):
    """Devolve sempre um só WAV (como um modelo sem lote)."""

    def generate_voice_clone(self, **kwargs):
        self.chamadas.append(kwargs)
        return [_tom(120.0, 3.0)], 24000


def _item_clone(texto, saida, chave, ref, **extra):
    item = {
        "text": texto, "ref_audio": str(ref), "emotion": "neutral",
        "pace": 1.0, "out_path": str(saida), "ref_text": "",
        "voice_description": "Voz masculina adulta.", "cache_key": chave,
        "character_id": "cid", "tts_voice": "", "gender": "male",
    }
    item.update(extra)
    return item


class TestPromptDeClonagemReutilizado(unittest.TestCase):
    def test_prompt_criado_uma_vez_e_reutilizado(self):
        with tempfile.TemporaryDirectory() as tmp:
            pasta = Path(tmp)
            ref = pasta / "ref_120.wav"
            _gravar(ref, _tom(120.0, 4.0))
            modelo = _ModeloLote()
            engine = TTSEngine(temp_dir=pasta)
            engine.model_base = modelo
            textos = [
                "Um texto de teste suficientemente longo para validar.",
                "Outro texto de teste suficientemente longo para validar.",
            ]
            for k, texto in enumerate(textos):
                ok = engine.clone_with_emotion(
                    texto, str(ref), "neutral", 1.0,
                    str(pasta / f"saida_{k}.wav"), cache_key=f"k|{k}",
                )
                self.assertTrue(ok)
            self.assertEqual(modelo.prompts_criados, 1)
            self.assertEqual(len(modelo.chamadas), 2)
            for chamada in modelo.chamadas:
                self.assertIn("voice_clone_prompt", chamada)
                self.assertNotIn("ref_audio", chamada)


class TestLoteDeClone(unittest.TestCase):
    TEXTOS = [
        "Primeiro texto do lote, suficientemente longo.",
        "Segundo texto do lote, suficientemente longo.",
        "Terceiro texto do lote, suficientemente longo.",
    ]

    def _motor(self, tmp, modelo):
        pasta = Path(tmp)
        ref = pasta / "ref_120.wav"
        _gravar(ref, _tom(120.0, 4.0))
        engine = TTSEngine(temp_dir=pasta)
        engine.model_base = modelo
        return engine, ref, pasta

    def test_uma_chamada_por_lote_e_ordem_dos_wavs(self):
        with tempfile.TemporaryDirectory() as tmp:
            modelo = _ModeloLote(tons_lote={
                self.TEXTOS[0]: 120.0,
                self.TEXTOS[1]: 126.0,
                self.TEXTOS[2]: 114.0,
            })
            engine, ref, pasta = self._motor(tmp, modelo)
            itens = [
                _item_clone(t, pasta / f"saida_{k}.wav", f"k|{k}", ref)
                for k, t in enumerate(self.TEXTOS)
            ]
            resultados = engine.clone_batch_with_emotion(itens)
            self.assertEqual(resultados, [True, True, True])
            self.assertEqual(len(modelo.chamadas), 1)
            self.assertEqual(modelo.prompts_criados, 1)
            chamada = modelo.chamadas[0]
            self.assertEqual(chamada["text"], self.TEXTOS)
            self.assertIn("voice_clone_prompt", chamada)
            self.assertEqual(chamada["temperature"], 0.05)
            for k, esperado in enumerate((120.0, 126.0, 114.0)):
                saida = pasta / f"saida_{k}.wav"
                self.assertTrue(saida.is_file())
                self.assertAlmostEqual(
                    voice_guard.f0_do_ficheiro(saida), esperado, delta=5.0
                )
                meta = json.loads(
                    (pasta / f"saida_{k}.meta.json").read_text(encoding="utf-8")
                )
                self.assertEqual(meta["mode"], "clone")
                self.assertEqual(meta["voice_key"], f"k|{k}")

    def test_voz_trocada_no_lote_e_refeita_individualmente(self):
        with tempfile.TemporaryDirectory() as tmp:
            modelo = _ModeloLote(
                tons_lote={self.TEXTOS[0]: 120.0, self.TEXTOS[1]: 210.0,
                           self.TEXTOS[2]: 122.0},
                tons_individuais=[121.0],
            )
            engine, ref, pasta = self._motor(tmp, modelo)
            itens = [
                _item_clone(t, pasta / f"saida_{k}.wav", f"k|{k}", ref)
                for k, t in enumerate(self.TEXTOS)
            ]
            resultados = engine.clone_batch_with_emotion(itens)
            self.assertEqual(resultados, [True, True, True])
            # 1 chamada em lote + 1 repetição individual do segmento trocado
            self.assertEqual(len(modelo.chamadas), 2)
            self.assertIsInstance(modelo.chamadas[0]["text"], list)
            self.assertIsInstance(modelo.chamadas[1]["text"], str)
            self.assertAlmostEqual(
                voice_guard.f0_do_ficheiro(pasta / "saida_1.wav"), 121.0,
                delta=5.0,
            )
            meta = json.loads(
                (pasta / "saida_1.meta.json").read_text(encoding="utf-8")
            )
            self.assertNotIn("voice_check", meta)
            self.assertEqual(modelo.prompts_criados, 1)

    def test_resposta_curta_do_lote_cai_para_individual(self):
        with tempfile.TemporaryDirectory() as tmp:
            modelo = _ModeloLoteCurto()
            engine, ref, pasta = self._motor(tmp, modelo)
            itens = [
                _item_clone(self.TEXTOS[0], pasta / "a.wav", "k|0", ref),
                _item_clone(self.TEXTOS[1], pasta / "b.wav", "k|1", ref),
            ]
            resultados = engine.clone_batch_with_emotion(itens)
            self.assertEqual(resultados, [True, True])
            # 1 tentativa em lote + 1 chamada individual por segmento
            self.assertEqual(len(modelo.chamadas), 3)
            self.assertEqual(modelo.prompts_criados, 1)
            self.assertIsInstance(modelo.chamadas[0]["text"], list)
            for chamada in modelo.chamadas[1:]:
                self.assertIsInstance(chamada["text"], str)
                self.assertIn("voice_clone_prompt", chamada)


class TestLoteDeDesign(unittest.TestCase):
    def test_uma_chamada_para_o_mesmo_prompt(self):
        with tempfile.TemporaryDirectory() as tmp:
            pasta = Path(tmp)
            modelo = _ModeloLote()
            engine = TTSEngine(temp_dir=pasta)
            engine.model_design = modelo
            descricao = "Voz masculina adulta, português de Portugal."
            itens = [
                {"text": "Primeiro texto do lote, suficientemente longo.",
                 "description": descricao, "emotion": "neutral", "pace": 1.0,
                 "out_path": str(pasta / "d0.wav"), "cache_key": "d|0",
                 "gender": "male"},
                {"text": "Segundo texto do lote, suficientemente longo.",
                 "description": descricao, "emotion": "neutral", "pace": 1.0,
                 "out_path": str(pasta / "d1.wav"), "cache_key": "d|1",
                 "gender": "male"},
            ]
            resultados = engine.generate_design_batch(itens)
            self.assertEqual(resultados, [True, True])
            self.assertEqual(len(modelo.design_chamadas), 1)
            chamada = modelo.design_chamadas[0]
            self.assertIsInstance(chamada["text"], list)
            self.assertEqual(len(chamada["text"]), 2)
            for k in range(2):
                self.assertTrue((pasta / f"d{k}.wav").is_file())
                meta = json.loads(
                    (pasta / f"d{k}.meta.json").read_text(encoding="utf-8")
                )
                self.assertEqual(meta["mode"], "design")
                self.assertEqual(meta["voice_key"], f"d|{k}")


class _ModeloSemPrompt(_ModeloLote):
    """Modelo cujo create_voice_clone_prompt falha."""

    def create_voice_clone_prompt(self, **kwargs):
        raise RuntimeError("prompt indisponível")


class _ModeloDesignFalha(_ModeloLote):
    """Primeiro item do lote sai curto (validação falha); individual sai bem."""

    def generate_voice_design(self, **kwargs):
        self.design_chamadas.append(kwargs)
        texto = kwargs.get("text")
        if isinstance(texto, list):
            return [_tom(140.0, 0.2), _tom(140.0, 3.0)], 24000
        return [_tom(140.0, 3.0)], 24000


class TestFallbackDoPrompt(unittest.TestCase):
    def _motor(self, tmp, modelo):
        pasta = Path(tmp)
        ref = pasta / "ref_120.wav"
        _gravar(ref, _tom(120.0, 4.0))
        engine = TTSEngine(temp_dir=pasta)
        engine.model_base = modelo
        return engine, ref, pasta

    def test_falha_no_prompt_usa_o_caminho_antigo(self):
        with tempfile.TemporaryDirectory() as tmp:
            modelo = _ModeloSemPrompt()
            engine, ref, pasta = self._motor(tmp, modelo)
            ok = engine.clone_with_emotion(
                "Um texto de teste suficientemente longo.", str(ref),
                "neutral", 1.0, str(pasta / "a.wav"), cache_key="k|0",
            )
            self.assertTrue(ok)
            self.assertEqual(len(modelo.chamadas), 1)
            self.assertNotIn("voice_clone_prompt", modelo.chamadas[0])
            self.assertIn("ref_audio", modelo.chamadas[0])

    def test_prompt_com_ref_text_usa_icl(self):
        with tempfile.TemporaryDirectory() as tmp:
            modelo = _ModeloLote()
            prompts = []
            original = modelo.create_voice_clone_prompt

            def criar(**kwargs):
                prompts.append(kwargs)
                return original(**kwargs)

            modelo.create_voice_clone_prompt = criar
            engine, ref, pasta = self._motor(tmp, modelo)
            ok = engine.clone_with_emotion(
                "Um texto de teste suficientemente longo.", str(ref),
                "neutral", 1.0, str(pasta / "a.wav"),
                ref_text="Uma transcrição da referência.", cache_key="k|0",
            )
            self.assertTrue(ok)
            self.assertEqual(len(prompts), 1)
            self.assertEqual(prompts[0]["ref_text"],
                             "Uma transcrição da referência.")
            self.assertFalse(prompts[0]["x_vector_only_mode"])
            self.assertIn("voice_clone_prompt", modelo.chamadas[0])
            self.assertNotIn("ref_audio", modelo.chamadas[0])


class TestLoteDeDesignFallback(unittest.TestCase):
    def test_item_invalido_no_lote_e_refeito_individualmente(self):
        with tempfile.TemporaryDirectory() as tmp:
            pasta = Path(tmp)
            modelo = _ModeloDesignFalha()
            engine = TTSEngine(temp_dir=pasta)
            engine.model_design = modelo
            descricao = "Voz masculina adulta, português de Portugal."
            itens = [
                {"text": "Primeiro texto do lote, suficientemente longo.",
                 "description": descricao, "emotion": "neutral", "pace": 1.0,
                 "out_path": str(pasta / "d0.wav"), "cache_key": "d|0",
                 "gender": "male"},
                {"text": "Segundo texto do lote, suficientemente longo.",
                 "description": descricao, "emotion": "neutral", "pace": 1.0,
                 "out_path": str(pasta / "d1.wav"), "cache_key": "d|1",
                 "gender": "male"},
            ]
            resultados = engine.generate_design_batch(itens)
            self.assertEqual(resultados, [True, True])
            # 1 chamada em lote + 1 repetição individual do item inválido
            self.assertEqual(len(modelo.design_chamadas), 2)
            self.assertIsInstance(modelo.design_chamadas[0]["text"], list)
            self.assertIsInstance(modelo.design_chamadas[1]["text"], str)
            self.assertEqual(modelo.design_chamadas[1]["text"], itens[0]["text"])
            for k in range(2):
                self.assertTrue((pasta / f"d{k}.wav").is_file())


if __name__ == "__main__":
    unittest.main()
