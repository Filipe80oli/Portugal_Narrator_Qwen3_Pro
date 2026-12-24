# test/test_f0_calibration.py
# ─── Calibração de F0 do áudio gerado ─────────────────────────────────────────

import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import soundfile as sf

from core.analysis_cache import update_analysis_f0_calibration
from tts import f0_calibration
from tts.voice_guard import f0_do_ficheiro


def _tom(path: Path, freq: float, seconds: float = 1.5) -> None:
    sr = 24000
    t = np.linspace(0, seconds, int(sr * seconds), endpoint=False)
    sf.write(str(path), (0.2 * np.sin(2 * np.pi * freq * t)).astype("float32"),
             sr)


class TestCalibracaoF0(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.dir = Path(self.tmp.name)

    def test_desloca_para_o_alvo_sem_mudar_a_duracao(self):
        origem = self.dir / "voz.wav"
        _tom(origem, 220.0)
        antes_dur = sf.info(str(origem)).duration

        resultado = f0_calibration.calibrar_ficheiros([origem], 180.0)

        self.assertEqual(resultado["alterados"], 1)
        destino = Path(resultado["caminhos"][0])
        self.assertTrue(destino.is_file())
        self.assertAlmostEqual(f0_do_ficheiro(destino), 180.0, delta=2.5)
        self.assertAlmostEqual(sf.info(str(destino)).duration, antes_dur,
                               delta=0.05)
        # O original fica intacto quando não se pede substituição.
        self.assertAlmostEqual(f0_do_ficheiro(origem), 220.0, delta=2.5)

    def test_substitui_no_lugar(self):
        origem = self.dir / "voz.wav"
        _tom(origem, 200.0)

        resultado = f0_calibration.calibrar_ficheiros(
            [origem], 160.0, substituir=True,
        )

        self.assertEqual(resultado["caminhos"][0], str(origem))
        self.assertAlmostEqual(f0_do_ficheiro(origem), 160.0, delta=2.5)

    def test_sem_desvio_nao_reescreve(self):
        origem = self.dir / "voz.wav"
        _tom(origem, 180.0)

        resultado = f0_calibration.calibrar_ficheiros([origem], 180.5)

        self.assertEqual(resultado["alterados"], 0)
        self.assertEqual(resultado["caminhos"], [str(origem)])
        self.assertEqual(resultado["semitons"], 0.0)

    def test_sem_alvo_nao_mexe(self):
        origem = self.dir / "voz.wav"
        _tom(origem, 180.0)

        resultado = f0_calibration.calibrar_ficheiros([origem], 0.0)

        self.assertEqual(resultado["alterados"], 0)
        self.assertAlmostEqual(f0_do_ficheiro(origem), 180.0, delta=2.5)

    def test_limita_o_deslocamento(self):
        origem = self.dir / "voz.wav"
        _tom(origem, 180.0)

        # Um alvo absurdo não pode virar outra voz nem rebentar o atempo.
        resultado = f0_calibration.calibrar_ficheiros(
            [origem], 720.0, semitons_max=4.0,
        )

        self.assertLessEqual(abs(resultado["semitons"]), 4.0)

    def test_calibra_a_sequencia_final_e_atualiza_os_caminhos(self):
        ref_a = self.dir / "ref_a.wav"
        ref_b = self.dir / "ref_b.wav"
        voz_a = self.dir / "voz_a.wav"
        voz_b = self.dir / "voz_b.wav"
        pausa = self.dir / "pausa.wav"
        _tom(ref_a, 220.0)
        _tom(ref_b, 150.0)
        _tom(voz_a, 180.0)
        _tom(voz_b, 180.0)
        _tom(pausa, 0.0)
        audio_seq = [str(voz_a), str(pausa), str(voz_b)]
        entries = [
            {"path": str(voz_a), "segment_index": 0, "kind": "voice"},
            {"path": str(pausa), "segment_index": 0, "kind": "pause"},
            {"path": str(voz_b), "segment_index": 1, "kind": "voice"},
        ]
        segments = [{"character_id": "a"}, {"character_id": "b"}]
        personagens = {
            "a": {"ref_audio": str(ref_a)},
            "b": {"ref_audio": str(ref_b)},
        }

        resultados = f0_calibration.calibrar_sequencia(
            audio_seq, entries, segments, personagens,
        )

        self.assertEqual(set(resultados), {"a", "b"})
        self.assertTrue(entries[0]["path"].endswith("_f0.wav"))
        self.assertTrue(entries[2]["path"].endswith("_f0.wav"))
        self.assertEqual(audio_seq[1], str(pausa))
        self.assertAlmostEqual(
            f0_do_ficheiro(audio_seq[0]), 220.0, delta=3.0,
        )
        self.assertAlmostEqual(
            f0_do_ficheiro(audio_seq[2]), 150.0, delta=3.0,
        )

    def test_design_nao_e_calibrado_pela_voz_do_banco(self):
        ref = self.dir / "ref.wav"
        voz = self.dir / "voz.wav"
        _tom(ref, 220.0)
        _tom(voz, 180.0)
        audio_seq = [str(voz)]
        entries = [{"path": str(voz), "segment_index": 0, "kind": "voice"}]

        resultados = f0_calibration.calibrar_sequencia(
            audio_seq, entries, [{"character_id": "a"}],
            {"a": {"ref_audio": str(ref), "voice_mode": "design"}},
        )

        self.assertEqual(resultados, {})
        self.assertEqual(audio_seq, [str(voz)])

    def test_calibra_o_preview_para_a_referencia(self):
        ref = self.dir / "ref.wav"
        preview = self.dir / "preview.wav"
        _tom(ref, 220.0)
        _tom(preview, 180.0)
        antes_dur = sf.info(str(preview)).duration

        resultado = f0_calibration.calibrar_preview(
            preview, {"voice_mode": "clone", "ref_audio": str(ref)},
        )

        self.assertEqual(resultado["alterados"], 1)
        self.assertEqual(resultado["caminhos"], [str(preview)])
        self.assertAlmostEqual(f0_do_ficheiro(preview), 220.0, delta=3.0)
        self.assertAlmostEqual(sf.info(str(preview)).duration, antes_dur,
                               delta=0.05)

    def _calibrar_final(self, ref: Path, voz: Path, cdata: dict,
                        motor: str = "qwen3") -> dict:
        f0_calibration.calibrar_sequencia(
            [str(voz)],
            [{"path": str(voz), "segment_index": 0, "kind": "voice"}],
            [{"character_id": "ana"}],
            {"ana": cdata},
            motor=motor,
        )
        return cdata["f0_calibracao"]

    def test_preview_reutiliza_o_deslocamento_final_da_analise(self):
        """O ▶ leva o desvio do M4B, não um novo desvio medido na amostra."""
        ref = self.dir / "ref.wav"
        voz = self.dir / "voz.wav"
        preview = self.dir / "preview.wav"
        _tom(ref, 220.0)
        _tom(voz, 200.0)          # o M4B precisou de +1,65 semitons
        _tom(preview, 180.0)      # a amostra é outro texto
        cdata = {"voice_mode": "clone", "ref_audio": str(ref)}
        analysis = self.dir / "livro.analysis.json"
        analysis.write_text(json.dumps({
            "characters": {"ana": cdata}, "segments": [],
        }, ensure_ascii=False), encoding="utf-8")

        guardado = self._calibrar_final(ref, voz, cdata)
        self.assertEqual(
            update_analysis_f0_calibration(str(analysis), {"ana": guardado}), 1,
        )
        # O ▶ trabalha com a análise recarregada, não só com o dict em memória.
        recarregado = json.loads(
            analysis.read_text(encoding="utf-8")
        )["characters"]["ana"]
        resultado = f0_calibration.calibrar_preview(
            preview, recarregado, motor="qwen3",
        )

        self.assertGreater(float(guardado["semitons"]), 1.5)
        self.assertEqual(resultado["alterados"], 1)
        # A amostra leva o mesmo desvio do M4B, não um novo desvio até 220 Hz.
        esperado = 180.0 * (2 ** (float(guardado["semitons"]) / 12.0))
        self.assertAlmostEqual(f0_do_ficheiro(preview), esperado, delta=4.0)
        self.assertLess(f0_do_ficheiro(preview), 210.0)

    def test_deslocamento_zero_guardado_impede_recalibracao(self):
        """Se o M4B não precisou de desvio, o ▶ também não deve inventar um."""
        ref = self.dir / "ref.wav"
        voz = self.dir / "voz.wav"
        preview = self.dir / "preview.wav"
        _tom(ref, 220.0)
        _tom(voz, 220.0)          # já está no alvo: o M4B não foi deslocado
        _tom(preview, 180.0)
        cdata = {"voice_mode": "clone", "ref_audio": str(ref)}

        guardado = self._calibrar_final(ref, voz, cdata)
        f0_calibration.calibrar_preview(preview, cdata, motor="qwen3")

        self.assertEqual(guardado["semitons"], 0.0)
        self.assertAlmostEqual(f0_do_ficheiro(preview), 180.0, delta=3.0)

    def test_preview_nao_reutiliza_deslocamento_de_outra_voz(self):
        """Mudar a referência invalida a calibração guardada."""
        ref = self.dir / "ref.wav"
        outra = self.dir / "outra.wav"
        voz = self.dir / "voz.wav"
        preview = self.dir / "preview.wav"
        _tom(ref, 220.0)
        _tom(outra, 150.0)
        _tom(voz, 200.0)
        _tom(preview, 180.0)
        cdata = {"voice_mode": "clone", "ref_audio": str(ref)}

        self._calibrar_final(ref, voz, cdata)
        cdata["ref_audio"] = str(outra)
        resultado = f0_calibration.calibrar_preview(
            preview, cdata, motor="qwen3",
        )

        self.assertEqual(resultado["alterados"], 1)
        self.assertAlmostEqual(f0_do_ficheiro(preview), 150.0, delta=3.0)

    def test_mover_a_referencia_nao_invalida_a_calibracao(self):
        """A limpeza move o WAV para voices/; o desvio continua válido."""
        ref = self.dir / "ref.wav"
        voz = self.dir / "voz.wav"
        _tom(ref, 220.0)
        _tom(voz, 200.0)
        cdata = {"voice_mode": "clone", "ref_audio": str(ref)}
        self._calibrar_final(ref, voz, cdata)

        movida = self.dir / "voices" / "ref.wav"
        movida.parent.mkdir()
        ref.replace(movida)
        cdata["ref_audio"] = str(movida)

        self.assertIsNotNone(
            f0_calibration.calibracao_guardada(cdata, motor="qwen3")
        )

    def test_preview_usa_o_f0_do_banco_antes_da_referencia(self):
        ref = self.dir / "ref.wav"
        preview = self.dir / "preview.wav"
        _tom(ref, 220.0)
        _tom(preview, 180.0)
        cdata = {"voice_mode": "clone", "bank_voice": "voz",
                 "ref_audio": str(ref)}

        with mock.patch("tts.voice_bank.entrada_por_id",
                        return_value={"f0_hz": 150.0}):
            resultado = f0_calibration.calibrar_preview(preview, cdata)

        self.assertEqual(resultado["alterados"], 1)
        self.assertAlmostEqual(f0_do_ficheiro(preview), 150.0, delta=3.0)

    def test_preview_design_nao_e_calibrado(self):
        ref = self.dir / "ref.wav"
        preview = self.dir / "preview.wav"
        _tom(ref, 220.0)
        _tom(preview, 180.0)

        resultado = f0_calibration.calibrar_preview(
            preview,
            {"voice_mode": "design", "ref_audio": str(ref)},
        )

        self.assertEqual(resultado, {})
        self.assertAlmostEqual(f0_do_ficheiro(preview), 180.0, delta=2.5)

    def test_preview_sem_alvo_ou_ficheiro_nao_mexe(self):
        preview = self.dir / "preview.wav"
        _tom(preview, 180.0)

        self.assertEqual(
            f0_calibration.calibrar_preview(
                preview, {"voice_mode": "clone"},
            ),
            {},
        )
        self.assertEqual(
            f0_calibration.calibrar_preview(
                self.dir / "nao_existe.wav",
                {"voice_mode": "clone", "ref_audio": str(preview)},
            ),
            {},
        )
        self.assertAlmostEqual(f0_do_ficheiro(preview), 180.0, delta=2.5)

    def test_mede_o_mediano_de_varios_segmentos(self):
        a = self.dir / "a.wav"
        b = self.dir / "b.wav"
        _tom(a, 200.0)
        _tom(b, 210.0)

        self.assertAlmostEqual(
            f0_calibration.medir_f0([a, b]), 205.0, delta=3.0,
        )


class TestControladorGuardaF0(unittest.TestCase):
    def test_geracao_persiste_o_deslocamento_na_analise(self):
        """Do áudio final até ao JSON: é o que o ▶ lê na sessão seguinte."""
        import asyncio
        import types

        import ui.app as appmod

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            output = root / "output"
            output.mkdir()
            ref = root / "ref.wav"
            voz = root / "voz.wav"
            _tom(ref, 220.0)
            _tom(voz, 200.0)
            cdata = {"name": "Ana", "voice_mode": "clone",
                     "ref_audio": str(ref)}
            analysis = root / "livro.analysis.json"
            analysis.write_text(json.dumps({
                "characters": {"ana": cdata},
                "segments": [{"text": "a", "character_id": "ana"}],
            }, ensure_ascii=False), encoding="utf-8")
            entries = [{"path": str(voz), "segment_index": 0,
                        "kind": "voice"}]

            class Host:
                characters = {"ana": cdata}
                segments = [{"text": "a", "character_id": "ana"}]
                sound_events = []
                _gen_sound_events = None
                _production_mode = "narrator"
                _gen_title = "Teste F0"
                _gen_author = "Autor"
                cover_path = ""
                current_analysis_file = str(analysis)
                tts = types.SimpleNamespace(_namespace="book", engine_id="qwen3")
                _persist_f0_calibration = (
                    appmod.AudiobookController._persist_f0_calibration
                )

                def __init__(self):
                    self.temp_dir = root
                    self.current_analysis_file = str(analysis)

                def _chapter_titles_for_export(self):
                    return None

                def log(self, _message):
                    pass

                def ui_after(self, _ms, fn):
                    fn()

                def ui_show_info(self, *_args):
                    pass

                def _cleanup_temp_after_export(self):
                    return {}

            def fake_create_m4b(files, title, author, cover, log_fn,
                                timeline=None, **_kwargs):
                (output / f"{title}.m4b").write_bytes(b"m4b")
                return True

            with mock.patch.object(appmod, "OUTPUT_DIR", output), \
                    mock.patch.object(appmod, "create_m4b", fake_create_m4b):
                asyncio.run(appmod.AudiobookController._concatenate_and_finish(
                    Host(), 1, 0, [], [str(voz)], entries,
                ))

            saved = json.loads(analysis.read_text(encoding="utf-8"))
            cal = saved["characters"]["ana"]["f0_calibracao"]
            self.assertEqual(cal["motor"], "qwen3")
            self.assertGreater(cal["semitons"], 1.5)
            self.assertTrue(Path(str(analysis) + ".bak").is_file())


class TestPersistenciaCalibracaoF0(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.dir = Path(self.tmp.name)
        self.analysis = self.dir / "livro.analysis.json"
        self.data = {
            "title": "Livro",
            "characters": {
                "ana": {"name": "Ana", "ref_audio": "a.wav"},
                "bruno": {"name": "Bruno"},
            },
            "segments": [{"text": "Era uma vez."}],
        }
        self.analysis.write_text(
            json.dumps(self.data, ensure_ascii=False), encoding="utf-8",
        )
        self.cal = {
            "semitons": 1.648, "f0_antes": 200.0, "f0_depois": 220.0,
            "f0_alvo": 220.0, "alterados": 3, "motor": "qwen3",
            "assinatura": "abc", "em": "2026-10-28T12:00:00",
        }

    def test_guarda_apenas_o_campo_f0(self):
        changed = update_analysis_f0_calibration(
            str(self.analysis), {"ana": self.cal, "sumida": self.cal},
        )

        self.assertEqual(changed, 1)
        saved = json.loads(self.analysis.read_text(encoding="utf-8"))
        self.assertEqual(saved["characters"]["ana"]["f0_calibracao"], self.cal)
        self.assertNotIn("f0_calibracao", saved["characters"]["bruno"])
        self.assertEqual(saved["segments"], self.data["segments"])
        self.assertEqual(saved["title"], "Livro")
        self.assertTrue(Path(str(self.analysis) + ".bak").is_file())

    def test_sem_alteracoes_nao_reescreve(self):
        update_analysis_f0_calibration(str(self.analysis), {"ana": self.cal})

        changed = update_analysis_f0_calibration(
            str(self.analysis), {"ana": dict(self.cal)},
        )

        self.assertEqual(changed, 0)

    def test_ficheiro_ou_elenco_ausente_nao_estoura(self):
        self.assertEqual(
            update_analysis_f0_calibration(
                str(self.dir / "nao_existe.json"), {"ana": self.cal},
            ),
            0,
        )
        outra = self.dir / "sem_elenco.json"
        outra.write_text(json.dumps({"segments": []}), encoding="utf-8")
        self.assertEqual(
            update_analysis_f0_calibration(str(outra), {"ana": self.cal}), 0,
        )


# ─── Faixa de F0 do género e da idade ───────────────────────────────────────
class TestFaixaDeF0(unittest.TestCase):
    """A voz pedida tem de ser a voz entregue.

    Com a MESMA descrição ("Voz neutra, tom neutro") saíram âncoras de 85 Hz e
    de 217 Hz: um homem adulto a 217 Hz soa a mulher/criança. A âncora passa a
    ser rejeitada (e a tentativa repetida) quando cai fora da faixa.
    """

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.dir = Path(self.tmp.name)

    def test_faixa_segue_o_genero_e_a_idade_do_banco(self):
        self.assertEqual(f0_calibration.faixa_f0("m", None),
                         f0_calibration.FAIXAS_F0["adulto_m"])
        self.assertEqual(f0_calibration.faixa_f0("f", 30),
                         f0_calibration.FAIXAS_F0["adulto_f"])
        self.assertEqual(f0_calibration.faixa_f0("masculino", 8),
                         f0_calibration.FAIXAS_F0["crianca_m"])
        self.assertEqual(f0_calibration.faixa_f0("feminina", 70),
                         f0_calibration.FAIXAS_F0["idoso_f"])

    def test_genero_desconhecido_nao_tem_faixa(self):
        self.assertIsNone(f0_calibration.faixa_f0("", None))
        self.assertTrue(f0_calibration.f0_em_faixa(217.0, None))

    def test_homem_adulto_agudo_esta_fora_da_faixa(self):
        faixa = f0_calibration.FAIXAS_F0["adulto_m"]
        self.assertTrue(f0_calibration.f0_em_faixa(120.0, faixa))
        self.assertFalse(f0_calibration.f0_em_faixa(217.0, faixa))

        desvio = f0_calibration.desvio_da_faixa(217.0, faixa)
        self.assertLess(desvio, 0)
        # 220 Hz é ~6 semitons acima do topo: no limite do que ainda é a mesma
        # pessoa, o que justifica o limite usado na correção final.
        self.assertAlmostEqual(desvio, -12 * np.log2(217.0 / faixa[1]),
                               places=1)
        self.assertEqual(f0_calibration.desvio_da_faixa(120.0, faixa), 0.0)

    def test_ancora_medida_fora_da_faixa_e_apanhada(self):
        agudo = self.dir / "anchor_homem.wav"
        _tom(agudo, 217.0)
        grave = self.dir / "anchor_outro.wav"
        _tom(grave, 118.0)

        homem = {"description": "Voz masculina, idade adulta",
                 "gender": "masculina", "ref_audio": str(agudo)}
        self.assertTrue(f0_calibration.ancora_fora_da_faixa(homem))
        self.assertFalse(f0_calibration.ancora_fora_da_faixa(
            {**homem, "ref_audio": str(grave)}
        ))

    def test_voz_do_banco_e_wav_do_utilizador_nao_sao_auditados(self):
        agudo = self.dir / "anchor_homem.wav"
        _tom(agudo, 217.0)
        homem = {"description": "Voz masculina", "ref_audio": str(agudo)}

        self.assertFalse(f0_calibration.ancora_fora_da_faixa(
            {**homem, "bank_voice": "adulto_m_01"}
        ))
        self.assertFalse(f0_calibration.ancora_fora_da_faixa(
            {"description": "Voz neutra", "ref_audio": str(agudo)}
        ))

    def test_genero_e_idade_da_descricao(self):
        self.assertEqual(
            f0_calibration.genero_e_idade(
                {"description": "Voz masculina, idade adulta"}),
            ("m", None),
        )
        self.assertEqual(
            f0_calibration.genero_e_idade(
                {"description": "Voz feminina, 34 anos"}),
            ("f", 34),
        )


class TestAncoraForaDaFaixa(unittest.TestCase):
    """O motor rejeita a âncora fora da faixa e fica com a melhor tentativa."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.dir = Path(self.tmp.name)
        self.homem = {"description": "Voz masculina, idade adulta",
                      "gender": "masculina"}

    def _gerar(self, frequencias):
        from tts.engine import TTSEngine

        class _Design:
            def __init__(self, valores):
                self.valores = list(valores)

            def generate_voice_design(self, **_kwargs):
                freq = self.valores.pop(0) if self.valores else 120.0
                sr = 24000
                t = np.linspace(0, 1.5, int(sr * 1.5), endpoint=False)
                return [0.2 * np.sin(2 * np.pi * freq * t)], sr

        class _Engine:
            def __init__(self, valores):
                self.model_design = _Design(valores)
                self.logs = []

            def log(self, mensagem):
                self.logs.append(str(mensagem))

            def _write_audio(self, wavs, sr, caminho):
                sf.write(str(caminho), wavs[0].astype("float32"), sr)
                return True

        engine = _Engine(frequencias)
        ancora = self.dir / "anchor_teste.wav"
        with mock.patch("tts.engine.validate_audio") as validar:
            validar.return_value = mock.Mock(ok=True, duration=1.5, rms=0.1,
                                             zcr=0.1)
            resultado = TTSEngine._generate_anchor_sync(
                engine, "tester", "instruct", str(ancora), dict(self.homem)
            )
        return engine, resultado, ancora

    def test_voz_aguda_e_rejeitada_e_repete(self):
        engine, ok, ancora = self._gerar([217.0, 118.0])

        self.assertTrue(ok)
        self.assertAlmostEqual(f0_do_ficheiro(ancora), 118.0, delta=3.0)
        self.assertTrue(any("fora da faixa" in m for m in engine.logs))

    def test_todas_fora_da_faixa_fica_a_mais_proxima_corrigida(self):
        engine, ok, ancora = self._gerar([300.0, 280.0, 260.0, 240.0])

        self.assertTrue(ok)
        f0 = f0_do_ficheiro(ancora)
        # 240 Hz desce no máximo 6 semitons (≈170 Hz) — nunca fica uma voz
        # irreconhecível, e nunca fica nenhuma âncora.
        self.assertGreater(f0, 160.0)
        self.assertLess(f0, 180.0)
        self.assertTrue(any("corrigida em" in m for m in engine.logs))


if __name__ == "__main__":
    unittest.main()
