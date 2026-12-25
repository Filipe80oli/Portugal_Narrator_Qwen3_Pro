# test/test_verificar_icl_regras.py
# ─── Regras e gravação de tools/verificar_icl_banco.py ───────────────────────
#
# Fixa o que foi verificado à mão noutras corridas:
#   - ASR da referência curta: com menos de 25 palavras também passa se o
#     CER <= 0.20 (ex.: Rodrigo, 16 palavras, WER 0.438, CER 0.151); a partir
#     de 25 palavras fica só o WER <= 0.35;
#   - `--varias-vozes`: "todas" com filtro de categorias e N por categoria, ou
#     lista de IDs (sem repetir e com filtro de categorias);
#   - gravação: `_gravar_resultado` junta ao histórico e mantém `varias_vozes`;
#     `_gravar_varias` só acrescenta o resumo a um ficheiro que já exista.

import argparse
import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

RAIZ = Path(__file__).resolve().parent.parent
SCRIPT = RAIZ / "tools" / "verificar_icl_banco.py"

_spec = importlib.util.spec_from_file_location("verificar_icl_banco", SCRIPT)
mod = importlib.util.module_from_spec(_spec)
sys.modules.setdefault("verificar_icl_banco", mod)
_spec.loader.exec_module(mod)


class _Seg:
    def __init__(self, texto):
        self.text = texto


class _ASR:
    """ASR simulado: devolve sempre a mesma transcrição."""

    def __init__(self, texto):
        self.texto = texto

    def transcribe(self, *args, **kwargs):
        return [_Seg(self.texto)], None


def _args_varias(varias, categorias="", por_categoria=0):
    return argparse.Namespace(varias_vozes=varias, varias_categorias=categorias,
                              varias_por_categoria=por_categoria)


class TestAsrReferenciaCurta(unittest.TestCase):
    def test_limiares(self):
        self.assertEqual(mod.ASR_WER_MAX, 0.35)
        self.assertEqual(mod.ASR_REF_CURTA_PALAVRAS, 25)
        self.assertEqual(mod.ASR_REF_CER_MAX, 0.20)

    def test_rodrigo_curto_passa_por_cer(self):
        r = mod._asr_referencia(
            _ASR("Eu vou, onde comi as almôndegas green cuisine, sencarno? "
                 "São deliciosas e tem proteína de vila!"),
            "x.wav",
            "Avó, ontem comi as almôndegas Green Cuisine, sem carne. "
            "São deliciosas e têm proteína de ervilha.",
        )
        self.assertEqual(r["palavras_ref"], 16)
        self.assertAlmostEqual(r["wer"], 0.438, places=3)
        self.assertAlmostEqual(r["cer"], 0.151, places=3)
        self.assertTrue(r["ok"])
        self.assertEqual(r["regra"], "cer_curto")

    def test_fronteira_24_passa_e_25_falha(self):
        base = ["termo%02d" % i for i in range(1, 26)]
        errada = [base[i] + ("x" if i < 10 else "") for i in range(25)]
        r24 = mod._asr_referencia(
            _ASR(" ".join(errada[:24])), "x.wav", " ".join(base[:24]))
        self.assertEqual(r24["palavras_ref"], 24)
        self.assertGreater(r24["wer"], mod.ASR_WER_MAX)
        self.assertLessEqual(r24["cer"], mod.ASR_REF_CER_MAX)
        self.assertTrue(r24["ok"])
        self.assertEqual(r24["regra"], "cer_curto")
        r25 = mod._asr_referencia(_ASR(" ".join(errada)), "x.wav",
                                  " ".join(base))
        self.assertEqual(r25["palavras_ref"], 25)
        self.assertGreater(r25["wer"], mod.ASR_WER_MAX)
        self.assertLessEqual(r25["cer"], mod.ASR_REF_CER_MAX)
        self.assertFalse(r25["ok"])
        self.assertEqual(r25["regra"], "falhou")

    def test_referencia_longa_com_wer_alto_falha(self):
        ref = ("Avó, ontem comi as almôndegas Green Cuisine, sem carne. "
               "São deliciosas e têm proteína de ervilha. A professora diz "
               "que os vegetais são bons para nós e para o planeta.")
        hip = (ref.replace("Avó,", "Eu vou,").replace("ontem", "onde")
               .replace("sem carne", "sencarno").replace("têm", "tem")
               .replace("A professora diz que os vegetais são bons para nós "
                        "e para o planeta.",
                        "O médico disse que os legumes são maus para mim e "
                        "para o mundo."))
        r = mod._asr_referencia(_ASR(hip), "x.wav", ref)
        self.assertGreaterEqual(r["palavras_ref"], 25)
        self.assertGreater(r["wer"], mod.ASR_WER_MAX)
        self.assertFalse(r["ok"])
        self.assertEqual(r["regra"], "falhou")

    def test_curta_por_wer(self):
        r = mod._asr_referencia(
            _ASR("Hoje em dia, o telemóvel é tudo para muita gente."),
            "x.wav", "Hoje em dia, o telemóvel é tudo para muita gente nova.")
        self.assertLessEqual(r["wer"], mod.ASR_WER_MAX)
        self.assertTrue(r["ok"])
        self.assertEqual(r["regra"], "wer")

    def test_curta_com_texto_trocado_falha(self):
        r = mod._asr_referencia(
            _ASR("Ele fechou o livro devagar, como se quisesse guardar tudo."),
            "x.wav", "Olá, esta é uma amostra com poucas palavras.")
        self.assertFalse(r["ok"])
        self.assertEqual(r["regra"], "falhou")


class TestSelecionarVozes(unittest.TestCase):
    VOZES = [
        {"id": "a1", "categoria": "adulto_f", "f0_hz": 180, "texto": "um"},
        {"id": "a2", "categoria": "adulto_f", "f0_hz": 200, "texto": "dois"},
        {"id": "a3", "categoria": "adulto_f", "f0_hz": 220, "texto": "três"},
        {"id": "b1", "categoria": "crianca_m", "f0_hz": 280, "texto": "quatro"},
        {"id": "b2", "categoria": "crianca_m", "f0_hz": 300, "texto": "cinco"},
        {"id": "sem", "categoria": "adulto_m", "f0_hz": 120, "texto": "  "},
    ]

    def setUp(self):
        from tts import voice_bank
        self.vb = voice_bank
        p1 = mock.patch.object(voice_bank, "disponivel", return_value=True)
        p2 = mock.patch.object(voice_bank, "vozes",
                               return_value=[dict(v) for v in self.VOZES])
        p3 = mock.patch.object(
            voice_bank, "entrada_por_id",
            side_effect=lambda vid: next(
                (dict(v) for v in self.VOZES if v["id"] == vid), None))
        self.addCleanup(p1.stop)
        self.addCleanup(p2.stop)
        self.addCleanup(p3.stop)
        p1.start()
        p2.start()
        p3.start()

    def ids(self, alvos):
        return [v["id"] for v, _ in alvos]

    def test_todas_com_uma_por_categoria(self):
        alvos = mod._selecionar_vozes(
            _args_varias("todas", "adulto_f,crianca_m", 1))
        self.assertEqual(self.ids(alvos), ["a2", "b2"])
        self.assertTrue(all(o == "varias (banco)" for _, o in alvos))

    def test_todas_com_n_por_categoria(self):
        alvos = mod._selecionar_vozes(_args_varias("todas", "adulto_f", 2))
        self.assertEqual(self.ids(alvos), ["a1", "a3"])

    def test_todas_ignora_voz_sem_texto(self):
        # A única voz de adulto_m não tem texto: fica de fora e não há alvos.
        with self.assertRaises(SystemExit):
            mod._selecionar_vozes(_args_varias("todas", "adulto_m", 1))

    def test_lista_de_ids_sem_repetir(self):
        alvos = mod._selecionar_vozes(_args_varias("a1,b1,a1"))
        self.assertEqual(self.ids(alvos), ["a1", "b1"])
        self.assertTrue(all(o == "pedida" for _, o in alvos))

    def test_lista_de_ids_com_filtro_de_categoria(self):
        alvos = mod._selecionar_vozes(_args_varias("a1,b1", "crianca_m"))
        self.assertEqual(self.ids(alvos), ["b1"])

    def test_erros(self):
        with self.assertRaises(SystemExit):
            mod._selecionar_vozes(_args_varias("todas,a1"))
        with self.assertRaises(SystemExit):
            mod._selecionar_vozes(_args_varias("nao_existe"))
        with self.assertRaises(SystemExit):
            mod._selecionar_vozes(_args_varias("sem"))
        with self.assertRaises(SystemExit):
            mod._selecionar_vozes(_args_varias("a1", "crianca_m"))

    def test_banco_indisponivel(self):
        with mock.patch.object(self.vb, "disponivel", return_value=False):
            with self.assertRaises(SystemExit):
                mod._selecionar_vozes(_args_varias("todas"))


class TestOkTxt(unittest.TestCase):
    def test_valores(self):
        self.assertEqual(mod._ok_txt(None), "não correu")
        self.assertEqual(mod._ok_txt(True), "OK")
        self.assertEqual(mod._ok_txt(False), "FALHOU")


class TestGravacao(unittest.TestCase):
    def test_gravar_resultado_mantem_varias_vozes(self):
        with tempfile.TemporaryDirectory() as tmp:
            saida = Path(tmp) / "res.json"
            saida.write_text(json.dumps({
                "meta": {"voz": "antiga"}, "resumo": {},
                "blocos": {}, "historico": [{"meta": {"voz": "antiga"}}],
                "varias_vozes": {"total": 3, "passaram_final": 2},
            }), encoding="utf-8")
            hist = mod._gravar_resultado(saida, {"voz": "nova"}, {"ok": 1},
                                         {"A": {}})
            self.assertEqual(len(hist), 2)
            dados = json.loads(saida.read_text(encoding="utf-8"))
            self.assertEqual(dados["meta"], {"voz": "nova"})
            self.assertEqual(len(dados["historico"]), 2)
            self.assertEqual(dados["varias_vozes"],
                             {"total": 3, "passaram_final": 2})

    def test_gravar_resultado_sem_varias_vozes(self):
        with tempfile.TemporaryDirectory() as tmp:
            saida = Path(tmp) / "res.json"
            mod._gravar_resultado(saida, {"voz": "nova"}, {}, {})
            dados = json.loads(saida.read_text(encoding="utf-8"))
            self.assertNotIn("varias_vozes", dados)
            self.assertEqual(len(dados["historico"]), 1)

    def test_gravar_varias(self):
        with tempfile.TemporaryDirectory() as tmp:
            saida = Path(tmp) / "res.json"
            saida.write_text(json.dumps({"meta": {"voz": "x"},
                                         "historico": []}), encoding="utf-8")
            mod._gravar_varias(saida, {"total": 2})
            dados = json.loads(saida.read_text(encoding="utf-8"))
            self.assertEqual(dados["varias_vozes"], {"total": 2})
            self.assertEqual(dados["meta"], {"voz": "x"})

    def test_gravar_varias_ficheiro_em_falta_ou_estragado(self):
        with tempfile.TemporaryDirectory() as tmp:
            falta = Path(tmp) / "nao_existe.json"
            mod._gravar_varias(falta, {"total": 1})
            self.assertFalse(falta.exists())
            estragado = Path(tmp) / "mau.json"
            estragado.write_text("{", encoding="utf-8")
            mod._gravar_varias(estragado, {"total": 1})
            self.assertEqual(estragado.read_text(encoding="utf-8"), "{")


if __name__ == "__main__":
    unittest.main()
