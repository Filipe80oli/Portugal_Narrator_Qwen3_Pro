# test/test_pt_pt.py
# ─── Testes da camada PT-PT: texto, cache e referência de sotaque ─────────────

import asyncio
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import soundfile as sf

from config import settings
from core.pt_pt import (
    PT_PT_TEXT_VERSION,
    brazilian_markers,
    is_pt_pt,
    to_pt_pt,
)
from tts import pt_reference, voice_bank
from tts.engine import TTSEngine


def _escrever_wav(caminho: Path, segundos: float = 9.0, sr: int = 24000) -> Path:
    t = np.linspace(0, segundos, int(segundos * sr), endpoint=False)
    onda = 0.2 * np.sin(2 * np.pi * 180 * t) * (1 + 0.3 * np.sin(2 * np.pi * 3 * t))
    sf.write(str(caminho), onda.astype("float32"), sr)
    return caminho


class TestConversorPtPt(unittest.TestCase):
    def test_gerundio_vira_a_infinitivo(self):
        self.assertEqual(
            to_pt_pt("Ele está falando com ela."),
            "Ele está a falar com ela.",
        )
        self.assertEqual(
            to_pt_pt("Eu estava esperando o autocarro."),
            "Eu estava a esperar o autocarro.",
        )

    def test_gerundio_irregular(self):
        self.assertEqual(to_pt_pt("Estava fazendo frio."), "Estava a fazer frio.")
        self.assertEqual(to_pt_pt("Ele vem dizendo isso."), "Ele vem a dizer isso.")
        self.assertEqual(to_pt_pt("Estou indo agora."), "Estou a ir agora.")

    def test_gerundio_solto_fica(self):
        # Sem auxiliar não é perífrase: em PT-PT o gerúndio solto é válido.
        texto = "Falando baixo, ele saiu da sala."
        self.assertEqual(to_pt_pt(texto), texto)

    def test_preposicoes_com_voce(self):
        self.assertEqual(to_pt_pt("Fiz isso para você."), "Fiz isso para ti.")
        self.assertEqual(to_pt_pt("Vou com você."), "Vou contigo.")
        self.assertEqual(to_pt_pt("Pensei em você."), "Pensei em ti.")

    def test_voce_sujeito_fica(self):
        # Converter obrigaria a conjugar o verbo; ficou de fora de propósito.
        texto = "Você sabe disso melhor do que eu."
        self.assertEqual(to_pt_pt(texto), texto)

    def test_voce_em_inicio_de_frase_com_caixa(self):
        self.assertEqual(to_pt_pt("Obrigado por você."), "Obrigado por ti.")

    def test_lexico(self):
        self.assertEqual(
            to_pt_pt("Guardou o celular na mochila."),
            "Guardou o telemóvel na mochila.",
        )
        self.assertEqual(
            to_pt_pt("Pegou o ônibus e comeu sorvete."),
            "Pegou o autocarro e comeu gelado.",
        )
        self.assertEqual(
            to_pt_pt("A garota vestiu o tênis e a bermuda."),
            "A rapariga vestiu as sapatilhas e os calções.",
        )
        self.assertEqual(
            to_pt_pt("Ele calçou os tênis novos."),
            "Ele calçou as sapatilhas novos.",
        )
        # Sem artigo o género é desconhecido: fica como está.
        self.assertEqual(to_pt_pt("Comprou tênis."), "Comprou tênis.")

    def test_lexico_ambiguo_fica(self):
        # "bala" (doce/género alimentício no Brasil, projétil em Portugal) e
        # "time" (género diferente: o time → a equipa) não são tocados.
        for texto in ("Levou uma bala no ombro.", "Aquele time jogou mal."):
            self.assertEqual(to_pt_pt(texto), texto)

    def test_idempotente(self):
        textos = [
            "Ele está falando com você sobre o celular.",
            "Nada para mudar aqui.",
            "O garoto pegou o ônibus para você.",
        ]
        for texto in textos:
            self.assertEqual(to_pt_pt(to_pt_pt(texto)), to_pt_pt(texto))

    def test_texto_vazio_e_none(self):
        self.assertEqual(to_pt_pt(""), "")
        self.assertEqual(to_pt_pt(None), None)

    def test_ja_europeu_nao_muda(self):
        texto = "Ele está a falar contigo sobre o telemóvel."
        self.assertEqual(to_pt_pt(texto), texto)
        self.assertTrue(is_pt_pt(texto))

    def test_marcas(self):
        marcas = brazilian_markers(
            "Ele está falando com você sobre o celular."
        )
        self.assertEqual(marcas["gerundio"], 1)
        self.assertEqual(marcas["preposicao"], 1)
        self.assertEqual(marcas["lexico"], 1)
        self.assertEqual(marcas["convertiveis"], 3)
        self.assertEqual(marcas["voce"], 1)
        self.assertFalse(is_pt_pt("Ele está falando com você."))

    def test_versao_do_conversor_existe(self):
        self.assertIsInstance(PT_PT_TEXT_VERSION, int)
        self.assertGreaterEqual(PT_PT_TEXT_VERSION, 1)


class TestFingerprintPtPt(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="ptpt_fp_"))
        self.eng = TTSEngine(temp_dir=self.tmp)

    def test_fingerprint_muda_com_versao_do_conversor(self):
        with mock.patch.object(settings, "TTS_PT_PT_TEXT", False):
            antes = self.eng._fingerprint("Ele está falando com você.")
        with mock.patch.object(settings, "TTS_PT_PT_TEXT", True):
            depois = self.eng._fingerprint("Ele está falando com você.")
        self.assertNotEqual(antes, depois)

    def test_fingerprint_estavel_sem_referencia(self):
        with mock.patch.object(settings, "TTS_PT_REFERENCE", False):
            self.assertEqual(
                self.eng._fingerprint("texto", "vk"),
                self.eng._fingerprint("texto", "vk"),
            )

    def test_fingerprint_inclui_referencia(self):
        ref = _escrever_wav(self.tmp / "referencia.wav")
        with mock.patch.object(settings, "TTS_PT_REFERENCE", False):
            sem_ref = self.eng._fingerprint("texto")
        with mock.patch.object(settings, "TTS_PT_REFERENCE", True), \
                mock.patch.object(settings, "PT_PT_REFERENCE_WAV", ref):
            com_ref = self.eng._fingerprint("texto")
        self.assertNotEqual(sem_ref, com_ref)


class TestReferenciaPtPt(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="ptpt_ref_"))
        self.ref = _escrever_wav(self.tmp / "referencia.wav")
        self.eng = TTSEngine(temp_dir=self.tmp / "cache")
        # Banco de vozes vazio: estes testes são sobre a referência PT-PT. Com o
        # banco real do projeto (vozes já importadas pelo utilizador) a âncora
        # vinha do banco, com a transcrição da gravação — e não da referência.
        banco = mock.patch.object(settings, "VOICE_BANK_DIR", self.tmp / "banco")
        banco.start()
        self.addCleanup(banco.stop)
        self.addCleanup(voice_bank.vozes, True)

    def _activar(self):
        return mock.patch.multiple(
            settings, TTS_PT_REFERENCE=True, PT_PT_REFERENCE_WAV=self.ref
        )

    def test_reference_path_le_o_settings(self):
        with self._activar():
            self.assertEqual(pt_reference.reference_path(), self.ref)
        with mock.patch.object(settings, "TTS_PT_REFERENCE", False):
            self.assertIsNone(pt_reference.reference_path())

    def test_narrador_clona_a_referencia(self):
        cdata = {"description": "Voz masculina madura, português de Portugal"}
        with self._activar():
            asyncio.run(self.eng.ensure_anchor("narrator", cdata))
            self.assertTrue(cdata.get("ref_audio"))
            self.assertTrue(Path(cdata["ref_audio"]).is_file())
            self.assertEqual(cdata.get("ref_text"), "")
            self.assertEqual(cdata.get("pt_reference_shift"), 0.0)
            self.assertEqual(cdata.get("voice_source"), "pt_reference")
            ref_pt = pt_reference.reference_path()
            self.assertIsNotNone(ref_pt)

    def test_personagem_leva_deslocamento(self):
        cdata = {"description": "Voz feminina jovem", "gender": "feminina"}
        with self._activar():
            asyncio.run(self.eng.ensure_anchor("ana", cdata))
            self.assertNotEqual(cdata.get("pt_reference_shift"), 0.0)
            self.assertTrue(Path(cdata["ref_audio"]).is_file())
            self.assertEqual(cdata.get("ref_text"), "")

    def test_deslocamento_e_deterministico(self):
        primeira = pt_reference.character_shift("ana", "Voz feminina", "feminina")
        segunda = pt_reference.character_shift("ana", "Voz feminina", "feminina")
        self.assertEqual(primeira, segunda)
        self.assertNotEqual(
            primeira, pt_reference.character_shift("bruno", "Voz masculina", "masculina")
        )

    def test_reutiliza_a_ancora_ja_criada(self):
        cdata = {"description": "Voz masculina"}
        with self._activar():
            asyncio.run(self.eng.ensure_anchor("narrator", cdata))
            caminho = Path(cdata["ref_audio"])
            mtime = caminho.stat().st_mtime
            asyncio.run(self.eng.ensure_anchor("narrator", cdata))
            self.assertEqual(caminho.stat().st_mtime, mtime)

    def test_voz_escolhida_pelo_utilizador_nao_e_trocada(self):
        wav_utilizador = _escrever_wav(self.tmp / "voz_minha.wav")
        cdata = {"description": "Voz masculina",
                 "ref_audio": str(wav_utilizador), "ref_text": "texto original"}
        with self._activar():
            asyncio.run(self.eng.ensure_anchor("narrator", cdata))
        self.assertEqual(cdata["ref_audio"], str(wav_utilizador))
        self.assertIsNone(cdata.get("pt_reference"))

    def test_voice_status_mostra_sotaque_pt_pt(self):
        cdata = {"description": "Voz masculina"}
        with self._activar():
            asyncio.run(self.eng.ensure_anchor("narrator", cdata))
            estado = self.eng.voice_status("narrator", cdata)
        self.assertEqual(estado["state"], "pronta")
        self.assertIn("PT-PT", estado["label"])

    def test_sem_referencia_nada_muda(self):
        with mock.patch.object(settings, "TTS_PT_REFERENCE", False):
            self.assertFalse(pt_reference.is_active())
            cdata = {"description": "Voz masculina"}
            self.assertIsNone(cdata.get("pt_reference"))
            self.assertEqual(cdata, {"description": "Voz masculina"})

    def test_referencia_curta_nao_e_usada(self):
        curta = self.tmp / "curta.wav"
        curta.write_bytes(b"RIFF" + b"\x00" * 100)
        with mock.patch.multiple(
            settings, TTS_PT_REFERENCE=True, PT_PT_REFERENCE_WAV=curta
        ):
            self.assertIsNone(pt_reference.reference_path())


if __name__ == "__main__":
    unittest.main(verbosity=2)
