# test/test_sound_voices.py
# ─── Quem grita decide o ficheiro ─────────────────────────────────────────────
#
# "Uma mulher gritou" e "o menino chorou" não podem tocar o mesmo som: o
# grito/crying genérico da pasta é de uma criança de quatro anos (é o que está
# no ATTRIBUTIONS.jsonl), pelo que um homem adulto a gritar saía com voz de
# bebé. O sujeito da frase escolhe a variante (scream_woman / scream_man /
# scream_child) e, enquanto o ficheiro da variante não existir, toca o genérico
# em vez de não tocar nada.

import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import soundfile as sf

from cinema import sound_analyzer, sound_db, sound_triggers
from cinema.sound_db import SoundDB
from cinema.sound_downloader import is_downloadable
from cinema.sound_triggers import actor_hint, voice_variant


def _wav(path: Path, seconds: float = 0.3, sr: int = 24000) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), np.zeros(int(sr * seconds), dtype=np.float32), sr)
    return str(path)


class TestQuemFazOSom(unittest.TestCase):
    def test_mulher_a_gritar(self):
        self.assertEqual(actor_hint("Uma mulher gritou na rua.", "gritou"),
                         ("f", ""))

    def test_menino_a_chorar(self):
        self.assertEqual(actor_hint("O menino chorou.", "chorou"),
                         ("m", "crianca"))

    def test_bebe_sem_genero_explicito(self):
        self.assertEqual(actor_hint("O bebé chorava.", "chorava"),
                         ("", "crianca"))

    def test_frase_de_acao_sem_quem(self):
        frase = "Ele levou a mão ao bolso e sacou a arma e disparou."
        self.assertEqual(actor_hint(frase, "disparou"), ("m", ""))

    def test_sujeito_da_mesma_oracao_manda(self):
        """Numa oração com duas personagens, quem está antes do verbo grita."""
        frase = "O pai olhou para a menina e ela gritou."
        self.assertEqual(actor_hint(frase, "gritou"), ("f", "crianca"))

    def test_se_a_oracao_nao_diz_procura_no_segmento(self):
        self.assertEqual(actor_hint("Estava sozinho. O homem riu.", "riu"),
                         ("m", ""))

    def test_sem_pista_nenhuma(self):
        self.assertEqual(actor_hint("Gritou no vazio.", "gritou"), ("", ""))


class TestVarianteDaVoz(unittest.TestCase):
    def test_genero_e_idade_escolhem_o_ficheiro(self):
        self.assertEqual(voice_variant("scream", "f", ""), "scream_woman")
        self.assertEqual(voice_variant("scream", "m", ""), "scream_man")
        self.assertEqual(voice_variant("scream", "f", "crianca"),
                         "scream_child")
        # A idade manda sobre o género: uma menina grita como uma criança.
        self.assertEqual(voice_variant("scream", "m", "crianca"),
                         "scream_child")

    def test_variante_fora_do_catalogo_fica_no_generico(self):
        """Um nome que o catálogo não lista nunca é escolhido."""
        with mock.patch.object(sound_triggers, "_VARIANTES_ATIVAS", set()):
            self.assertEqual(voice_variant("crying", "f", ""), "crying")
            self.assertEqual(voice_variant("scream", "m", ""), "scream")

    def test_chorar_e_rir_tambem_têm_variantes(self):
        self.assertEqual(voice_variant("crying", "m", ""), "crying_man")
        self.assertEqual(voice_variant("laughter", "f", ""), "laughter_woman")
        self.assertEqual(voice_variant("shouting", "f", ""), "shouting_woman")
        self.assertEqual(voice_variant("crying", "", "crianca"),
                         "crying_child")

    def test_texto_manda_sobre_a_variante_do_modelo(self):
        self.assertEqual(voice_variant("scream_woman", "m", ""), "scream_man")

    def test_sem_pista_respeita_o_que_o_modelo_pediu(self):
        self.assertEqual(voice_variant("scream_woman"), "scream_woman")
        self.assertEqual(voice_variant("scream"), "scream")

    def test_nomes_que_nao_sao_de_voz_ficam_iguais(self):
        self.assertEqual(voice_variant("gunshot", "f", "crianca"), "gunshot")


class TestAnaliseGuardaAVariante(unittest.TestCase):
    def _validate(self, raw, text):
        return sound_analyzer._validate_sounds(
            raw, ["scream", "crying", "scream_man", "scream_woman",
                  "scream_child", "crying_woman", "crying_child"], text,
        )

    def test_mulher_a_chorar_escolhe_o_choro_de_mulher(self):
        item = self._validate(
            [{"sound": "crying", "position": "during"}],
            "A mulher chorou durante o enterro.",
        )[0]
        self.assertEqual(item["sound"], "crying_woman")
        self.assertEqual(item["trigger"], "chorou")

    def test_mulher_a_gritar_escolhe_o_grito_de_mulher(self):
        item = self._validate(
            [{"sound": "scream", "position": "during"}],
            "Uma mulher gritou de dor.",
        )[0]
        self.assertEqual(item["sound"], "scream_woman")
        self.assertEqual(item["trigger"], "gritou")
        self.assertGreater(item["offset_ms"], 0)

    def test_crianca_a_gritar_escolhe_o_grito_de_crianca(self):
        item = self._validate(
            [{"sound": "scream", "position": "during"}],
            "O menino gritou no corredor.",
        )[0]
        self.assertEqual(item["sound"], "scream_child")

    def test_homem_a_gritar_escolhe_o_grito_de_homem(self):
        item = self._validate(
            [{"sound": "scream", "position": "during"}],
            "Ele levou as mãos à cara e gritou.",
        )[0]
        self.assertEqual(item["sound"], "scream_man")

    def test_sem_quem_no_texto_fica_o_generico(self):
        item = self._validate(
            [{"sound": "scream", "position": "during"}],
            "Gritou no vazio.",
        )[0]
        self.assertEqual(item["sound"], "scream")

    def test_variante_sem_ficheiro_descarrega(self):
        self.assertTrue(is_downloadable("scream_woman", "sfx"))
        self.assertIn("scream_woman", sound_analyzer._available_sfx())


class TestFallbackDoBanco(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.raiz = Path(self.tmp.name)
        patcher = mock.patch.object(sound_db, "SOUNDS_DIR", self.raiz)
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_variante_em_falta_toca_o_generico(self):
        generico = _wav(self.raiz / "action" / "scream.wav")

        achado = SoundDB().find_effect("scream_woman")

        self.assertIsNotNone(achado, "o efeito desapareceu em vez de degradar")
        self.assertEqual(Path(achado).resolve(), Path(generico).resolve())

    def test_variante_existente_manda(self):
        _wav(self.raiz / "action" / "scream.wav")
        mulher = _wav(self.raiz / "action" / "scream_woman.wav")

        achado = SoundDB().find_effect("scream_woman")

        self.assertEqual(Path(achado).resolve(), Path(mulher).resolve())


if __name__ == "__main__":
    unittest.main()
