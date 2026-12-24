# test/test_sound_triggers.py
# ─── O efeito entra na palavra da ação, não no início da frase ───────────────
#
# A análise sempre soube QUE som toca e se ele vem antes/durante/depois da
# fala, mas nunca QUANDO: sem âncora, um tiro disparado a meio da frase
# ("Ele levou a mão ao bolso e sacou a arma e disparou") tocava antes de a
# frase começar. O instante passa a sair da posição da palavra-gatilho no
# texto, e as análises antigas (sem gatilho nenhum) são colocadas ao carregar.

import os
import tempfile
import unittest
from pathlib import Path

import numpy as np
import soundfile as sf

from cinema import sound_analyzer
from cinema.sound_triggers import (
    CHARS_PER_SECOND, TRIGGER_AFTER_MARGIN_S, cue_offset_seconds, find_trigger,
    guess_trigger, legacy_trigger_offset_seconds, trigger_for,
    trigger_offset_seconds,
)
from cinema.timeline import (
    backfill_sfx_offsets, build_cinema_timeline, sfx_offset_seconds,
)

FRASE = "Ele levou a mão ao bolso e sacou a arma e disparou."


def _make_wav(path: Path, seconds: float, sr: int = 24000) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), np.zeros(int(sr * seconds), dtype=np.float32), sr)
    return str(path)


class TestFindTrigger(unittest.TestCase):
    def test_encontra_a_palavra_ignorando_acentos_e_maiusculas(self):
        texto = "A TROVOADA rebentou e ele GRITOU."
        grito = find_trigger(texto, "gritou")
        self.assertEqual(texto[grito:grito + len("gritou")].lower(), "gritou")
        trovao = find_trigger(texto, "trovoada")
        self.assertEqual(
            texto[trovao:trovao + len("trovoada")].upper(), "TROVOADA"
        )

    def test_aceita_palavra_com_pontuacao_ou_so_o_radical(self):
        texto = "Bateu à porta, esperou."
        self.assertIsNotNone(find_trigger(texto, "bateu,"))
        # O modelo às vezes devolve o radical em vez da palavra inteira.
        self.assertIsNotNone(find_trigger("Ele disparou duas vezes.", "dispar"))

    def test_palavra_que_nao_existe_no_texto_nao_tem_posicao(self):
        self.assertIsNone(find_trigger(FRASE, "explodiu"))
        self.assertIsNone(find_trigger(FRASE, ""))


class TestTriggerOffset(unittest.TestCase):
    def test_offset_e_o_fim_da_palavra_mais_margem(self):
        posicao = find_trigger(FRASE, "disparou")
        fim = posicao + len("disparou")
        esperado = min(fim / CHARS_PER_SECOND + TRIGGER_AFTER_MARGIN_S,
                       len(FRASE) / CHARS_PER_SECOND)
        self.assertAlmostEqual(
            trigger_offset_seconds(FRASE, "disparou"), esperado, places=3,
        )

    def test_efeito_da_porta_entra_depois_de_dizer_bateu_a_porta(self):
        texto = "João bateu a porta com força."
        antigo = legacy_trigger_offset_seconds(texto, "bateu a porta")
        novo = trigger_offset_seconds(texto, "bateu a porta")
        self.assertAlmostEqual(antigo, 5 / CHARS_PER_SECOND, places=3)
        self.assertAlmostEqual(
            novo,
            min((5 + len("bateu a porta")) / CHARS_PER_SECOND
                + TRIGGER_AFTER_MARGIN_S, len(texto) / CHARS_PER_SECOND),
            places=3,
        )
        self.assertGreater(novo, 1.4)
        self.assertGreater(novo, antigo)

    def test_palavra_inicial_nao_entra_antes_de_ser_dita(self):
        self.assertAlmostEqual(
            trigger_offset_seconds("Disparou sem avisar.", "disparou"),
            len("Disparou") / CHARS_PER_SECOND + TRIGGER_AFTER_MARGIN_S,
            places=3,
        )

    def test_gatilho_ausente_nao_inventa_instante(self):
        self.assertIsNone(trigger_offset_seconds(FRASE, "explodiu"))


class TestGuessTrigger(unittest.TestCase):
    def test_escolhe_a_palavra_da_acao_e_nao_o_objeto(self):
        """Um tiro acontece no "disparou", não em "sacou a arma"."""
        self.assertEqual(guess_trigger(FRASE, "gunshot"), "disparou")

    def test_sons_sem_palavra_de_acao_ficam_sem_gatilho(self):
        self.assertEqual(guess_trigger("Chovia sobre a cidade.", "rain"), "")
        self.assertEqual(guess_trigger(FRASE, "som_inexistente"), "")

    def test_usa_a_forma_do_texto_original(self):
        self.assertEqual(
            guess_trigger("Ele GRITOU de dor.", "scream"), "GRITOU"
        )

    def test_gatilho_do_modelo_vale_se_estiver_no_texto(self):
        self.assertEqual(trigger_for(FRASE, "gunshot", "disparou"), "disparou")
        # Alucinação: cai para a palavra de ação encontrada no texto.
        self.assertEqual(trigger_for(FRASE, "gunshot", "canhão"), "disparou")

    def test_cue_offset_usa_o_gatilho_gravado(self):
        item = {"sound": "gunshot", "position": "during"}
        self.assertAlmostEqual(
            cue_offset_seconds(FRASE, item),
            trigger_offset_seconds(FRASE, "disparou"), places=3,
        )
        antigo = {"sound": "gunshot", "trigger": "disparou"}
        self.assertIsNotNone(cue_offset_seconds(FRASE, antigo))
        self.assertIsNone(cue_offset_seconds(FRASE, {"sound": "rain"}))


class TestValidationKeepsTheTrigger(unittest.TestCase):
    def _validate(self, raw, text=FRASE):
        return sound_analyzer._validate_sounds(raw, ["gunshot", "thunder"],
                                               text)

    def test_efeito_durante_fica_com_offset_do_gatilho(self):
        item = self._validate([{
            "sound": "gunshot", "duration": 1.0, "volume": -6,
            "position": "during", "trigger": "disparou",
        }])[0]
        self.assertEqual(item["trigger"], "disparou")
        self.assertEqual(
            item["offset_ms"],
            int(round(trigger_offset_seconds(FRASE, "disparou") * 1000)),
        )
        self.assertGreater(item["offset_ms"], 0)

    def test_before_e_after_nao_usam_o_offset(self):
        for posicao in ("before", "after"):
            with self.subTest(position=posicao):
                item = self._validate([{
                    "sound": "gunshot", "position": posicao,
                    "trigger": "disparou",
                }])[0]
                self.assertEqual(item["position"], posicao)
                self.assertNotIn("offset_ms", item)

    def test_gatilho_inventado_e_substituido_pela_palavra_da_acao(self):
        item = self._validate([{
            "sound": "gunshot", "position": "during", "trigger": "canhão",
        }])[0]
        self.assertEqual(item["trigger"], "disparou")

    def test_ambiencia_sem_gatilho_fica_no_inicio(self):
        item = self._validate([{
            "sound": "thunder", "position": "during", "trigger": "",
        }])[0]
        self.assertNotIn("trigger", item)
        self.assertNotIn("offset_ms", item)

    def test_os_prompts_pedem_o_gatilho(self):
        self.assertIn('"trigger"', sound_analyzer.SOUND_PROMPT_TEMPLATE)
        self.assertIn('"trigger"', sound_analyzer.SOUND_BATCH_PROMPT_TEMPLATE)


class TestBackfill(unittest.TestCase):
    """Análises antigas: o gatilho é descoberto no texto, sem repetir a análise."""

    def test_analise_sem_offset_fica_presa_a_palavra(self):
        segments = [{"text": FRASE}]
        events = [{"sounds": [
            {"sound": "gunshot", "duration": 1.0, "position": "during"},
        ], "music": None}]

        self.assertEqual(backfill_sfx_offsets(segments, events), 1)

        item = events[0]["sounds"][0]
        esperado = trigger_offset_seconds(FRASE, "disparou")
        self.assertAlmostEqual(sfx_offset_seconds(item), esperado, places=3)
        self.assertGreater(sfx_offset_seconds(item), 1.0)

    def test_offset_escolhido_no_painel_nunca_e_substituido(self):
        segments = [{"text": FRASE}]
        events = [{"sounds": [
            {"sound": "gunshot", "position": "during",
             "offset_s": 0.5, "offset_ms": 500},
        ], "music": None}]

        self.assertEqual(backfill_sfx_offsets(segments, events), 0)
        self.assertAlmostEqual(sfx_offset_seconds(events[0]["sounds"][0]), 0.5)

    def test_e_idempotente(self):
        segments = [{"text": FRASE}]
        events = [{"sounds": [
            {"sound": "gunshot", "position": "during"},
        ], "music": None}]

        backfill_sfx_offsets(segments, events)
        primeiro = dict(events[0]["sounds"][0])
        self.assertEqual(backfill_sfx_offsets(segments, events), 0)
        self.assertEqual(events[0]["sounds"][0], primeiro)

    def test_offset_automatico_antigo_e_recalculado(self):
        segments = [{"text": FRASE}]
        antigo = legacy_trigger_offset_seconds(FRASE, "disparou")
        events = [{"sounds": [
            {"sound": "gunshot", "position": "during", "trigger": "disparou",
             "offset_ms": int(round(antigo * 1000))},
        ], "music": None}]

        self.assertEqual(backfill_sfx_offsets(segments, events), 1)
        item = events[0]["sounds"][0]
        self.assertAlmostEqual(
            sfx_offset_seconds(item),
            trigger_offset_seconds(FRASE, "disparou"), places=3,
        )
        self.assertEqual(backfill_sfx_offsets(segments, events), 0)

    def test_before_e_after_nao_sao_mexidos(self):
        segments = [{"text": FRASE}]
        events = [{"sounds": [
            {"sound": "thunder", "position": "before"},
            {"sound": "paper_rustle", "position": "after"},
        ], "music": None}]

        self.assertEqual(backfill_sfx_offsets(segments, events), 0)
        for item in events[0]["sounds"]:
            self.assertNotIn("offset_ms", item)


class TestControllerPlacesTheCues(unittest.TestCase):
    """O carregamento da análise coloca os cues sem tocar nos do utilizador."""

    def _host(self, events):
        from ui.app import AudiobookController

        host = AudiobookController.__new__(AudiobookController)
        host.segments = [{"text": FRASE, "pace": 1.0}]
        host.sound_events = events
        host.messages = []
        host.log = lambda msg: host.messages.append(msg)
        return host

    def test_carregar_a_analise_prenche_o_offset(self):
        events = [{"sounds": [
            {"sound": "gunshot", "position": "during"},
        ], "music": None}]
        host = self._host(events)

        self.assertEqual(host._place_sound_offsets(), 1)
        item = host.sound_events[0]["sounds"][0]
        self.assertGreater(sfx_offset_seconds(item), 1.0)
        self.assertTrue(any("palavra da ação" in m for m in host.messages))

    def test_sem_cues_por_colocar_nao_escreve_nada(self):
        host = self._host([{"sounds": [], "music": None}])

        self.assertEqual(host._place_sound_offsets(), 0)
        self.assertEqual(host.messages, [])


class TestCueLandsOnTheWord(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.sfx = _make_wav(self.root / "gunshot.wav", 1.0)

    def tearDown(self):
        self.tmp.cleanup()

    def _timeline(self, events, *, speed: float = 1.0):
        segments = [{"text": FRASE, "pace": 1.0}]
        entries = [{
            "path": _make_wav(self.root / "voz.wav", 10.0),
            "segment_index": 0, "kind": "voice", "duration": 10.0,
        }]
        return build_cinema_timeline(
            segments, events, entries,
            sfx_resolver=lambda _name: self.sfx,
            music_resolver=lambda _name: None,
            log_fn=lambda _msg: None,
            narration_speed=speed,
        )

    def test_analise_antiga_toca_no_disparo_e_nao_no_inicio(self):
        events = [{"sounds": [
            {"sound": "gunshot", "duration": 1.0, "position": "during"},
        ], "music": None}]

        cue = self._timeline(events)["sfx"][0]

        self.assertGreater(cue["start"], 1.0, "o tiro voltou ao início da frase")
        self.assertAlmostEqual(
            cue["start"], trigger_offset_seconds(FRASE, "disparou"), places=3,
        )
        self.assertAlmostEqual(cue["voice_offset"], cue["start"], places=3)

    def test_instante_acompanha_a_velocidade_da_narracao(self):
        events = [{"sounds": [
            {"sound": "gunshot", "duration": 1.0, "position": "during",
             "trigger": "disparou",
             "offset_ms": 3200},
        ], "music": None}]

        cue = self._timeline(events, speed=0.8)["sfx"][0]

        self.assertAlmostEqual(cue["start"], 4.0, places=3)


if __name__ == "__main__":
    unittest.main()
