# test/test_segment_types.py
# ─── Tipo do segmento e IDs de personagem ────────────────────────────────────
# Dois bugs apanhados na análise de teste de "Contando Milagres":
#
# 1. `_split_discourse_and_narration` reconstruía os segmentos sem a chave
#    `type`. Como `core.pauses` decide a pausa pelo tipo (turn/tag/paragraph/
#    line), o diálogo voltava a ser tratado como narração e perdia a pausa de
#    troca de falante.
# 2. A Fase 1 aceitava IDs com acentos vindos do modelo ("jovem_boné"), que
#    não casavam com o mesmo falante escrito sem acento noutro bloco/tag.

import unittest

from core.ollama_analyzer import _voice_fallback_description
from core.pauses import apply_pauses, classify_pause
from core.speaker_attribution import make_character_id
from ui.app import AudiobookController


def _app():
    app = AudiobookController.__new__(AudiobookController)
    app.user_settings = {"pauses": {}}
    app.aliases = {}
    app.characters = {
        "narrator": {"name": "Narrador", "type": "narrator"},
        "tanner_hughes": {"name": "Tanner Hughes", "type": "personagem"},
        "casey": {"name": "Casey", "type": "personagem"},
    }
    return app


class TestCharacterIds(unittest.TestCase):
    def test_ids_are_ascii(self):
        self.assertEqual(make_character_id("Jovem Boné"), "jovem_bone")
        self.assertEqual(make_character_id("Jovem Mulher Cabelos Escuros"),
                         "jovem_mulher_cabelos_escuros")
        self.assertEqual(make_character_id("Tanner Hughes"), "tanner_hughes")
        self.assertEqual(make_character_id("  "), "")

    def test_fallback_description_ignores_mismatched_name(self):
        # Caso real: o modelo devolveu o nome de outra pessoa para este id.
        # O nome não entra na descrição e não contamina o género inferido.
        desc = _voice_fallback_description(
            "vince_thomas", {"name": "Jovem Mulher Cabelos Loiros"})
        self.assertNotIn("Mulher", desc)
        self.assertNotIn("feminina", desc)
        self.assertNotIn("(", desc)

    def test_fallback_description_uses_gender_not_name(self):
        # O nome da personagem não é característica de voz: sai da descrição.
        desc = _voice_fallback_description(
            "jovem_mulher_cabelos_escuros",
            {"name": "Jovem Mulher Cabelos Escuros"})
        self.assertIn("feminina", desc)
        self.assertNotIn("Jovem Mulher", desc)
        self.assertNotIn("(", desc)


class TestSegmentTypePreserved(unittest.TestCase):
    def setUp(self):
        self.app = _app()

    def test_narration_keeps_type(self):
        segs = self.app._smart_segment_splitter([
            {"text": "Tanner colocou as bolsas no porta-malas.",
             "character_id": "narrator", "emotion": "neutral",
             "type": "narration", "pace": 1.0, "pause_ms": 0},
        ])
        self.assertEqual([s["type"] for s in segs], ["narration"])

    def test_dialogue_tag_keeps_type(self):
        segs = self.app._smart_segment_splitter([
            {"text": "disse ele, mantendo a voz firme.",
             "character_id": "narrator", "emotion": "neutral",
             "type": "dialogue_tag", "pace": 1.0, "pause_ms": 0},
        ])
        self.assertEqual([s["type"] for s in segs], ["dialogue_tag"])

    def test_thought_keeps_type(self):
        segs = self.app._smart_segment_splitter([
            {"text": "Meu carro, lamentou. Meu carro novo...",
             "character_id": "tanner_hughes", "emotion": "sad",
             "type": "thought", "pace": 1.0, "pause_ms": 0},
        ])
        self.assertEqual([s["type"] for s in segs], ["thought"])

    def test_dash_dialogue_is_split_with_turn_pause(self):
        segs = self.app._smart_segment_splitter([
            {"text": "— Não estou pedindo — disse ele, mantendo a voz firme.",
             "character_id": "narrator", "emotion": "neutral",
             "type": "narration", "pace": 1.0, "pause_ms": 0},
        ])
        types = [s.get("type") for s in segs]
        self.assertIn("dialogue", types)
        self.assertIn("dialogue_tag", types)
        self.assertTrue(all(t for t in types), f"Segmento sem type: {segs}")

    def test_dash_dialogue_after_colon_is_split(self):
        segs = self.app._smart_segment_splitter([
            {"text": "Ele disse: — Vou sair.",
             "character_id": "narrator", "emotion": "neutral",
             "type": "narration", "pace": 1.0, "pause_ms": 0},
        ])
        self.assertEqual([s["text"] for s in segs], ["Ele disse:", "Vou sair."])
        self.assertEqual(segs[1].get("type"), "dialogue")

    def test_curly_quotes_dialogue_is_split(self):
        segs = self.app._smart_segment_splitter([
            {"text": "Ele disse: “Vou sair.” E fechou a porta.",
             "character_id": "narrator", "emotion": "neutral",
             "type": "narration", "pace": 1.0, "pause_ms": 0},
        ])
        types = [s.get("type") for s in segs]
        self.assertIn("dialogue", types)
        self.assertIn("narration", types)

    def test_consecutive_speakers_get_turn_pause(self):
        segs = [
            {"text": "Eu estava só tentando falar com a minha namorada.",
             "character_id": "tanner_hughes", "emotion": "neutral",
             "type": "dialogue", "pace": 1.0, "pause_ms": 0},
            {"text": "Eu NÃO sou sua namorada!",
             "character_id": "casey", "emotion": "angry",
             "type": "dialogue", "pace": 1.0, "pause_ms": 0},
        ]
        self.assertEqual(classify_pause(segs[0], segs[1]), "turn")
        apply_pauses(segs, {"pauses": {"turn": 350}})
        self.assertEqual(segs[0]["pause_ms"], 350)



class TestEnfaseEDedupe(unittest.TestCase):
    def setUp(self):
        self.app = _app()

    def test_aspas_de_enfase_ficam_narracao(self):
        segs = self.app._smart_segment_splitter([
            {"text": "Chamavam-lhe o «rei do bairro» e ele gostava.",
             "character_id": "narrator", "emotion": "neutral",
             "type": "narration", "pace": 1.0, "pause_ms": 0},
        ])
        self.assertTrue(all(s.get("type") == "narration" for s in segs), segs)
        self.assertIn("rei do bairro", " ".join(s["text"] for s in segs))

    def test_dedupe_mantem_quebras_e_repeticoes_curtas(self):
        from ui.app import _remover_duplicados_consecutivos
        longo = ("Esta é uma frase comprida que o modelo emitiu "
                 "duas vezes seguidas.")
        segments = [
            {"text": "", "character_id": "narrator", "is_chapter_break": True},
            {"text": "— Não.", "character_id": "ana", "type": "dialogue"},
            {"text": "— Não.", "character_id": "ana", "type": "dialogue"},
            {"text": longo, "character_id": "narrator", "type": "narration"},
            {"text": longo, "character_id": "narrator", "type": "narration"},
            {"text": "", "character_id": "narrator", "is_scene_break": True},
        ]
        unique, removed = _remover_duplicados_consecutivos(segments)
        self.assertEqual(removed, 1)
        self.assertEqual(len(unique), 5)
        self.assertTrue(unique[0].get("is_chapter_break"))
        self.assertEqual([s["text"] for s in unique].count("— Não."), 2)
        self.assertTrue(unique[-1].get("is_scene_break"))


if __name__ == "__main__":
    unittest.main()
