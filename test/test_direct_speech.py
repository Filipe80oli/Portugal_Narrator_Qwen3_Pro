# test/test_direct_speech.py
# ─── Parser gramatical de discurso directo ─────────────────────────────────
# Testes sintéticos das construções que o LLM cortava ou confundia:
# sujeito antes/depois do verbo, objecto indirecto, pronome, tag pura e
# narração em terceira pessoa.

import unittest

from core.direct_speech import parse_paragraph, parse_tag, parse_text
from core.speaker_attribution import attribute_dialogue

NARRATOR = {"name": "Narrador", "type": "narrator"}
DAVE = {"name": "Dave", "type": "personagem", "description": "Voz masculina"}
VINCE = {"name": "Vince", "type": "personagem", "description": "Voz masculina"}


class TestTagGrammar(unittest.TestCase):
    def test_subject_before_verb_beats_indirect_object(self):
        tag = parse_tag("Dave disse a Vince quando ele se endireitou.")
        self.assertEqual(tag.subject, "Dave")
        self.assertEqual(tag.subject_kind, "name")
        self.assertEqual(tag.object, "Vince")

    def test_indirect_object_is_not_subject(self):
        tag = parse_tag("disse a Vince quando ele se endireitou.")
        self.assertIsNone(tag.subject)
        self.assertEqual(tag.object, "Vince")

    def test_postverbal_subject_and_pronoun(self):
        self.assertEqual(parse_tag("perguntou-lhe Hendrik, sem olhar.").subject,
                         "Hendrik")
        tag = parse_tag("perguntou ela.")
        self.assertEqual(tag.subject_kind, "pronoun")
        self.assertEqual(tag.gender, "f")

    def test_descriptive_role_is_not_a_name(self):
        tag = parse_tag("disse a moça de cabelos escuros.")
        self.assertEqual(tag.subject_kind, "role")
        self.assertEqual(tag.subject, "moça de cabelos escuros")

    def test_narration_is_not_a_tag(self):
        self.assertIsNone(parse_tag("Hördur inclinou-se para a frente."))
        self.assertIsNone(parse_tag("tentou Elma adivinhar."))
        self.assertIsNone(parse_tag("Virou a sua atenção para Theresa."))


class TestParagraphGrammar(unittest.TestCase):
    def test_você_clause_is_speech_even_with_dicendi_verb(self):
        units = parse_paragraph(
            "— Foi você quem contou a ele sobre a Linda Lisa. — Dave disse "
            "a Vince quando ele se endireitou. A Linda Lisa Cabot era um "
            "barco. — Quantas vezes você acha que Hanratty ouviu essa história?",
            0,
        )
        self.assertEqual(
            [u.kind for u in units],
            ["speech", "tag", "speech"],
        )
        self.assertEqual(units[1].tag.subject, "Dave")
        self.assertEqual(units[1].tag.object, "Vince")

    def test_child_tag_without_subject_is_tag(self):
        units = parse_paragraph(
            "— Vocês rapazes terão que me ajudar a levantar. — diz ele quando "
            "consegue fôlego. — Ambas as minhas pernas estão adormecidas.",
            0,
        )
        self.assertEqual([u.kind for u in units], ["speech", "tag", "speech"])
        self.assertEqual(units[1].tag.subject, "ele")

    def test_narration_between_dashes_is_not_speech(self):
        units = parse_paragraph(
            "— Nada, querido. Só a recordar. — Virou a sua atenção para "
            "Theresa. Os seus olhos brilhavam. — Apetece-te jogar?",
            0,
        )
        self.assertEqual(
            [u.kind for u in units], ["speech", "narration", "speech"]
        )

    def test_plain_narration_is_narration(self):
        units = parse_paragraph(
            "Hördur inclinou-se para a frente, apoiando a face numa mão.", 0
        )
        self.assertEqual([u.kind for u in units], ["narration"])


class TestIntegration(unittest.TestCase):
    def test_missing_preverbal_subject_is_recovered(self):
        text = (
            "— Foi você quem contou a ele sobre a Linda Lisa. — Dave disse a "
            "Vince quando ele se endireitou. A Linda Lisa Cabot era um barco. "
            "— Quantas vezes você acha que Hanratty ouviu essa história?"
        )
        segments = [
            {"text": "Foi você quem contou a ele sobre a Linda Lisa.",
             "character_id": "narrator", "type": "dialogue"},
            {"text": "disse a Vince quando ele se endireitou.",
             "character_id": "narrator", "type": "dialogue_tag"},
            {"text": "Quantas vezes você acha que Hanratty ouviu essa história?",
             "character_id": "narrator", "type": "dialogue"},
        ]
        characters = {"narrator": dict(NARRATOR), "dave": dict(DAVE),
                      "vince": dict(VINCE)}

        attribute_dialogue(segments, text, characters)

        self.assertEqual(segments[0]["character_id"], "dave")
        self.assertEqual(segments[1]["character_id"], "narrator")
        self.assertEqual(segments[2]["character_id"], "dave")
        self.assertEqual(segments[1]["type"], "dialogue_tag")

    def test_pure_tag_never_gets_the_named_character(self):
        text = "— Vamos — afirmou Vince."
        segments = [
            {"text": "Vamos", "character_id": "narrator", "type": "dialogue"},
            {"text": "afirmou Vince.", "character_id": "vince",
             "type": "dialogue"},
        ]
        characters = {"narrator": dict(NARRATOR), "vince": dict(VINCE)}

        attribute_dialogue(segments, text, characters)

        self.assertEqual(segments[0]["character_id"], "vince")
        self.assertEqual(segments[1]["character_id"], "narrator")
        self.assertEqual(segments[1]["type"], "dialogue_tag")

    def test_third_person_action_is_narration(self):
        text = "Hördur inclinou-se para a frente, apoiando a face numa mão."
        segments = [{
            "text": "Hördur inclinou-se para a frente, apoiando a face numa mão.",
            "character_id": "hordur", "type": "dialogue",
        }]
        characters = {
            "narrator": dict(NARRATOR),
            "hordur": {"name": "Hördur", "type": "personagem",
                       "description": "Voz masculina"},
        }

        attribute_dialogue(segments, text, characters)

        self.assertEqual(segments[0]["character_id"], "narrator")
        self.assertEqual(segments[0]["type"], "narration")

    def test_first_person_narration_keeps_the_character_voice(self):
        """Narrador-personagem: Johnny conta a história; não usar outra voz."""
        text = "Eu vi Johnny no cais. Ele acenou para mim."
        segments = [{
            "text": text, "character_id": "johnny_gravlin",
            "type": "narration",
        }]
        characters = {
            "narrator": dict(NARRATOR),
            "johnny_gravlin": {
                "name": "Johnny Gravlin", "type": "personagem",
                "description": "Voz masculina que conta a história.",
            },
        }

        attribute_dialogue(segments, text, characters)

        self.assertEqual(segments[0]["character_id"], "johnny_gravlin")

    def test_untagged_turn_is_recovered_from_a_later_tag(self):
        """Um bloco de falas sem tag pode ser alternado a partir da tag futura."""
        text = (
            "– Oi – disse Ana. Ana olhou para Bia.\n\n"
            "– Primeira fala.\n\n"
            "– Segunda fala.\n\n"
            "– Terceira fala – disse Bia."
        )
        characters = {
            "narrator": dict(NARRATOR),
            "ana": {"name": "Ana", "type": "personagem", "gender": "feminina",
                    "description": "Voz feminina."},
            "bia": {"name": "Bia", "type": "personagem", "gender": "feminina",
                    "description": "Voz feminina."},
        }

        by_paragraph = parse_text(text, characters)

        self.assertEqual(by_paragraph[2][0].speaker, "ana")
        self.assertEqual(by_paragraph[1][0].speaker, "bia")

    def test_homodiegetic_narrator_uses_the_same_character_voice(self):
        """Num livro em 1.ª pessoa, a narração usa a voz de Mickey7."""
        narration = [
            f"Eu caminhava pelo corredor e via a luz número {i}."
            for i in range(12)
        ]
        narration.append("Gabe sorriu para ela e saiu da sala.")
        text = "\n\n".join(narration)
        segments = [
            {"text": part, "character_id": "mickey7", "type": "narration"}
            for part in narration[:-1]
        ] + [{
            "text": narration[-1], "character_id": "narrator",
            "type": "narration",
        }]
        characters = {
            "narrator": dict(NARRATOR),
            "mickey7": {
                "name": "Mickey7", "type": "personagem",
                "description": "Voz masculina jovem.",
            },
            "gabe_torricelli": {
                "name": "Gabe Torricelli", "type": "personagem",
                "description": "Voz masculina.",
            },
        }

        attribute_dialogue(segments, text, characters)

        self.assertEqual(segments[-1]["character_id"], "mickey7")



class TestTagComArtigoFeminino(unittest.TestCase):
    def test_disso_a_marta_atribui_a_fala_a_marta(self):
        text = "— Bom dia — disse a Marta."
        segments = [
            {"text": "Bom dia", "character_id": "narrator", "type": "dialogue"},
            {"text": "disse a Marta.", "character_id": "narrator",
             "type": "dialogue_tag"},
        ]
        characters = {
            "narrator": dict(NARRATOR),
            "ana": {"name": "Ana", "description": "voz feminina"},
            "marta": {"name": "Marta",
                      "description": "Mulher idosa, mãe de Ana"},
        }
        attribute_dialogue(segments, text, characters)
        self.assertEqual(segments[0]["character_id"], "marta")


if __name__ == "__main__":
    unittest.main()
