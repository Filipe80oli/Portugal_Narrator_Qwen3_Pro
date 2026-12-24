# test/test_contextual_attribution.py
# ─── Resposta sem tag depois de uma pergunta nomeada ───────────────────────
"""Testes da regra que corrige o modelo quando ele repete o perguntador.

Caso real: «As Palavras Que Nunca TE Direi», par. 313 — Brian pergunta pela
carta e a resposta «Li-a quando voltei do golfe…» é da Theresa; o modelo
devolvia Brian por herdar o falante do parágrafo anterior.
"""

import unittest
from unittest.mock import patch

from core import contextual_attribution as ca
from core.speaker_attribution import _CharacterIndex


CHARACTERS = {
    "brian": {
        "name": "Brian",
        "description": "Voz masculina, portuguesa de Portugal.",
        "gender": "masculina",
    },
    "deanna": {
        "name": "Deanna",
        "description": "Voz feminina, portuguesa de Portugal.",
        "gender": "feminina",
    },
    "theresa_osborne": {
        "name": "Theresa Osborne",
        "description": "Voz feminina, portuguesa de Portugal.",
        "gender": "feminina",
    },
}

PARAGRAPHS = [
    "Theresa e Deanna estavam à mesa do restaurante.",
    "Perto do final do jantar, Brian perguntou sobre a carta que dera à costa.",
    "– Li-a quando voltei do golfe. A Deanna tinha-a pendurado no frigorífico.",
    "Deanna encolheu os ombros e riu-se. Virou-se para Theresa.",
]
TEXT = "\n\n".join(PARAGRAPHS)

TANNER_CHARACTERS = {
    "tanner_hughes": {
        "name": "Tanner Hughes",
        "description": "Voz masculina, portuguesa de Portugal.",
        "gender": "masculina",
    },
    "mitch": {
        "name": "Mitch",
        "description": "Voz masculina, portuguesa de Portugal.",
        "gender": "masculina",
    },
}

PARAGRAPHS_1663 = [
    "Tanner deixou o comentário suspenso no ar por um momento antes de balançar a cabeça.",
    "– Não, eu não me importo – garantiu ele, resgatando uma lembrança da avó. – Acho que mencionei que minha mãe morreu quando deu à luz – começou, antes de contar a ela todo o resto.",
    "Kaitlyn permaneceu em silêncio.",
]
TEXT_1663 = "\n\n".join(PARAGRAPHS_1663)


class TestAsker(unittest.TestCase):
    def setUp(self):
        self.index = _CharacterIndex(CHARACTERS, {})

    def test_nome_antes_do_verbo(self):
        self.assertEqual(
            ca._asker_in_paragraph(PARAGRAPHS[1], self.index), "brian"
        )

    def test_nome_depois_do_verbo(self):
        self.assertEqual(
            ca._asker_in_paragraph("– Onde estás? – perguntou Theresa.", self.index),
            "theresa_osborne",
        )

    def test_perguntou_se_reflexivo_nao_e_pergunta(self):
        self.assertIsNone(
            ca._asker_in_paragraph("Garrett perguntou-se se ela sabia.", self.index)
        )


class TestAnswerToAsker(unittest.TestCase):
    def setUp(self):
        self.index = _CharacterIndex(CHARACTERS, {})

    def test_resposta_ao_perguntador_vai_para_o_outro(self):
        self.assertEqual(
            ca._answer_to_asker(
                PARAGRAPHS, 2, PARAGRAPHS[2], "brian", self.index
            ),
            "theresa_osborne",
        )

    def test_nao_troca_quando_o_candidato_nao_e_o_perguntador(self):
        self.assertIsNone(
            ca._answer_to_asker(
                PARAGRAPHS, 2, PARAGRAPHS[2], "deanna", self.index
            )
        )

    def test_sem_pergunta_no_paragrafo_anterior_nao_troca(self):
        self.assertIsNone(
            ca._answer_to_asker(
                PARAGRAPHS, 1, PARAGRAPHS[1], "brian", self.index
            )
        )


class TestAttributeWithContext(unittest.TestCase):
    @patch.object(ca, "_ask_ollama", return_value={1: "Brian"})
    def test_313_do_livro_real_com_modelo_falso(self, _ask):
        segments = [{
            "text": "Li-a quando voltei do golfe. A Deanna tinha-a pendurado no frigorífico.",
            "character_id": "narrator",
            "type": "narration",
        }]
        stats = ca.attribute_with_context(
            segments,
            TEXT,
            CHARACTERS,
            aliases={},
            model_name="fake",
            ollama_url="http://127.0.0.1:11434",
            radius=50,
            num_ctx=1024,
        )
        self.assertEqual(segments[0]["character_id"], "theresa_osborne")
        self.assertEqual(stats.answer_arbitrated, 1)

    @patch.object(
        ca, "_ask_ollama",
        return_value={1: "Tanner Hughes", 2: "Mitch"},
    )
    def test_1663_mesmo_paragrafo_nao_divide_sem_tag(self, _ask):
        segments = [
            {
                "text": "Não, eu não me importo",
                "character_id": "tanner_hughes",
                "type": "dialogue",
            },
            {
                "text": "Acho que mencionei que minha mãe morreu quando deu à luz",
                "character_id": "tanner_hughes",
                "type": "dialogue",
            },
        ]
        stats = ca.attribute_with_context(
            segments,
            TEXT_1663,
            TANNER_CHARACTERS,
            aliases={},
            model_name="fake",
            ollama_url="http://127.0.0.1:11434",
            radius=50,
            num_ctx=1024,
        )
        self.assertEqual(
            [seg["character_id"] for seg in segments],
            ["tanner_hughes", "tanner_hughes"],
        )
        self.assertEqual(stats.same_paragraph_kept, 1)


if __name__ == "__main__":
    unittest.main()