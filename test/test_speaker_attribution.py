# test/test_speaker_attribution.py
# ─── Atribuição determinística de falas (sem Ollama) ────────────────────────
# Regressões cobertas:
#   • fala antes de "— disse Casey" tem de ir para Casey, não para o narrador;
#   • a fala seguinte à mesma tag (continuação) também é de Casey;
#   • falas sem tag alternam entre os dois falantes já conhecidos da cena;
#   • narração e tags continuam no narrador;
#   • personagens nomeadas nas tags são criadas se faltarem no elenco;
#   • créditos/front matter não entram na descoberta de personagens;
#   • personagens sem segmentos são mantidas, não apagadas.

import sys
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from core.post_processor import post_process_analysis_universal  # noqa: E402
from core.speaker_attribution import (  # noqa: E402
    _CharacterIndex,
    _is_scene_shift,
    attribute_dialogue,
    filter_discovery_text,
    is_non_story_paragraph,
    tag_gender,
    tag_name,
)

NARRATOR = {
    "name": "Narrador",
    "type": "narrator",
    "description": "Voz masculina madura",
}


def _segments(*texts, cid="narrator"):
    return [{"text": t, "character_id": cid} for t in texts]


class TestTagName(unittest.TestCase):
    def test_extracts_name_after_and_before_verb(self):
        self.assertEqual(tag_name("exclamou Mitch."), "Mitch")
        self.assertEqual(tag_name("perguntou Casey, assim que Kaitlyn entrou."), "Casey")
        self.assertEqual(tag_name("Kaitlyn perguntou."), "Kaitlyn")
        self.assertEqual(tag_name("disse Glen, quando pareceu assimilar."), "Glen")

    def test_ignores_pronouns_and_generic_roles(self):
        self.assertIsNone(tag_name("disse ele."))
        self.assertIsNone(tag_name("respondeu ela, sem olhar."))
        self.assertIsNone(tag_name("disse o pai."))
        self.assertIsNone(tag_name("Tanner entrou no carro."))


class TestTagAttribution(unittest.TestCase):
    def test_speech_before_tag_goes_to_named_speaker(self):
        text = "– Exatamente! – exclamou Mitch. – Pode assistir comigo se quiser."
        segments = _segments(
            "Exatamente!",
            "exclamou Mitch.",
            "Pode assistir comigo se quiser.",
        )
        characters = {"narrator": dict(NARRATOR)}

        stats = attribute_dialogue(segments, text, characters)

        self.assertEqual(segments[0]["character_id"], "mitch")
        self.assertEqual(segments[1]["character_id"], "narrator")
        # Continuação depois da tag: mesmo falante (convenção do livro).
        self.assertEqual(segments[2]["character_id"], "mitch")
        self.assertIn("mitch", characters)
        self.assertEqual(characters["mitch"]["name"], "Mitch")
        self.assertEqual(stats.tagged, 2)
        self.assertEqual(stats.created, ["mitch"])

    def test_glen_paragraph(self):
        text = ("– Espere – disse Glen, quando pareceu assimilar completamente "
                "a informação. – Ela só foi compartilhar isso com você agora?")
        segments = _segments(
            "Espere",
            "disse Glen, quando pareceu assimilar completamente a informação.",
            "Ela só foi compartilhar isso com você agora?",
        )
        characters = {"narrator": dict(NARRATOR)}
        attribute_dialogue(segments, text, characters)
        self.assertEqual(segments[0]["character_id"], "glen")
        self.assertEqual(segments[1]["character_id"], "narrator")
        self.assertEqual(segments[2]["character_id"], "glen")

    def test_narration_is_never_reassigned(self):
        text = "Tanner entrou no carro. – Não sei – disse Tanner."
        segments = _segments(
            "Tanner entrou no carro.",
            "Não sei",
            "disse Tanner.",
        )
        characters = {
            "narrator": dict(NARRATOR),
            "tanner_hughes": {"name": "Tanner Hughes", "type": "personagem"},
        }
        attribute_dialogue(segments, text, characters)
        self.assertEqual(segments[0]["character_id"], "narrator")
        self.assertEqual(segments[1]["character_id"], "tanner_hughes")
        self.assertEqual(segments[2]["character_id"], "narrator")


class TestAlternation(unittest.TestCase):
    def test_untagged_replies_alternate_between_known_speakers(self):
        # Cada falante tem de aparecer em pelo menos duas tags para entrar
        # na alternância (um figurante nomeado uma só vez não absorve falas).
        text = (
            "– Onde vocês estavam? – perguntou Casey, assim que Kaitlyn entrou em casa.\n\n"
            "– Estávamos no parque – respondeu Kaitlyn.\n\n"
            "– Com quem?\n\n"
            "– Com o Tanner.\n\n"
            "– E o Tanner é...? – perguntou Casey.\n\n"
            "– Não sei – respondeu Kaitlyn."
        )
        segments = _segments(
            "Onde vocês estavam?",
            "perguntou Casey, assim que Kaitlyn entrou em casa.",
            "Estávamos no parque",
            "respondeu Kaitlyn.",
            "Com quem?",
            "Com o Tanner.",
            "E o Tanner é...?",
            "perguntou Casey.",
            "Não sei",
            "respondeu Kaitlyn.",
        )
        characters = {"narrator": dict(NARRATOR)}

        attribute_dialogue(segments, text, characters)

        self.assertEqual(segments[0]["character_id"], "casey")
        self.assertEqual(segments[2]["character_id"], "kaitlyn")
        self.assertEqual(segments[4]["character_id"], "casey")
        self.assertEqual(segments[5]["character_id"], "kaitlyn")
        self.assertEqual(segments[1]["character_id"], "narrator")
        self.assertEqual(segments[3]["character_id"], "narrator")

    def test_scene_heading_resets_alternation(self):
        """Sem reset, os falantes da cena anterior recebiam falas na cena
        seguinte (foi assim que Mitch apareceu a citar Mateus numa cena do
        Jasper). O título do capítulo corta a alternância."""
        text = (
            "– Onde vocês estavam? – perguntou Casey.\n\n"
            "– Estávamos no parque – respondeu Kaitlyn.\n\n"
            "– Com quem? – perguntou Casey.\n\n"
            "– Com o Tanner – respondeu Kaitlyn.\n\n"
            "CAPÍTULO 2\n\n"
            "– E agora?"
        )
        segments = _segments(
            "Onde vocês estavam?", "perguntou Casey.",
            "Estávamos no parque", "respondeu Kaitlyn.",
            "Com quem?", "perguntou Casey.",
            "Com o Tanner", "respondeu Kaitlyn.",
            "E agora?",
        )
        characters = {"narrator": dict(NARRATOR)}
        attribute_dialogue(segments, text, characters)
        self.assertEqual(segments[-1]["character_id"], "narrator")

    def test_existing_non_narrator_assignment_is_preserved(self):
        text = "– Com quem?\n\n– Com o Tanner."
        segments = _segments("Com quem?", "Com o Tanner.")
        segments[0]["character_id"] = "tanner_hughes"
        characters = {"narrator": dict(NARRATOR)}
        attribute_dialogue(segments, text, characters)
        self.assertEqual(segments[0]["character_id"], "tanner_hughes")


class TestPronounGender(unittest.TestCase):
    """Concordância das tags pronominais — "disse ela" também identifica."""

    def test_tag_gender_reads_pronoun_agreement(self):
        self.assertEqual(tag_gender("disse ela, fungando."), "f")
        self.assertEqual(tag_gender("respondeu ele, baixinho."), "m")
        self.assertIsNone(tag_gender("disse o pai."))

    def test_long_narration_is_not_a_tag(self):
        self.assertIsNone(tag_gender(
            "Quando se recuperou, ela pediu que ele lhe entregasse o bloco "
            "de anotações e a caneta."
        ))

    def test_enclitic_pronoun_does_not_hide_the_name(self):
        self.assertEqual(tag_name("perguntou-me Kaitlyn, à porta."), "Kaitlyn")

    def test_only_female_speaker_gets_the_line_with_disse_ela(self):
        text = (
            "— Não estou pedindo — disse ele.\n\n"
            "— Eu não sou sua namorada! — disse ela, fungando.\n\n"
            "— Solte a moça! — gritou ela."
        )
        segments = [
            {"text": "Não estou pedindo", "character_id": "tanner_hughes"},
            {"text": "disse ele.", "character_id": "narrator"},
            {"text": "Eu não sou sua namorada!", "character_id": "tanner_hughes"},
            {"text": "disse ela, fungando.", "character_id": "narrator"},
            {"text": "Solte a moça!", "character_id": "casey"},
            {"text": "gritou ela.", "character_id": "narrator"},
        ]
        characters = {
            "narrator": dict(NARRATOR),
            "tanner_hughes": {
                "name": "Tanner Hughes",
                "description": "Voz masculina, 30-40 anos",
            },
            "casey": {
                "name": "Casey",
                "description": "Voz feminina, 16-20 anos",
            },
            # Molly não tem segmentos: não deve competir com a Casey.
            "molly_edwards": {
                "name": "Molly Edwards",
                "description": "Mulher, voz gentil",
            },
        }

        stats = attribute_dialogue(segments, text, characters)

        self.assertEqual(segments[2]["character_id"], "casey")
        self.assertEqual(segments[0]["character_id"], "tanner_hughes")
        self.assertEqual(segments[4]["character_id"], "casey")
        self.assertEqual(stats.gendered, 1)

    def test_two_female_candidates_are_ambiguous(self):
        text = "— Eu não sou sua namorada! — disse ela, fungando."
        segments = [
            {"text": "Eu não sou sua namorada!", "character_id": "tanner_hughes"},
            {"text": "disse ela, fungando.", "character_id": "narrator"},
            {"text": "Frase antiga.", "character_id": "casey"},
            {"text": "Outra frase antiga.", "character_id": "molly_edwards"},
        ]
        characters = {
            "narrator": dict(NARRATOR),
            "tanner_hughes": {"name": "Tanner Hughes", "description": "Voz masculina"},
            "casey": {"name": "Casey", "description": "Voz feminina"},
            "molly_edwards": {"name": "Molly Edwards", "description": "Mulher, voz gentil"},
        }
        attribute_dialogue(segments, text, characters)
        self.assertEqual(segments[0]["character_id"], "tanner_hughes")


class TestDialogueOrder(unittest.TestCase):
    """Falas sem tag seguem a ordem do diálogo, não o palpite do modelo."""

    def test_untagged_replies_alternate_in_order(self):
        text = (
            "— Você está bem?\n\n"
            "— Acho que sim — murmurou ela.\n\n"
            "— Preciso ter certeza.\n\n"
            "— Estou bem.\n"
        )
        segments = [
            {"text": "Você está bem?", "character_id": "tanner_hughes"},
            # O modelo deu a fala da rapariga ao protagonista.
            {"text": "Acho que sim", "character_id": "tanner_hughes"},
            {"text": "murmurou ela.", "character_id": "narrator"},
            {"text": "Preciso ter certeza.", "character_id": "tanner_hughes"},
            {"text": "Estou bem.", "character_id": "tanner_hughes"},
            # Presença antiga da Casey: conta como personagem com falas.
            {"text": "Fala antiga.", "character_id": "casey"},
        ]
        characters = {
            "narrator": dict(NARRATOR),
            "tanner_hughes": {"name": "Tanner Hughes", "description": "Voz masculina"},
            "casey": {"name": "Casey", "description": "Voz feminina"},
        }

        stats = attribute_dialogue(segments, text, characters)

        self.assertEqual(segments[1]["character_id"], "casey")
        self.assertEqual(segments[3]["character_id"], "tanner_hughes")
        self.assertEqual(segments[4]["character_id"], "casey")
        self.assertGreaterEqual(stats.ordered, 1)

    def test_short_reply_is_mapped_and_gets_pronoun_gender(self):
        text = "— Não — respondeu ela."
        segments = [
            {"text": "Não", "character_id": "tanner_hughes"},
            {"text": "respondeu ela.", "character_id": "narrator"},
            {"text": "Fala antiga.", "character_id": "casey"},
        ]
        characters = {
            "narrator": dict(NARRATOR),
            "tanner_hughes": {"name": "Tanner Hughes", "description": "Voz masculina"},
            "casey": {"name": "Casey", "description": "Voz feminina"},
        }

        attribute_dialogue(segments, text, characters)

        self.assertEqual(segments[0]["character_id"], "casey")

    def test_healthy_scene_is_not_overridden(self):
        text = (
            "— Primeira fala do Tanner.\n\n"
            "— Resposta da Casey.\n\n"
            "— Outra fala do Tanner."
        )
        segments = [
            {"text": "Primeira fala do Tanner.", "character_id": "tanner_hughes"},
            {"text": "Resposta da Casey.", "character_id": "casey"},
            {"text": "Outra fala do Tanner.", "character_id": "tanner_hughes"},
        ]
        characters = {
            "narrator": dict(NARRATOR),
            "tanner_hughes": {"name": "Tanner Hughes", "description": "Voz masculina"},
            "casey": {"name": "Casey", "description": "Voz feminina"},
        }

        attribute_dialogue(segments, text, characters)

        self.assertEqual([s["character_id"] for s in segments],
                         ["tanner_hughes", "casey", "tanner_hughes"])

    def test_scene_shift_marker_is_recognised(self):
        self.assertTrue(_is_scene_shift("No dia seguinte, Tanner acordou cedo."))
        self.assertTrue(_is_scene_shift("Mais tarde, ela voltou ao bar."))
        self.assertFalse(_is_scene_shift("Ela olhou para ele sem responder."))

    def test_scene_shift_clears_speakers_of_the_previous_scene(self):
        # Sem reset, a cena nova herdava o último falante e a alternância
        # trocava a voz; com o marcador temporal, o modelo fica como está.
        text = (
            "— Fala um.\n\n"
            "— Fala dois — disse ela.\n\n"
            "— Fala três.\n\n"
            "No dia seguinte, Tanner estava na cozinha.\n\n"
            "— Fala quatro."
        )
        segments = [
            {"text": "Fala um.", "character_id": "tanner_hughes"},
            {"text": "Fala dois", "character_id": "tanner_hughes"},
            {"text": "disse ela.", "character_id": "narrator"},
            {"text": "Fala três.", "character_id": "tanner_hughes"},
            {"text": "Fala quatro.", "character_id": "tanner_hughes"},
            {"text": "Fala antiga.", "character_id": "casey"},
        ]
        characters = {
            "narrator": dict(NARRATOR),
            "tanner_hughes": {"name": "Tanner Hughes", "description": "Voz masculina"},
            "casey": {"name": "Casey", "description": "Voz feminina"},
        }

        attribute_dialogue(segments, text, characters)

        self.assertEqual(segments[1]["character_id"], "casey")
        self.assertEqual(segments[4]["character_id"], "tanner_hughes")

    def test_model_scene_break_resets_context(self):
        # A Fase 2 marca cenas novas com um segmento vazio `is_scene_break`.
        # Esse marcador tem de cortar a alternância, mesmo sem título.
        text = (
            "— Fala um.\n\n"
            "— Fala dois — disse ela.\n\n"
            "— Fala três.\n\n"
            "— Fala quatro."
        )
        segments = [
            {"text": "Fala um.", "character_id": "tanner_hughes"},
            {"text": "Fala dois", "character_id": "tanner_hughes"},
            {"text": "disse ela.", "character_id": "narrator"},
            {"text": "Fala três.", "character_id": "tanner_hughes"},
            {"text": "", "character_id": "narrator", "is_scene_break": True},
            {"text": "Fala quatro.", "character_id": "tanner_hughes"},
            {"text": "Fala antiga.", "character_id": "casey"},
        ]
        characters = {
            "narrator": dict(NARRATOR),
            "tanner_hughes": {"name": "Tanner Hughes", "description": "Voz masculina"},
            "casey": {"name": "Casey", "description": "Voz feminina"},
        }

        attribute_dialogue(segments, text, characters)

        self.assertEqual(segments[1]["character_id"], "casey")
        self.assertEqual(segments[5]["character_id"], "tanner_hughes")

    def test_three_people_scene_disables_order_rule(self):
        # Três pessoas presentes e com falas no livro: a alternância de duas
        # vozes já não é fiável, mesmo que só duas tenham tag na cena.
        text = (
            "Tanner, Glen e Casey estavam na sala. Tanner olhou para Glen; "
            "Casey sorriu.\n\n"
            "— Fala um.\n\n"
            "— Fala dois — disse ela.\n\n"
            "— Fala três."
        )
        segments = [
            {"text": "Fala um.", "character_id": "tanner_hughes"},
            {"text": "Fala dois", "character_id": "tanner_hughes"},
            {"text": "disse ela.", "character_id": "narrator"},
            {"text": "Fala três.", "character_id": "tanner_hughes"},
            {"text": "Fala antiga do Glen.", "character_id": "glen_edwards"},
            {"text": "Fala antiga da Casey.", "character_id": "casey"},
        ]
        characters = {
            "narrator": dict(NARRATOR),
            "tanner_hughes": {"name": "Tanner Hughes", "description": "Voz masculina"},
            "glen_edwards": {"name": "Glen Edwards", "description": "Voz masculina"},
            "casey": {"name": "Casey", "description": "Voz feminina"},
        }

        attribute_dialogue(segments, text, characters)

        self.assertEqual(segments[1]["character_id"], "casey")
        self.assertEqual(segments[3]["character_id"], "tanner_hughes")

    def test_monologue_keeps_the_single_speaker(self):
        text = (
            "— Primeira frase da explicação.\n\n"
            "— Segunda frase da explicação.\n\n"
            "— Terceira frase da explicação."
        )
        segments = [
            {"text": "Primeira frase da explicação.", "character_id": "tanner_hughes"},
            {"text": "Segunda frase da explicação.", "character_id": "tanner_hughes"},
            {"text": "Terceira frase da explicação.", "character_id": "tanner_hughes"},
        ]
        characters = {
            "narrator": dict(NARRATOR),
            "tanner_hughes": {"name": "Tanner Hughes", "description": "Voz masculina"},
        }

        attribute_dialogue(segments, text, characters)

        self.assertEqual({s["character_id"] for s in segments}, {"tanner_hughes"})


class TestNicknames(unittest.TestCase):
    """Alcunhas e descrições têm de resolver para o elenco existente."""

    CHARACTERS = {
        "narrator": dict(NARRATOR),
        "jovem_bone": {
            "name": "Jovem Boné",
            "description": "Voz masculina, 16-20 anos",
        },
        "jovem_mulher_cabelos_escuros": {
            "name": "Jovem Mulher Cabelos Escuros",
            "description": "Voz feminina, 16-20 anos",
        },
    }

    def test_nickname_from_descriptive_name(self):
        index = _CharacterIndex(self.CHARACTERS)
        self.assertEqual(index.resolve("Boné"), "jovem_bone")

    def test_descriptor_phrase_resolves_by_containment(self):
        index = _CharacterIndex(self.CHARACTERS)
        self.assertEqual(index.resolve("moça de cabelos escuros"),
                         "jovem_mulher_cabelos_escuros")

    def test_tag_name_reads_descriptor(self):
        self.assertEqual(tag_name("disse a moça de cabelos escuros."),
                         "moça de cabelos escuros")
        self.assertEqual(tag_name("perguntou o rapaz do boné."),
                         "rapaz de boné")

    def test_descriptor_tag_does_not_create_a_character(self):
        text = "— Quem diabos é você? — perguntou o rapaz do boné."
        segments = [
            {"text": "Quem diabos é você?", "character_id": "narrator"},
            {"text": "perguntou o rapaz do boné.", "character_id": "narrator"},
        ]
        characters = {cid: dict(data) for cid, data in self.CHARACTERS.items()}

        stats = attribute_dialogue(segments, text, characters)

        self.assertEqual(segments[0]["character_id"], "jovem_bone")
        self.assertEqual(stats.created, [])
        self.assertNotIn("rapaz_de_bone", characters)

    def test_alias_with_article_resolves_bare_role(self):
        # O extrator de aliases devolve "a garota", "o rapaz do boné".
        # O artigo não pode impedir o tag "disse a garota" de casar.
        characters = {
            "narrator": dict(NARRATOR),
            "casey": {"name": "Casey", "description": "Voz feminina"},
        }
        index = _CharacterIndex(characters, {"casey": ["a garota", "a menina"]})
        self.assertEqual(index.resolve("garota"), "casey")
        self.assertEqual(index.resolve("Garota"), "casey")

        text = "— Depois dessa ela nunca vai me dar um carro — interrompeu a garota."
        segments = _segments(
            "Depois dessa ela nunca vai me dar um carro",
            "interrompeu a garota.",
        )
        attribute_dialogue(segments, text, characters,
                           {"casey": ["a garota"]})
        self.assertEqual(segments[0]["character_id"], "casey")

    def test_description_detail_identifies_named_character(self):
        # "Jovem mulher de cabelos escuros" na descrição gera a alcunha
        # "cabelos escuros", mesmo que a personagem se chame Casey.
        characters = {
            "narrator": dict(NARRATOR),
            "casey": {
                "name": "Casey",
                "description": "Jovem mulher de cabelos escuros, voz feminina",
            },
        }
        index = _CharacterIndex(characters)
        self.assertEqual(index.resolve("a moça de cabelos escuros"), "casey")
        self.assertEqual(index.resolve("a garota de cabelos escuros"), "casey")

    def test_description_of_voice_does_not_create_alias(self):
        characters = {
            "narrator": dict(NARRATOR),
            "casey": {"name": "Casey", "description": "Voz feminina, 16-20 anos"},
        }
        index = _CharacterIndex(characters)
        # A descrição de voz não gera alcunhas como "voz" ou "16 20 anos".
        self.assertIsNone(index.resolve("voz"))
        self.assertIsNone(index.resolve("16 20 anos"))
        self.assertFalse(any(key.startswith("voz") for key in index.keys))

    def test_bare_role_resolves_when_unique_in_cast(self):
        characters = {
            "narrator": dict(NARRATOR),
            "tanner_hughes": {
                "name": "Tanner Hughes",
                "description": "Voz masculina, 30-40 anos",
            },
            "casey": {"name": "Casey", "description": "Voz feminina, jovem"},
        }
        index = _CharacterIndex(characters)
        self.assertEqual(index.resolve("a rapariga"), "casey")
        self.assertEqual(index.resolve("a garota"), "casey")
        self.assertEqual(index.resolve("a moça"), "casey")

    def test_bare_role_with_two_candidates_is_ambiguous(self):
        characters = {
            "narrator": dict(NARRATOR),
            "casey": {"name": "Casey", "description": "Voz feminina, 16-20 anos"},
            "kaitlyn": {"name": "Kaitlyn", "description": "Voz feminina, 16-20 anos"},
        }
        index = _CharacterIndex(characters)
        self.assertIsNone(index.resolve("a rapariga"))
        self.assertIsNone(index.resolve("a garota"))

    def test_conflicting_alias_is_not_resolved(self):
        characters = {
            "narrator": dict(NARRATOR),
            "casey": {"name": "Casey", "description": "Voz feminina"},
            "linda": {"name": "Linda", "description": "Voz feminina"},
        }
        index = _CharacterIndex(
            characters, {"casey": ["a garota"], "linda": ["a garota"]}
        )
        self.assertIsNone(index.resolve("garota"))


class TestEpithetSceneDetection(unittest.TestCase):
    """Descrições em minúsculas contam como presença na cena."""

    def test_lowercase_epithets_make_a_scene_collective(self):
        text = (
            "Tanner entrou na sala. Tanner olhou para a garota e para o rapaz "
            "do boné. A garota não respondeu; o rapaz do boné fumava.\n\n"
            "— Fala um.\n\n"
            "— Fala dois — disse ela.\n\n"
            "— Fala três."
        )
        segments = [
            {"text": "Fala um.", "character_id": "tanner_hughes"},
            {"text": "Fala dois", "character_id": "tanner_hughes"},
            {"text": "disse ela.", "character_id": "narrator"},
            {"text": "Fala três.", "character_id": "tanner_hughes"},
            # Falas antigas: ambas as personagens já têm segmentos no livro.
            {"text": "Fala antiga da Casey.", "character_id": "casey"},
            {"text": "Fala antiga do rapaz.", "character_id": "jovem_bone"},
        ]
        characters = {
            "narrator": dict(NARRATOR),
            "tanner_hughes": {"name": "Tanner Hughes", "description": "Voz masculina"},
            "casey": {"name": "Casey", "description": "Voz feminina"},
            "jovem_bone": {"name": "Jovem Boné", "description": "Voz masculina"},
        }

        stats = attribute_dialogue(
            segments, text, characters, {"casey": ["a garota"]}
        )

        # Três participantes: a ordem de duas vozes não se aplica; a terceira
        # fala fica como o modelo a deixou (conservador).
        self.assertEqual(segments[1]["character_id"], "casey")
        self.assertEqual(segments[3]["character_id"], "tanner_hughes")
        self.assertEqual(stats.ordered, 0)

    def test_single_epithet_mention_does_not_change_the_scene(self):
        # Uma única referência ("a garota") é passageira: não desliga a ordem
        # do diálogo, que continua a alternar as duas vozes da cena.
        text = (
            "Tanner olhou para a garota.\n\n"
            "— Fala um.\n\n"
            "— Fala dois — disse ela.\n\n"
            "— Fala três.\n\n"
            "— Fala quatro."
        )
        segments = [
            {"text": "Fala um.", "character_id": "tanner_hughes"},
            {"text": "Fala dois", "character_id": "tanner_hughes"},
            {"text": "disse ela.", "character_id": "narrator"},
            {"text": "Fala três.", "character_id": "tanner_hughes"},
            {"text": "Fala quatro.", "character_id": "tanner_hughes"},
            {"text": "Fala antiga da Casey.", "character_id": "casey"},
        ]
        characters = {
            "narrator": dict(NARRATOR),
            "tanner_hughes": {"name": "Tanner Hughes", "description": "Voz masculina"},
            "casey": {"name": "Casey", "description": "Voz feminina"},
        }
        attribute_dialogue(segments, text, characters, {"casey": ["a garota"]})
        self.assertEqual(segments[3]["character_id"], "tanner_hughes")
        self.assertEqual(segments[4]["character_id"], "casey")


class TestDiscoveryFilter(unittest.TestCase):
    def test_credits_and_homage_are_removed(self):
        text = (
            "coordenação editorial: Gabriel Machado\n\n"
            "A Editora Arqueiro agradece a sua escolha. Agora, você tem em "
            "mãos um dos nossos livros.\n\n"
            "GERALDO JORDÃO PEREIRA (1938-2008) começou sua carreira aos 17 "
            "anos, quando foi trabalhar com seu pai.\n\n"
            "– Olá – disse Kaitlyn."
        )
        filtered = filter_discovery_text(text)
        self.assertNotIn("Gabriel Machado", filtered)
        self.assertNotIn("Arqueiro agradece", filtered)
        self.assertNotIn("GERALDO", filtered)
        self.assertIn("Kaitlyn", filtered)

    def test_normal_narration_is_kept(self):
        paragraph = ("Kaitlyn pensou em pedir ajuda a Mitch – aos 9 anos, ele "
                     "já tinha idade para isso.")
        self.assertFalse(is_non_story_paragraph(paragraph))
        self.assertIn("Mitch", filter_discovery_text(paragraph))


class TestOrphanCharacters(unittest.TestCase):
    def test_character_without_segments_is_kept(self):
        characters = {
            "narrator": dict(NARRATOR),
            "glen": {"name": "Glen", "type": "personagem"},
        }
        segments = _segments("Ela só foi compartilhar isso com você agora?")
        chars, _ = post_process_analysis_universal(
            characters, segments, normalize=False, merge_duplicates=False,
            enhance_descriptions=False,
        )
        self.assertIn("glen", chars)



class TestDescricaoNaoRoubaNomeETagComArtigo(unittest.TestCase):
    CHARACTERS = {
        "narrator": {"name": "Narrador"},
        "ana": {"name": "Ana", "description": "voz feminina, jovem"},
        "rui": {"name": "Rui", "description": "voz masculina"},
        "marta": {"name": "Marta", "description": "Mulher idosa, mãe de Ana"},
        "vince": {"name": "Vince", "description": "voz masculina"},
    }

    def test_descricao_nao_torna_o_nome_de_outra_ambiguo(self):
        from core.speaker_attribution import _CharacterIndex
        index = _CharacterIndex(self.CHARACTERS)
        self.assertEqual(index.resolve("Ana"), "ana")
        self.assertNotIn("ana", index.ambiguous)
        self.assertEqual(index.resolve("Marta"), "marta")

    def test_disso_a_marta_e_sujeito_feminino(self):
        self.assertEqual(tag_name("disse a Marta.", self.CHARACTERS), "Marta")

    def test_disso_a_vince_continua_destinatario(self):
        self.assertIsNone(tag_name("disse a Vince.", self.CHARACTERS))

    def test_sem_elenco_mantem_a_regra_antiga(self):
        self.assertIsNone(tag_name("disse a Marta."))


if __name__ == "__main__":
    unittest.main()
