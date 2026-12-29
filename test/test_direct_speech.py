# test/test_direct_speech.py
# ─── Parser gramatical de discurso directo ─────────────────────────────────
# Testes sintéticos das construções que o LLM cortava ou confundia:
# sujeito antes/depois do verbo, objecto indirecto, pronome, tag pura e
# narração em terceira pessoa.

import unittest

from core.direct_speech import (
    _CharacterIndex, _resolve_tag_subject,
    is_isolated_speech_tag, parse_paragraph, parse_tag, parse_text,
)
from core.post_processor import fix_indirect_speech_misattributed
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

    def test_role_and_possessive_subjects(self):
        tag = parse_tag("perguntou o velho.")
        self.assertEqual(tag.subject, "velho")
        self.assertEqual(tag.subject_kind, "role")
        tag = parse_tag("disse a minha mãe.")
        self.assertEqual(tag.subject, "mãe")
        self.assertEqual(tag.subject_kind, "role")


class TestIsolatedTagDetection(unittest.TestCase):
    def test_true_for_isolated_tags(self):
        for text in (
            "disse Inês.", "murmurou ele.", "murmurou ele",
            "perguntou o velho.", "disse a minha mãe.",
        ):
            self.assertTrue(is_isolated_speech_tag(text), text)

    def test_false_for_speech_or_capitalised_reply(self):
        for text in (
            "Disse Carlos.", "Disse Inês.", "Disse que não.",
            "Boa tarde, senhor Candeias.", "Não sei nada.",
            "— Olá — disse ela.",
        ):
            self.assertFalse(is_isolated_speech_tag(text), text)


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


class TestReportedSpeechInsideDialogue(unittest.TestCase):
    def test_discurso_relatado_com_diz_que_e_fala(self):
        units = parse_paragraph(
            "— A minha professora diz que a tipografia guardava os moldes "
            "de chumbo. Talvez a carta fale deles.", 0,
        )
        self.assertEqual([u.kind for u in units], ["speech"])

    def test_fala_com_duas_frases_e_contou_me_e_fala(self):
        units = parse_paragraph(
            "— A Marta contou-me. Disse que o senhor Candeias ficou muito "
            "nervoso.", 0,
        )
        self.assertEqual([u.kind for u in units], ["speech"])

    def test_discurso_relatado_numa_so_frase_e_fala(self):
        units = parse_paragraph(
            "— A minha professora diz que a tipografia guardava os moldes de chumbo.",
            0,
        )
        self.assertEqual([u.kind for u in units], ["speech"])

    def test_tag_curta_em_posicao_de_fala_continua_a_ser_tag(self):
        units = parse_paragraph("— disse ele — Não sei nada.", 0)
        self.assertEqual([u.kind for u in units], ["tag", "speech"])
        self.assertEqual(units[0].tag.subject, "ele")

    def test_tag_com_possessivo_em_posicao_de_fala(self):
        units = parse_paragraph(
            "— disse ele, apertando a minha mão — Não sei nada.", 0,
        )
        self.assertEqual([u.kind for u in units], ["tag", "speech"])
        self.assertEqual(units[0].tag.subject, "ele")

    def test_tag_longa_em_posicao_de_fala(self):
        units = parse_paragraph(
            "— disse ele, limpando as mãos ao avental com um pano que "
            "tirou do bolso. — Não sei nada.", 0,
        )
        self.assertEqual([u.kind for u in units], ["tag", "speech"])
        self.assertEqual(units[0].tag.subject, "ele")


class TestCorteDeCenaNaoInverteTag(unittest.TestCase):
    def test_palavras_2314_dis_se_ele_resolve_garrett_apos_corte(self):
        # Regressão de palavras-2314: o segmento 2314 é «— Não — disse ele.»
        # (parágrafo 1797). O corte em «De volta ao escritório» limpa `recent`,
        # mas a tag explícita «disse ele» tem de continuar a resolver Garrett,
        # e não o único nome local (Theresa).
        characters = {
            "narrator": dict(NARRATOR),
            "theresa_osborne": {
                "name": "Theresa Osborne", "type": "personagem",
                "description": "Voz feminina",
            },
            "garrett": {
                "name": "Garrett", "type": "personagem",
                "description": "Voz masculina",
            },
            "david": {
                "name": "David", "type": "personagem",
                "description": "Voz masculina",
            },
            "kevin": {
                "name": "Kevin", "type": "personagem",
                "description": "Voz masculina",
            },
        }
        text = (
            "— Vamos — disse David.\n\n"
            "— Sim — disse Kevin.\n\n"
            "De volta ao escritório, Theresa atendeu ao telefone.\n\n"
            "— Sim — disse Garrett.\n\n"
            "Theresa esperou em silêncio.\n\n"
            "Theresa olhou pela janela.\n\n"
            "Theresa respirou fundo.\n\n"
            "Theresa encarou o telefone.\n\n"
            "— Não — disse ele. — De todo. Não me arrependo de nada."
        )
        units = parse_text(text, characters)[8]
        speech = [u for u in units if u.kind == "speech"]
        self.assertEqual(speech[0].text.strip(), "Não")
        self.assertEqual(speech[0].speaker, "garrett")


class TestTagPronomeVariosRecentes(unittest.TestCase):
    def _characters(self):
        return {
            "narrator": dict(NARRATOR),
            "rui": {"name": "Rui", "type": "personagem", "gender": "masculino"},
            "bruno": {"name": "Bruno", "type": "personagem", "gender": "masculino"},
            "ana": {"name": "Ana", "type": "personagem", "gender": "feminino"},
            "garrett": {"name": "Garrett", "type": "personagem", "gender": "masculino"},
            "kevin": {"name": "Kevin", "type": "personagem", "gender": "masculino"},
            "theresa": {"name": "Theresa", "type": "personagem", "gender": "feminino"},
        }

    def test_dis_ele_escolhe_o_mais_recente_do_genero(self):
        # Recentes: Rui, Bruno, Ana. «disse ele» é masculino; o mais recente
        # desse género (Bruno) ganha, mesmo Ana tendo falado por último.
        chars = self._characters()
        tag = parse_tag("disse ele.")
        index = _CharacterIndex(chars)
        cid = _resolve_tag_subject(
            tag, index, chars, set(), ["rui", "bruno", "ana"],
        )
        self.assertEqual(cid, "bruno")

    def test_tag_que_nomeia_o_interlocutor_nao_escolhe_esse_nome(self):
        # «disse ele a Garrett»: Garrett é o destinatário, não o falante.
        chars = self._characters()
        tag = parse_tag("disse ele a Garrett.")
        index = _CharacterIndex(chars)
        cid = _resolve_tag_subject(
            tag, index, chars,
            {"theresa", "kevin", "garrett"},
            ["theresa", "kevin", "garrett"],
        )
        self.assertEqual(cid, "kevin")

    def test_muitos_recentes_do_mesmo_genero_nao_adivinha(self):
        # Três ou mais recentes do mesmo género e sem nome na tag: a pista é
        # fraca e o tag fica sem falante, em vez de escolher o último.
        chars = self._characters()
        chars["glen"] = {"name": "Glen", "type": "personagem", "gender": "masculino"}
        tag = parse_tag("disse ele.")
        index = _CharacterIndex(chars)
        cid = _resolve_tag_subject(
            tag, index, chars, set(),
            ["rui", "bruno", "glen", "ana"],
        )
        self.assertIsNone(cid)

    def test_ordem_de_recent_segue_quem_falou_por_ultimo(self):
        # Rui, Bruno e Rui outra vez: Rui fica no fim e é quem «disse ele»
        # escolhe entre os dois homens recentes.
        chars = self._characters()
        text = (
            "— Venha — disse Rui.\n\n"
            "— Agora — disse Bruno.\n\n"
            "— Outra vez — disse Rui.\n\n"
            "— Fica — disse ele."
        )
        units = parse_text(text, chars)[3]
        speech = [u for u in units if u.kind == "speech"]
        self.assertEqual(speech[0].speaker, "rui")


class TestReconcilePreservaAtribuicao(unittest.TestCase):
    def _characters(self):
        return {
            "narrator": dict(NARRATOR),
            "ines": {"name": "Inês", "type": "personagem"},
            "rui": {"name": "Rui", "type": "personagem"},
            "marta": {"name": "Marta", "type": "personagem"},
            "senhor_candeias": {"name": "Senhor Candeias", "type": "personagem"},
        }

    def test_single_local_nao_troca_falantes_certos(self):
        text = (
            "— Foi uma jornalista. Chamava-se Marta.\n\n"
            "— Marta? — O velho franziu o rosto. — Ela anda a fazer perguntas "
            "sobre a antiga tipografia. Já cá esteve duas vezes.\n\n"
            "— A minha professora diz que a tipografia guardava os moldes de "
            "chumbo da antiga imprensa local. Talvez a carta fale deles.\n\n"
            "— Isso já é especulação. Porque não pergunta ao próprio senhor "
            "Candeias?\n\n"
            "— Já tentei. Ele fecha-se todo. Só fala com quem conhece."
        )
        segments = [
            {"text": "Foi uma jornalista. Chamava-se Marta.",
             "character_id": "ines", "type": "dialogue"},
            {"text": "Marta?", "character_id": "senhor_candeias",
             "type": "dialogue"},
            {"text": "Ela anda a fazer perguntas sobre a antiga tipografia. "
                     "Já cá esteve duas vezes.",
             "character_id": "senhor_candeias", "type": "dialogue"},
            {"text": "A minha professora diz que a tipografia guardava os "
                     "moldes de chumbo da antiga imprensa local. Talvez a "
                     "carta fale deles.",
             "character_id": "rui", "type": "dialogue"},
            {"text": "Isso já é especulação. Porque não pergunta ao próprio "
                     "senhor Candeias?",
             "character_id": "ines", "type": "dialogue"},
            {"text": "Já tentei. Ele fecha-se todo. Só fala com quem conhece.",
             "character_id": "rui", "type": "dialogue"},
        ]
        attribute_dialogue(segments, text, self._characters())
        self.assertEqual(
            [(s["character_id"], s["type"]) for s in segments],
            [("ines", "dialogue"), ("senhor_candeias", "dialogue"),
             ("senhor_candeias", "dialogue"), ("rui", "dialogue"),
             ("ines", "dialogue"), ("rui", "dialogue")],
        )

    def test_inferencia_fraca_nao_atribui_fala_em_narrator(self):
        text = (
            "— Foi uma jornalista. Chamava-se Marta.\n\n"
            "— Marta? — O velho franziu o rosto. — Ela anda a fazer perguntas "
            "sobre a antiga tipografia. Já cá esteve duas vezes.\n\n"
            "— A minha professora diz que a tipografia guardava os moldes de "
            "chumbo da antiga imprensa local. Talvez a carta fale deles.\n\n"
            "— Isso já é especulação. Porque não pergunta ao próprio senhor "
            "Candeias?\n\n"
            "— Já tentei. Ele fecha-se todo. Só fala com quem conhece."
        )
        segments = [
            {"text": "Foi uma jornalista. Chamava-se Marta.",
             "character_id": "ines", "type": "dialogue"},
            {"text": "Marta?", "character_id": "senhor_candeias",
             "type": "dialogue"},
            {"text": "Ela anda a fazer perguntas sobre a antiga tipografia. "
                     "Já cá esteve duas vezes.",
             "character_id": "narrator", "type": "dialogue"},
            {"text": "A minha professora diz que a tipografia guardava os "
                     "moldes de chumbo da antiga imprensa local. Talvez a "
                     "carta fale deles.",
             "character_id": "narrator", "type": "dialogue"},
            {"text": "Isso já é especulação. Porque não pergunta ao próprio "
                     "senhor Candeias?",
             "character_id": "ines", "type": "dialogue"},
            {"text": "Já tentei. Ele fecha-se todo. Só fala com quem conhece.",
             "character_id": "narrator", "type": "dialogue"},
        ]
        attribute_dialogue(segments, text, self._characters())
        self.assertEqual(
            [s["character_id"] for s in segments],
            ["ines", "senhor_candeias", "narrator", "narrator",
             "ines", "narrator"],
        )
        self.assertTrue(all(s["type"] == "dialogue" for s in segments))

    def test_fala_contou_me_nao_e_rebaixada_a_tag(self):
        text = ("— A Marta contou-me. Disse que o senhor Candeias ficou "
                "muito nervoso.")
        segments = [{
            "text": "A Marta contou-me. Disse que o senhor Candeias ficou "
                    "muito nervoso.",
            "character_id": "rui", "type": "dialogue",
        }]
        attribute_dialogue(segments, text, self._characters())
        self.assertEqual(segments[0]["character_id"], "rui")
        self.assertEqual(segments[0]["type"], "dialogue")


class TestDiscursoIndireto(unittest.TestCase):
    def _chars(self):
        return {
            "narrator": NARRATOR,
            "brian": {"name": "Brian", "type": "personagem", "description": "Voz masculina"},
            "dave_bowie": {"name": "Dave Bowie", "type": "personagem", "description": "Voz masculina"},
            "casey": {"name": "Casey", "type": "personagem", "description": "Voz feminina"},
            "mitch": {"name": "Mitch", "type": "personagem", "description": "Voz masculina"},
            "mickey7": {"name": "Mickey7", "type": "personagem", "description": "Voz masculina"},
        }

    def test_tres_casos_indiretos_recebem_tipo_e_voz_no_mesmo_passo(self):
        segments = [
            {"text": "e depois admitiu que não seria capaz de fazer algo semelhante.",
             "character_id": "narrator", "type": "dialogue_tag"},
            {"text": "Perto do final do jantar, Brian perguntou sobre a carta que dera à costa.",
             "character_id": "brian", "type": "dialogue"},
            {"text": "George disse a Johnny que ele e Nancy deveriam correr de volta para a praia e esperar por ele.",
             "character_id": "dave_bowie", "type": "dialogue"},
        ]
        fix_indirect_speech_misattributed(self._chars(), segments)
        self.assertEqual([s["type"] for s in segments], ["narration"] * 3)
        self.assertEqual([s["character_id"] for s in segments], ["narrator"] * 3)

    def test_livro_primeira_pessoa_usa_voz_da_personagem(self):
        segments = [
            {"text": "Eu acordei e vesti o fato espacial.",
             "character_id": "mickey7", "type": "narration"}
            for _ in range(12)
        ] + [{
            "text": "George disse a Johnny que ele e Nancy deveriam esperar.",
            "character_id": "dave_bowie", "type": "dialogue",
        }]
        fix_indirect_speech_misattributed(self._chars(), segments)
        self.assertEqual(segments[-1]["type"], "narration")
        self.assertEqual(segments[-1]["character_id"], "mickey7")

    def test_fala_direta_com_disse_que_nao_e_convertida(self):
        segments = [
            {"text": "Casey disse que vocês dois se envolveram em um acidente.",
             "character_id": "casey", "type": "dialogue"},
            {"text": "Ela disse que quer morar com meu pai.",
             "character_id": "mitch", "type": "dialogue_tag"},
        ]
        fix_indirect_speech_misattributed(self._chars(), segments)
        self.assertEqual([s["type"] for s in segments], ["dialogue", "dialogue_tag"])
        self.assertEqual([s["character_id"] for s in segments], ["casey", "mitch"])

    def test_clitico_me_em_disse_me_e_discurso_indireto(self):
        seg = {
            "text": "Ela disse-me que não iria à festa.",
            "character_id": "brian", "type": "dialogue",
        }
        fix_indirect_speech_misattributed(self._chars(), [seg])
        self.assertEqual(seg["type"], "narration")
        self.assertEqual(seg["character_id"], "narrator")

    def test_dialogo_no_narrador_com_nome_e_indireto_e_corrigido(self):
        seg = {
            "text": "Perto do final do jantar, Brian perguntou sobre a carta que dera à costa.",
            "character_id": "narrator", "type": "dialogue",
        }
        fix_indirect_speech_misattributed(self._chars(), [seg])
        self.assertEqual(seg["type"], "narration")
        self.assertEqual(seg["character_id"], "narrator")

    def test_fala_direta_ela_disse_que_nao_e_convertida(self):
        seg = {
            "text": "Ela disse que suas tatuagens também eram iradas.",
            "character_id": "narrator", "type": "dialogue",
        }
        fix_indirect_speech_misattributed(self._chars(), [seg])
        self.assertEqual(seg["type"], "dialogue")
        self.assertEqual(seg["character_id"], "narrator")

    def test_fala_curta_sem_sujeito_nao_e_convertida(self):
        seg = {
            "text": "Ainda nem disse que ia.",
            "character_id": "brian", "type": "dialogue",
        }
        fix_indirect_speech_misattributed(self._chars(), [seg])
        self.assertEqual(seg["type"], "dialogue")
        self.assertEqual(seg["character_id"], "brian")

    def test_discurso_indireto_com_personagem_muda_tipo_e_voz_juntos(self):
        seg = {
            "text": "Mitch ouviu notícias sobre um cervo branco. E disse que existe uma foto...",
            "character_id": "mitch", "type": "dialogue",
        }
        fix_indirect_speech_misattributed(self._chars(), [seg])
        self.assertEqual(seg["type"], "narration")
        self.assertEqual(seg["character_id"], "narrator")
        self.assertFalse(
            seg["type"] == "dialogue" and seg["character_id"] == "narrator"
        )

    def test_primeira_pessoa_nao_guarda_me_nem_nos(self):
        segments = [
            {"text": "Ela disse que me telefonou.",
             "character_id": "brian", "type": "dialogue"},
            {"text": "Ela disse que nos viu no parque.",
             "character_id": "brian", "type": "dialogue"},
        ]
        fix_indirect_speech_misattributed(self._chars(), segments)
        self.assertEqual([s["type"] for s in segments], ["dialogue", "dialogue"])
        self.assertEqual([s["character_id"] for s in segments], ["brian", "brian"])

    def test_livro_primeira_pessoa_com_pronome_e_corrigido(self):
        segments = [
            {"text": "Eu acordei e vesti o fato espacial.",
             "character_id": "mickey7", "type": "narration"}
            for _ in range(12)
        ] + [{
            "text": "Eu admiti que não consegui abrir a porta.",
            "character_id": "mickey7", "type": "dialogue",
        }]
        fix_indirect_speech_misattributed(self._chars(), segments)
        self.assertEqual(segments[-1]["type"], "narration")
        self.assertEqual(segments[-1]["character_id"], "mickey7")

    def test_tag_pura_com_que_relativo_nao_e_narracao(self):
        seg = {
            "text": "disse ela à mulher que atendeu o telefone.",
            "character_id": "narrator", "type": "dialogue_tag",
        }
        fix_indirect_speech_misattributed(self._chars(), [seg])
        self.assertEqual(seg["type"], "dialogue_tag")
        self.assertEqual(seg["character_id"], "narrator")

    def test_reconciliacao_preserva_narracao_indireta(self):
        text = (
            "— George disse a Johnny que ele e Nancy deveriam correr de volta "
            "para a praia e esperar por ele. — Dave disse. — Disse para "
            "assegurarem que ninguém chegasse perto."
        )
        segments = [
            {"text": "George disse a Johnny que ele e Nancy deveriam correr de volta para a praia e esperar por ele.",
             "character_id": "narrator", "type": "narration"},
            {"text": "Dave disse.",
             "character_id": "narrator", "type": "dialogue_tag"},
            {"text": "Disse para assegurarem que ninguém chegasse perto.",
             "character_id": "dave_bowie", "type": "dialogue"},
        ]
        attribute_dialogue(segments, text, self._chars())
        self.assertEqual(segments[0]["type"], "narration")
        self.assertEqual(segments[0]["character_id"], "narrator")

    def test_reconciliacao_corrige_fala_direta_marcada_como_narracao(self):
        text = "— Casey disse que vocês dois se envolveram em um acidente. — disse ela."
        segments = [{
            "text": "Casey disse que vocês dois se envolveram em um acidente.",
            "character_id": "narrator", "type": "narration",
        }]
        attribute_dialogue(segments, text, self._chars())
        self.assertEqual(segments[0]["type"], "dialogue")

    def test_reconciliacao_corrige_fala_direta_ele_disse_que(self):
        text = "— Ele disse que o Arlo voltou — repetiu Casey, indo em direção à porta."
        segments = [{
            "text": "Ele disse que o Arlo voltou",
            "character_id": "narrator", "type": "narration",
        }]
        attribute_dialogue(segments, text, self._chars())
        self.assertEqual(segments[0]["type"], "dialogue")
        self.assertEqual(segments[0]["character_id"], "casey")


if __name__ == "__main__":
    unittest.main()
