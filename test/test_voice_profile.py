# test/test_voice_profile.py
# ─── Descrições de voz: PT-PT, sem frases ocas e sem o nome entre parênteses ──
#
# Regras pedidas pelo utilizador (casos reais da análise de "Contando Milagres"):
#
# 1. Todas as personagens falam português de Portugal; só uma personagem
#    explicitamente brasileira mantém o sotaque do Brasil.
# 2. "sotaque não especificado" (e "sotaque neutro" / "sotaque americano
#    padrão") é uma perda de tempo — passa a "português de Portugal".
# 3. O nome entre parênteses não é característica de voz:
#    "Voz neutra, português de Portugal, tom neutro. (Jovem Boné)".

import unittest

from core.voice_profile import (
    BR_ACCENT, PT_ACCENT, fallback_voice_description, infer_gender_from_name,
    is_generic_voice_fallback, normalize_character_voices,
    prefer_voice_description, standardize_voice_description,
)


class TestParentesisComNome(unittest.TestCase):
    def test_remove_nome_entre_parenteses(self):
        desc = standardize_voice_description(
            "Voz neutra, português de Portugal, tom neutro. (Jovem Boné)",
            name="Jovem Boné", cid="jovem_bone",
        )
        self.assertNotIn("(", desc)
        self.assertNotIn("Jovem Boné", desc)
        self.assertNotIn("jovem_bone", desc)

    def test_remove_nome_trocado_pelo_modelo(self):
        # Caso real: o modelo deu a `vince_thomas` o nome de outra pessoa.
        desc = standardize_voice_description(
            "Voz masculina, tom calmo. (Jovem Mulher Cabelos Loiros)",
            name="Jovem Mulher Cabelos Loiros", cid="vince_thomas",
        )
        self.assertNotIn("(", desc)

    def test_guarda_parentesis_com_informacao(self):
        desc = standardize_voice_description(
            "Voz feminina, adolescente (17 anos), tom preocupado.",
            name="Casey", cid="casey",
        )
        self.assertIn("(17 anos)", desc)

    def test_guarda_parentesis_de_outra_pessoa(self):
        desc = standardize_voice_description(
            "Voz masculina, idade madura (46 anos em 1986), tom reflexivo.",
            name="Jovem Jasper", cid="jovem_jasper",
        )
        self.assertIn("(46 anos em 1986)", desc)


class TestSotaquePortugal(unittest.TestCase):
    def test_sotaque_nao_especificado_passou_a_pt_pt(self):
        desc = standardize_voice_description(
            "Voz masculina, idade madura, tom autoritário, sotaque não especificado.",
            name="Donley", cid="donley",
        )
        self.assertIn(PT_ACCENT, desc)
        self.assertNotIn("não especificado", desc.lower())

    def test_sotaque_neutro_passou_a_pt_pt(self):
        desc = standardize_voice_description(
            "Voz feminina, com tom de decepção. Sotaque neutro.",
            name="Kaitlyn Cooper", cid="kaitlyn_cooper",
        )
        self.assertIn(f"Português de Portugal.", desc)
        self.assertNotIn("neutro", desc.lower().replace("tom neutro", ""))

    def test_sotaque_americano_passou_a_pt_pt(self):
        desc = standardize_voice_description(
            "Voz masculina, tom reflexivo e melancólico, sotaque americano padrão.",
            name="Tanner Hughes", cid="tanner_hughes",
        )
        self.assertIn(PT_ACCENT, desc)
        self.assertNotIn("americano", desc)

    def test_sotaque_de_lisboa_e_preservado(self):
        desc = standardize_voice_description(
            "Voz masculina, sotaque de Lisboa, tom calmo.",
            name="Zé", cid="ze",
        )
        self.assertIn("Lisboa", desc)

    def test_personagem_brasileira_mantem_brasil(self):
        desc = standardize_voice_description(
            "Voz masculina, sotaque brasileiro, tom calmo.",
            name="Ricardo", cid="ricardo",
        )
        self.assertIn("Brasil", desc)
        self.assertNotIn(PT_ACCENT, desc)

    def test_brasileira_nao_fica_com_sotaque_a_pt_pt(self):
        desc = standardize_voice_description(
            "Voz masculina, português do Brasil, sotaque não especificado.",
            name="Ricardo", cid="ricardo",
        )
        self.assertIn(BR_ACCENT, desc)
        self.assertEqual(desc.count(BR_ACCENT), 1)

    def test_sotaque_desconhecido_nao_vira_duas_vezes(self):
        desc = standardize_voice_description(
            "Voz masculina, sotaque não especificado, voz calma, português de Portugal.",
            name="X", cid="x",
        )
        self.assertEqual(desc.count(PT_ACCENT), 1)

    def test_acrescenta_pt_pt_quando_falta(self):
        desc = standardize_voice_description(
            "Voz feminina, jovem/adulta, tagarela, tom musical.",
            name="Deborah", cid="deborah",
        )
        self.assertIn(PT_ACCENT.lower(), desc.lower())

    def test_sem_voz_nao_acrescenta_sotaque(self):
        desc = standardize_voice_description(
            "Canino, sem fala audível, comunicação por abanar o rabo.",
            name="Arlo", cid="arlo",
        )
        self.assertNotIn(PT_ACCENT, desc)


class TestFrasesOcas(unittest.TestCase):
    def test_tom_nao_especificado_vira_tom_neutro(self):
        desc = standardize_voice_description(
            "Voz feminina, adulta, tom não especificado, sotaque não especificado.",
            name="Evelyn", cid="evelyn",
        )
        self.assertIn("tom neutro", desc)
        self.assertNotIn("não especificado", desc.lower())

    def test_idade_nao_especificada_desaparece(self):
        desc = standardize_voice_description(
            "Menino, idade não especificada, tom curioso e assertivo, sotaque não especificado.",
            name="Mitch", cid="mitch",
        )
        self.assertNotIn("idade não especificada", desc.lower())
        self.assertIn("tom curioso e assertivo", desc)

    def test_maiuscula_inicial_e_pontuacao(self):
        desc = standardize_voice_description(
            "voz masculina, idade jovem-adulta, tom impaciente, sotaque não especificado",
            name="Josh Littleton", cid="josh_littleton",
        )
        self.assertTrue(desc[:1].isupper(), desc)
        self.assertTrue(desc.endswith("."), desc)

    def test_normalizacao_e_idempotente(self):
        original = ("Voz neutra, português de Portugal, tom neutro. (Jovem Boné)")
        uma = standardize_voice_description(original, name="Jovem Boné", cid="jovem_bone")
        duas = standardize_voice_description(uma, name="Jovem Boné", cid="jovem_bone")
        self.assertEqual(uma, duas)


class TestGeneroEFallback(unittest.TestCase):
    def test_genero_pelo_nome(self):
        self.assertEqual(infer_gender_from_name("Jovem Mulher Cabelos Escuros"),
                         "feminina")
        self.assertEqual(infer_gender_from_name("Homem do Chapéu"), "masculina")
        self.assertEqual(infer_gender_from_name("Jacqueline Garell"),
                         "feminina")
        # Sem pista nenhuma continua a não se inventar género.
        self.assertEqual(infer_gender_from_name("Garell"), "neutra")

    def test_genero_nao_confunde_irmao_com_irma(self):
        self.assertEqual(infer_gender_from_name("Irmão de Casey"), "masculina")

    def test_fallback_sem_nome_entre_parenteses(self):
        desc = fallback_voice_description("Jovem Mulher Cabelos Loiros",
                                          "jovem_mulher_cabelos_loiros")
        self.assertEqual(desc, f"Voz feminina, {PT_ACCENT}, tom neutro.")
        self.assertNotIn("(", desc)

    def test_fallback_prefere_id_estavel_quando_o_nome_discorda(self):
        # `vince_thomas` chegou a vir com o nome de outra pessoa.
        desc = fallback_voice_description(
            "Jovem Mulher Cabelos Loiros", "vince_thomas")
        self.assertNotIn("feminina", desc)
        self.assertIn("neutra", desc)

    def test_fallback_vazio_usa_o_id(self):
        desc = standardize_voice_description("", name="Molly Edwards", cid="molly_edwards")
        self.assertIn(PT_ACCENT, desc)
        self.assertIn("Voz", desc)

    def test_fallback_neutro_ganha_genero_inferivel(self):
        desc = standardize_voice_description(
            "Voz neutra, português de Portugal, tom neutro.",
            name="Jovem Mulher Cabelos Escuros",
            cid="jovem_mulher_cabelos_escuros",
        )
        self.assertIn("feminina", desc)

    def test_generico_reconhecido(self):
        self.assertTrue(is_generic_voice_fallback(
            "Voz neutra, português de Portugal, tom neutro."))
        self.assertFalse(is_generic_voice_fallback(
            "Voz feminina, idade madura, tom gentil, português de Portugal."))


class TestPreferenciaAoFundir(unittest.TestCase):
    def test_descricao_real_ganha_ao_generico(self):
        generico = "Voz neutra, português de Portugal, tom neutro."
        real = "Voz feminina, idade madura, tom gentil e paciente, português de Portugal."
        self.assertEqual(prefer_voice_description(generico, real), real)
        self.assertEqual(prefer_voice_description(real, generico), real)

    def test_mais_longa_ganha_entre_duas_reais(self):
        curta = "Voz feminina, jovem, português de Portugal."
        longa = ("Voz feminina, idade madura, tom gentil e paciente, "
                 "sotaque lisboeta, português de Portugal.")
        self.assertEqual(prefer_voice_description(curta, longa), longa)

    def test_vazio_nao_apaga_descricao(self):
        real = "Voz masculina, tom calmo, português de Portugal."
        self.assertEqual(prefer_voice_description("", real), real)
        self.assertEqual(prefer_voice_description(real, ""), real)


class TestElenco(unittest.TestCase):
    def test_normaliza_elenco_e_conta_alteracoes(self):
        characters = {
            "narrator": {"name": "Narrador", "type": "narrator",
                         "description": "Voz masculina madura, português de Portugal."},
            "jovem_bone": {"name": "Jovem Boné",
                           "description": "Voz neutra, português de Portugal, tom neutro. (Jovem Boné)"},
            "donley": {"name": "Charlie Donley",
                       "description": "Voz masculina, tom autoritário, sotaque não especificado."},
            "ricardo": {"name": "Ricardo",
                        "description": "Voz masculina, sotaque brasileiro, tom calmo."},
            "arlo": {"name": "Arlo",
                     "description": "Canino, sem fala audível, comunicação por abanar o rabo."},
        }
        changed = normalize_character_voices(characters)
        # As cinco entradas mudam: quatro descrições/géneros e o Arlo, que não
        # fala mas fica na mesma com o género de recurso.
        self.assertEqual(changed, 5)
        self.assertNotIn("(", characters["jovem_bone"]["description"])
        self.assertIn(PT_ACCENT, characters["donley"]["description"])
        self.assertIn("Brasil", characters["ricardo"]["description"])
        self.assertEqual(characters["narrator"]["gender"], "masculina")
        self.assertEqual(characters["arlo"]["gender"], "masculina")
        self.assertEqual(
            characters["arlo"]["description"],
            "Canino, sem fala audível, comunicação por abanar o rabo.",
        )

    def test_elenco_ja_normalizado_nao_muda(self):
        characters = {
            "narrator": {"description": "Voz masculina madura, português de Portugal.",
                         "gender": "masculina"},
            "casey": {"name": "Casey", "gender": "feminina",
                      "description": "Voz feminina, adolescente (17 anos), tom preocupado, português de Portugal."},
        }
        self.assertEqual(normalize_character_voices(characters), 0)

    def test_genero_do_nome_corrige_descricao_neutra(self):
        # Caso real: Monica com "Voz neutra, português de Portugal, tom neutro."
        # gerava uma voz masculina. "Neutra" é o TOM (sem expressão); o género
        # vem do nome e passa a estar escrito na descrição e no elenco.
        characters = {
            "monica": {"name": "Monica",
                       "description": "Voz neutra, português de Portugal, tom neutro."},
        }
        self.assertEqual(normalize_character_voices(characters), 1)
        desc = characters["monica"]["description"]
        self.assertIn("feminina", desc)
        self.assertIn("tom neutro", desc)          # o tom não se perde
        self.assertEqual(characters["monica"]["gender"], "feminina")

    def test_todas_as_personagens_ficam_com_genero(self):
        # Sem pista nenhuma, o campo não pode ficar vazio: vale o masculino
        # de recurso que os motores já usam.
        characters = {
            "jovem_motorista_tatuado": {
                "name": "Jovem Motorista Tatuado",
                "description": "Jovem, idade adolescente, tom raivoso e exigente, português de Portugal.",
            },
            "pessoa_1": {
                "name": "Pessoa 1",
                "description": "Voz neutra, português de Portugal, tom neutro.",
            },
        }
        normalize_character_voices(characters)
        self.assertEqual(characters["jovem_motorista_tatuado"]["gender"], "masculina")
        self.assertEqual(characters["pessoa_1"]["gender"], "masculina")


if __name__ == "__main__":
    unittest.main()
