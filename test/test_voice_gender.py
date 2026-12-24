# test/test_voice_gender.py
# ─── Género da voz: do nome/ID até ao prompt do motor ────────────────────────
#
# Caso real: a Monica (descrição "Voz neutra, português de Portugal, tom
# neutro.") saiu com voz masculina. A causa não era a descrição estar errada —
# "neutra" é o TOM (entrega sem expressão), não o género — mas o facto de os
# motores só distinguirem female/male e caírem no masculino quando a descrição
# não diz nada. Estes testes fixam a cadeia completa:
#
#   nome/ID + campo `gender` + descrição  ->  descrição com género  ->  motor
#
# E garantem que "neutra" (tom) e o género são coisas separadas.

import asyncio
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from core import ollama_analyzer as oa  # noqa: E402
from core.voice_profile import (  # noqa: E402
    FEMININE,
    MASCULINE,
    NEUTRAL,
    character_gender,
    described_gender,
    infer_gender_from_name,
    is_narrator_id,
    narrator_entry,
    narrator_gender,
    normalize_character_voices,
    normalize_gender_field,
    standardize_voice_description,
)
from tts.engine import TTSEngine  # noqa: E402
from tts.kokoro_engine import KokoroEngine  # noqa: E402
from tts.xtts_engine import XTTSEngine  # noqa: E402

NEUTRA = "Voz neutra, português de Portugal, tom neutro."


class TestGeneroNaDescricao(unittest.TestCase):
    def test_neutra_e_tom_e_nao_genero(self):
        self.assertEqual(described_gender(NEUTRA), NEUTRAL)
        self.assertEqual(described_gender("Voz feminina, tom neutro."), FEMININE)
        self.assertEqual(described_gender("Voz de homem idoso."), MASCULINE)

    def test_primeira_mencao_e_a_do_timbre(self):
        self.assertEqual(
            described_gender("Voz masculina, suave como a de uma mulher."),
            MASCULINE,
        )

    def test_tom_neutro_nao_apaga_genero_explicito(self):
        desc = standardize_voice_description("Voz feminina, tom neutro.", cid="monica")
        self.assertIn("feminina", desc)
        self.assertIn("tom neutro", desc)


class TestCampoGenero(unittest.TestCase):
    def test_aceita_as_formas_do_modelo(self):
        for raw in ("F", "f", "feminino", "Female", " mulher "):
            self.assertEqual(normalize_gender_field(raw), FEMININE, raw)
        for raw in ("M", "masculino", "male", "homem"):
            self.assertEqual(normalize_gender_field(raw), MASCULINE, raw)
        for raw in ("", None, "desconhecido", "unknown", "n/a"):
            self.assertEqual(normalize_gender_field(raw), NEUTRAL, raw)

    def test_prioridade_descricao_campo_nome(self):
        cdata = {"name": "Monica", "description": NEUTRA}
        # Só o nome diz o género: resolve na mesma.
        self.assertEqual(character_gender(cdata, "monica"), FEMININE)
        # A descrição cala-se: vale o campo do elenco.
        cdata["description"] = "Voz grave."
        cdata["gender"] = "masculino"
        self.assertEqual(character_gender(cdata, "monica"), MASCULINE)
        # A descrição explícita volta a mandar (é o que o utilizador edita).
        cdata["description"] = "Voz feminina, grave."
        self.assertEqual(character_gender(cdata, "monica"), FEMININE)


class TestInferenciaDoNome(unittest.TestCase):
    def test_nomes_conhecidos(self):
        self.assertEqual(infer_gender_from_name("Monica"), FEMININE)
        self.assertEqual(infer_gender_from_name("Mónica"), FEMININE)
        self.assertEqual(infer_gender_from_name("Mônica"), FEMININE)
        self.assertEqual(infer_gender_from_name("Tanner Hughes"), MASCULINE)
        self.assertEqual(infer_gender_from_name("Audrey"), FEMININE)

    def test_terminacao_para_nomes_fora_da_lista(self):
        # Nomes que a lista não tem: -a é feminino, -o é masculino.
        self.assertEqual(infer_gender_from_name("Rosalina"), FEMININE)
        self.assertEqual(infer_gender_from_name("Osvaldo"), MASCULINE)

    def test_masculino_nao_reescreve_descricao_neutra(self):
        # O masculino já é a voz de recurso do motor: reescrever a descrição
        # invalidaria o cache de áudio sem mudar a voz. O género fica no elenco.
        desc = standardize_voice_description(
            NEUTRA, name="Tanner Hughes", cid="tanner_hughes")
        self.assertEqual(desc, NEUTRA)

    def test_sem_pista_nao_inventa(self):
        self.assertEqual(infer_gender_from_name("Casey"), NEUTRAL)
        # Papéis sem género definido (uma criança pode ser menino ou menina).
        self.assertEqual(infer_gender_from_name("crianca"), NEUTRAL)
        self.assertEqual(infer_gender_from_name("testemunha"), NEUTRAL)

    def test_papel_generico_continua_a_mandar(self):
        self.assertEqual(infer_gender_from_name("Irmão de Casey"), MASCULINE)
        self.assertEqual(infer_gender_from_name("a mulher do balcão"), FEMININE)


class TestDescricaoNormalizada(unittest.TestCase):
    def test_voz_neutra_ganha_genero_e_mantem_o_tom(self):
        desc = standardize_voice_description(NEUTRA, name="Monica", cid="monica")
        self.assertEqual(desc, f"Voz feminina, português de Portugal, tom neutro.")

    def test_campo_do_elenco_entra_quando_o_nome_nao_diz(self):
        desc = standardize_voice_description(
            NEUTRA, cid="pessoa_1", gender="feminina")
        self.assertIn("feminina", desc)
        self.assertIn("tom neutro", desc)

    def test_sem_expressao_nao_e_duplicada(self):
        desc = standardize_voice_description(
            "Voz neutra, sem expressão, português de Portugal.", cid="monica")
        self.assertIn("feminina", desc)
        self.assertIn("sem expressão", desc)
        self.assertNotIn("tom neutro", desc)

    def test_idempotente(self):
        uma = standardize_voice_description(NEUTRA, name="Monica", cid="monica")
        duas = standardize_voice_description(uma, name="Monica", cid="monica")
        self.assertEqual(uma, duas)

    def test_descricao_sem_voz_nao_e_mexida(self):
        texto = "Canino, sem fala audível, comunicação por abanar o rabo."
        self.assertEqual(standardize_voice_description(texto, cid="arlo"), texto)


class TestMotoresUsamOGenero(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def test_qwen_voicedesign_pede_mulher(self):
        engine = TTSEngine(temp_dir=self.tmp, log_fn=lambda _m: None)
        prompt, _, _, shift = engine._build_voice_prompt(
            NEUTRA, "neutral", FEMININE)
        self.assertIn("Adult Portuguese woman", prompt)
        self.assertEqual(shift, 0)

    def test_qwen_sem_genero_mantem_o_masculino_de_recurso(self):
        engine = TTSEngine(temp_dir=self.tmp, log_fn=lambda _m: None)
        prompt, _, _, _ = engine._build_voice_prompt(NEUTRA, "neutral")
        self.assertIn("Adult Portuguese man", prompt)

    def test_qwen_ancora_diz_woman(self):
        engine = TTSEngine(temp_dir=self.tmp, log_fn=lambda _m: None)
        instruct = engine._anchor_instruct(NEUTRA, "female")
        self.assertIn("A adult woman.", instruct)
        self.assertIn("Maintain the requested gender.", instruct)

    def test_kokoro_escolhe_voz_feminina(self):
        from config import settings
        engine = KokoroEngine(temp_dir=self.tmp, log_fn=lambda _m: None)
        self.assertEqual(
            engine._pick_voice("monica", NEUTRA, "", FEMININE),
            settings.KOKORO_VOICES["female"])
        self.assertEqual(engine._pick_voice("monica", NEUTRA, ""),
                         settings.KOKORO_NARRATOR_VOICE)

    def test_xtts_desloca_para_cima_com_voz_feminina(self):
        engine = XTTSEngine(temp_dir=self.tmp, log_fn=lambda _m: None)
        self.assertGreater(engine._fallback_shift("monica", NEUTRA, FEMININE), 0)
        self.assertLess(engine._fallback_shift("monica", "Voz masculina"), 0)


class TestNarradorDecidePelaAnalise(unittest.TestCase):
    """Quem conta a história decide a voz da narração (omissão: homem)."""

    def test_sem_pista_fica_homem(self):
        entrada = narrator_entry()
        self.assertEqual(entrada["gender"], MASCULINE)
        self.assertEqual(entrada["description"],
                         "Voz masculina madura, português de Portugal.")

    def test_genero_decidido_escreve_a_descricao(self):
        entrada = narrator_entry(gender="feminino")
        self.assertEqual(entrada["gender"], FEMININE)
        self.assertEqual(entrada["description"],
                         "Voz feminina madura, português de Portugal.")
        # É a descrição que decide a voz — no motor e no banco de vozes.
        self.assertEqual(character_gender(entrada, "narrator"), FEMININE)

    def test_entrada_do_narrador_atravessa_a_normalizacao_do_elenco(self):
        """Carregar a análise guardada não pode mexer no narrador.

        A descrição entra na chave do cache de áudio: se cada carregamento lhe
        acrescentasse um ponto final, a narração já gerada era deitada fora sem
        a voz ser outra.
        """
        for genero in (FEMININE, MASCULINE):
            elenco = {"narrator": narrator_entry(gender=genero)}
            antes = dict(elenco["narrator"])
            self.assertEqual(normalize_character_voices(elenco), 0, genero)
            self.assertEqual(elenco["narrator"], antes, genero)

    def test_maioria_dos_blocos_decide(self):
        self.assertEqual(narrator_gender({FEMININE: 3, MASCULINE: 1}), FEMININE)
        self.assertEqual(narrator_gender({MASCULINE: 2}), MASCULINE)

    def test_empate_e_ausencia_ficam_homem(self):
        # Um bloco a dizer homem e outro mulher não é pista: é ruído. A
        # omissão do projeto é a resposta defensável.
        self.assertEqual(narrator_gender({FEMININE: 2, MASCULINE: 2}), MASCULINE)
        self.assertEqual(narrator_gender({}), MASCULINE)
        self.assertEqual(narrator_gender(None), MASCULINE)

    def test_narradora_ja_escrita_no_painel_nao_e_contrariada(self):
        # Uma descrição que já diz o género é preservada tal e qual: é ela que
        # decide a voz, e o campo passa a concordar com ela.
        desc = "Voz feminina madura, português de Portugal"
        entrada = narrator_entry(description=desc)
        self.assertEqual(entrada["description"], desc)
        self.assertEqual(entrada["gender"], FEMININE)

    def test_id_do_narrador_num_so_dicionario(self):
        for cid in ("narrator", "narrador", "narradora", "narrador_principal"):
            self.assertTrue(is_narrator_id(cid), cid)
        for cid in ("maria", "jovem_mulher", "dr_silva"):
            self.assertFalse(is_narrator_id(cid), cid)


class _Resposta:
    """Resposta mínima que o analisador sabe ler de um `requests.post`."""

    def __init__(self, payload: object):
        self._payload = payload

    def raise_for_status(self) -> None:
        return None

    def json(self) -> dict:
        return {"response": json.dumps(self._payload, ensure_ascii=False)}


class _OllamaFalso:
    """Faz de modelo: vota o género do narrador só onde o texto dá pista.

    A pista está na concordância da 1.ª pessoa — «estava cansada» (mulher) ou
    «estava cansado» (homem) — e só conta o que vem DEPOIS de "TEXTO:": as
    próprias regras do prompt escrevem as duas formas como exemplo, e um
    `in` no prompt inteiro faria o falso votar sempre.
    """

    def __init__(self):
        self.prompts: list[str] = []
        self.resposta_narrador = "narrator"

    def post(self, url, json=None, timeout=None, **kwargs):  # noqa: A002
        prompt = str((json or {}).get("prompt") or "")
        self.prompts.append(prompt)
        if "personagens candidatas" in prompt:
            return _Resposta({"merges": []})
        excerto = prompt.split("TEXTO:", 1)[-1]
        if "cansada" in excerto:
            return _Resposta(_narrador_json("feminino", self.resposta_narrador))
        if "cansado" in excerto:
            return _Resposta(_narrador_json("masculino", self.resposta_narrador))
        return _Resposta({})


def _narrador_json(genero: str, cid: str = "narrator") -> dict:
    return {"characters": {cid: {
        "name": "Narrador", "type": "narrator", "gender": genero,
        "description": "Voz neutra",
    }}}


class TestNarradorNaFase1(unittest.TestCase):
    """A Fase 1 decide quem conta: votos por bloco, omissão homem.

    O modelo lê o livro em blocos de 4000 caracteres (mínimo do pipeline).
    Aqui monta-se o livro bloco a bloco, para controlar onde entra a pista de
    género — e o resto da narração fica neutra, como num livro sem pistas.
    """

    CHUNK = 4000
    _FRASE = "O comboio parou na estação e ninguém desceu. "

    def setUp(self):
        self.ollama = _OllamaFalso()
        patcher = mock.patch.object(oa.requests, "post", self.ollama.post)
        patcher.start()
        self.addCleanup(patcher.stop)

    def _bloco(self, marca: str) -> str:
        """Um bloco de leitura, com a evidência à cabeça (longe da fronteira)."""
        return (marca + ". " + self._FRASE * 200)[:self.CHUNK]

    def _descobrir(self, texto: str) -> dict:
        return asyncio.run(oa.discover_characters(
            "http://ollama-de-teste", "modelo-de-teste", texto,
            user_settings={"phase1_chunk_size": self.CHUNK},
        ))

    def test_maioria_dos_blocos_poe_narradora(self):
        texto = (self._bloco("Naquela manhã estava cansada")
                 + self._bloco("Também eu estava cansada")
                 + self._bloco("A tarde caiu devagar"))

        personagens = self._descobrir(texto)

        self.assertEqual(personagens["narrator"]["gender"], FEMININE)
        self.assertEqual(personagens["narrator"]["description"],
                         "Voz feminina madura, português de Portugal.")

    def test_maioria_dos_blocos_poe_narrador(self):
        texto = (self._bloco("Naquela manhã estava cansado")
                 + self._bloco("Também eu estava cansado")
                 + self._bloco("A tarde caiu devagar"))

        personagens = self._descobrir(texto)

        self.assertEqual(personagens["narrator"]["gender"], MASCULINE)

    def test_livro_sem_pista_fica_com_o_narrador_homem(self):
        texto = (self._bloco("A tarde caiu devagar")
                 + self._bloco("O comboio seguiu para norte")
                 + self._bloco("Ninguém falou durante a viagem"))

        personagens = self._descobrir(texto)

        self.assertEqual(personagens["narrator"]["gender"], MASCULINE)
        self.assertEqual(personagens["narrator"]["description"],
                         "Voz masculina madura, português de Portugal.")
        self.assertEqual(personagens["narrator"]["type"], "narrator")

    def test_um_bloco_de_cada_lado_e_empate_e_fica_homem(self):
        texto = (self._bloco("Naquela manhã estava cansada")
                 + self._bloco("Naquela manhã estava cansado")
                 + self._bloco("A tarde caiu devagar"))

        personagens = self._descobrir(texto)

        self.assertEqual(personagens["narrator"]["gender"], MASCULINE)

    def test_id_narradora_tambem_e_o_narrador_e_nao_uma_personagem(self):
        """O modelo às vezes responde "narradora" — e isso é o mesmo papel.

        Sem esta tradução, a "narradora" entrava no elenco como personagem
        nova (com voz própria) e o livro ficava sem narradora nenhuma.
        """
        self.ollama.resposta_narrador = "narradora"
        texto = self._bloco("Naquela manhã estava cansada")

        personagens = self._descobrir(texto)

        self.assertNotIn("narradora", personagens)
        self.assertEqual(personagens["narrator"]["gender"], FEMININE)

    def test_o_prompt_pede_o_genero_do_narrador_e_nao_o_esconde(self):
        texto = self._bloco("Naquela manhã estava cansada")

        self._descobrir(texto)

        prompt = self.ollama.prompts[0]
        self.assertIn("NARRADOR — GÉNERO", prompt)
        # O narrador não pode aparecer na lista de "já identificadas": a lista
        # manda não repetir o que lá está, e ele é a única entrada de que
        # interessa o género.
        conhecidas = prompt.split("PERSONAGENS JÁ IDENTIFICADAS", 1)[1]
        self.assertNotIn("narrator", conhecidas.split("REGRAS:", 1)[0])


if __name__ == "__main__":
    unittest.main()
