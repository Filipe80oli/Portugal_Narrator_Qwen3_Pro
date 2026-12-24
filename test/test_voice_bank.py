# test/test_voice_bank.py
# ─── Banco de vozes PT-PT: escolha de voz e âncora clonada do banco ───────────
#
# O banco resolve o problema que o utilizador mediu: com uma única referência de
# sotaque, todas as personagens eram a mesma voz deslocada em pitch (todas as
# masculinas a 120 Hz, todas as femininas a 163 Hz). Com o banco, cada
# personagem recebe uma gravação própria — escolhida pela descrição (género e
# idade), sem repetir vozes dentro do mesmo elenco, e sempre com a mesma voz
# para o mesmo ID (o cache do áudio depende disso).

import asyncio
import json
import tempfile
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np
import soundfile as sf

import tts.engine as engine_mod
from config import settings
from core.voice_profile import narrator_entry
from tts import voice_bank
from tts.engine import TTSEngine, anchor_description_hash, anchor_name_hash


def _wav(path: Path, seconds: float = 1.0, freq: float = 180.0) -> None:
    sr = 24000
    t = np.linspace(0, seconds, int(sr * seconds), endpoint=False)
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), (0.2 * np.sin(2 * np.pi * freq * t)).astype("float32"),
             sr)


def _entrada(banco: Path, categoria: str, indice: int, genero: str = "m",
             idade: int = 40, texto: str = "", f0: float = 120.0) -> dict:
    voz_id = f"teste_{categoria}_{indice}"
    caminho = banco / categoria / f"{voz_id}.wav"
    _wav(caminho)
    return {
        "id": voz_id,
        "categoria": categoria,
        "genero": genero,
        "idade": idade,
        "wav": f"{categoria}/{voz_id}.wav",
        "texto": texto or f"Texto de referência da voz {voz_id}.",
        "fonte": "teste",
        "duracao_s": 1.0,
        "f0_hz": f0,
    }


def _escrever_banco(banco: Path, vozes: list[dict]) -> None:
    banco.mkdir(parents=True, exist_ok=True)
    (banco / "indice.json").write_text(
        json.dumps({"versao": 1, "vozes": vozes}, ensure_ascii=False),
        encoding="utf-8",
    )
    voice_bank.vozes(forcar=True)


class _BancoBase(unittest.TestCase):
    """Banco temporário: cada teste traz o seu e apaga o cache do módulo."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.banco = Path(self.tmp.name) / "banco"
        patcher = mock.patch.object(settings, "VOICE_BANK_DIR", self.banco)
        patcher.start()
        self.addCleanup(patcher.stop)
        activo = mock.patch.object(settings, "VOICE_BANK_ENABLED", True)
        activo.start()
        self.addCleanup(activo.stop)
        self.addCleanup(voice_bank.vozes, True)

    def criar(self, vozes: list[dict]) -> list[dict]:
        _escrever_banco(self.banco, vozes)
        return vozes


class TestCategorias(unittest.TestCase):
    def test_faixas_de_idade(self):
        self.assertEqual(voice_bank.categoria_base("f", 8), "crianca_f")
        self.assertEqual(voice_bank.categoria_base("m", 12), "crianca_m")
        self.assertEqual(voice_bank.categoria_base("f", 13), "jovem_f")
        self.assertEqual(voice_bank.categoria_base("m", 24), "jovem_m")
        self.assertEqual(voice_bank.categoria_base("f", 25), "adulto_f")
        self.assertEqual(voice_bank.categoria_base("m", 59), "adulto_m")
        self.assertEqual(voice_bank.categoria_base("f", 60), "idoso_f")
        self.assertEqual(voice_bank.categoria_base("m", 92), "idoso_m")

    def test_sem_idade_fica_adulto(self):
        self.assertEqual(voice_bank.categoria_base("f", None), "adulto_f")
        self.assertEqual(voice_bank.categoria_base("", None), "adulto_m")

    def test_idade_da_descricao(self):
        self.assertEqual(voice_bank.idade_da_descricao("Voz feminina, 17 anos."), 17)
        self.assertEqual(voice_bank.idade_da_descricao("Voz masculina idosa (72 anos)"), 72)
        self.assertEqual(voice_bank.idade_da_descricao("a 9-year-old child"), 9)
        self.assertIsNone(voice_bank.idade_da_descricao("Voz neutra"))

    def test_palavras_de_idade_na_descricao(self):
        self.assertEqual(voice_bank.idade_da_descricao("Voz de homem jovem"), 20)
        self.assertEqual(
            voice_bank.idade_da_descricao("Voz de mulher idosa e satisfeita"), 70)
        self.assertEqual(voice_bank.idade_da_descricao("Voz de um velho viúvo"), 70)
        self.assertEqual(voice_bank.idade_da_descricao("Voz masculina, criança"), 8)
        self.assertEqual(voice_bank.idade_da_descricao("Voz feminina, adolescente"), 16)
        self.assertEqual(voice_bank.idade_da_descricao("Voz de menina"), 8)
        # «menina ou mulher jovem»: «jovem» manda sobre «menina».
        self.assertEqual(
            voice_bank.idade_da_descricao("Voz de menina ou mulher jovem"), 20)
        self.assertIsNone(voice_bank.idade_da_descricao("Voz de mulher madura"))

    def test_idade_em_anos_manda_sobre_palavra(self):
        self.assertEqual(
            voice_bank.idade_da_descricao("Voz feminina, 72 anos, idosa"), 72)
        self.assertEqual(
            voice_bank.idade_da_descricao("Voz masculina de 40 anos, jovem"), 40)
        self.assertEqual(
            voice_bank.idade_da_descricao("Voz feminina, 15 anos, criança"), 15)
        self.assertEqual(
            voice_bank.categoria_preferida("marta", "Voz feminina, 45 anos, idosa"),
            "adulto_f",
        )

    def test_categoria_pedida_por_palavra_de_idade(self):
        self.assertEqual(
            voice_bank.categoria_preferida(
                "velha", "Voz de mulher idosa e satisfeita."),
            "idoso_f",
        )
        self.assertEqual(
            voice_bank.categoria_preferida(
                "vitor", "Voz de homem jovem, por vezes hesitante."),
            "jovem_m",
        )
        self.assertEqual(
            voice_bank.categoria_preferida("velho", "Voz de um velho viúvo"),
            "idoso_m",
        )
        self.assertEqual(
            voice_bank.categoria_preferida("joaquina", "Voz de menina ou mulher jovem"),
            "jovem_f",
        )
        self.assertEqual(
            voice_bank.categoria_preferida("ines", "Voz feminina, criança"),
            "crianca_f",
        )

    def test_categoria_pedida_pela_descricao(self):
        self.assertEqual(
            voice_bank.categoria_preferida(
                "monica", "Voz feminina, idosa (70 anos), português de Portugal."),
            "idoso_f",
        )
        self.assertEqual(
            voice_bank.categoria_preferida("tanner", "Voz masculina, 16 anos"),
            "jovem_m",
        )
        # Sem idade, a descrição só decide o género.
        self.assertEqual(
            voice_bank.categoria_preferida("ana", "Voz feminina, tom neutro"),
            "adulto_f",
        )

    def test_narrador_tem_categoria_propria(self):
        self.assertEqual(voice_bank.categoria_preferida("narrator", ""), "narrador")
        self.assertEqual(voice_bank.categoria_preferida("narrador", ""), "narrador")

    def test_o_genero_da_descricao_manda_sobre_o_campo(self):
        self.assertEqual(
            voice_bank.categoria_preferida(
                "x", "Voz feminina, adulta", genero="masculina"),
            "adulto_f",
        )
        # Sem pista na descrição, vale o campo do elenco.
        self.assertEqual(
            voice_bank.categoria_preferida("x", "Voz neutra", genero="feminina"),
            "adulto_f",
        )

    def test_cadeia_nunca_troca_de_genero(self):
        self.assertEqual(voice_bank.cadeia("crianca_f"),
                         ("crianca_f", "jovem_f", "adulto_f"))
        self.assertEqual(voice_bank.cadeia("idoso_m"), ("idoso_m", "adulto_m"))
        self.assertNotIn("adulto_f", voice_bank.cadeia("adulto_m"))

    def test_menino_abaixo_dos_dez_pede_voz_de_menina(self):
        """Decisão do banco: até aos 10 anos, menino e menina soam à mesma coisa.

        As vozes de menino do banco são de rapazes de 10-12 anos (a voz já
        mudou), pelo que um menino de 6 anos é servido pelas vozes de menina —
        mas a cadeia a seguir é a masculina: sem vozes de menina, ele não pode
        acabar com uma voz de mulher.
        """
        self.assertEqual(
            voice_bank.categorias_pedidas("tomas", "Voz masculina, 6 anos"),
            ("crianca_f", "crianca_m", "jovem_m", "adulto_m"),
        )
        # Aos 10 anos a voz já mudou: volta a preferir as vozes de menino.
        self.assertEqual(
            voice_bank.categorias_pedidas("tomas", "Voz masculina, 10 anos"),
            ("crianca_m", "jovem_m", "adulto_m"),
        )
        # «criança» já conta como idade (8 anos): um menino de 8 anos é
        # servido primeiro pelas vozes de menina, tal como «6 anos».
        self.assertEqual(
            voice_bank.categorias_pedidas("tomas", "Voz masculina, criança"),
            ("crianca_f", "crianca_m", "jovem_m", "adulto_m"),
        )
        # Sem idade em anos nem palavra de idade: só o género (adulto).
        self.assertEqual(
            voice_bank.categorias_pedidas("tomas", "Voz masculina, tom neutro"),
            ("adulto_m", "jovem_m", "idoso_m"),
        )

    def test_menina_pede_sempre_as_vozes_de_menina(self):
        self.assertEqual(
            voice_bank.categorias_pedidas("rita", "Voz feminina, 8 anos"),
            ("crianca_f", "jovem_f", "adulto_f"),
        )


class TestBancoRealIdosoF(unittest.TestCase):
    """Confirma no índice real do projeto que a Velha caquetica não recebe as
    três gravações idoso_f desativadas (F0 115–126 Hz, zona masculina)."""

    DESATIVADAS = {
        "pt_pt_mulheres_idosas_03_dona_adelaide",
        "pt_pt_mulheres_idosas_04_senhora_zulmira",
        "pt_pt_mulheres_idosas_05_avo_branca",
    }

    def setUp(self):
        self.banco = Path(getattr(settings, "VOICES_DIR")) / "banco_de_vozes"
        if not (self.banco / "indice.json").is_file():
            self.skipTest("banco de vozes real não encontrado")
        patcher = mock.patch.object(settings, "VOICE_BANK_DIR", self.banco)
        patcher.start()
        self.addCleanup(patcher.stop)
        ativo = mock.patch.object(settings, "VOICE_BANK_ENABLED", True)
        ativo.start()
        self.addCleanup(ativo.stop)
        self.addCleanup(voice_bank.vozes, True)

    def test_velha_caquetica_nao_recebe_as_vozes_desativadas(self):
        ids = {v["id"] for v in voice_bank.vozes(forcar=True)}
        self.assertFalse(self.DESATIVADAS & ids)
        escolhida = voice_bank.escolher(
            "velha_caquetica",
            "Voz de mulher idosa e satisfeita. Português de Portugal.",
            "feminina",
        )
        self.assertIsNotNone(escolhida)
        self.assertEqual(escolhida["categoria"], "idoso_f")
        self.assertNotIn(escolhida["id"], self.DESATIVADAS)
        # Qualquer idoso_f ativa serve (catálogo Gemini ou FalAR-TTS).
        ativas_idoso_f = {
            v["id"] for v in voice_bank.vozes(forcar=True)
            if v.get("categoria") == "idoso_f"
        }
        self.assertIn(escolhida["id"], ativas_idoso_f)


class TestFaixaDeF0DoBanco(_BancoBase):
    """Uma voz catalogada na faixa errada não pode ser oferecida.

    No banco real, 41 de 143 gravações estão na categoria errada — a pasta das
    «mulheres idosas» mede 112-126 Hz, ou seja, são vozes de homem. Oferecê-las
    punha uma mulher do elenco a soar a homem, apesar de a categoria dizer o
    contrário.
    """

    def test_voz_na_faixa_errada_e_postergada(self):
        self.criar([
            _entrada(self.banco, "idoso_f", 0, "f", 78, f0=117.0),
            _entrada(self.banco, "adulto_f", 0, "f", 45, f0=190.0),
        ])
        escolhida = voice_bank.escolher(
            "avo", "Voz feminina, idosa (78 anos)", "feminina", 78,
        )
        self.assertEqual(escolhida["id"], "teste_adulto_f_0")

    def test_categoria_sem_nenhuma_voz_plausivel_continua_a_servir(self):
        self.criar([_entrada(self.banco, "idoso_f", 0, "f", 78, f0=117.0)])
        escolhida = voice_bank.escolher(
            "avo", "Voz feminina, idosa (78 anos)", "feminina", 78,
        )
        self.assertEqual(escolhida["id"], "teste_idoso_f_0")

    def test_voz_sem_f0_medido_continua_valida(self):
        entrada = _entrada(self.banco, "adulto_f", 0, "f", 45)
        entrada.pop("f0_hz")
        self.criar([entrada])
        escolhida = voice_bank.escolher("ana", "Voz feminina, adulta")
        self.assertEqual(escolhida["id"], "teste_adulto_f_0")
        self.assertTrue(voice_bank.f0_plausivel(entrada))

    def test_faixa_da_categoria_e_a_do_genero_e_idade(self):
        self.assertFalse(voice_bank.f0_plausivel(
            {"categoria": "adulto_f", "f0_hz": 135.5}
        ))
        self.assertTrue(voice_bank.f0_plausivel(
            {"categoria": "adulto_f", "f0_hz": 190.0}
        ))
        self.assertTrue(voice_bank.f0_plausivel(
            {"categoria": "adulto_m", "f0_hz": 90.0}
        ))


class TestEscolha(_BancoBase):
    def test_sem_banco_nao_ha_voz(self):
        self.assertIsNone(voice_bank.escolher("ana", "Voz feminina"))

    def test_voz_marcada_como_nao_utilizavel_nunca_e_escolhida(self):
        """As três idoso_f com F0 masculina (115–126 Hz) ficam de fora."""
        ruins = []
        for i, (idade, f0) in enumerate([(72, 126.0), (75, 116.0), (80, 118.0)], 3):
            v = _entrada(self.banco, "idoso_f", i, "f", idade, f0=f0)
            v["utilizavel"] = False
            v["motivo_desutilizacao"] = "F0 em zona masculina"
            ruins.append(v)
        boas = [
            _entrada(self.banco, "idoso_f", 0, "f", 78, f0=234.5),
            _entrada(self.banco, "idoso_f", 1, "f", 82, f0=197.8),
        ]
        adulta = _entrada(self.banco, "adulto_f", 0, "f", 50)
        self.criar(ruins + boas + [adulta])

        ids_ruins = {v["id"] for v in ruins}
        ids_boas = {v["id"] for v in boas}
        desc = "Voz de mulher idosa e satisfeita. Português de Portugal."

        # `vozes()` esconde as desativadas; não são encontradas pelo id.
        self.assertFalse(ids_ruins & {v["id"] for v in voice_bank.vozes(forcar=True)})
        for vid in ids_ruins:
            self.assertIsNone(voice_bank.entrada_por_id(vid))

        # A Velha caquetica só pode receber uma das duas vozes plausíveis.
        escolhida = voice_bank.escolher("velha_caquetica", desc, "feminina")
        self.assertIn(escolhida["id"], ids_boas)
        # Mesmo com as duas boas em uso, repete uma boa; nunca cai nas más.
        repetida = voice_bank.escolher(
            "velha_caquetica", desc, "feminina",
            em_uso=[v["id"] for v in boas])
        self.assertIn(repetida["id"], ids_boas)
        # Uma voz guardada apontada para uma desativada é substituída.
        guardada = voice_bank.escolher(
            "velha_caquetica", desc, "feminina", voz_guardada=sorted(ids_ruins)[0])
        self.assertIn(guardada["id"], ids_boas)

    def test_so_com_idoso_f_desativadas_cai_para_adulto_f(self):
        ruins = []
        for i, f0 in enumerate([126.0, 116.0, 118.0], 3):
            v = _entrada(self.banco, "idoso_f", i, "f", 75, f0=f0)
            v["utilizavel"] = False
            ruins.append(v)
        adulta = _entrada(self.banco, "adulto_f", 0, "f", 50)
        self.criar(ruins + [adulta])

        escolhida = voice_bank.escolher(
            "velha_caquetica", "Voz de mulher idosa e satisfeita.", "feminina")
        self.assertEqual(escolhida["id"], adulta["id"])

    def test_palavra_de_idade_escolhe_a_categoria_certa(self):
        self.criar([
            _entrada(self.banco, "adulto_f", 0, "f", 40),
            _entrada(self.banco, "idoso_f", 0, "f", 76),
            _entrada(self.banco, "jovem_m", 0, "m", 20),
            _entrada(self.banco, "adulto_m", 0, "m", 42),
        ])
        idosa = voice_bank.escolher("velha", "Voz de mulher idosa e satisfeita.")
        self.assertEqual(idosa["categoria"], "idoso_f")
        jovem = voice_bank.escolher("vitor", "Voz de homem jovem, hesitante.")
        self.assertEqual(jovem["categoria"], "jovem_m")
        # Com idade em anos, a palavra não troca a categoria.
        anos = voice_bank.escolher("marta", "Voz feminina, 45 anos, idosa")
        self.assertEqual(anos["categoria"], "adulto_f")

    def test_escolha_e_estavel_para_o_mesmo_id(self):
        self.criar([_entrada(self.banco, "adulto_f", i, "f", 35)
                    for i in range(5)])
        primeira = voice_bank.escolher("ana", "Voz feminina, adulta")
        segunda = voice_bank.escolher("ana", "Voz feminina, adulta")
        self.assertIsNotNone(primeira)
        self.assertEqual(primeira["id"], segunda["id"])

    def test_nao_escolhe_voz_de_outro_genero(self):
        self.criar([_entrada(self.banco, "adulto_f", 0, "f", 35)])
        self.assertIsNone(voice_bank.escolher("tanner", "Voz masculina, adulta"))

    def test_cai_para_a_faixa_etaria_mais_proxima(self):
        self.criar([_entrada(self.banco, "jovem_m", 0, "m", 20)])
        escolhida = voice_bank.escolher("rapez", "Voz masculina, 8 anos")
        self.assertEqual(escolhida["id"], "teste_jovem_m_0")

    def test_evita_repetir_vozes_do_elenco(self):
        self.criar([_entrada(self.banco, "adulto_m", i, "m", 40)
                    for i in range(3)])
        usados: set[str] = set()
        escolhidos = []
        for cid in ("a", "b", "c"):
            voz = voice_bank.escolher(cid, "Voz masculina, adulta",
                                      em_uso=usados)
            usados.add(voz["id"])
            escolhidos.append(voz["id"])
        self.assertEqual(len(set(escolhidos)), 3)

    def test_prefere_a_voz_da_idade_mais_proxima(self):
        """Com muitas vozes adultas, a idade decide antes da hash.

        Antes, uma personagem de 54 anos podia receber a voz de 30 só porque
        a hash calhou: a categoria era a mesma, a idade não era.
        """
        self.criar([_entrada(self.banco, "adulto_f", 0, "f", 30),
                    _entrada(self.banco, "adulto_f", 1, "f", 55)])

        escolhida = voice_bank.escolher("ana", "Voz feminina, 54 anos")

        self.assertEqual(escolhida["idade"], 55)

    def test_escolha_manual_vale_em_outra_faixa_etaria(self):
        """A voz escolhida à mão não é trocada só porque a idade não bate."""
        self.criar([_entrada(self.banco, "adulto_f", 0, "f", 40),
                    _entrada(self.banco, "jovem_f", 0, "f", 20)])

        manual = voice_bank.escolher(
            "ana", "Voz feminina, 40 anos",
            voz_guardada="teste_jovem_f_0", manual=True,
        )
        automatica = voice_bank.escolher(
            "ana", "Voz feminina, 40 anos",
            voz_guardada="teste_jovem_f_0",
        )

        self.assertEqual(manual["id"], "teste_jovem_f_0")
        self.assertEqual(automatica["categoria"], "adulto_f")

    def test_atribuir_elenco_nao_mexe_em_wav_do_utilizador(self):
        self.criar([_entrada(self.banco, "adulto_f", 0, "f", 35)])
        proprio = Path(self.tmp.name) / "minha_voz.wav"
        _wav(proprio, freq=220.0)

        atribuicoes = voice_bank.atribuir_elenco({
            "ana": {"description": "Voz feminina, adulta.",
                    "ref_audio": str(proprio)},
        })

        self.assertEqual(atribuicoes, {})

    def test_atribuir_elenco_ignora_referencia_em_falta(self):
        """Um caminho que já não existe não é uma escolha do utilizador."""
        self.criar([_entrada(self.banco, "adulto_f", 0, "f", 35)])
        perdida = Path(self.tmp.name) / "cache_limpo" / "voz.wav"

        atribuicoes = voice_bank.atribuir_elenco({
            "ana": {"description": "Voz feminina, adulta.",
                    "ref_audio": str(perdida)},
        })

        self.assertIn("ana", atribuicoes)

    def test_voz_manual_fica_reservada_antes_do_sorteio(self):
        vozes = self.criar([_entrada(self.banco, "adulto_f", 0, "f", 40),
                            _entrada(self.banco, "adulto_f", 1, "f", 40)])
        # Um id cuja hash prefere a voz que o utilizador já reservou.
        cid = next(
            c for c in (f"p{i}" for i in range(200))
            if voice_bank._hash_rank(c, vozes[0]["id"])
            < voice_bank._hash_rank(c, vozes[1]["id"])
        )

        atribuicoes = voice_bank.atribuir_elenco({
            cid: {"description": "Voz feminina, 40 anos."},
            "zz_manual": {"description": "Voz feminina, 40 anos.",
                          "bank_voice": vozes[0]["id"],
                          "bank_voice_manual": True},
        })

        self.assertEqual(atribuicoes["zz_manual"], vozes[0]["id"])
        self.assertEqual(atribuicoes[cid], vozes[1]["id"])

    def test_sem_vozes_livres_repetem_antes_de_desistir(self):
        self.criar([_entrada(self.banco, "adulto_f", 0, "f", 30)])
        voz = voice_bank.escolher("outra", "Voz feminina, adulta",
                                  em_uso={"teste_adulto_f_0"})
        self.assertIsNotNone(voz)

    def test_voz_guardada_manda_se_servir_a_descricao(self):
        self.criar([_entrada(self.banco, "adulto_f", i, "f", 30)
                    for i in range(3)])
        guardada = "teste_adulto_f_2"
        self.assertEqual(
            voice_bank.escolher("ana", "Voz feminina, adulta",
                                voz_guardada=guardada)["id"],
            guardada,
        )

    def test_descricao_editada_troca_de_voz(self):
        self.criar([_entrada(self.banco, "adulto_f", 0, "f", 30),
                    _entrada(self.banco, "idoso_f", 1, "f", 70)])
        trocada = voice_bank.escolher(
            "ana", "Voz feminina, idosa (70 anos)",
            voz_guardada="teste_adulto_f_0",
        )
        self.assertEqual(trocada["id"], "teste_idoso_f_1")

    def test_narrador_prefere_a_propria_categoria(self):
        self.criar([_entrada(self.banco, "adulto_m", 0, "m", 50),
                    _entrada(self.banco, "narrador", 1, "m", 50)])
        voz = voice_bank.escolher("narrator", "Voz masculina madura")
        self.assertEqual(voz["id"], "teste_narrador_1")

    def test_narrador_escolhe_a_voz_do_seu_genero(self):
        """O narrador é a voz que mais se ouve: as de narração são de propósito.

        O banco pode ter uma gravação de narração masculina e outra feminina; a
        personagem não pode cair na voz do outro género só porque é a primeira
        da lista.
        """
        self.criar([_entrada(self.banco, "narrador", 0, "m", 50),
                    _entrada(self.banco, "narrador", 1, "f", 45)])

        masculino = voice_bank.escolher("narrator", "Voz masculina, madura")
        feminino = voice_bank.escolher("narrator", "Voz feminina, madura")

        self.assertEqual(masculino["genero"], "m")
        self.assertEqual(feminino["genero"], "f")

    def test_entrada_do_narrador_traz_a_voz_do_genero_certo(self):
        """A decisão da análise chega ao banco sem mais nenhuma tradução.

        É a corrente toda do pedido: o modelo diz quem conta (ou não diz nada)
        → `narrator_entry` escreve a descrição com o género → o banco entrega a
        gravação desse género. Sem pista, a entrada é a masculina.
        """
        self.criar([_entrada(self.banco, "narrador", 0, "m", 50),
                    _entrada(self.banco, "narrador", 1, "f", 45)])

        omissao = voice_bank.escolher(
            "narrator", narrator_entry()["description"])
        decidida = voice_bank.escolher(
            "narrator", narrator_entry(gender="feminino")["description"])

        self.assertEqual(omissao["genero"], "m")
        self.assertEqual(decidida["genero"], "f")


class TestMeninoNovo(_BancoBase):
    """A escolha da voz para um menino com menos de 10 anos."""

    def test_tem_vozes_de_menina_e_de_menino_escolhe_a_de_menina(self):
        self.criar([_entrada(self.banco, "crianca_f", 0, "f", 8),
                    _entrada(self.banco, "crianca_m", 0, "m", 11)])

        escolhida = voice_bank.escolher("tomas", "Voz masculina, 6 anos")

        self.assertEqual(escolhida["categoria"], "crianca_f")

    def test_sem_vozes_de_menina_fica_com_a_de_menino(self):
        self.criar([_entrada(self.banco, "crianca_m", 0, "m", 11)])

        escolhida = voice_bank.escolher("tomas", "Voz masculina, 6 anos")

        self.assertEqual(escolhida["categoria"], "crianca_m")

    def test_sem_criancas_fica_com_a_melhor_masculina(self):
        self.criar([_entrada(self.banco, "jovem_m", 0, "m", 20),
                    _entrada(self.banco, "adulto_f", 0, "f", 30)])

        escolhida = voice_bank.escolher("tomas", "Voz masculina, 6 anos")

        self.assertEqual(escolhida["categoria"], "jovem_m")


class TestVozPendente(_BancoBase):
    """`pendente`: há voz do banco escolhida mas a âncora ainda é outra."""

    def _voz(self) -> dict:
        return self.criar([
            _entrada(self.banco, "adulto_f", 0, "f", 35),
        ])[0]

    def test_sem_referencia_e_pendente(self):
        self._voz()
        self.assertTrue(voice_bank.pendente(
            "ana", {"description": "Voz feminina, adulta"}))

    def test_wav_do_utilizador_nunca_esta_pendente(self):
        self._voz()
        escolhido = Path(self.tmp.name) / "minha_voz.wav"
        _wav(escolhido, freq=220.0)
        self.assertFalse(voice_bank.pendente(
            "ana", {"description": "Voz feminina, adulta",
                    "ref_audio": str(escolhido)}))

    def test_referencia_em_falta_esta_pendente(self):
        """Se o WAV desapareceu, o banco pode voltar a preparar a âncora."""
        self._voz()
        perdida = Path(self.tmp.name) / "cache_limpo" / "voz.wav"
        self.assertTrue(voice_bank.pendente(
            "ana", {"description": "Voz feminina, adulta",
                    "ref_audio": str(perdida)}))

    def test_ancora_com_a_mesma_voz_do_banco_nao_esta_pendente(self):
        voz = self._voz()
        entrada = voice_bank.entrada_por_id(voz["id"])
        self.assertFalse(voice_bank.pendente("ana", {
            "description": "Voz feminina, adulta",
            "ref_audio": "anchor_ana_deadbeef.wav",
            "bank_voice": voz["id"],
            "bank_stamp": voice_bank.marca(entrada),
            "voice_source": "bank",
        }))

    def test_ancora_antiga_sem_voz_do_banco_esta_pendente(self):
        self._voz()
        self.assertTrue(voice_bank.pendente("ana", {
            "description": "Voz feminina, adulta",
            "ref_audio": "anchor_ana_deadbeef.wav",
        }))

    def test_gravacao_reimportada_obriga_a_refazer_a_ancora(self):
        voz = self._voz()
        cdata = {
            "description": "Voz feminina, adulta",
            "ref_audio": "anchor_ana_deadbeef.wav",
            "bank_voice": voz["id"],
            "bank_stamp": "marca-antiga",
            "voice_source": "bank",
        }
        self.assertTrue(voice_bank.pendente("ana", cdata))

    def test_descricao_editada_obriga_a_trocar_de_voz(self):
        self.criar([_entrada(self.banco, "adulto_f", 0, "f", 35),
                    _entrada(self.banco, "idoso_f", 1, "f", 70)])
        guardada = "teste_adulto_f_0"
        entrada = voice_bank.entrada_por_id(guardada)
        self.assertTrue(voice_bank.pendente("ana", {
            "description": "Voz feminina, idosa (70 anos)",
            "ref_audio": "anchor_ana_deadbeef.wav",
            "bank_voice": guardada,
            "bank_stamp": voice_bank.marca(entrada),
            "voice_source": "bank",
        }))

    def test_sem_banco_nao_ha_pendentes(self):
        self.assertFalse(voice_bank.pendente(
            "ana", {"description": "Voz feminina, adulta"}))


class TestSeparacaoF0(_BancoBase):
    """Vozes que contracenam não podem partir do mesmo F0.

    O modelo comprime diferenças pequenas: duas referências a 100 Hz podem
    sair quase iguais (foi o que aconteceu ao narrador e ao Tanner no ensaio:
    2,2 Hz de diferença no áudio final). A referência exige 25 Hz dentro do
    mesmo género.
    """

    def test_evita_a_voz_dentro_do_raio(self):
        self.criar([_entrada(self.banco, "adulto_m", 0, "m", 40, f0=100.0),
                    _entrada(self.banco, "adulto_m", 1, "m", 40, f0=140.0)])

        voz = voice_bank.escolher(
            "tanner", "Voz masculina, adulta",
            f0_em_uso=[94.4], separacao_f0_min=25.0,
        )

        self.assertEqual(voz["f0_hz"], 140.0)

    def test_sem_voz_separada_nao_troca_de_faixa_etaria(self):
        """A separação escolhe dentro da categoria, nunca num adolescente.

        Antes, um adulto sem voz adulta separada descia a jovem (ou a idoso)
        só para cumprir os 25 Hz. Um timbre de 16 anos num homem de 40 é pior
        do que duas vozes adultas próximas.
        """
        self.criar([_entrada(self.banco, "adulto_m", 0, "m", 40, f0=100.0),
                    _entrada(self.banco, "jovem_m", 0, "m", 16, f0=160.0)])

        voz = voice_bank.escolher(
            "tanner", "Voz masculina, 40 anos",
            f0_em_uso=[94.4], separacao_f0_min=25.0,
        )

        self.assertEqual(voz["categoria"], "adulto_m")
        self.assertEqual(voz["f0_hz"], 100.0)

    def test_sem_alternativa_escolhe_a_que_mais_se_afasta(self):
        self.criar([_entrada(self.banco, "adulto_m", 0, "m", 40, f0=95.0),
                    _entrada(self.banco, "adulto_m", 1, "m", 40, f0=100.0),
                    _entrada(self.banco, "adulto_m", 2, "m", 40, f0=108.0)])

        voz = voice_bank.escolher(
            "tanner", "Voz masculina, adulta",
            f0_em_uso=[94.4], separacao_f0_min=25.0,
        )

        self.assertEqual(voz["f0_hz"], 108.0)

    def test_referencia_de_outro_genero_nao_conta(self):
        """Um homem a 140 Hz e uma mulher a 145 Hz não se confundem.

        A distância de F0 só é exigida entre vozes do mesmo género; se a
        referência feminina bloqueasse a masculina, o Tanner não podia subir
        para uma voz adulta separada do narrador.
        """
        self.criar([_entrada(self.banco, "adulto_f", 0, "f", 30, f0=145.0),
                    _entrada(self.banco, "adulto_m", 0, "m", 40, f0=140.0),
                    _entrada(self.banco, "adulto_m", 1, "m", 60, f0=100.0)])

        vozes = voice_bank.atribuir_elenco({
            "kaitlyn": {"description": "Voz feminina, adulta"},
            "tanner": {"description": "Voz masculina, 40 anos"},
        }, separar={"kaitlyn", "tanner"})

        # Se a referência feminina de 145 Hz contasse, o Tanner (que escolhe
        # depois) ficava proibido da voz de 140 Hz e caía na de 60 anos.
        self.assertEqual(voice_bank.entrada_por_id(vozes["tanner"])["f0_hz"],
                         140.0)

    def test_atribuir_elenco_cumpre_a_separacao_no_grupo(self):
        self.criar([_entrada(self.banco, "adulto_m", i, "m", 40,
                             f0=f0)
                    for i, f0 in enumerate((90.0, 100.0, 140.0))])

        atribuicoes = voice_bank.atribuir_elenco({
            "a": {"description": "Voz masculina, 40 anos"},
            "b": {"description": "Voz masculina, 40 anos"},
            "c": {"description": "Voz masculina, 40 anos"},
        }, separar={"a", "b"})

        f0s = [voice_bank.entrada_por_id(atribuicoes[c])["f0_hz"]
               for c in ("a", "b")]
        self.assertGreaterEqual(abs(f0s[0] - f0s[1]), 25.0)
        self.assertEqual(len(set(atribuicoes.values())), 3)

    def test_grupo_escolhe_antes_do_resto_do_elenco(self):
        """As personagens do trecho ficam com as primeiras escolhas."""
        self.criar([_entrada(self.banco, "adulto_m", 0, "m", 40, f0=90.0),
                    _entrada(self.banco, "adulto_m", 1, "m", 40, f0=100.0),
                    _entrada(self.banco, "adulto_m", 2, "m", 40, f0=140.0)])

        atribuicoes = voice_bank.atribuir_elenco({
            "a_fora": {"description": "Voz masculina, 40 anos"},
            "b_cena": {"description": "Voz masculina, 40 anos"},
            "c_cena": {"description": "Voz masculina, 40 anos"},
        }, separar={"b_cena", "c_cena"})

        f0s = [voice_bank.entrada_por_id(atribuicoes[c])["f0_hz"]
               for c in ("b_cena", "c_cena")]
        self.assertGreaterEqual(abs(f0s[0] - f0s[1]), 25.0)
        self.assertNotIn(atribuicoes["a_fora"],
                         {atribuicoes["b_cena"], atribuicoes["c_cena"]})

    def test_voz_guardada_que_colide_e_trocada(self):
        """Uma análise antiga com a voz automática colada muda no grupo.

        Só a escolha MANUAL fica intocada; a automática guardada é uma
        sugestão, e a separação do trecho tem prioridade sobre ela.
        """
        self.criar([_entrada(self.banco, "adulto_m", 0, "m", 30, f0=90.0),
                    _entrada(self.banco, "adulto_m", 1, "m", 40, f0=100.0),
                    _entrada(self.banco, "adulto_m", 2, "m", 60, f0=140.0)])

        vozes = voice_bank.atribuir_elenco({
            "a": {"description": "Voz masculina, 30 anos"},
            "b": {"description": "Voz masculina, 40 anos",
                  "bank_voice": "teste_adulto_m_1"},
        }, separar={"a", "b"})

        self.assertEqual(voice_bank.entrada_por_id(vozes["a"])["f0_hz"],
                         90.0)
        self.assertEqual(voice_bank.entrada_por_id(vozes["b"])["f0_hz"],
                         140.0)

    def test_meninos_com_voz_de_menina_tambem_sao_separados(self):
        """Um menino de 8 anos usa crianca_f, mas contracena com os meninos.

        A separação tem de o guardar no grupo masculino (o género PEDIDO), e
        não no feminino da gravação que o serve.
        """
        self.criar([_entrada(self.banco, "crianca_f", 0, "f", 8, f0=250.0),
                    _entrada(self.banco, "crianca_f", 1, "f", 9, f0=260.0),
                    _entrada(self.banco, "crianca_f", 2, "f", 10, f0=300.0)])

        vozes = voice_bank.atribuir_elenco({
            "a": {"description": "Voz masculina, 8 anos"},
            "b": {"description": "Voz masculina, 8 anos"},
        }, separar={"a", "b"})

        self.assertEqual(voice_bank.entrada_por_id(vozes["a"])["f0_hz"],
                         250.0)
        self.assertEqual(voice_bank.entrada_por_id(vozes["b"])["f0_hz"],
                         300.0)

    def test_voz_manual_reserva_o_f0_para_o_grupo(self):
        self.criar([_entrada(self.banco, "adulto_m", 0, "m", 40, f0=100.0),
                    _entrada(self.banco, "adulto_m", 1, "m", 40, f0=140.0)])

        atribuicoes = voice_bank.atribuir_elenco({
            "auto": {"description": "Voz masculina, adulta"},
            "manual": {"description": "Voz masculina, adulta",
                       "bank_voice": "teste_adulto_m_0",
                       "bank_voice_manual": True},
        }, separar={"auto", "manual"})

        self.assertEqual(atribuicoes["manual"], "teste_adulto_m_0")
        self.assertEqual(atribuicoes["auto"], "teste_adulto_m_1")


class TestAtribuicaoElenco(_BancoBase):
    def test_referencia_em_falta_nao_impede_a_atribuicao(self):
        """Reproduz «Vozes automáticas» com um ref_audio que já não existe."""
        self.criar([_entrada(self.banco, "adulto_f", 0, "f", 35)])
        engine = TTSEngine(temp_dir=Path(self.tmp.name) / "temp",
                           log_fn=lambda _m: None)
        cdata = {
            "description": "Voz feminina, adulta.",
            "ref_audio": str(Path(self.tmp.name) / "cache_limpo" / "voz.wav"),
        }

        atribuidas = engine.atribuir_vozes({"ana": cdata})

        self.assertEqual(atribuidas, 1)
        self.assertTrue(cdata.get("bank_voice"))
        estado = engine.voice_status("ana", cdata)
        self.assertEqual(estado["state"], "por_criar")
        self.assertIn("banco", estado["label"])

    def test_cada_personagem_recebe_voz_diferente(self):
        self.criar([_entrada(self.banco, "adulto_m", i, "m", 40)
                    for i in range(3)]
                   + [_entrada(self.banco, "adulto_f", i, "f", 40)
                      for i in range(3)])
        elenco = {
            "a": {"description": "Voz masculina, adulta"},
            "b": {"description": "Voz masculina, adulta"},
            "c": {"description": "Voz feminina, adulta"},
            "narrador": {"description": "Voz masculina, adulta"},
        }
        atribuicoes = voice_bank.atribuir_elenco(elenco)
        self.assertEqual(len(set(atribuicoes.values())), 4)


class TestPreparacaoAncorasDoBanco(_BancoBase):
    def test_prepara_a_ancora_da_voz_acabada_de_atribuir(self):
        """«Vozes automáticas» deixa a âncora pronta, não só a escolha."""
        import threading

        from ui.app import AudiobookController

        voz = self.criar([_entrada(self.banco, "adulto_f", 0, "f", 35)])[0]
        cdata = {
            "name": "Ana",
            "description": "Voz feminina, adulta.",
            "bank_voice": voz["id"],
        }
        temp_dir = Path(self.tmp.name) / "temp"

        class Host:
            def __init__(self):
                self.characters = {"ana": cdata}
                self.tts = TTSEngine(temp_dir=temp_dir,
                                     log_fn=lambda _m: None)
                self._stop_event = threading.Event()
                self.messages = []
                self.persistiu = False

            def log(self, message):
                self.messages.append(message)

            def set_progress(self, *_args):
                pass

            def ui_after(self, _ms, fn):
                fn()

            def _display_characters(self):
                pass

            def _persist_anchor_paths(self):
                self.persistiu = True

        host = Host()
        asyncio.run(AudiobookController._prepare_bank_anchors(host, ["ana"]))

        self.assertTrue(Path(str(cdata.get("ref_audio"))).is_file())
        self.assertTrue(host.persistiu)
        self.assertIn("1/1", host.messages[-1])
        self.assertEqual(host.tts.voice_status("ana", cdata)["state"],
                         "pronta")


class TestPreparacaoParalelaDasAncoras(_BancoBase):
    """Um elenco grande: cópias em paralelo, mas nunca acima do limite."""

    def _host(self, characters, tts):
        class Host:
            def __init__(self):
                self.characters = characters
                self.tts = tts
                self._stop_event = threading.Event()
                self.messages = []
                self.persistiu = 0

            def log(self, message):
                self.messages.append(message)

            def set_progress(self, *_args):
                pass

            def ui_after(self, _ms, fn):
                fn()

            def _display_characters(self):
                pass

            def _persist_anchor_paths(self):
                self.persistiu += 1

        return Host()

    def test_copia_em_paralelo_respeitando_o_limite(self):
        from ui.app import AudiobookController

        class MotorLento:
            def __init__(self, destino):
                self.destino = destino
                self.ativo = 0
                self.pico = 0
                self.travo = threading.Lock()

            def copy_bank_anchor(self, cid, cdata):
                with self.travo:
                    self.ativo += 1
                    self.pico = max(self.pico, self.ativo)
                time.sleep(0.1)
                with self.travo:
                    self.ativo -= 1
                caminho = self.destino / f"anchor_{cid}.wav"
                caminho.write_bytes(b"RIFF" + b"\0" * 2048)
                cdata["ref_audio"] = str(caminho)
                return True

        destino = Path(self.tmp.name) / "temp"
        destino.mkdir()
        personagens = {
            f"p{i}": {"description": "Voz neutra.", "bank_voice": f"v{i}"}
            for i in range(8)
        }
        motor = MotorLento(destino)
        host = self._host(personagens, motor)

        with mock.patch("ui.app.BANK_ANCHOR_WORKERS", 3):
            asyncio.run(AudiobookController._prepare_bank_anchors(
                host, list(personagens)))

        # Três de cada vez: nem acima do limite, nem uma cópia a seguir à outra.
        self.assertEqual(motor.pico, 3)
        self.assertTrue(all(c["ref_audio"] for c in personagens.values()))
        self.assertEqual(host.persistiu, 1)
        self.assertTrue(any("8/8" in m for m in host.messages))

    def test_motor_sem_atalho_usa_ensure_anchor(self):
        from ui.app import AudiobookController

        destino = Path(self.tmp.name) / "temp"
        destino.mkdir()

        class MotorAntigo:
            def __init__(self):
                self.vistos = []

            async def ensure_anchor(self, cid, cdata):
                self.vistos.append(cid)
                caminho = destino / f"anchor_{cid}.wav"
                caminho.write_bytes(b"RIFF" + b"\0" * 2048)
                cdata["ref_audio"] = str(caminho)

        personagens = {
            "ana": {"description": "Voz feminina.", "bank_voice": "v1"},
            "bruno": {"description": "Voz masculina.", "bank_voice": "v2"},
        }
        motor = MotorAntigo()
        host = self._host(personagens, motor)

        asyncio.run(AudiobookController._prepare_bank_anchors(
            host, list(personagens)))

        self.assertEqual(sorted(motor.vistos), ["ana", "bruno"])
        self.assertTrue(all(c["ref_audio"] for c in personagens.values()))

    def test_paragem_nao_copia_nem_finge_sucesso(self):
        from ui.app import AudiobookController

        class MotorContado:
            def __init__(self):
                self.copias = []

            def copy_bank_anchor(self, cid, cdata):
                self.copias.append(cid)
                return True

        personagens = {
            "ana": {"description": "Voz feminina.", "bank_voice": "v1"},
            "bruno": {"description": "Voz masculina.", "bank_voice": "v2"},
        }
        motor = MotorContado()
        host = self._host(personagens, motor)
        host._stop_event.set()

        asyncio.run(AudiobookController._prepare_bank_anchors(
            host, list(personagens)))

        self.assertEqual(motor.copias, [])
        self.assertEqual(host.persistiu, 0)
        self.assertTrue(any("interrompida" in m
                            for m in host.messages))

    def test_falha_do_banco_ainda_tenta_a_cadeia_normal(self):
        """Sem cópia do banco, o motor tenta a referência/VoiceDesign."""
        from ui.app import AudiobookController

        destino = Path(self.tmp.name) / "temp"
        destino.mkdir()

        class MotorMisto:
            def __init__(self):
                self.cadeia = []

            def copy_bank_anchor(self, cid, cdata):
                return False

            async def ensure_anchor(self, cid, cdata):
                self.cadeia.append(cid)
                caminho = destino / f"anchor_{cid}.wav"
                caminho.write_bytes(b"RIFF" + b"\0" * 2048)
                cdata["ref_audio"] = str(caminho)

        personagens = {
            "ana": {"description": "Voz feminina.", "bank_voice": "v1"},
            "bruno": {"description": "Voz masculina.", "bank_voice": "v2"},
        }
        motor = MotorMisto()
        host = self._host(personagens, motor)

        asyncio.run(AudiobookController._prepare_bank_anchors(
            host, list(personagens)))

        self.assertEqual(sorted(motor.cadeia), ["ana", "bruno"])
        self.assertTrue(all(c["ref_audio"] for c in personagens.values()))
        self.assertTrue(any("2/2" in m for m in host.messages))


class TestMigracaoDeVozesDeUmBancoAntigo(_BancoBase):
    """Ao abrir uma análise, ids de um banco anterior são reatribuídos."""

    def test_reatribui_automaticas_e_preserva_manuais(self):
        from ui.app import AudiobookController

        vozes = self.criar([
            _entrada(self.banco, "adulto_f", 0, "f", 34),
            _entrada(self.banco, "adulto_m", 0, "m", 45),
        ])
        app = AudiobookController.__new__(AudiobookController)
        app.tts = SimpleNamespace(engine_id="qwen3")
        app.characters = {
            "ana": {"name": "Ana", "description": "Voz feminina, adulta",
                    "bank_voice": "mulher1", "bank_stamp": "antigo",
                    "ref_audio": "temp/anchor_ana_antigo.wav",
                    "ref_text": "texto antigo"},
            "bruno": {"name": "Bruno", "description": "Voz masculina, adulta",
                      "bank_voice": "homem1", "bank_voice_manual": True},
            "carla": {"name": "Carla", "description": "Voz feminina, adulta",
                      "bank_voice": vozes[0]["id"]},
        }
        app.messages = []
        app.log = lambda m: app.messages.append(m)

        trocas = app._migrate_bank_voices()

        self.assertEqual(set(trocas), {"ana", "bruno"})
        self.assertEqual(trocas["ana"][0], "mulher1")
        self.assertEqual(app.characters["ana"]["bank_voice"], vozes[0]["id"])
        self.assertEqual(app.characters["ana"]["bank_stamp"], "")
        self.assertEqual(app.characters["ana"]["voice_source"], "bank")
        # A âncora antiga sai da referência: o painel mostra «por preparar».
        self.assertEqual(app.characters["ana"]["ref_audio"], "")
        self.assertEqual(app.characters["ana"]["ref_text"], "")
        # Uma escolha manual órfã também recebe voz, mas continua fixa.
        self.assertEqual(app.characters["bruno"]["bank_voice"], vozes[1]["id"])
        self.assertTrue(app.characters["bruno"]["bank_voice_manual"])
        # A voz que já existia no banco não é tocada.
        self.assertEqual(app.characters["carla"]["bank_voice"], vozes[0]["id"])
        self.assertTrue(any("mulher1 →" in m for m in app.messages))
        self.assertTrue(any("manual" in m for m in app.messages))

    def test_motor_que_nao_usa_o_banco_nao_mexe(self):
        from ui.app import AudiobookController

        app = AudiobookController.__new__(AudiobookController)
        app.tts = SimpleNamespace(engine_id="kokoro")
        cdata = {"description": "Voz feminina, adulta",
                 "bank_voice": "mulher1"}
        app.characters = {"ana": cdata}
        app.messages = []
        app.log = lambda m: app.messages.append(m)

        self.assertEqual(app._migrate_bank_voices(), {})
        self.assertEqual(cdata["bank_voice"], "mulher1")
        self.assertEqual(app.messages, [])


class TestAncoraDoBanco(_BancoBase):
    def setUp(self):
        super().setUp()
        patcher = mock.patch.object(engine_mod.settings, "TTS_PT_REFERENCE", False)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.engine = TTSEngine(temp_dir=Path(self.tmp.name) / "cache",
                                log_fn=lambda _m: None)
        self.engine._namespace = "livro"

    def test_ancora_e_copia_da_voz_do_banco_com_a_transcricao(self):
        vozes = self.criar([_entrada(self.banco, "adulto_f", 0, "f", 35,
                                     texto="Esta é a gravação de referência.")])
        cdata = {"description": "Voz feminina, adulta, português de Portugal."}

        asyncio.run(self.engine.ensure_anchor("ana", cdata))

        self.assertEqual(cdata["bank_voice"], vozes[0]["id"])
        self.assertEqual(cdata["voice_source"], "bank")
        self.assertEqual(cdata["ref_text"], "Esta é a gravação de referência.")
        ancora = Path(cdata["ref_audio"])
        self.assertTrue(ancora.is_file())
        self.assertTrue(ancora.name.startswith("anchor_ana_"))
        self.assertEqual(
            anchor_name_hash(ancora.name),
            anchor_description_hash(cdata["description"]),
        )
        # A âncora é uma cópia fiel: nenhum pitch shift pelo caminho.
        self.assertEqual(
            ancora.read_bytes(),
            (self.banco / vozes[0]["wav"]).read_bytes(),
        )

    def test_amostra_do_livro_velha_e_jovem_recebem_a_categoria_certa(self):
        """Descrições reais da «Tragédia da Rua das Flores» (amostra).

        Antes da leitura das palavras de idade, «Voz de mulher idosa» e «Voz de
        homem jovem» ficavam em adulto. Agora a Velha caquetica recebe uma voz
        idosa e o Vítor da Silva uma voz jovem, e a âncora é a cópia dessa voz.
        """
        adulta = _entrada(self.banco, "adulto_f", 0, "f", 55)
        idosa = _entrada(self.banco, "idoso_f", 0, "f", 74)
        adulto = _entrada(self.banco, "adulto_m", 0, "m", 45)
        jovem = _entrada(self.banco, "jovem_m", 0, "m", 19)
        self.criar([adulta, idosa, adulto, jovem])

        velha = {"description": "Voz de mulher idosa e satisfeita. "
                                "Português de Portugal.",
                 "gender": "feminina"}
        vitor = {"description": "Voz de homem jovem, por vezes hesitante ou "
                                "cansada. Português de Portugal.",
                 "gender": "masculina"}
        asyncio.run(self.engine.ensure_anchor("velha_caquetica", velha))
        asyncio.run(self.engine.ensure_anchor("vitor_da_silva", vitor))

        self.assertEqual(velha["bank_voice"], idosa["id"])
        self.assertEqual(vitor["bank_voice"], jovem["id"])
        self.assertEqual(Path(velha["ref_audio"]).read_bytes(),
                         (self.banco / idosa["wav"]).read_bytes())
        self.assertEqual(Path(vitor["ref_audio"]).read_bytes(),
                         (self.banco / jovem["wav"]).read_bytes())

        # Com idade em anos, a palavra não troca a categoria (adulto_f).
        com_anos = {"description": "Voz de mulher idosa, 42 anos. "
                                   "Português de Portugal.",
                    "gender": "feminina"}
        asyncio.run(self.engine.ensure_anchor("marta", com_anos))
        self.assertEqual(com_anos["bank_voice"], adulta["id"])
        self.assertEqual(Path(com_anos["ref_audio"]).read_bytes(),
                         (self.banco / adulta["wav"]).read_bytes())

    def test_reutiliza_a_ancora_sem_recopiar(self):
        self.criar([_entrada(self.banco, "adulto_m", 0, "m", 45)])
        cdata = {"description": "Voz masculina, adulta, português de Portugal."}
        asyncio.run(self.engine.ensure_anchor("tanner", cdata))
        mtime = Path(cdata["ref_audio"]).stat().st_mtime_ns

        asyncio.run(self.engine.ensure_anchor("tanner", cdata))

        self.assertEqual(Path(cdata["ref_audio"]).stat().st_mtime_ns, mtime)

    def test_copia_do_banco_nao_carrega_o_voicedesign(self):
        vozes = self.criar([_entrada(self.banco, "adulto_f", 0, "f", 35)])
        cdata = {"description": "Voz feminina, adulta, português de Portugal.",
                 "bank_voice": vozes[0]["id"]}
        carregados = []

        async def _nunca():
            carregados.append(True)

        self.engine.load_voicedesign = _nunca

        self.assertTrue(self.engine.copy_bank_anchor("ana", cdata))

        self.assertEqual(carregados, [])
        self.assertEqual(
            Path(cdata["ref_audio"]).read_bytes(),
            (self.banco / vozes[0]["wav"]).read_bytes(),
        )

    def test_descricao_nova_gera_ancora_de_outra_voz(self):
        self.criar([_entrada(self.banco, "adulto_f", 0, "f", 30),
                    _entrada(self.banco, "crianca_f", 1, "f", 8)])
        cdata = {"description": "Voz feminina, adulta."}
        asyncio.run(self.engine.ensure_anchor("ana", cdata))
        antiga = cdata["ref_audio"]

        cdata["description"] = "Voz feminina, criança (8 anos)."
        asyncio.run(self.engine.ensure_anchor("ana", cdata))

        self.assertEqual(cdata["bank_voice"], "teste_crianca_f_1")
        self.assertNotEqual(cdata["ref_audio"], antiga)

    def test_wav_do_utilizador_nunca_e_substituido(self):
        self.criar([_entrada(self.banco, "adulto_f", 0, "f", 30)])
        escolhido = Path(self.tmp.name) / "minha_voz.wav"
        _wav(escolhido, freq=220.0)
        cdata = {"description": "Voz feminina, adulta.",
                 "ref_audio": str(escolhido), "ref_text": "texto meu"}

        asyncio.run(self.engine.ensure_anchor("ana", cdata))

        self.assertEqual(cdata["ref_audio"], str(escolhido))
        self.assertIsNone(cdata.get("bank_voice"))

    def test_estado_no_painel_mostra_o_banco(self):
        self.criar([_entrada(self.banco, "idoso_m", 0, "m", 70)])
        cdata = {"description": "Voz masculina, idosa (70 anos)."}
        asyncio.run(self.engine.ensure_anchor("glen", cdata))

        estado = self.engine.voice_status("glen", cdata)

        self.assertEqual(estado["state"], "pronta")
        self.assertIn("banco", estado["label"])
        self.assertIn("teste_idoso_m_0", estado["detail"])
        self.assertIn("70", estado["detail"])

    def test_estado_do_painel_diz_quando_nao_ha_transcricao(self):
        """Sem `texto` no índice, a clonagem é só pelo timbre — e o painel di-lo."""
        entrada = _entrada(self.banco, "adulto_m", 0, "m", 45)
        entrada.pop("texto")                     # voz importada sem transcrição
        self.criar([entrada])
        cdata = {"description": "Voz masculina, adulta (45 anos)."}
        asyncio.run(self.engine.ensure_anchor("tanner", cdata))

        detalhe = self.engine.voice_status("tanner", cdata)["detail"]

        self.assertIn("timbre", detalhe)

    def test_a_ancora_do_banco_respeita_o_modo_design_escolhido(self):
        """A voz do banco fica guardada, mas não rouba a escolha «design».

        Antes a âncora do banco forçava `voice_mode="clone"`, e o painel
        dizia design enquanto a síntese clonava: a caixa não tinha controlo.
        """
        self.criar([_entrada(self.banco, "adulto_f", 0, "f", 35)])
        cdata = {"description": "Voz feminina, adulta.",
                 "voice_mode": "design"}

        asyncio.run(self.engine.ensure_anchor("ana", cdata))

        self.assertEqual(cdata["voice_mode"], "design")
        self.assertTrue(cdata.get("ref_audio"))
        self.assertEqual(self.engine.voice_status("ana", cdata)["state"],
                         "design")

    def test_prepare_anchors_atribui_sem_carregar_o_voicedesign(self):
        self.criar([_entrada(self.banco, "adulto_f", i, "f", 35)
                    for i in range(2)])
        carregou = []
        self.engine.load_voicedesign = _async_registo(carregou)
        elenco = {
            "ana": {"description": "Voz feminina, adulta."},
            "rita": {"description": "Voz feminina, adulta."},
        }

        atribuidas = asyncio.run(self.engine.prepare_anchors(elenco))

        self.assertEqual(atribuidas, 2)
        self.assertEqual(carregou, [])
        self.assertNotEqual(elenco["ana"]["bank_voice"],
                            elenco["rita"]["bank_voice"])

    def test_sem_banco_a_ancora_volta_a_precisar_do_voicedesign(self):
        cdata = {"description": "Voz feminina, adulta."}
        self.assertTrue(self.engine.anchor_needs_voicedesign("ana", cdata))

    def test_com_banco_a_ancora_nao_precisa_do_voicedesign(self):
        self.criar([_entrada(self.banco, "adulto_f", 0, "f", 30)])
        cdata = {"description": "Voz feminina, adulta."}
        self.assertFalse(self.engine.anchor_needs_voicedesign("ana", cdata))


def _async_registo(registo: list):
    async def _fake():
        registo.append(True)
    return _fake


class TestChaveDeCache(unittest.TestCase):
    """Mudar de voz do banco tem de invalidar o áudio em cache."""

    def _app(self, characters):
        from ui.app import AudiobookController

        app = AudiobookController.__new__(AudiobookController)
        app.characters = characters
        app._production_mode = "novela"
        app._gen_speed = 1.0
        app.tts = SimpleNamespace(cache_tag="qwen3")
        return app

    def test_voz_do_banco_entra_na_chave(self):
        seg = {"character_id": "ana", "text": "Olá.", "emotion": "neutral"}
        sem_banco = self._app({"ana": {"description": "Voz feminina"}})
        primeira = sem_banco._segment_voice_key(seg)

        sem_banco.characters["ana"]["bank_voice"] = "teste_adulto_f_0"
        segunda = sem_banco._segment_voice_key(seg)
        self.assertNotEqual(primeira, segunda)

        sem_banco.characters["ana"]["bank_voice"] = "teste_adulto_f_1"
        terceira = sem_banco._segment_voice_key(seg)
        self.assertNotEqual(segunda, terceira)

    def test_ancora_do_banco_nao_entra_pelo_caminho(self):
        seg = {"character_id": "ana", "text": "Olá."}
        app = self._app({
            "ana": {"description": "Voz feminina",
                    "bank_voice": "teste_adulto_f_0",
                    "ref_audio": "temp_audio_chunks/anchor_ana_deadbeef.wav"},
        })
        com_caminho = app._segment_voice_key(seg)
        app.characters["ana"]["ref_audio"] = (
            "voices/livro/anchor_ana_deadbeef.wav")
        self.assertEqual(com_caminho, app._segment_voice_key(seg))


if __name__ == "__main__":
    unittest.main()
