# test/test_banco_vozes.py
# ─── Importador de vozes: agrupar locutores e ler a fala ─────────────────────
#
# Dois erros medidos nos áudios reais, ambos silenciosos:
#
#   · o VAD corta a fala a cada micro-silêncio (~108 intervalos por minuto, de
#     0,5 s): sem os juntar, 18 minutos de conversa davam 16 janelas e nada
#     era importado;
#   · com as janelas curtas/ímpares o modelo de locutor devolve vetores
#     ortogonais aos vizinhos, e o MESMO locutor aparecia partido em dezenas
#     de «pessoas» (90 grupos em 230 janelas).
#
# Estes testes fixam o comportamento que corrige os dois: agrupar por centros
# com um limiar medido, e juntar intervalos com pausas curtas.

import json
import os
import shutil
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from config import settings
from tts import voice_bank
from tools import banco_vozes as bv


def _unitario(aleatorio: np.ndarray, base: np.ndarray | None = None) -> np.ndarray:
    if base is not None:
        aleatorio = aleatorio - float(aleatorio @ base) * base
    return aleatorio / np.linalg.norm(aleatorio)


def _pessoa(base: np.ndarray, cosseno: float, semente: int) -> np.ndarray:
    """Voz de outra pessoa com um cosseno definido em relação a `base`."""
    rng = np.random.default_rng(semente)
    aleatorio = rng.normal(0, 1, base.shape).astype("float32")
    return (cosseno * base
            + np.sqrt(1 - cosseno ** 2) * _unitario(aleatorio, base))


def _familia(centro: np.ndarray, quantas: int, semente: int) -> list[np.ndarray]:
    """Janelas do MESMO locutor: parecidas entre si (0,9), como na medição."""
    rng = np.random.default_rng(semente)
    return [_unitario(centro + rng.normal(0, 0.03, centro.shape).astype(
        "float32")) for _ in range(quantas)]


class TestAgruparPorCentro(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(0)
        self.a = _unitario(rng.normal(0, 1, 192).astype("float32"))
        # Duas pessoas de vozes parecidas (0,35 de cosseno entre as duas, o
        # pior caso medido em locutores do mesmo podcast): o limiar de 0,55
        # tem de as manter separadas.
        self.b = _pessoa(self.a, 0.35, 1)

    def test_separa_duas_pessoas_em_dois_grupos(self):
        vetores = np.asarray(_familia(self.a, 40, 100)
                             + _familia(self.b, 25, 500))

        grupos = bv._agrupar_por_centro(vetores)

        self.assertGreaterEqual(len(grupos), 2)
        self.assertEqual(len(grupos[0]["indices"]), 40)
        self.assertEqual(len(grupos[1]["indices"]), 25)
        # Cada grupo tem de ficar do seu lado (a assinatura do grupo é a
        # parecença média das janelas ao centro: alta num locutor só).
        self.assertGreater(grupos[0]["semelhanca"], 0.8)
        self.assertGreater(grupos[1]["semelhanca"], 0.8)

    def test_janelas_contaminadas_ficam_em_grupos_pequenos(self):
        vetores = np.asarray(_familia(self.a, 30, 200)
                             + [_unitario(np.random.default_rng(9 + i).normal(
                                 0, 1, 192).astype("float32"))
                                for i in range(3)])

        grupos = bv._agrupar_por_centro(vetores)

        # O locutor é o grupo grande; os três vetores soltos não se diluem nele.
        self.assertEqual(len(grupos[0]["indices"]), 30)

    def test_grupos_cobrem_todas_as_janelas_uma_vez(self):
        vetores = np.asarray(_familia(self.a, 12, 300)
                             + _familia(self.b, 9, 700))

        grupos = bv._agrupar_por_centro(vetores)

        vistos = sorted(i for grupo in grupos for i in grupo["indices"])
        self.assertEqual(vistos, list(range(len(vetores))))

    def test_poucas_janelas_nao_estouram(self):
        self.assertEqual(bv._agrupar_por_centro(
            np.asarray([self.a], dtype="float32"))[0]["indices"], [0])


class TestJuntarIntervalos(unittest.TestCase):
    def test_pausas_curtas_juntam_a_locucao(self):
        # O que o VAD devolve num podcast: fala de meio segundo a cada segundo.
        intervalos = [(i * 16000, i * 16000 + 8000) for i in range(60)]

        juntos = bv._juntar_intervalos(intervalos, 16000)

        self.assertEqual(len(juntos), 1)
        self.assertAlmostEqual((juntos[0][1] - juntos[0][0]) / 16000, 59.5,
                               places=1)

    def test_pausa_longa_separa_locucoes(self):
        intervalos = [(0, 16000 * 8), (16000 * 14, 16000 * 22)]

        juntos = bv._juntar_intervalos(intervalos, 16000)

        self.assertEqual(len(juntos), 2)

    def test_restos_curtos_saem(self):
        intervalos = [(0, 8000), (16000 * 30, 16000 * 30 + 8000)]

        self.assertEqual(bv._juntar_intervalos(intervalos, 16000), [])


class TestJanelasDeFala(unittest.TestCase):
    """A leitura de um WAV sintético: janelas só dentro da fala, e válidas."""

    def test_le_janelas_de_uma_gravacao(self):
        import soundfile as sf

        tmp = Path(self._testMethodName).with_suffix(".wav")
        self.addCleanup(tmp.unlink, True)
        sr = 16000
        # 12 s de silêncio, 20 s de fala (tom modulado), 8 s de silêncio.
        t = np.arange(int(20 * sr)) / sr
        fala = (0.3 * np.sin(2 * np.pi * 180 * t)
                * (1 + 0.5 * np.sin(2 * np.pi * 4 * t))).astype("float32")
        sf.write(str(tmp), np.concatenate([
            np.zeros(int(12 * sr), dtype="float32"), fala,
            np.zeros(int(8 * sr), dtype="float32")]), sr)

        janelas = bv._janelas_de_fala(tmp, com_assinatura=False)

        self.assertGreaterEqual(len(janelas), 2)
        for janela in janelas:
            self.assertGreater(janela["inicio"], 11.0)
            self.assertLess(janela["fim"], 33.0)
            self.assertAlmostEqual(janela["fim"] - janela["inicio"],
                                   bv.JANELA_S, places=3)

    def test_comprimento_da_janela_e_valido_para_o_modelo(self):
        # Segundos inteiros pares: comprimentos como 4,5/5/7 s devolvem lixo.
        for valor in (bv.JANELA_S, bv.JANELA_FINA_S, bv.PEDIDO_MIN_S):
            self.assertEqual(valor % 2, 0, f"{valor} s não é um comprimento válido")


class TestPastasDoPacote(unittest.TestCase):
    """Os nomes de subpasta que a app aceita em `--pacote`."""

    def test_nomes_de_pasta_do_utilizador(self):
        esperado = {
            "criança_menina": "crianca_f", "criança_menino": "crianca_m",
            "mulher": "adulto_f", "homem": "adulto_m",
            "jovem_mulher": "jovem_f", "jovem_homem": "jovem_m",
            "idosa": "idoso_f", "idoso": "idoso_m",
        }
        for pasta, categoria in esperado.items():
            self.assertEqual(bv.PASTAS_CATEGORIA.get(bv._slug(pasta)), categoria,
                             f"pasta {pasta}")

    def test_categorias_do_banco_todas_cobertas(self):
        # Todas as categorias do banco têm de ter pelo menos um nome de pasta:
        # sem isso, uma voz dessas só entra por `--wav`/`--mover`.
        self.assertEqual(
            set(bv.PASTAS_CATEGORIA.values()) | {"narrador"},
            set(voice_bank.CATEGORIAS),
        )


class TestImportarPacote(unittest.TestCase):
    """`--pacote`: uma pasta por categoria, um ficheiro por pessoa."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.raiz = Path(self.tmp.name)
        self.banco = self.raiz / "banco"
        patcher = mock.patch.object(settings, "VOICE_BANK_DIR", self.banco)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.addCleanup(voice_bank.vozes, True)
        self.pacote = self.raiz / "audio"

    def _ficheiro(self, subpasta: str, nome: str,
                  segundos: float = 14.0) -> Path:
        """Gravação de uma pessoa: silêncio, fala (tom modulado), silêncio."""
        import soundfile as sf

        sr = 24000
        t = np.arange(int(segundos * sr)) / sr
        fala = (0.3 * np.sin(2 * np.pi * 200 * t)
                * (1 + 0.4 * np.sin(2 * np.pi * 3 * t))).astype("float32")
        caminho = self.pacote / subpasta / nome
        caminho.parent.mkdir(parents=True, exist_ok=True)
        sf.write(str(caminho), np.concatenate([
            np.zeros(int(0.6 * sr), dtype="float32"), fala,
            np.zeros(int(0.6 * sr), dtype="float32")]), sr)
        return caminho

    def test_importa_uma_subpasta_por_categoria(self):
        self._ficheiro("criança_menina", "menina1.wav")
        self._ficheiro("idoso", "idoso1.wav")

        novos = bv.importar_pacote(self.pacote, bv.ler_indice(), audicoes=1)

        self.assertEqual(novos, 2)
        dados = bv.ler_indice()
        self.assertEqual({v["id"]: v["categoria"] for v in dados["vozes"]},
                         {"menina1": "crianca_f", "idoso1": "idoso_m"})
        for voz in dados["vozes"]:
            self.assertTrue((self.banco / voz["wav"]).is_file(), voz["id"])
            self.assertGreaterEqual(voz["duracao_s"], bv.DURACAO_MIN)
            self.assertLessEqual(voz["duracao_s"], bv.DURACAO_MAX)

    def test_nao_importa_duas_vezes_o_mesmo_ficheiro(self):
        self._ficheiro("mulher", "mulher1.wav")
        dados = bv.ler_indice()

        self.assertEqual(bv.importar_pacote(self.pacote, dados, audicoes=1), 1)
        self.assertEqual(bv.importar_pacote(self.pacote, dados, audicoes=1), 0)
        self.assertEqual(len(dados["vozes"]), 1)

    def test_refazer_substitui_a_voz(self):
        self._ficheiro("mulher", "mulher1.wav")
        dados = bv.ler_indice()
        bv.importar_pacote(self.pacote, dados, audicoes=1)

        self.assertEqual(
            bv.importar_pacote(self.pacote, dados, audicoes=1, refazer=True), 1)
        self.assertEqual([v["id"] for v in dados["vozes"]], ["mulher1"])

    def test_subpasta_desconhecida_e_ignorada(self):
        self._ficheiro("vozes_malucas", "x1.wav")
        dados = bv.ler_indice()

        self.assertEqual(bv.importar_pacote(self.pacote, dados, audicoes=1), 0)
        self.assertEqual(dados["vozes"], [])

    def test_pasta_sem_subpastas_nao_faz_nada(self):
        self.pacote.mkdir(parents=True, exist_ok=True)
        self.assertEqual(bv.importar_pacote(self.pacote, bv.ler_indice()), 0)

    def test_indice_com_voz_sem_ficheiro_sai(self):
        """O índice já disse 13 vozes com o banco vazio: as metas mentiam."""
        self.banco.mkdir(parents=True, exist_ok=True)
        self._ficheiro("mulher", "mulher1.wav")
        bv.importar_pacote(self.pacote, bv.ler_indice(), audicoes=1)
        # Uma entrada a mais, de um ficheiro que já não existe.
        dados = json.loads((self.banco / "indice.json").read_text(
            encoding="utf-8"))
        fantasma = dict(dados["vozes"][0])
        fantasma.update({"id": "fantasma", "wav": "adulto_f/fantasma.wav"})
        dados["vozes"].append(fantasma)
        (self.banco / "indice.json").write_text(
            json.dumps(dados, ensure_ascii=False), encoding="utf-8")

        lido = bv.ler_indice()

        self.assertEqual([v["id"] for v in lido["vozes"]], ["mulher1"])

    def test_leia_me_explica_a_regra_das_meninas(self):
        dados = bv.ler_indice()

        bv.escrever_leia_me(dados)

        texto = (self.banco / "LEIA-ME.md").read_text(encoding="utf-8")
        self.assertIn(f"menos de {voice_bank.IDADE_MENINA_ATE} anos", texto)


class TestCatalogoGemini(unittest.TestCase):
    """Catálogo do Gemini Studio: perfis por pasta, idade e transcrição."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.raiz = Path(self.tmp.name)
        self.banco = self.raiz / "banco"
        self.catalogo = self.raiz / "catalogo"
        patcher = mock.patch.object(settings, "VOICE_BANK_DIR", self.banco)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.addCleanup(voice_bank.vozes, True)

    def _voz(self, pasta: str, voz_id: str, *, idade: int, gender: str,
             frase: str) -> None:
        import soundfile as sf

        destino = self.catalogo / pasta
        destino.mkdir(parents=True, exist_ok=True)
        sr = 24000
        t = np.arange(int(3.0 * sr)) / sr
        fala = (0.3 * np.sin(2 * np.pi * 200 * t)).astype("float32")
        wav = f"{voz_id}.wav"
        sf.write(str(destino / wav), fala, sr)
        perfil = {
            "categoria": pasta,
            "pasta": pasta,
            "vozes": [{
                "id": voz_id,
                "folder": pasta,
                "name": voz_id.title(),
                "gender": gender,
                "age": idade,
                "accent": "Lisboa",
                "timbre": "Claro",
                "suggestedRole": "Narradora",
                "sampleSentence": frase,
                "audioFilename": wav,
                "ttsVoiceRef": "Kore",
                "ttsPrompt": "pt-PT",
            }],
        }
        (destino / "perfil_vozes.json").write_text(
            json.dumps(perfil, ensure_ascii=False), encoding="utf-8")

    def test_importa_pasta_de_perfis_com_idade_e_transcricao(self):
        self._voz("01_criancas_meninas", "gemini_menina", idade=8,
                  gender="feminino", frase="Olha o esquilo no pinheiro.")

        self.assertEqual(bv.importar_catalogo(self.catalogo, bv.ler_indice()), 1)

        dados = bv.ler_indice()
        voz = dados["vozes"][0]
        self.assertEqual(voz["categoria"], "crianca_f")
        self.assertEqual(voz["idade"], 8)
        # A frase do catálogo é um pedido ao Gemini, não a transcrição do
        # WAV: fica como metadado e não vai para o ICL.
        self.assertEqual(voz["texto"], "")
        self.assertEqual(voz["texto_catalogo"], "Olha o esquilo no pinheiro.")
        self.assertEqual(voz["fonte"], "gemini")
        self.assertEqual(voz["sotaque"], "Lisboa")
        self.assertTrue((self.banco / voz["wav"]).is_file())
        self.assertEqual(voice_bank.escolher(
            "x", "Voz feminina, 8 anos")["id"], "gemini_menina")

    def test_categoria_e_decidida_pela_idade_nao_pela_pasta(self):
        # Uma "mulher jovem" de 29 anos é adulta para o banco (25-59).
        self._voz("05_mulheres_jovens", "gemini_29", idade=29,
                  gender="feminino", frase="A vida académica começou.")

        self.assertEqual(bv.importar_catalogo(self.catalogo, bv.ler_indice()), 1)

        self.assertEqual(bv.ler_indice()["vozes"][0]["categoria"], "adulto_f")

    def test_reimportar_nao_duplica_e_refazer_substitui(self):
        self._voz("07_mulheres_adultas", "gemini_45", idade=45,
                  gender="feminino", frase="O silêncio na sala.")
        dados = bv.ler_indice()

        self.assertEqual(bv.importar_catalogo(self.catalogo, dados), 1)
        self.assertEqual(bv.importar_catalogo(self.catalogo, dados), 0)
        self.assertEqual(bv.importar_catalogo(self.catalogo, dados,
                                              refazer=True), 1)
        self.assertEqual([v["id"] for v in dados["vozes"]], ["gemini_45"])

    def test_catalogo_json_fora_da_pasta_usa_catalogo_pasta(self):
        self._voz("08_homens_adultos", "gemini_48", idade=48,
                  gender="masculino", frase="Ao entrar no casarão.")
        mestre = self.raiz / "voice_catalog.json"
        perfil = json.loads((self.catalogo / "08_homens_adultos"
                             / "perfil_vozes.json").read_text(
                                 encoding="utf-8"))
        mestre.write_text(json.dumps(
            {"vozes": perfil["vozes"]}, ensure_ascii=False), encoding="utf-8")

        novos = bv.importar_catalogo(mestre, bv.ler_indice(),
                                     pasta=self.catalogo)

        self.assertEqual(novos, 1)
        self.assertEqual(bv.ler_indice()["vozes"][0]["categoria"],
                         "adulto_m")


class TestGeneroDaVoz(unittest.TestCase):
    def test_f0_fora_da_zona_ambigua_decide_sozinho(self):
        self.assertEqual(bv._genero_da_voz(200.0, 1100.0), "f")
        self.assertEqual(bv._genero_da_voz(120.0, 1700.0), "m")

    def test_na_zona_ambigua_decide_o_centroide(self):
        self.assertEqual(bv._genero_da_voz(155.0, 1600.0), "f")
        self.assertEqual(bv._genero_da_voz(155.0, 1100.0), "m")
        self.assertEqual(bv._genero_da_voz(155.0, 1300.0), "")

    def test_sem_f0_decide_o_centroide(self):
        self.assertEqual(bv._genero_da_voz(0.0, 1600.0), "f")
        self.assertEqual(bv._genero_da_voz(0.0, 1100.0), "m")
        self.assertEqual(bv._genero_da_voz(0.0, 0.0), "")


class TestF0NaFaixa(unittest.TestCase):
    def test_aceita_f0_dentro_da_faixa_da_categoria(self):
        self.assertTrue(bv._f0_na_faixa("adulto_f", 200.0))
        self.assertTrue(bv._f0_na_faixa("adulto_m", 120.0))

    def test_rejeita_f0_fora_da_faixa_da_categoria(self):
        self.assertFalse(bv._f0_na_faixa("adulto_f", 300.0))
        self.assertFalse(bv._f0_na_faixa("idoso_f", 100.0))

    def test_sem_medida_ou_categoria_desconhecida_aceita(self):
        self.assertTrue(bv._f0_na_faixa("adulto_f", 0.0))
        self.assertTrue(bv._f0_na_faixa("narrador", 200.0))


class TestIndexarCatalogoNoLugar(unittest.TestCase):
    """O catálogo passa a ser o banco, sem copiar as gravações.

    `voices/banco_de_vozes` já é a pasta das vozes: importá-la com `--catalogo`
    duplicaria 140 WAV dentro dela. O `--indexar` escreve o `indice.json` e
    aponta `wav` para os ficheiros que lá estão; a pasta `narrador/` entra na
    categoria de narração e as cópias 24 kHz mono substituem os originais.
    """

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.raiz = Path(self.tmp.name)
        self.catalogo = self.raiz / "banco_de_vozes"
        patcher = mock.patch.object(settings, "VOICE_BANK_DIR", self.catalogo)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.addCleanup(voice_bank.vozes, True)

    def _voz(self, pasta: str, voz_id: str, *, idade: int, gender: str,
             duracao: float = 3.0, freq: float = 200.0) -> Path:
        import soundfile as sf

        destino = self.catalogo / pasta
        destino.mkdir(parents=True, exist_ok=True)
        sr = 24000
        t = np.arange(int(duracao * sr)) / sr
        fala = (0.3 * np.sin(2 * np.pi * freq * t)).astype("float32")
        wav = f"{voz_id}.wav"
        sf.write(str(destino / wav), fala, sr)
        perfil_path = destino / "perfil_vozes.json"
        perfil = (json.loads(perfil_path.read_text(encoding="utf-8"))
                  if perfil_path.is_file()
                  else {"categoria": pasta, "pasta": pasta, "vozes": []})
        perfil.setdefault("vozes", []).append({
            "id": voz_id, "folder": pasta, "name": voz_id.title(),
            "gender": gender, "age": idade, "accent": "Lisboa",
            "timbre": "Claro", "suggestedRole": "Narrador",
            "sampleSentence": "Esta é a frase pedida ao Gemini.",
            "audioFilename": wav, "ttsVoiceRef": "Kore",
            "ttsPrompt": "pt-PT",
        })
        perfil_path.write_text(json.dumps(perfil, ensure_ascii=False),
                               encoding="utf-8")
        return destino / wav

    def _narrador(self, nome: str, *, duracao: float, sr: int = 24000,
                  canais: int = 1, freq: float = 150.0) -> Path:
        import soundfile as sf

        pasta = self.catalogo / "narrador"
        pasta.mkdir(parents=True, exist_ok=True)
        t = np.arange(int(duracao * sr)) / sr
        fala = (0.3 * np.sin(2 * np.pi * freq * t)).astype("float32")
        dados = fala if canais == 1 else np.column_stack([fala, fala])
        sf.write(str(pasta / nome), dados, sr)
        return pasta / nome

    def test_indexa_no_lugar_e_inclui_a_pasta_narrador(self):
        self._voz("08_homens_adultos", "gemini_48", idade=48,
                  gender="masculino", freq=110.0)
        # A mesma voz do catálogo, colocada em `narrador/` pelo utilizador.
        self._narrador("gemini_48.wav", duracao=4.0, freq=110.0)
        # O mesmo áudio em duas resoluções: uma só voz de narração.
        self._narrador("PT_Marcos_Fernandes.wav", duracao=3.5, sr=44100,
                       canais=2, freq=120.0)
        self._narrador("local_pt_marcos_fernandes.wav", duracao=3.5,
                       freq=120.0)
        self._narrador("Patrícia Lourenço.wav", duracao=3.0, sr=44100,
                       canais=2, freq=220.0)
        self._narrador("local_patricia_lourenco.wav", duracao=3.0,
                       freq=220.0)

        self.assertEqual(bv.main(["--indexar"]), 0)

        vozes = voice_bank.vozes(forcar=True)
        self.assertEqual(len(vozes), 4)
        self.assertEqual(sum(1 for v in vozes if v["categoria"] == "narrador"),
                         3)
        # O catálogo não foi copiado para `adulto_m/`: o índice aponta para o
        # ficheiro que já existia.
        self.assertFalse((self.catalogo / "adulto_m").exists())
        self.assertTrue(all((self.catalogo / v["wav"]).is_file()
                            for v in vozes))
        # A voz do catálogo continua em adulto_m e ganha uma entrada própria
        # de narração (o mesmo id do catálogo não pode ser substituído).
        ids = {v["id"] for v in vozes}
        self.assertIn("gemini_48", ids)
        self.assertIn("gemini_48_narrador", ids)
        antonio = voice_bank.entrada_por_id("gemini_48_narrador")
        self.assertEqual(antonio["nome"], "Gemini_48")
        self.assertEqual(antonio["genero"], "m")
        narrador = voice_bank.escolher("narrator", "Voz masculina, madura")
        self.assertEqual(narrador["categoria"], "narrador")
        self.assertEqual(narrador["genero"], "m")

    def test_reindexar_encaminha_o_progresso_e_atualiza_o_indice(self):
        """A app reindexa pelo módulo e recebe o relatório, sem imprimir."""
        self._voz("08_homens_adultos", "gemini_48", idade=48,
                  gender="masculino")
        linhas: list[str] = []

        total = voice_bank.reindexar(log_fn=linhas.append)

        self.assertEqual(total, 1)
        self.assertFalse(voice_bank.indice_desatualizado())
        self.assertTrue(any("Catálogo no lugar" in linha for linha in linhas))
        self.assertTrue(any("✅ Índice" in linha for linha in linhas))

    def test_reutiliza_metricas_quando_o_wav_nao_mudou(self):
        self._voz("08_homens_adultos", "gemini_48", idade=48,
                  gender="masculino")
        bv.indexar_catalogo(self.catalogo)
        antes = voice_bank.vozes(forcar=True)[0]
        self.assertTrue(antes.get("wav_hash"))
        self.assertTrue(antes.get("wav_mtime_ns"))
        self.assertTrue(antes.get("wav_bytes"))

        linhas: list[str] = []
        with mock.patch.object(bv, "_medir_no_lugar",
                               side_effect=AssertionError("não devia medir")):
            total = bv.indexar_catalogo(self.catalogo, log_fn=linhas.append)

        self.assertEqual(total, 1)
        depois = voice_bank.vozes(forcar=True)[0]
        for chave in ("f0_hz", "duracao_s", "amostragem", "genero_medido"):
            self.assertEqual(depois[chave], antes[chave])
        self.assertTrue(any("1 reutilizadas, 0 medidas" in linha
                            for linha in linhas))

    def test_reindexar_preserva_voz_marcada_como_nao_utilizavel(self):
        self._voz("08_homens_adultos", "gemini_48", idade=48,
                  gender="masculino")
        bv.indexar_catalogo(self.catalogo)
        indice = self.catalogo / "indice.json"
        dados = json.loads(indice.read_text(encoding="utf-8"))
        for voz in dados["vozes"]:
            voz["utilizavel"] = False
            voz["motivo_desutilizacao"] = "teste"
        indice.write_text(json.dumps(dados, ensure_ascii=False, indent=2),
                          encoding="utf-8")
        self.assertEqual(voice_bank.vozes(forcar=True), [])

        with mock.patch.object(bv, "_medir_no_lugar",
                               side_effect=AssertionError("não devia medir")):
            total = bv.indexar_catalogo(self.catalogo)

        self.assertEqual(total, 1)
        cru = json.loads(indice.read_text(encoding="utf-8"))
        entrada = cru["vozes"][0]
        self.assertIs(entrada.get("utilizavel"), False)
        self.assertEqual(entrada.get("motivo_desutilizacao"), "teste")
        self.assertEqual(voice_bank.vozes(forcar=True), [])

    def test_reindexar_preserva_a_transcricao_da_voz(self):
        """O `texto` (clonagem ICL) não pode desaparecer numa reindexação."""
        self._voz("08_homens_adultos", "gemini_48", idade=48,
                  gender="masculino")
        bv.indexar_catalogo(self.catalogo)
        indice = self.catalogo / "indice.json"
        dados = json.loads(indice.read_text(encoding="utf-8"))
        for voz in dados["vozes"]:
            voz["texto"] = "Bom dia, esta é a minha voz."
            voz["texto_origem"] = "asr:faster-whisper-medium"
        indice.write_text(json.dumps(dados, ensure_ascii=False, indent=2),
                          encoding="utf-8")

        with mock.patch.object(bv, "_medir_no_lugar",
                               side_effect=AssertionError("não devia medir")):
            total = bv.indexar_catalogo(self.catalogo)

        self.assertEqual(total, 1)
        voz = voice_bank.vozes(forcar=True)[0]
        self.assertEqual(voz["texto"], "Bom dia, esta é a minha voz.")
        self.assertEqual(voz["texto_origem"], "asr:faster-whisper-medium")

    def test_reindexar_descarta_transcricao_quando_o_audio_muda(self):
        """Um WAV substituído não herda a transcrição do áudio antigo."""
        import soundfile as sf

        wav = self._voz("08_homens_adultos", "gemini_48", idade=48,
                        gender="masculino")
        bv.indexar_catalogo(self.catalogo)
        indice = self.catalogo / "indice.json"
        dados = json.loads(indice.read_text(encoding="utf-8"))
        for voz in dados["vozes"]:
            voz["texto"] = "Texto do áudio antigo."
        indice.write_text(json.dumps(dados, ensure_ascii=False, indent=2),
                          encoding="utf-8")
        sr = 24000
        t = np.arange(int(3.0 * sr)) / sr
        sf.write(str(wav),
                 (0.3 * np.sin(2 * np.pi * 160.0 * t)).astype("float32"), sr)

        total = bv.indexar_catalogo(self.catalogo)

        self.assertEqual(total, 1)
        voz = voice_bank.vozes(forcar=True)[0]
        self.assertEqual(voz["texto"], "")
        self.assertNotIn("texto_origem", voz)

    def test_reindexar_preserva_transcricao_sem_hash_anterior(self):
        """Um índice antigo, sem `wav_hash`, conserva o `texto` na reindexação."""
        self._voz("08_homens_adultos", "gemini_48", idade=48,
                  gender="masculino")
        bv.indexar_catalogo(self.catalogo)
        indice = self.catalogo / "indice.json"
        dados = json.loads(indice.read_text(encoding="utf-8"))
        for voz in dados["vozes"]:
            voz["texto"] = "Texto sem hash."
            voz["texto_origem"] = "asr:teste"
            voz.pop("wav_hash", None)
        indice.write_text(json.dumps(dados, ensure_ascii=False, indent=2),
                          encoding="utf-8")

        total = bv.indexar_catalogo(self.catalogo)

        self.assertEqual(total, 1)
        voz = voice_bank.vozes(forcar=True)[0]
        self.assertEqual(voz["texto"], "Texto sem hash.")
        self.assertEqual(voz["texto_origem"], "asr:teste")

    def test_leia_me_conta_so_vozes_ativas(self):
        """As desativadas aparecem à parte e não contam para as metas."""
        self._voz("07_mulheres_adultas", "gemini_a", idade=40,
                  gender="feminino")
        self._voz("07_mulheres_adultas", "gemini_b", idade=45,
                  gender="feminino")
        bv.indexar_catalogo(self.catalogo)
        indice = self.catalogo / "indice.json"
        dados = json.loads(indice.read_text(encoding="utf-8"))
        for voz in dados["vozes"]:
            if voz["id"] == "gemini_b":
                voz["utilizavel"] = False
                voz["motivo_desutilizacao"] = "teste"
        indice.write_text(json.dumps(dados, ensure_ascii=False, indent=2),
                          encoding="utf-8")
        dados = json.loads(indice.read_text(encoding="utf-8"))

        bv.escrever_leia_me(dados)

        texto = (self.catalogo / "LEIA-ME.md").read_text(encoding="utf-8")
        self.assertIn("| 1 (1 desativadas) |", texto)
        self.assertIn("| adulto_f | 1 | 20 | 19 |", texto)

    def test_reindexar_mantem_vozes_importadas_de_corpus(self):
        """A reindexação do catálogo não pode apagar as vozes do --fonte."""
        import soundfile as sf

        self._voz("08_homens_adultos", "gemini_48", idade=48,
                  gender="masculino")
        bv.indexar_catalogo(self.catalogo)
        pasta = self.catalogo / "adulto_f"
        pasta.mkdir(parents=True, exist_ok=True)
        wav = pasta / "falar_686.wav"
        sr = 24000
        t = np.arange(int(3.0 * sr)) / sr
        sf.write(str(wav), (0.3 * np.sin(2 * np.pi * 200.0 * t)).astype("float32"),
                 sr)
        indice = self.catalogo / "indice.json"
        dados = json.loads(indice.read_text(encoding="utf-8"))
        dados["vozes"].append({
            "id": "falar_686", "categoria": "adulto_f", "genero": "f",
            "genero_corpus": "f", "idade": 43, "wav": "adulto_f/falar_686.wav",
            "texto": "Senhor presidente, senhores deputados.",
            "fonte": "falar", "fonte_dataset": "inesc-id/FalAR-TTS",
            "fonte_url": "https://hf.co/datasets/inesc-id/FalAR-TTS",
            "licenca": "CC BY 4.0", "credito": "FalAR-TTS", "falante": "686",
            "f0_hz": 200.0, "duracao_s": 3.0,
        })
        indice.write_text(json.dumps(dados, ensure_ascii=False, indent=2),
                          encoding="utf-8")

        total = bv.indexar_catalogo(self.catalogo)

        self.assertEqual(total, 2)
        voz = voice_bank.entrada_por_id("falar_686")
        self.assertIsNotNone(voz)
        self.assertEqual(voz["fonte"], "falar")
        self.assertEqual(voz["texto"], "Senhor presidente, senhores deputados.")
        self.assertEqual(voz["licenca"], "CC BY 4.0")
        # Sem o WAV, a voz importada sai do índice.
        wav.unlink()
        self.assertEqual(bv.indexar_catalogo(self.catalogo), 1)
        self.assertIsNone(voice_bank.entrada_por_id("falar_686"))

    def test_mede_apenas_a_voz_nova(self):
        self._voz("08_homens_adultos", "gemini_48", idade=48,
                  gender="masculino")
        bv.indexar_catalogo(self.catalogo)
        self._voz("07_mulheres_adultas", "gemini_29", idade=29,
                  gender="feminino")

        linhas: list[str] = []
        with mock.patch.object(bv, "_medir_no_lugar",
                               wraps=bv._medir_no_lugar) as medir:
            total = bv.indexar_catalogo(self.catalogo, log_fn=linhas.append)

        self.assertEqual(total, 2)
        self.assertEqual(medir.call_count, 1)
        self.assertTrue(any("1 reutilizadas, 1 medidas" in linha
                            for linha in linhas))

    def test_remede_a_voz_cujo_wav_mudou(self):
        import soundfile as sf

        wav = self._voz("08_homens_adultos", "gemini_48", idade=48,
                        gender="masculino", freq=110.0)
        bv.indexar_catalogo(self.catalogo)
        antes = voice_bank.vozes(forcar=True)[0]["f0_hz"]

        sr = 24000
        t = np.arange(int(3.0 * sr)) / sr
        novo = (0.3 * np.sin(2 * np.pi * 220.0 * t)).astype("float32")
        sf.write(str(wav), novo, sr)
        futuro = time.time() + 5
        os.utime(wav, (futuro, futuro))

        linhas: list[str] = []
        with mock.patch.object(bv, "_medir_no_lugar",
                               wraps=bv._medir_no_lugar) as medir:
            bv.indexar_catalogo(self.catalogo, log_fn=linhas.append)

        self.assertEqual(medir.call_count, 1)
        depois = voice_bank.vozes(forcar=True)[0]["f0_hz"]
        self.assertNotEqual(depois, antes)
        self.assertAlmostEqual(depois, 220.0, delta=25.0)

    def test_indice_antigo_sem_assinatura_reutiliza_se_o_wav_e_antigo(self):
        self._voz("08_homens_adultos", "gemini_48", idade=48,
                  gender="masculino")
        bv.indexar_catalogo(self.catalogo)

        indice = self.catalogo / "indice.json"
        dados = json.loads(indice.read_text(encoding="utf-8"))
        for voz in dados["vozes"]:
            voz.pop("wav_hash", None)
            voz.pop("wav_mtime_ns", None)
            voz.pop("wav_bytes", None)
        # Reescrito agora: o índice fica mais novo do que o WAV, como no
        # índice criado por uma versão anterior a esta assinatura.
        indice.write_text(json.dumps(dados, ensure_ascii=False), encoding="utf-8")

        linhas: list[str] = []
        with mock.patch.object(bv, "_medir_no_lugar",
                               side_effect=AssertionError("não devia medir")):
            total = bv.indexar_catalogo(self.catalogo, log_fn=linhas.append)

        self.assertEqual(total, 1)
        self.assertTrue(any("1 reutilizadas, 0 medidas" in linha
                            for linha in linhas))
        self.assertTrue(all(v.get("wav_mtime_ns")
                            for v in voice_bank.vozes(forcar=True)))

    def test_indice_antigo_com_wav_mais_novo_remede(self):
        """Sem assinatura, um WAV posterior ao índice obriga a medir outra vez."""
        wav = self._voz("08_homens_adultos", "gemini_48", idade=48,
                        gender="masculino")
        bv.indexar_catalogo(self.catalogo)

        indice = self.catalogo / "indice.json"
        dados = json.loads(indice.read_text(encoding="utf-8"))
        for voz in dados["vozes"]:
            voz.pop("wav_hash", None)
            voz.pop("wav_mtime_ns", None)
            voz.pop("wav_bytes", None)
        indice.write_text(json.dumps(dados, ensure_ascii=False), encoding="utf-8")
        futuro = time.time() + 5
        os.utime(wav, (futuro, futuro))

        linhas: list[str] = []
        with mock.patch.object(bv, "_medir_no_lugar",
                               wraps=bv._medir_no_lugar) as medir:
            bv.indexar_catalogo(self.catalogo, log_fn=linhas.append)

        self.assertEqual(medir.call_count, 1)
        self.assertTrue(any("0 reutilizadas, 1 medidas" in linha
                            for linha in linhas))

    def test_reutiliza_metricas_do_narrador(self):
        self._voz("08_homens_adultos", "gemini_48", idade=48,
                  gender="masculino")
        self._narrador("PT_Marcos_Fernandes.wav", duracao=3.5, freq=120.0)
        bv.indexar_catalogo(self.catalogo)

        linhas: list[str] = []
        with mock.patch.object(bv, "_medir_no_lugar",
                               side_effect=AssertionError("não devia medir")):
            total = bv.indexar_catalogo(self.catalogo, log_fn=linhas.append)

        self.assertEqual(total, 2)
        self.assertTrue(any("2 reutilizadas, 0 medidas" in linha
                            for linha in linhas))

    def test_worker_da_app_reindexa_e_relata_no_registo(self):
        """O caminho do arranque: a thread da app usa o índice do banco."""
        from ui.app import AudiobookController

        self._voz("08_homens_adultos", "gemini_48", idade=48,
                  gender="masculino")
        app = AudiobookController.__new__(AudiobookController)
        mensagens: list[str] = []
        app.log = mensagens.append

        app._reindex_voice_bank_worker()

        self.assertFalse(voice_bank.indice_desatualizado())
        self.assertTrue(any("1 voz(es) (+1 nova(s))" in m
                            for m in mensagens))

    def test_verificacao_do_arranque_dispara_a_thread(self):
        """Do aviso de índice atrasado até ao registo final, sem mocks."""
        from ui.app import AudiobookController

        self._voz("08_homens_adultos", "gemini_48", idade=48,
                  gender="masculino")
        app = AudiobookController.__new__(AudiobookController)
        app.user_settings = {}
        mensagens: list[str] = []
        app.log = mensagens.append

        app._check_voice_bank_index()
        app._bank_reindex_thread.join(60)

        self.assertFalse(app._bank_reindex_thread.is_alive())
        self.assertFalse(voice_bank.indice_desatualizado())
        self.assertTrue(any("reindexar em segundo plano" in m
                            for m in mensagens))
        self.assertTrue(any("1 voz(es) (+1 nova(s))" in m
                            for m in mensagens))

    def test_categoria_continua_a_sair_da_idade(self):
        self._voz("05_mulheres_jovens", "gemini_29", idade=29,
                  gender="feminino")

        bv.indexar_catalogo(self.catalogo)

        voz = voice_bank.vozes(forcar=True)[0]
        self.assertEqual(voz["categoria"], "adulto_f")
        self.assertGreater(voz["f0_hz"], 0)
        self.assertEqual(voz["texto"], "")
        self.assertEqual(voz["texto_catalogo"],
                         "Esta é a frase pedida ao Gemini.")

    def test_pasta_que_nao_e_o_banco_avisa(self):
        self._voz("08_homens_adultos", "gemini_48", idade=48,
                  gender="masculino")
        outra = self.raiz / "outra"
        with mock.patch.object(settings, "VOICE_BANK_DIR", outra):
            bv.indexar_catalogo(self.catalogo)
        self.assertTrue((self.catalogo / "indice.json").is_file())

    def test_avisa_quando_o_catalogo_muda_depois_do_indice(self):
        self._voz("08_homens_adultos", "gemini_48", idade=48,
                  gender="masculino")
        bv.indexar_catalogo(self.catalogo)
        self.assertFalse(voice_bank.indice_desatualizado())
        self.assertEqual(voice_bank.aviso_indice_desatualizado(), "")

        # Uma voz nova no narrador (sem perfil) tem de obrigar ao --indexar.
        novo = self._narrador("Nova Narradora.wav", duracao=3.2, freq=210.0)
        time.sleep(0.05)
        os.utime(novo)                 # agora: mais recente que o índice

        self.assertTrue(voice_bank.indice_desatualizado())
        self.assertIn("--indexar", voice_bank.aviso_indice_desatualizado())

        bv.indexar_catalogo(self.catalogo)
        self.assertFalse(voice_bank.indice_desatualizado())

    def test_audio_substituido_com_mesmo_mtime_e_tamanho_avisa(self):
        """Conteúdo diferente não se esconde atrás de mtime e tamanho iguais."""
        import soundfile as sf

        wav = self._voz("08_homens_adultos", "gemini_48", idade=48,
                        gender="masculino", freq=110.0)
        bv.indexar_catalogo(self.catalogo)
        antes = voice_bank.vozes(forcar=True)[0]
        estado = wav.stat()

        sr = 24000
        t = np.arange(int(3.0 * sr)) / sr
        outro = (0.3 * np.sin(2 * np.pi * 220.0 * t)).astype("float32")
        sf.write(str(wav), outro, sr)
        os.utime(wav, ns=(estado.st_atime_ns, estado.st_mtime_ns))

        novo = wav.stat()
        self.assertEqual(novo.st_size, estado.st_size)
        self.assertEqual(novo.st_mtime_ns, estado.st_mtime_ns)
        self.assertNotEqual(voice_bank.hash_audio(wav), antes["wav_hash"])
        self.assertTrue(voice_bank.indice_desatualizado())

        with mock.patch.object(bv, "_medir_no_lugar",
                               wraps=bv._medir_no_lugar) as medir:
            bv.indexar_catalogo(self.catalogo)

        self.assertEqual(medir.call_count, 1)
        depois = voice_bank.vozes(forcar=True)[0]
        self.assertNotEqual(depois["f0_hz"], antes["f0_hz"])
        self.assertNotEqual(depois["wav_hash"], antes["wav_hash"])

    def test_substituir_um_wav_indexado_avisa(self):
        wav = self._voz("08_homens_adultos", "gemini_48", idade=48,
                        gender="masculino")
        bv.indexar_catalogo(self.catalogo)

        futuro = time.time() + 5
        os.utime(wav, (futuro, futuro))

        self.assertTrue(voice_bank.indice_desatualizado())

    def test_voz_apagada_do_catalogo_avisa(self):
        wav = self._voz("08_homens_adultos", "gemini_48", idade=48,
                        gender="masculino")
        bv.indexar_catalogo(self.catalogo)

        wav.unlink()

        self.assertTrue(voice_bank.indice_desatualizado())

    def test_indice_em_falta_avisa_e_banco_importado_nao(self):
        self._voz("08_homens_adultos", "gemini_48", idade=48,
                  gender="masculino")
        self.assertTrue(voice_bank.indice_desatualizado())

        importada = self.raiz / "importado"
        (importada / "adulto_m").mkdir(parents=True)
        (importada / "indice.json").write_text(
            json.dumps({"versao": 1, "vozes": []}), encoding="utf-8")
        with mock.patch.object(settings, "VOICE_BANK_DIR", importada):
            self.assertFalse(voice_bank.indice_desatualizado())
            self.assertEqual(voice_bank.aviso_indice_desatualizado(), "")


class TestTranscricaoCobreAudio(unittest.TestCase):
    """O importador não aceita texto que só cubra parte do áudio.

    Caso real (falar_516): 20,17 s de áudio com 165 caracteres do 1.º segmento
    STM (8,8 car./s de fala ativa). As vozes legítimas mais lentas dão 11,6
    (`falar_516` corrigida) e 11,7 (`falar_420`) car./s.
    """

    COMPLETO_516 = (
        "Resulta da separação de temas que saiu agora do divórcio recente "
        "com o PSD e, portanto, na separação de bens, calhou a educação "
        "como reduto ideológico ao CDS, ou se se trata, sim, de um luto "
        "pelo legado de um noncrato."
    )
    TRUNCADO_516 = (
        "Resulta da separação de temas que saiu agora do divórcio recente "
        "com o PSD e, portanto, na separação de bens, calhou a educação "
        "como reduto ideológico ao CDS, ou se."
    )

    def test_texto_truncado_da_falar_516_e_rejeitado(self):
        duracao_fala = 20.17 * 0.93          # 18,76 s com fala

        self.assertFalse(bv._transcricao_cobre_audio(
            self.TRUNCADO_516, duracao_fala))

    def test_texto_completo_da_falar_516_e_aceite(self):
        duracao_fala = 20.17 * 0.93

        self.assertTrue(bv._transcricao_cobre_audio(
            self.COMPLETO_516, duracao_fala))

    def test_voz_lenta_legitima_e_aceite(self):
        # falar_420: 79 caracteres em 7,48 s (6,73 s com fala), 11,7 car./s.
        self.assertTrue(bv._transcricao_cobre_audio("x" * 79, 7.48 * 0.90))

    def test_texto_vazio_ou_duracao_nula_e_rejeitado(self):
        self.assertFalse(bv._transcricao_cobre_audio("", 10.0))
        self.assertFalse(bv._transcricao_cobre_audio("alguma coisa", 0.0))

    def test_duracao_com_fala_ignora_silencio(self):
        import soundfile as sf

        with tempfile.TemporaryDirectory() as tmp:
            sr = 24000
            t = np.arange(int(2 * sr)) / sr
            fala = (0.3 * np.sin(2 * np.pi * 190 * t)).astype("float32")
            caminho = Path(tmp) / "com_silencio.wav"
            sf.write(str(caminho), np.concatenate([
                fala, np.zeros(int(8 * sr), dtype="float32")]), sr)

            duracao = bv._duracao_com_fala_s(caminho, 10.0)

        self.assertAlmostEqual(duracao, 2.0, places=1)


class TestConstruirFonteValidaCobertura(unittest.TestCase):
    """O fluxo do `construir_fonte` rejeita trechos cujo texto não cobre o áudio."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.raiz = Path(self.tmp.name)
        self.banco = self.raiz / "banco"
        patcher = mock.patch.object(settings, "VOICE_BANK_DIR", self.banco)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.addCleanup(voice_bank.vozes, True)
        self.origem = self.raiz / "origem.wav"
        self._wav(self.origem, 16.0)

    def _wav(self, caminho: Path, duracao: float, sr: int = 24000) -> None:
        import soundfile as sf

        caminho.parent.mkdir(parents=True, exist_ok=True)
        t = np.arange(int(duracao * sr)) / sr
        fala = (0.3 * np.sin(2 * np.pi * 190 * t)).astype("float32")
        sf.write(str(caminho), fala, sr)

    def _linha(self, stm: str,
               ref: str = "texto de referência da linha") -> dict:
        return {"row": {
            "file_name": [{"src": "http://exemplo/audio.wav"}],
            "ref_trans_clean": ref,
            "raw_stm_content": stm,
            "age": "30",
            "gender": "female",
            "speaker_id": "516",
            "cer": "0.1",
        }}

    def _construir(self, linha: dict, audicoes: int = 2,
                   duracao_linha: float = 16.0) -> int:
        def importar(origem, destino, inicio=None, fim=None, ajuste=1.0,
                     duracao_min=6.0):
            dur = duracao_linha if inicio is None else (fim - inicio)
            self._wav(Path(destino), dur)
            return {"duracao_s": round(dur, 2), "rms": 0.2, "f0_hz": 190.0,
                    "amostragem": 24000}

        def descarregar(url, tmp):
            Path(tmp).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(self.origem, tmp)
            return True

        pagina = {"rows": [linha], "num_rows_total": 1}
        with mock.patch.object(bv, "paginas", return_value=pagina), \
                mock.patch.object(bv, "_descarregar", side_effect=descarregar), \
                mock.patch.object(bv, "_importar_audio", side_effect=importar), \
                mock.patch.object(bv, "_medir_neutralidade", return_value={
                    "neutralidade": 1.0, "genero": "f", "f0_hz": 190.0,
                    "centroide_hz": 1500.0}), \
                mock.patch.object(bv, "_f0_na_faixa", return_value=True):
            return bv.construir_fonte(
                "falar", ["adulto_f"], 1, {"versao": 1, "vozes": []},
                max_pedidos=1, pausa=0.0, audicoes=audicoes)

    def test_linha_inteira_com_texto_de_referencia_e_preferida(self):
        # O ref_trans_clean cobre os 16 s: a linha inteira ganha aos segmentos,
        # mesmo com o 1.º segmento a cobrir o seu corte de 8 s.
        ref = (
            "Esta é a transcrição completa da linha inteira, que cobre todo "
            "o áudio de dezasseis segundos e serve de referência para a "
            "clonagem de voz no banco, sem texto truncado nem segmentos."
        )
        stm = (
            "audio/0001.wav 1 516 0.000 8.000 <o,f0,unknown> "
            "Resulta da separação de temas, ou se.\n"
            "audio/0001.wav 1 516 8.400 16.000 <o,f0,unknown> "
            "Trata-se de um luto pelo legado de Nuno Crato, disse ontem no "
            "parlamento, e o país inteiro ouviu."
        )

        adicionados = self._construir(self._linha(stm, ref))

        self.assertEqual(adicionados, 1)
        voz = bv.ler_indice()["vozes"][0]
        self.assertEqual(voz["texto"], ref)
        self.assertAlmostEqual(voz["duracao_s"], 16.0, places=1)

    def test_linha_real_da_falar_516_fica_com_texto_completo(self):
        # Linha 0002 do FalAR-TTS, falante 516 (o caso que era truncado):
        # 20,17 s de áudio e o ref_trans_clean completo (220 caracteres).
        ref = (
            "resulta da separação de temas que saiu agora do divórcio "
            "recente com o PSD e se, portanto, na separação de bens calhou "
            "a educação, como reduto ideológico, ao CDS, ou se se trata, "
            "sim, de um luto pelo legado de Nuno Crato"
        )
        stm = (
            "audio/13_1_21_4_0002.wav 1 516 0.031 14.209 <o,f0,unknown> "
            "Resulta da separação de temas que saiu agora do divórcio recente "
            "com o PSD e, portanto, na separação de bens, calhou a educação "
            "como reduto ideológico ao CDS, ou se.\n"
            "audio/13_1_21_4_0002.wav 1 516 14.749 19.724 <o,f0,unknown> "
            "Trata-se de um luto pelo legado de Nuno Crat."
        )

        adicionados = self._construir(self._linha(stm, ref), audicoes=3,
                                      duracao_linha=20.17)

        self.assertEqual(adicionados, 1)
        voz = bv.ler_indice()["vozes"][0]
        self.assertEqual(voz["texto"], ref)
        self.assertIn("se trata", voz["texto"])
        self.assertAlmostEqual(voz["duracao_s"], 20.17, places=1)

    def test_segmento_com_texto_curto_e_rejeitado_e_fica_o_completo(self):
        # Sem linha inteira válida (o ref não cobre os 16 s): o 1.º segmento
        # tem 44 car. em 8 s (5,5 car./s), não cobre; o 2.º tem 96 car. em
        # 7,6 s (12,6 car./s), cobre.
        stm = (
            "audio/0001.wav 1 516 0.000 8.000 <o,f0,unknown> "
            "Resulta da separação de temas, ou se.\n"
            "audio/0001.wav 1 516 8.400 16.000 <o,f0,unknown> "
            "Trata-se de um luto pelo legado de Nuno Crato, disse ontem no "
            "parlamento, e o país inteiro ouviu."
        )

        adicionados = self._construir(self._linha(stm))

        self.assertEqual(adicionados, 1)
        vozes = bv.ler_indice()["vozes"]
        self.assertEqual(len(vozes), 1)
        self.assertIn("Trata-se de um luto", vozes[0]["texto"])
        self.assertNotIn("ou se.", vozes[0]["texto"])
        self.assertAlmostEqual(vozes[0]["duracao_s"], 7.6, places=1)
        self.assertFalse((self.banco / "_provas").exists())

    def test_nenhum_texto_a_cobrir_o_audio_nao_importa_voz(self):
        stm = ("audio/0001.wav 1 516 0.000 8.000 <o,f0,unknown> "
               "Resulta da separação de temas, ou se.")

        adicionados = self._construir(self._linha(stm), audicoes=1)

        self.assertEqual(adicionados, 0)
        self.assertEqual(bv.ler_indice()["vozes"], [])


class TestLinhaDeComando(unittest.TestCase):
    """O contrato do `--wav` na linha de comandos.

    Os exemplos do topo de `tools/banco_vozes.py` (e o comentário em
    `tts/voice_bank.py`) dizem `--wav a_minha_voz.wav --categoria adulto_f`,
    portanto `--categoria` tem de servir para importar — não só para o
    `--mover`/`--nomear`. Sem isso, o comando dos exemplos morria com
    «indica exatamente uma --categoria», sem nada a dizer porquê.
    """

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.raiz = Path(self.tmp.name)
        self.banco = self.raiz / "banco"
        patcher = mock.patch.object(settings, "VOICE_BANK_DIR", self.banco)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.addCleanup(voice_bank.vozes, True)
        self.audio = self.raiz / "a_minha_voz.wav"
        import soundfile as sf

        sr = 24000
        t = np.arange(int(14 * sr)) / sr
        fala = (0.3 * np.sin(2 * np.pi * 190 * t)
                * (1 + 0.4 * np.sin(2 * np.pi * 3 * t))).astype("float32")
        sf.write(str(self.audio), np.concatenate([
            np.zeros(int(0.5 * sr), dtype="float32"), fala,
            np.zeros(int(0.5 * sr), dtype="float32")]), sr)

    def test_categoria_importa_a_gravacao(self):
        codigo = bv.main(["--wav", str(self.audio), "--categoria", "narrador",
                          "--genero", "m", "--audicoes", "1"])

        self.assertEqual(codigo, 0)
        dados = bv.ler_indice()
        self.assertEqual(len(dados["vozes"]), 1)
        voz = dados["vozes"][0]
        self.assertEqual(voz["categoria"], "narrador")
        self.assertEqual(voz["genero"], "m")
        self.assertTrue((self.banco / voz["wav"]).is_file(), voz["wav"])
        # O LEIA-ME é a vista do banco: tem de ficar escrito na mesma execução.
        self.assertTrue((self.banco / "LEIA-ME.md").is_file())

    def test_sem_categoria_nao_importa_para_lado_nenhum(self):
        with self.assertRaises(SystemExit) as erro:
            bv.main(["--wav", str(self.audio), "--audicoes", "1"])

        self.assertEqual(erro.exception.code, 2)
        self.assertFalse(bv.ler_indice()["vozes"])

    def test_categoria_desconhecida_e_recusada(self):
        with self.assertRaises(SystemExit) as erro:
            bv.main(["--wav", str(self.audio), "--categoria", "narradores",
                     "--audicoes", "1"])

        self.assertEqual(erro.exception.code, 2)

    def test_categorias_com_mais_de_uma_e_recusado(self):
        with self.assertRaises(SystemExit) as erro:
            bv.main(["--wav", str(self.audio), "--categorias",
                     "adulto_f,adulto_m", "--audicoes", "1"])

        self.assertEqual(erro.exception.code, 2)

    def test_texto_que_nao_cobre_o_audio_e_recusado(self):
        codigo = bv.main(["--wav", str(self.audio), "--categoria", "narrador",
                          "--genero", "m", "--texto", "texto curto",
                          "--audicoes", "1"])

        self.assertEqual(codigo, 1)
        self.assertFalse(bv.ler_indice()["vozes"])
        self.assertFalse(list(self.banco.glob("narrador/*.wav")))

    def test_por_omissao_o_corpus_continua_a_pedir_todas(self):
        # `--categorias` passou a ter omissão None (o `--wav` precisa de
        # distinguir «não disse nada» de «disse todas»): o corpus não pode
        # ficar só com a lista vazia.
        parser_categorias = []
        with mock.patch.object(bv, "construir_fonte") as fonte:
            fonte.return_value = 0
            bv.main(["--fonte", "falar", "--por-categoria", "0"])
            parser_categorias = list(fonte.call_args.args[1])

        self.assertEqual(parser_categorias, list(voice_bank.CATEGORIAS))


if __name__ == "__main__":
    unittest.main()
