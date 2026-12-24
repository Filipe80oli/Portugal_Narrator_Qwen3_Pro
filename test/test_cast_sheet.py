# test/test_cast_sheet.py
# ── Folha de elenco: o que vai para a revisão antes de gerar ─────────────────
#
# A folha tem de mostrar a voz que o motor VAI usar, não a que está guardada:
# em design a voz do banco é ignorada (salvo escolha manual), em clone conta a
# voz do banco/âncora/WAV. Estes testes fixam essa distinção, os campos pedidos
# (personagem, voz, idade, sotaque, modo) e o formato CSV para Excel.

import csv
import tempfile
import unittest
from pathlib import Path

from core.cast_sheet import COLUNAS, escrever_csv, linhas_elenco
from ui.app import AudiobookController


def _voz(voz_id="v1", nome="Camila", idade=17, sotaque="Lisboa",
         texto="Frase de referência."):
    return {
        "id": voz_id,
        "nome": nome,
        "idade": idade,
        "sotaque": sotaque,
        "categoria": "jovem_f",
        "genero": "f",
        "texto": texto,
    }


class TestLinhasElenco(unittest.TestCase):
    def test_voz_do_banco_tem_os_campos_pedidos(self):
        personagens = {
            "casey": {
                "name": "Casey",
                "description": "Voz feminina, adolescente (17 anos).",
                "age": 17,
                "bank_voice": "v1",
                "voice_mode": "clone",
                "ref_audio": "voices/ancoras/anchor_casey_deadbeef.wav",
            }
        }

        linhas = linhas_elenco(
            personagens,
            vozes=lambda _vid: _voz(),
            modo_de=lambda _c: "clone",
            estado_de=lambda _cid, _c: "✅ pronta",
        )

        self.assertEqual(len(linhas), 1)
        linha = linhas[0]
        self.assertEqual(linha["Personagem"], "Casey")
        self.assertEqual(linha["Voz"], "Camila")
        self.assertEqual(linha["Idade (personagem)"], "17")
        self.assertEqual(linha["Idade (voz)"], "17")
        self.assertEqual(linha["Sotaque"], "Lisboa")
        self.assertEqual(linha["Modo"], "clone")
        self.assertEqual(linha["Clonagem"], "ICL")
        self.assertEqual(linha["Origem"], "banco")
        self.assertEqual(linha["Estado"], "✅ pronta")
        self.assertEqual(linha["ID da voz"], "v1")
        self.assertEqual(linha["Referência"], "anchor_casey_deadbeef.wav")

    def test_voz_sem_transcricao_clona_pelo_timbre(self):
        personagens = {
            "ana": {
                "name": "Ana",
                "description": "Voz feminina, adulta.",
                "bank_voice": "v1",
                "voice_mode": "clone",
            }
        }

        linha = linhas_elenco(
            personagens, vozes=lambda _vid: _voz(texto="")
        )[0]

        self.assertEqual(linha["Clonagem"], "timbre")

    def test_design_sem_escolha_manual_nao_mostra_voz_do_banco(self):
        personagens = {
            "casey": {
                "name": "Casey",
                "description": "Voz feminina, adolescente (17 anos).",
                "bank_voice": "v1",
                "voice_mode": "design",
                "ref_audio": "voices/ancoras/anchor_casey_deadbeef.wav",
            }
        }

        linha = linhas_elenco(personagens, vozes=lambda _vid: _voz())[0]

        self.assertEqual(linha["Voz"], "por descrição")
        self.assertEqual(linha["Origem"], "descrição")
        self.assertEqual(linha["Clonagem"], "")
        self.assertEqual(linha["ID da voz"], "")
        # O sotaque do banco não se aplica: a voz saiu da descrição.
        self.assertEqual(linha["Sotaque"], "pt-PT (descrição)")

    def test_design_com_escolha_manual_usa_o_prompt_do_banco(self):
        personagens = {
            "ana": {
                "name": "Ana",
                "description": "Voz feminina, adulta.",
                "bank_voice": "v1",
                "bank_voice_manual": True,
                "voice_mode": "design",
            }
        }

        linha = linhas_elenco(personagens, vozes=lambda _vid: _voz())[0]

        self.assertEqual(linha["Voz"], "Camila")
        self.assertEqual(linha["Origem"], "prompt do banco")
        self.assertEqual(linha["ID da voz"], "v1")
        self.assertEqual(linha["Sotaque"], "Lisboa")

    def test_clone_com_wav_proprio_mostra_o_ficheiro(self):
        personagens = {
            "ana": {
                "name": "Ana",
                "description": "Voz feminina, adulta.",
                "voice_mode": "clone",
                "ref_audio": "C:/vozes/minha_voz.wav",
            }
        }

        linha = linhas_elenco(personagens, vozes=lambda _vid: None)[0]

        self.assertEqual(linha["Voz"], "minha_voz")
        self.assertEqual(linha["Origem"], "WAV próprio")
        self.assertEqual(linha["Referência"], "minha_voz.wav")
        self.assertEqual(linha["Sotaque"], "")
        self.assertEqual(linha["ID da voz"], "")

    def test_idade_vem_da_descricao_quando_nao_ha_campo_age(self):
        personagens = {
            "mitch": {
                "name": "Mitch",
                "description": "Menino de 9 anos, curioso.",
                "voice_mode": "clone",
            }
        }

        linha = linhas_elenco(personagens)[0]

        self.assertEqual(linha["Idade (personagem)"], "9")

    def test_genero_cai_para_a_voz_quando_a_personagem_e_neutra(self):
        personagens = {
            "x": {
                "name": "X",
                "description": "Voz neutra.",
                "bank_voice": "v1",
                "voice_mode": "clone",
            }
        }

        linha = linhas_elenco(personagens, vozes=lambda _vid: _voz())[0]

        self.assertEqual(linha["Género"], "F")

    def test_modo_efetivo_do_motor_vem_do_callback(self):
        personagens = {
            "ana": {
                "name": "Ana",
                "description": "Voz feminina, adulta.",
                "voice_mode": "design",
                "ref_audio": "C:/vozes/minha_voz.wav",
            }
        }

        linha = linhas_elenco(
            personagens,
            modo_de=lambda _c: "clone",   # motor sem VoiceDesign
            vozes=lambda _vid: None,
        )[0]

        self.assertEqual(linha["Modo"], "clone")
        self.assertEqual(linha["Origem"], "WAV próprio")

    def test_ordem_do_livro_e_preservada(self):
        personagens = {
            "narrator": {"name": "Narrador", "voice_mode": "clone"},
            "casey": {"name": "Casey", "voice_mode": "clone"},
            "mitch": {"name": "Mitch", "voice_mode": "clone"},
        }

        linhas = linhas_elenco(personagens, vozes=lambda _vid: None)

        self.assertEqual([l["Personagem"] for l in linhas],
                         ["Narrador", "Casey", "Mitch"])


class TestControllerExport(unittest.TestCase):
    def test_exportar_folha_pela_logica_da_app(self):
        with tempfile.TemporaryDirectory() as tmp:
            destino = Path(tmp) / "Livro Teste - elenco.csv"
            app = AudiobookController.__new__(AudiobookController)
            app.characters = {
                "casey": {
                    "name": "Casey",
                    "description": "Voz feminina, adolescente (17 anos).",
                    "voice_mode": "clone",
                    "bank_voice": "v1",
                }
            }
            app.book_title = "Livro Teste"
            app.ui_read_character_values = lambda: None
            app.voice_mode_of = lambda _c: "clone"
            app.voice_status_for = lambda _cid, _c: {"label": "✅ pronta"}
            app.ui_get_title = lambda: "Livro Teste"
            app.ui_choose_cast_sheet_path = lambda _name: str(destino)
            app.remember_path = lambda *_args, **_kwargs: None
            app.log = lambda *_args, **_kwargs: None
            app.ui_show_info = lambda *_args, **_kwargs: None
            app.ui_show_warning = lambda *_args, **_kwargs: None
            app.ui_show_error = lambda *_args, **_kwargs: None

            escrito = app.export_cast_sheet()

            self.assertEqual(Path(escrito), destino)
            self.assertTrue(destino.is_file())
            with open(destino, encoding="utf-8-sig", newline="") as fh:
                linha = next(csv.DictReader(fh, delimiter=";"))
            self.assertEqual(linha["Personagem"], "Casey")
            self.assertEqual(linha["Modo"], "clone")
            self.assertEqual(linha["Estado"], "✅ pronta")


class TestCsv(unittest.TestCase):
    def test_csv_tem_bom_ponto_e_virgula_e_todos_os_campos(self):
        with tempfile.TemporaryDirectory() as tmp:
            destino = Path(tmp) / "elenco.csv"
            linhas = linhas_elenco(
                {"casey": {
                    "name": "Casey",
                    "description": "Voz feminina, adolescente (17 anos).",
                    "age": 17,
                    "bank_voice": "v1",
                    "voice_mode": "clone",
                }},
                vozes=lambda _vid: _voz(),
            )

            escrever_csv(destino, linhas)

            self.assertTrue(destino.read_bytes().startswith(b"\xef\xbb\xbf"))
            with open(destino, encoding="utf-8-sig", newline="") as fh:
                reader = csv.DictReader(fh, delimiter=";")
                self.assertEqual(tuple(reader.fieldnames), COLUNAS)
                lida = next(reader)
            self.assertEqual(lida["Personagem"], "Casey")
            self.assertEqual(lida["Voz"], "Camila")
            self.assertEqual(lida["Sotaque"], "Lisboa")
            self.assertEqual(lida["Modo"], "clone")


if __name__ == "__main__":
    unittest.main()
