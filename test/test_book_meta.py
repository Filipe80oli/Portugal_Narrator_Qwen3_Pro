# test/test_book_meta.py
# ─── Título/autor do ficheiro, capa e último diretório ───────────────────────
#
# "Contando Milagres - Nicholas Sparks.txt" passou a dar título e autor em
# campos separados. A capa escolhida é copiada para analyses/covers/ e o
# caminho fica no .analysis.json, para voltar a aparecer ao carregar a análise.
# O último diretório de cada diálogo é memorizado em config/recent_dirs.json.

import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from core import book_meta
from core.analysis_cache import (
    compute_book_hash, load_analysis, save_analysis, update_analysis_meta,
)
from core.book_meta import (
    book_stem, last_dir, remember_dir, split_title_author,
)
from ui.app import AudiobookController


class TestSplitTitleAuthor(unittest.TestCase):
    def test_separa_traco_central(self):
        self.assertEqual(
            split_title_author("Contando Milagres - Nicholas Sparks"),
            ("Contando Milagres", "Nicholas Sparks"),
        )

    def test_aceita_travessao_e_meia_risca(self):
        for sep in ("–", "—"):
            self.assertEqual(
                split_title_author(f"Contando Milagres {sep} Nicholas Sparks"),
                ("Contando Milagres", "Nicholas Sparks"),
            )

    def test_nao_parte_titulo_com_conjuncao(self):
        self.assertEqual(
            split_title_author("Harry Potter - e a Pedra Filosofal"),
            ("Harry Potter - e a Pedra Filosofal", ""),
        )
        self.assertEqual(
            split_title_author("O Senhor dos Anéis - A Irmandade do Anel"),
            ("O Senhor dos Anéis - A Irmandade do Anel", ""),
        )

    def test_ultimo_separador_e_o_autor(self):
        self.assertEqual(
            split_title_author("Série - Livro 2 - Autor Humano"),
            ("Série - Livro 2", "Autor Humano"),
        )

    def test_sem_separador_fica_tudo_no_titulo(self):
        self.assertEqual(split_title_author("Cem Anos de Solidão"),
                         ("Cem Anos de Solidão", ""))

    def test_remove_extensao(self):
        self.assertEqual(split_title_author("1984 - George Orwell.txt"),
                         ("1984", "George Orwell"))

    def test_nome_de_analise_nao_contamina_o_autor(self):
        caminho = (
            "C:/livros/Contando Milagres - Nicholas Sparks.analysis.json"
        )
        self.assertEqual(book_stem(caminho),
                         "Contando Milagres - Nicholas Sparks")
        self.assertEqual(split_title_author(caminho),
                         ("Contando Milagres", "Nicholas Sparks"))

    def test_pontos_no_titulo_nao_sao_extensao(self):
        self.assertEqual(book_stem("Sr. Ninguém"), "Sr. Ninguém")

    def test_by_como_ultimo_recurso(self):
        self.assertEqual(split_title_author("Livro by Stephen King"),
                         ("Livro", "Stephen King"))

    def test_numero_do_lado_direito_nao_e_autor(self):
        self.assertEqual(split_title_author("Saga - Livro 3"),
                         ("Saga - Livro 3", ""))


class TestRecentDirs(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.file = Path(self.tmp.name) / "recent_dirs.json"
        patcher = mock.patch.object(book_meta, "RECENT_FILE", self.file)
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_memoriza_a_pasta_do_ficheiro(self):
        livro = Path(self.tmp.name) / "livros" / "Conto.txt"
        livro.parent.mkdir()

        remember_dir(livro, "book")

        self.assertEqual(last_dir("book"), str(livro.parent))
        self.assertTrue(self.file.is_file())

    def test_cada_tipo_tem_a_sua_pasta(self):
        for nome in ("livros", "capas"):
            (Path(self.tmp.name) / nome).mkdir()
        remember_dir(Path(self.tmp.name) / "livros" / "a.txt", "book")
        remember_dir(Path(self.tmp.name) / "capas" / "a.jpg", "cover")

        self.assertIn("livros", last_dir("book"))
        self.assertIn("capas", last_dir("cover"))

    def test_pasta_apagada_nao_e_devolvida(self):
        pasta = Path(self.tmp.name) / "livros"
        pasta.mkdir()
        remember_dir(pasta, "book")
        pasta.rmdir()

        self.assertEqual(last_dir("book", "/fallback"), "/fallback")


class TestAnalysisMetadata(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        patcher = mock.patch("core.analysis_cache.ANALYSIS_DIR", self.root)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.book = self.root / "Contando Milagres - Nicholas Sparks.txt"
        self.book.write_text("Era uma vez.", encoding="utf-8")

    def test_save_analysis_guarda_titulo_autor_capa(self):
        saved = save_analysis(
            str(self.book), "Era uma vez.", {"narrator": {"name": "N"}},
            [{"text": "Era uma vez."}], "modelo",
            title="Contando Milagres", author="Nicholas Sparks",
            cover_path=str(self.root / "capa.png"),
        )
        data = load_analysis(saved)

        self.assertEqual(data["title"], "Contando Milagres")
        self.assertEqual(data["author"], "Nicholas Sparks")
        self.assertEqual(data["cover_path"], str(self.root / "capa.png"))

    def test_update_meta_nao_toca_em_personagens(self):
        saved = save_analysis(
            str(self.book), "Era uma vez.",
            {"ana": {"name": "Ana", "description": "Voz feminina."}},
            [{"text": "Era uma vez.", "character_id": "ana"}], "modelo",
            title="Antigo", author="",
        )
        antes = load_analysis(saved)

        self.assertTrue(update_analysis_meta(saved, title="Novo",
                                             author="Autora", cover_path=""))
        depois = load_analysis(saved)

        self.assertEqual(depois["title"], "Novo")
        self.assertEqual(depois["author"], "Autora")
        self.assertEqual(depois["characters"], antes["characters"])
        self.assertEqual(depois["segments"], antes["segments"])
        self.assertTrue(Path(saved + ".bak").is_file())

    def test_update_meta_sem_alteracoes_nao_reescreve(self):
        saved = save_analysis(
            str(self.book), "Era uma vez.", {}, [], "modelo",
            title="Igual", author="Autor",
        )
        self.assertTrue(update_analysis_meta(saved, title="Igual"))
        self.assertFalse(Path(saved + ".bak").is_file())


class TestLoadAnalysisRestoresMetadata(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.covers = self.root / "covers"
        patcher = mock.patch("ui.app.COVERS_DIR", self.covers)
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_voltar_a_carregar_repõe_titulo_autor_e_capa(self):
        cover = self.root / "capa.png"
        cover.write_bytes(b"\x89PNG\r\n\x1a\nfake")
        analysis = self.root / "livro.analysis.json"
        analysis.write_text(json.dumps({
            "book_file": "",
            "title": "Contando Milagres",
            "author": "Nicholas Sparks",
            "cover_path": str(cover),
            "characters": {},
            "segments": [],
        }), encoding="utf-8")

        app = AudiobookController.__new__(AudiobookController)
        app.characters = {}
        app.segments = []
        app.aliases = {}
        app.sound_events = []
        app.raw_text = ""
        app._full_text_hash = ""
        app.file_path = ""
        app.cover_path = ""
        app.book_title = ""
        app.book_author = ""
        app.current_analysis_file = None
        app.user_settings = {}
        app.model_name = "modelo"
        app.log = lambda *args, **kwargs: None
        app.ui_after = lambda _ms, fn: fn()
        app.ui_set_cache_metrics = lambda _text: None
        app.ui_set_file_info = lambda _text: None
        app.ui_set_action_enabled = lambda *_args: None
        app._display_characters = lambda: None
        app._display_sound_events = lambda: None
        mostrado = {}
        app.ui_set_title = lambda title: mostrado.update(title=title)
        app.ui_set_author = lambda author: mostrado.update(author=author)
        app.ui_set_cover = lambda path: mostrado.update(cover=path)
        app.ui_show_error = lambda *args: None
        app.ui_show_warning = lambda *args: None
        app.ui_ask_yes_no = lambda *args: True

        app._load_analysis_data(str(analysis))

        self.assertEqual(mostrado["title"], "Contando Milagres")
        self.assertEqual(mostrado["author"], "Nicholas Sparks")
        self.assertEqual(Path(mostrado["cover"]).parent, self.covers)
        self.assertTrue(Path(mostrado["cover"]).is_file())
        self.assertEqual(app.book_title, "Contando Milagres")
        self.assertEqual(app.book_author, "Nicholas Sparks")


class TestCoverCopy(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.covers = self.root / "covers"
        patcher = mock.patch("ui.app.COVERS_DIR", self.covers)
        patcher.start()
        self.addCleanup(patcher.stop)

        self.app = AudiobookController.__new__(AudiobookController)
        self.app.file_path = str(self.root / "Contando Milagres - Nicholas Sparks.txt")
        self.app.cover_path = ""
        self.app.current_analysis_file = None
        self.app.book_title = ""
        self.app.book_author = ""
        self.app.log = lambda *args, **kwargs: None
        self.app.ui_show_warning = lambda *args, **kwargs: None
        self.shown = []
        self.app.ui_set_cover = self.shown.append

    def _image(self, name: str) -> Path:
        path = self.root / name
        path.write_bytes(b"\x89PNG\r\n\x1a\nfake")
        return path

    def test_copia_a_capa_para_analyses_covers(self):
        origem = self._image("capa.png")

        guardada = self.app.set_cover(str(origem), persist=False)

        self.assertEqual(Path(guardada).parent, self.covers)
        self.assertTrue(Path(guardada).is_file())
        self.assertIn("Contando Milagres", Path(guardada).name)
        self.assertEqual(self.shown, [guardada])

    def test_capa_substituida_com_outra_extensao_nao_deixa_orfas(self):
        self.app.set_cover(str(self._image("capa.png")), persist=False)
        antiga = Path(self.app.cover_path)

        self.app.set_cover(str(self._image("capa.jpg")), persist=False)

        self.assertFalse(antiga.exists())
        self.assertTrue(Path(self.app.cover_path).is_file())

    def test_capa_fica_gravada_na_analise_carregada(self):
        analysis = self.root / "livro.analysis.json"
        analysis.write_text(json.dumps({"characters": {}, "segments": []}),
                            encoding="utf-8")
        self.app.current_analysis_file = str(analysis)
        self.app.book_title = "Contando Milagres"
        self.app.book_author = "Nicholas Sparks"

        guardada = self.app.set_cover(str(self._image("capa.png")))

        data = json.loads(analysis.read_text(encoding="utf-8"))
        self.assertEqual(data["cover_path"], guardada)
        self.assertEqual(data["title"], "Contando Milagres")
        self.assertEqual(data["author"], "Nicholas Sparks")

    def test_limpar_capa(self):
        self.app.set_cover(str(self._image("capa.png")), persist=False)

        self.assertEqual(self.app.set_cover("", persist=False), "")
        self.assertEqual(self.app.cover_path, "")
        self.assertEqual(self.shown[-1], "")


class TestCargaNaoRepeteTrabalho(unittest.TestCase):
    """Carregar uma análise não repete a leitura do livro nem do JSON.

    O botão 🗂️ já abre o .analysis.json para saber o livro associado e
    `_load_analysis_data` voltava a lê-lo; e a verificação do `book_hash`
    extraía o livro inteiro outra vez, além da extração que preenche
    `raw_text`. Ambos eram trabalho a dobrar a cada carga.
    """

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.covers = self.root / "covers"
        patcher = mock.patch("ui.app.COVERS_DIR", self.covers)
        patcher.start()
        self.addCleanup(patcher.stop)

        self.book = self.root / "Contando Milagres.txt"
        self.texto = "Era uma vez.\n\nOutra vez.\n"
        self.book.write_text(self.texto, encoding="utf-8")

        self.analysis = self.root / "Contando Milagres.analysis.json"
        self.analysis.write_text(json.dumps({
            "book_file": str(self.book),
            "book_hash": compute_book_hash(self.texto),
            "characters": {},
            "segments": [{"text": "Era uma vez.", "character_id": "narrator",
                          "type": "narration"}],
            "aliases": {},
        }), encoding="utf-8")

        app = AudiobookController.__new__(AudiobookController)
        app.characters = {}
        app.segments = []
        app.aliases = {}
        app.sound_events = []
        app.raw_text = ""
        app._full_text_hash = ""
        app.file_path = str(self.book)
        app.cover_path = ""
        app.book_title = ""
        app.book_author = ""
        app.current_analysis_file = None
        app.user_settings = {}
        app.model_name = "modelo"
        app.log = lambda *args, **kwargs: None
        app.ui_after = lambda _ms, fn: fn()
        app.ui_set_cache_metrics = lambda _text: None
        app.ui_set_file_info = lambda _text: None
        app.ui_set_action_enabled = lambda *_args: None
        app._display_characters = lambda: None
        app._display_sound_events = lambda: None
        app.ui_set_title = lambda _title: None
        app.ui_set_author = lambda _author: None
        app.ui_set_cover = lambda _path: None
        app.ui_show_error = lambda *args: None
        app.ui_show_warning = lambda *args: None
        app.ui_ask_yes_no = lambda *args: True
        self.app = app

    def test_livro_ja_em_memoria_nao_e_extraido_outra_vez(self):
        from ui import app as app_mod

        extracoes = []
        real = app_mod.extract_text

        def contar(path):
            extracoes.append(path)
            return real(path)

        with mock.patch.object(app_mod, "extract_text", contar):
            self.app._load_analysis_data(str(self.analysis))
            self.app._load_analysis_data(str(self.analysis))

        self.assertEqual(len(extracoes), 1)
        self.assertEqual(self.app.raw_text, self.texto)
        self.assertEqual(self.app._full_text_hash,
                         compute_book_hash(self.texto))

    def test_json_ja_aberto_nao_e_relido(self):
        from ui import app as app_mod

        dados = json.loads(self.analysis.read_text(encoding="utf-8"))
        with mock.patch.object(app_mod, "load_analysis") as ler:
            self.app._load_analysis_data(str(self.analysis), dados)

        ler.assert_not_called()
        self.assertEqual(len(self.app.segments), 1)
        self.assertEqual(self.app.current_analysis_file, str(self.analysis))

    def test_livro_alterado_continua_a_avisar(self):
        self.book.write_text("Texto totalmente diferente sobre outra coisa.\n\n",
                             encoding="utf-8")
        perguntas = []
        self.app.ui_ask_yes_no = lambda *args: perguntas.append(args) or True

        self.app._load_analysis_data(str(self.analysis))

        self.assertTrue(perguntas)
        self.assertNotEqual(self.app._full_text_hash,
                            compute_book_hash(self.texto))


if __name__ == "__main__":
    unittest.main()
