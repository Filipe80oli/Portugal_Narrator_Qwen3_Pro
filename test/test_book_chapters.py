# test/test_book_chapters.py
# ─── Capítulos do M4B: índice do livro → instantes da timeline ───────────────

import json
import shutil
import subprocess
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest import mock

import numpy as np
import soundfile as sf

from core.book_chapters import chapter_marks, section_title, _toc_entries


def _make_epub(root: Path, titles: list[str], paragraphs: list[str],
               preface: str = "") -> Path:
    """EPUB mínimo: um ficheiro por capítulo, com toc.ncx a apontar para eles.

    `preface` acrescenta um ficheiro antes do primeiro capítulo (fora do
    índice), para testar o material que vem antes do primeiro capítulo.
    """
    path = root / "livro.epub"
    files: dict[str, str] = {}
    if preface:
        files["OEBPS/pre.xhtml"] = (
            '<?xml version="1.0" encoding="utf-8"?>'
            '<html xmlns="http://www.w3.org/1999/xhtml"><body>'
            f"<p>{preface}</p></body></html>"
        )
    for index, (title, text) in enumerate(zip(titles, paragraphs), start=1):
        files[f"OEBPS/ch{index}.xhtml"] = (
            '<?xml version="1.0" encoding="utf-8"?>'
            '<html xmlns="http://www.w3.org/1999/xhtml"><body>'
            f"<h1>{title}</h1><p>{text}</p>"
            "</body></html>"
        )
    points = "".join(
        f'<navPoint id="n{i}" playOrder="{i}">'
        f"<navLabel><text>{title}</text></navLabel>"
        f'<content src="ch{i}.xhtml"/></navPoint>'
        for i, title in enumerate(titles, start=1)
    )
    files["OEBPS/toc.ncx"] = (
        '<?xml version="1.0" encoding="utf-8"?>'
        '<ncx xmlns="http://www.daisy.org/z3986/2005/ncx/" version="2005-1">'
        f"<navMap>{points}</navMap></ncx>"
    )
    manifest = "".join(
        f'<item id="c{i}" href="ch{i}.xhtml" '
        'media-type="application/xhtml+xml"/>'
        for i in range(1, len(titles) + 1)
    ) + '<item id="ncx" href="toc.ncx" media-type="application/x-dtbncx+xml"/>'
    if preface:
        manifest += '<item id="pre" href="pre.xhtml" ' \
                    'media-type="application/xhtml+xml"/>'
    spine = ('<itemref idref="pre"/>' if preface else "") + "".join(
        f'<itemref idref="c{i}"/>' for i in range(1, len(titles) + 1)
    )
    files["OEBPS/content.opf"] = (
        '<?xml version="1.0" encoding="utf-8"?>'
        '<package xmlns="http://www.idpf.org/2007/opf" version="2.0" '
        'unique-identifier="id">'
        '<metadata xmlns:dc="http://purl.org/dc/elements/1.1/">'
        "<dc:title>Teste</dc:title></metadata>"
        f"<manifest>{manifest}</manifest>"
        f'<spine toc="ncx">{spine}</spine></package>'
    )
    files["META-INF/container.xml"] = (
        '<?xml version="1.0"?>'
        '<container version="1.0" '
        'xmlns="urn:oasis:names:tc:opendocument:xmlns:container">'
        "<rootfiles><rootfile full-path=\"OEBPS/content.opf\" "
        'media-type="application/oebps-package+xml"/></rootfiles></container>'
    )
    with zipfile.ZipFile(path, "w") as archive:
        for name, data in files.items():
            archive.writestr(name, data)
    return path


class TestBookChapters(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="capitulos_"))
        self.titles = ["Um", "Dois", "Três"]
        self.paragraphs = [
            "O sol nasceu sobre a serra e o rio continuava gelado.",
            "Ela atravessou a ponte sem olhar para trás uma única vez.",
            "No fim da tarde a cidade inteira parecia adormecer.",
        ]
        self.epub = _make_epub(self.tmp, self.titles, self.paragraphs)
        self.segments = [{"text": text} for text in self.paragraphs]
        self.timeline = {
            "total_seconds": 12.0,
            "segments": [
                {"index": 0, "start": 0.0, "end": 4.0},
                {"index": 1, "start": 4.0, "end": 8.0},
                {"index": 2, "start": 8.0, "end": 12.0},
            ],
        }

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_toc_titles_are_read_in_order(self):
        entries = _toc_entries(str(self.epub))
        self.assertEqual([title for title, _ in entries], self.titles)
        self.assertTrue(entries[0][1].endswith("ch1.xhtml"))

    def test_chapters_follow_the_timeline(self):
        chapters = chapter_marks(self.timeline, self.segments, str(self.epub))
        self.assertEqual([c["title"] for c in chapters], self.titles)
        self.assertEqual([c["start"] for c in chapters], [0.0, 4.0, 8.0])
        self.assertEqual([c["end"] for c in chapters], [4.0, 8.0, 12.0])

    def test_front_matter_becomes_an_opening_chapter(self):
        preface = "Esta obra foi publicada originalmente em 2024."
        epub = _make_epub(self.tmp, self.titles, self.paragraphs,
                          preface=preface)
        segments = [{"text": preface}] + self.segments
        timeline = {
            "total_seconds": 20.0,
            "segments": [
                {"index": 0, "start": 0.0, "end": 5.0},
                {"index": 1, "start": 5.0, "end": 12.0},
                {"index": 2, "start": 12.0, "end": 16.0},
                {"index": 3, "start": 16.0, "end": 20.0},
            ],
        }
        chapters = chapter_marks(timeline, segments, str(epub))
        self.assertEqual(chapters[0]["title"], "Abertura")
        self.assertEqual(chapters[0]["start"], 0.0)
        self.assertEqual(chapters[0]["end"], 5.0)
        self.assertEqual(chapters[1]["title"], "Um")
        self.assertEqual(chapters[1]["start"], 5.0)

    def _narrated_book(self) -> tuple[Path, list[dict], dict]:
        """Livro TXT sem cabeçalhos + segmentos onde os títulos são narrados."""
        book = self.tmp / "livro.txt"
        book.write_text("\n\n".join(self.paragraphs) + "\n", encoding="utf-8")
        segments = [
            {"text": "Capítulo 1", "type": "narration"},
            {"text": self.paragraphs[0], "type": "narration"},
            {"text": "Capítulo 2", "type": "narration"},
            {"text": self.paragraphs[1], "type": "narration"},
            {"text": "Agradecimentos", "type": "narration"},
            {"text": self.paragraphs[2], "type": "narration"},
        ]
        timeline = {
            "total_seconds": 12.0,
            "segments": [
                {"index": index, "start": index * 2.0,
                 "end": (index + 1) * 2.0}
                for index in range(len(segments))
            ],
        }
        return book, segments, timeline

    def test_section_titles_are_recognised(self):
        cases = {
            "Capítulo 12": "Capítulo 12",
            "CAPÍTULO 3": "CAPÍTULO 3",
            "Capítulo 7 — O regresso": "Capítulo 7 — O regresso",
            "PARTE II": "PARTE II",
            "Prólogo": "Prólogo",
            "Agradecimentos": "Agradecimentos",
            "XIV": "Capítulo XIV",
            "12.": "Capítulo 12",
            "Um": "Um",
        }
        for text, expected in cases.items():
            self.assertEqual(section_title(text), expected, text)

    def test_sentences_are_not_section_titles(self):
        for text in (
            "Acabámos o capítulo 3.",
            "Capítulo 3, disse ele.",
            "— Capítulo 1",
            "um",
            "Um dia, tudo mudou de repente e ninguém voltou a falar no assunto.",
            self.paragraphs[0],
            "",
        ):
            self.assertEqual(section_title(text), "", text)

    def test_narrated_headings_give_chapters_without_a_toc(self):
        book, segments, timeline = self._narrated_book()
        chapters = chapter_marks(timeline, segments, str(book))
        self.assertEqual([c["title"] for c in chapters],
                         ["Capítulo 1", "Capítulo 2", "Agradecimentos"])
        self.assertEqual([c["start"] for c in chapters], [0.0, 4.0, 8.0])
        self.assertEqual([c["end"] for c in chapters], [4.0, 8.0, 12.0])

    def test_narrated_headings_work_without_the_book_file(self):
        _book, segments, timeline = self._narrated_book()
        missing = self.tmp / "nao_existe.epub"
        chapters = chapter_marks(timeline, segments, str(missing))
        self.assertEqual([c["title"] for c in chapters],
                         ["Capítulo 1", "Capítulo 2", "Agradecimentos"])
        self.assertEqual(chapter_marks(timeline, segments, ""), chapters)

    def test_narrated_heading_in_dialogue_is_not_a_chapter(self):
        _book, segments, timeline = self._narrated_book()
        segments[2] = {"text": "Capítulo 2", "type": "dialogue"}
        chapters = chapter_marks(timeline, segments, "")
        self.assertEqual([c["title"] for c in chapters],
                         ["Capítulo 1", "Agradecimentos"])

    def test_toc_wins_over_narrated_headings(self):
        segments = [{"text": "Capítulo 99", "type": "narration"}] \
            + self.segments
        timeline = {
            "total_seconds": 16.0,
            "segments": [
                {"index": 0, "start": 0.0, "end": 4.0},
                {"index": 1, "start": 4.0, "end": 8.0},
                {"index": 2, "start": 8.0, "end": 12.0},
                {"index": 3, "start": 12.0, "end": 16.0},
            ],
        }
        chapters = chapter_marks(timeline, segments, str(self.epub))
        self.assertNotIn("Capítulo 99", [c["title"] for c in chapters])
        self.assertEqual([c["title"] for c in chapters], self.titles)

    def test_missing_pieces_mean_no_chapters(self):
        self.assertEqual(chapter_marks(self.timeline, self.segments, ""), [])
        self.assertEqual(chapter_marks(None, self.segments, str(self.epub)), [])
        self.assertEqual(chapter_marks(self.timeline, [], str(self.epub)), [])
        missing = self.tmp / "nao_existe.epub"
        self.assertEqual(chapter_marks(self.timeline, self.segments,
                                       str(missing)), [])

    def test_unknown_timeline_segments_mean_no_chapters(self):
        timeline = {"total_seconds": 12.0, "segments": []}
        self.assertEqual(chapter_marks(timeline, self.segments,
                                       str(self.epub)), [])

    def test_metadata_file_escapes_titles(self):
        from tts.exporter import _write_chapters

        path = self.tmp / "capitulos.txt"
        ok = _write_chapters(path, [
            {"title": "Capítulo 1; Parte #2", "start": 0.0, "end": 3.0},
            {"title": "Fim = fim", "start": 3.0, "end": 6.0},
        ])
        self.assertTrue(ok)
        content = path.read_text(encoding="utf-8")
        self.assertIn("title=Capítulo 1\\; Parte \\#2", content)
        self.assertIn("title=Fim \\= fim", content)
        self.assertIn("START=3000", content)

    def test_m4b_carries_the_chapter_track(self):
        from tts import exporter

        sr = 24000
        voice = self.tmp / "voz.wav"
        sf.write(str(voice), np.zeros(int(12 * sr), dtype=np.float32), sr)
        sfx = self.tmp / "efeito.wav"
        sf.write(str(sfx), np.zeros(int(2 * sr), dtype=np.float32), sr)
        timeline = dict(self.timeline)
        timeline["music"] = []
        timeline["sfx"] = [{"path": str(sfx), "start": 1.0,
                            "duration": 2.0, "volume_db": -6.0}]

        with mock.patch.object(exporter, "OUTPUT_DIR", self.tmp):
            ok = exporter.create_m4b(
                [str(voice)], "com_capitulos", "Autor", "", lambda _m: None,
                timeline=timeline, segments=self.segments,
                book_file=str(self.epub),
            )
        self.assertTrue(ok)

        probe = subprocess.run(
            ["ffprobe", "-v", "error", "-show_chapters", "-of", "json",
             str(self.tmp / "com_capitulos.m4b")],
            capture_output=True,
        )
        self.assertEqual(probe.returncode, 0, probe.stderr.decode())
        chapters = json.loads(probe.stdout.decode())["chapters"]
        self.assertEqual([c["tags"]["title"] for c in chapters], self.titles)
        self.assertEqual(
            [round(float(c["start_time"]), 2) for c in chapters],
            [0.0, 4.0, 8.0],
        )

    def test_m4b_gets_chapters_from_narrated_headings(self):
        """Livro TXT sem cabeçalhos: a faixa de capítulos vem dos segmentos."""
        from tts import exporter

        book, segments, timeline = self._narrated_book()
        sr = 24000
        voice = self.tmp / "voz.wav"
        sf.write(str(voice), np.zeros(int(12 * sr), dtype=np.float32), sr)

        with mock.patch.object(exporter, "OUTPUT_DIR", self.tmp):
            ok = exporter.create_m4b(
                [str(voice)], "sem_toc", "Autor", "", lambda _m: None,
                timeline=timeline, segments=segments, book_file=str(book),
            )
        self.assertTrue(ok)

        probe = subprocess.run(
            ["ffprobe", "-v", "error", "-show_chapters", "-of", "json",
             str(self.tmp / "sem_toc.m4b")],
            capture_output=True,
        )
        self.assertEqual(probe.returncode, 0, probe.stderr.decode())
        chapters = json.loads(probe.stdout.decode())["chapters"]
        self.assertEqual([c["tags"]["title"] for c in chapters],
                         ["Capítulo 1", "Capítulo 2", "Agradecimentos"])
        self.assertEqual([round(float(c["start_time"]), 2) for c in chapters],
                         [0.0, 4.0, 8.0])


if __name__ == "__main__":
    unittest.main(verbosity=2)
