# test/test_analyzer_order.py
# ─── Ordem dos segmentos devolvidos pelo Ollama ──────────────────────────────
#
# Quando o bloco começa a meio de um diálogo, o modelo às vezes devolve a tag
# antes da fala ("disse ele." antes de "Vou"). O áudio sairia invertido.

import sys
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from core.ollama_analyzer import order_segments_by_source  # noqa: E402


def seg(text, cid="narrator", typ="narration"):
    return {"text": text, "character_id": cid, "type": typ}


class TestOrderSegments(unittest.TestCase):
    def test_tag_before_speech_is_reordered(self):
        source = "— Vou — disse ele."
        model_order = [seg("disse ele.", "narrator", "dialogue_tag"),
                       seg("Vou", "carlos", "dialogue")]
        out = order_segments_by_source(model_order, source)
        self.assertEqual([s["text"] for s in out], ["Vou", "disse ele."])
        self.assertEqual([s["type"] for s in out], ["dialogue", "dialogue_tag"])

    def test_correct_order_is_untouched(self):
        source = "Carlos hesitou. — Vou — disse ele."
        segments = [seg("Carlos hesitou."),
                    seg("Vou", "carlos", "dialogue"),
                    seg("disse ele.", "narrator", "dialogue_tag")]
        self.assertEqual(order_segments_by_source(segments, source), segments)

    def test_case_insensitive_match(self):
        source = "— vou — disse ele."
        model_order = [seg("disse ele.", "narrator", "dialogue_tag"),
                       seg("Vou", "carlos", "dialogue")]
        out = order_segments_by_source(model_order, source)
        self.assertEqual([s["text"] for s in out], ["Vou", "disse ele."])

    def test_unknown_text_keeps_list_intact(self):
        segments = [seg("disse ele.", "narrator", "dialogue_tag"),
                    seg("Frase inventada.", "carlos", "dialogue")]
        self.assertEqual(order_segments_by_source(segments, "— Vou — disse ele."),
                         segments)

    def test_empty_break_skips_reordering(self):
        segments = [{"text": "", "is_scene_break": True},
                    seg("disse ele.", "narrator", "dialogue_tag"),
                    seg("Vou", "carlos", "dialogue")]
        self.assertEqual(order_segments_by_source(segments, "— Vou — disse ele."),
                         segments)


if __name__ == "__main__":
    unittest.main()
