# test/test_literary_gold.py
# ─── Testes do benchmark literário e do harness ─────────────────────────────
# Sem Ollama, sem áudio e sem alterar analyses/ nem evaluation/.

import hashlib
import importlib.util
import json
import re
import sys
import tempfile
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from config.settings import SOUND_CATEGORIES  # noqa: E402
from core.ollama_analyzer import EMOTION_MAP  # noqa: E402

GOLD_PATH = PROJECT_ROOT / "evaluation" / "literary_gold" / "literary_gold.json"
SAMPLES_DIR = PROJECT_ROOT / "evaluation" / "literary_gold" / "samples"
REPORT_JSON = (
    PROJECT_ROOT / "evaluation" / "literary_gold" / "reports"
    / "baseline_cached_analyses.json"
)
REPORT_MD = (
    PROJECT_ROOT / "evaluation" / "literary_gold" / "reports"
    / "baseline_cached_analyses.md"
)
ATTRIBUTION_GOLD = (
    PROJECT_ROOT / "evaluation" / "attribution_gold" / "gold.json"
)
SAMPLE_IDS = ("contando", "palavras", "homem", "tragedia", "ruido", "mickey7")
DIMENSIONS = (
    "direct_speech", "indirect_speech", "emotion", "cinema_sound",
    "cinema_music",
)
EMOTIONS = frozenset(str(v) for v in EMOTION_MAP.values())
MUSIC_STYLES = frozenset(str(v) for v in SOUND_CATEGORIES["music"])
SOUND_RE = re.compile(r"^[a-z][a-z0-9_]*$")

_spec = importlib.util.spec_from_file_location(
    "avaliar_literatura", PROJECT_ROOT / "tools" / "avaliar_literatura.py"
)
av = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(av)

_builder_path = (
    PROJECT_ROOT / "evaluation" / "literary_gold" / "build_literary_gold.py"
)
builder = None
if _builder_path.is_file():
    _bspec = importlib.util.spec_from_file_location(
        "build_literary_gold", _builder_path,
    )
    builder = importlib.util.module_from_spec(_bspec)
    _bspec.loader.exec_module(builder)


def _case(case_id, dim, **extra):
    case = {
        "id": case_id,
        "book": "b",
        "dimension": dim,
        "segment_index": extra.pop("segment_index", 0),
        "text": "texto",
        "text_sha1": "x",
        "category": "cat",
        "evidence": "evidência",
        "scoreable": True,
        "context_before": [],
        "context_after": [],
        "source": "sample",
    }
    case.update(extra)
    return case


def _sample_gold():
    cases = [
        _case("d1", "direct_speech", segment_index=0,
              expected_direct=True, accepted_types=["dialogue"]),
        _case("d2", "direct_speech", segment_index=1,
              expected_direct=False, accepted_types=["dialogue_tag"]),
        _case("i1", "indirect_speech", segment_index=2,
              expected_type="narration", expected_voice="narrator"),
        _case("i2", "indirect_speech", segment_index=3,
              expected_type="narration", expected_voice="narrator"),
        _case("e1", "emotion", segment_index=4,
              expected_emotion="sad", accepted_emotions=["sad", "angry"]),
        _case("e2", "emotion", segment_index=5,
              expected_emotion="joyful", accepted_emotions=["joyful"]),
        _case("s1", "cinema_sound", segment_index=6,
              expected_sound=True, accepted_sounds=["door_close", "door_open"]),
        _case("s2", "cinema_sound", segment_index=7,
              expected_sound=False, accepted_sounds=[]),
        _case("m1", "cinema_music", segment_index=8,
              expected_music_decision="scene", accepted_music=["sad"]),
        _case("m2", "cinema_music", segment_index=9,
              expected_music_decision="ambience_only", accepted_music=[]),
        _case("m3", "cinema_music", segment_index=10,
              expected_music_decision="silence", accepted_music=[]),
    ]
    return {
        "schema_version": 1,
        "books": {"b": {"title": "B", "narrative_voice": "narrator"}},
        "cases": cases,
    }


def _all_correct_predictions():
    return {
        "d1": {"type": "dialogue"},
        "d2": {"type": "narration"},
        "i1": {"type": "narration", "character_id": "narrator"},
        "i2": {"type": "narration", "character_id": "narrator"},
        "e1": {"emotion": "angry"},
        "e2": {"emotion": "joyful"},
        "s1": {"sounds": ["door_close"]},
        "s2": {"sounds": []},
        "m1": {"music": "sad"},
        "m2": {"music": None},
        "m3": {"music": "silence"},
    }


@unittest.skipUnless(
    GOLD_PATH.exists(),
    "literary_gold.json local ausente (evaluation/ está no .gitignore)",
)
class TestLiteraryGoldFile(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.gold = av.load_gold(GOLD_PATH)

    def test_counts(self):
        counts = self.gold["counts"]
        self.assertEqual(counts["total"], 111)
        self.assertEqual(counts["evaluable"], 111)
        self.assertEqual(counts["books"], 6)
        self.assertEqual(counts["books_with_cases"], 6)
        self.assertEqual(counts["by_dimension"], {
            "direct_speech": 26,
            "indirect_speech": 13,
            "emotion": 30,
            "cinema_sound": 20,
            "cinema_music": 22,
        })
        self.assertEqual(counts["by_book"], {
            "contando": 33,
            "palavras": 13,
            "homem": 12,
            "tragedia": 32,
            "ruido": 11,
            "mickey7": 10,
        })
        self.assertEqual(counts["by_dimension_book"]["direct_speech"], {
            "contando": 5, "palavras": 5, "homem": 4, "tragedia": 4,
            "ruido": 4, "mickey7": 4,
        })
        self.assertEqual(counts["by_dimension_book"]["indirect_speech"], {
            "contando": 2, "palavras": 3, "homem": 3, "tragedia": 2,
            "ruido": 2, "mickey7": 1,
        })
        self.assertEqual(counts["by_dimension_book"]["cinema_sound"], {
            "contando": 10, "palavras": 0, "homem": 0, "tragedia": 10,
            "ruido": 0, "mickey7": 0,
        })
        self.assertEqual(counts["by_dimension_book"]["cinema_music"], {
            "contando": 11, "palavras": 0, "homem": 0, "tragedia": 11,
            "ruido": 0, "mickey7": 0,
        })
        self.assertEqual(len(self.gold["cases"]), 111)
        self.assertEqual(self.gold["label_policy"]["version"], 1)

    def test_book_metadata(self):
        books = self.gold["books"]
        self.assertEqual(set(books), set(SAMPLE_IDS))
        for book, meta in books.items():
            self.assertTrue((PROJECT_ROOT / meta["analysis"]).is_file(), book)
            self.assertIn(meta["narrative_voice"], ("narrator", "mickey7"))
        self.assertEqual(books["mickey7"]["narrative_voice"], "mickey7")
        self.assertEqual(books["contando"]["narrative_voice"], "narrator")
        self.assertTrue(books["contando"]["sound_events_aligned"])
        self.assertTrue(books["tragedia"]["sound_events_aligned"])
        self.assertEqual(books["contando"]["sound_events"], 5759)
        self.assertEqual(books["palavras"]["sound_events"], 4792)
        self.assertEqual(books["palavras"]["sanitized_segments"], 4782)
        self.assertFalse(books["palavras"]["sound_events_aligned"])
        for book in ("homem", "ruido", "mickey7"):
            self.assertIsNone(books[book]["sound_events"])
            self.assertIsNone(books[book]["sound_events_aligned"])

    def test_case_integrity_and_labels(self):
        seen = set()
        for case in self.gold["cases"]:
            cid = case["id"]
            self.assertNotIn(cid, seen, cid)
            seen.add(cid)
            self.assertTrue(cid.startswith("lit-"), cid)
            self.assertEqual(case["book"], case["book"], cid)
            self.assertIn(case["book"], SAMPLE_IDS, cid)
            self.assertIn(case["dimension"], DIMENSIONS, cid)
            self.assertTrue(case["scoreable"], cid)
            self.assertEqual(len(case["text_sha1"]), 40, cid)
            self.assertEqual(
                hashlib.sha1(case["text"].encode("utf-8")).hexdigest(),
                case["text_sha1"],
                cid,
            )
            self.assertTrue(case["category"], cid)
            self.assertGreaterEqual(len(case["evidence"]), 8, cid)
            self.assertIsInstance(case["segment_index"], int, cid)
            self.assertIsInstance(case["raw_segment_index"], int, cid)
            self.assertTrue(case["source"].endswith(f"/{case['book']}.json"), cid)
            self.assertIsInstance(case["context_before"], list, cid)
            self.assertIsInstance(case["context_after"], list, cid)

            dim = case["dimension"]
            if dim == "direct_speech":
                self.assertIsInstance(case["expected_direct"], bool, cid)
                accepted = case["accepted_types"]
                self.assertTrue(accepted, cid)
                self.assertEqual("dialogue" in accepted, case["expected_direct"], cid)
            elif dim == "indirect_speech":
                self.assertEqual(case["expected_type"], "narration", cid)
                self.assertEqual(
                    case["expected_voice"],
                    self.gold["books"][case["book"]]["narrative_voice"],
                    cid,
                )
            elif dim == "emotion":
                self.assertIn(case["expected_emotion"], EMOTIONS, cid)
                accepted = case["accepted_emotions"]
                self.assertTrue(accepted, cid)
                self.assertIn(case["expected_emotion"], accepted, cid)
                self.assertTrue(set(accepted) <= EMOTIONS, cid)
            elif dim == "cinema_sound":
                self.assertIsInstance(case["expected_sound"], bool, cid)
                accepted = case["accepted_sounds"]
                if case["expected_sound"]:
                    self.assertTrue(accepted, cid)
                else:
                    self.assertEqual(accepted, [], cid)
                for name in accepted:
                    self.assertRegex(name, SOUND_RE, cid)
            elif dim == "cinema_music":
                decision = case["expected_music_decision"]
                self.assertIn(
                    decision, ("scene", "ambience_only", "silence"), cid
                )
                accepted = case["accepted_music"]
                if decision == "scene":
                    self.assertTrue(accepted, cid)
                    self.assertTrue(set(accepted) <= MUSIC_STYLES, cid)
                else:
                    self.assertEqual(accepted, [], cid)

    def test_mickey7_indirect_uses_first_person_voice(self):
        indirect = [
            case for case in self.gold["cases"]
            if case["book"] == "mickey7"
            and case["dimension"] == "indirect_speech"
        ]
        self.assertEqual(len(indirect), 1)
        self.assertEqual(indirect[0]["expected_voice"], "mickey7")
        self.assertEqual(indirect[0]["expected_type"], "narration")

    def test_samples_match_gold(self):
        for book in SAMPLE_IDS:
            path = SAMPLES_DIR / f"{book}.json"
            self.assertTrue(path.is_file(), path)
            sample = json.loads(path.read_text(encoding="utf-8"))
            self.assertEqual(sample["kind"], "literary_sample", book)
            self.assertEqual(sample["book"], book, book)
            gold_cases = {
                case["id"]: case for case in self.gold["cases"]
                if case["book"] == book
            }
            self.assertEqual(len(sample["cases"]), len(gold_cases), book)
            for raw in sample["cases"]:
                case = gold_cases[raw["id"]]
                self.assertEqual(raw["dimension"], case["dimension"], raw["id"])
                self.assertEqual(
                    raw["segment_index"], case["segment_index"], raw["id"]
                )
                self.assertEqual(raw["text"], case["text"], raw["id"])
                self.assertEqual(
                    raw["text_sha1"], case["text_sha1"], raw["id"]
                )
                self.assertEqual(raw["category"], case["category"], raw["id"])
                self.assertEqual(raw["evidence"], case["evidence"], raw["id"])
                for key in (
                    "expected_direct", "accepted_types", "expected_type",
                    "expected_voice", "expected_emotion", "accepted_emotions",
                    "expected_sound", "accepted_sounds",
                    "expected_music_decision", "accepted_music",
                ):
                    if key in case and key != "expected_voice":
                        self.assertEqual(raw.get(key), case[key], raw["id"])

    def test_attribution_gold_untouched(self):
        if not ATTRIBUTION_GOLD.is_file():
            self.skipTest("gold.json da atribuição ausente")
        attr = json.loads(ATTRIBUTION_GOLD.read_text(encoding="utf-8"))
        counts = attr["counts"]
        self.assertEqual(counts["total"], 573)
        self.assertEqual(counts["scoreable"], 561)
        self.assertEqual(counts["seed_cases"], 483)
        self.assertEqual(counts["sample_cases"], 90)
        self.assertEqual(len(attr["cases"]), 573)
        attr_ids = {case["id"] for case in attr["cases"]}
        self.assertFalse(attr_ids & {case["id"] for case in self.gold["cases"]})
        self.assertTrue(set(self.gold["books"]) <= set(attr["books"]))


class TestScoring(unittest.TestCase):
    def setUp(self):
        self.gold = _sample_gold()

    def test_all_correct_and_special_metrics(self):
        report = av.score_literary(
            self.gold, _all_correct_predictions(), title="Teste"
        )
        s = report["summary"]
        self.assertEqual(s["total"], 11)
        self.assertEqual(s["evaluated"], 11)
        self.assertEqual(s["missing"], 0)
        self.assertEqual(s["correct"], 11)
        self.assertAlmostEqual(s["accuracy"], 1.0)
        self.assertEqual(s["baseline_correct"], 5)
        self.assertAlmostEqual(s["baseline_accuracy"], 5 / 11)
        self.assertAlmostEqual(s["delta"], 6 / 11)
        self.assertEqual(report["errors"], [])
        self.assertEqual(report["missing"], [])

        dims = report["dimensions"]
        self.assertEqual(dims["direct_speech"]["correct"], 2)
        self.assertEqual(dims["direct_speech"]["expected_true_correct"], 1)
        self.assertEqual(dims["direct_speech"]["expected_true_total"], 1)
        self.assertEqual(dims["direct_speech"]["expected_false_correct"], 1)
        self.assertEqual(dims["direct_speech"]["expected_false_total"], 1)
        self.assertEqual(dims["direct_speech"]["baseline_correct"], 1)

        self.assertEqual(dims["indirect_speech"]["correct"], 2)
        self.assertEqual(dims["indirect_speech"]["type_correct"], 2)
        self.assertEqual(dims["indirect_speech"]["voice_correct"], 2)
        self.assertEqual(dims["indirect_speech"]["baseline_correct"], 2)

        self.assertEqual(dims["emotion"]["correct"], 2)
        self.assertEqual(dims["emotion"]["baseline_correct"], 0)
        self.assertEqual(
            set(dims["emotion"]["by_expected_emotion"]), {"sad", "joyful"}
        )

        self.assertEqual(dims["cinema_sound"]["correct"], 2)
        self.assertEqual(dims["cinema_sound"]["sound_present_correct"], 1)
        self.assertEqual(dims["cinema_sound"]["sound_present_total"], 1)
        self.assertEqual(dims["cinema_sound"]["sound_absent_correct"], 1)
        self.assertEqual(dims["cinema_sound"]["sound_absent_total"], 1)
        self.assertEqual(dims["cinema_sound"]["baseline_correct"], 1)

        music = dims["cinema_music"]
        self.assertEqual(music["correct"], 3)
        self.assertEqual(music["scene_correct"], 1)
        self.assertEqual(music["scene_total"], 1)
        self.assertEqual(music["ambience_only_correct"], 1)
        self.assertEqual(music["ambience_only_total"], 1)
        self.assertEqual(music["silence_correct"], 1)
        self.assertEqual(music["silence_total"], 1)
        self.assertEqual(music["baseline_correct"], 1)
        silence_row = next(r for r in report["details"] if r["id"] == "m3")
        self.assertEqual(silence_row["predicted_music"], "silence")
        self.assertEqual(silence_row["predicted_value"], "silence")

    def test_wrong_and_missing_predictions(self):
        preds = {
            "d1": {"type": "narration"},
            "d2": {"type": "dialogue"},
            "i1": {"type": "dialogue", "character_id": "narrator"},
            "i2": {"type": "narration", "character_id": "other"},
            "e1": {"emotion": "neutral"},
            "e2": {"emotion": "joyful"},
            "s1": {"sounds": ["footsteps"]},
            "s2": {"sounds": ["sigh"]},
            "m1": {"music": "tense"},
            "m2": {"music": "peaceful"},
            # m3 ausente
        }
        report = av.score_literary(self.gold, preds)
        s = report["summary"]
        self.assertEqual(s["total"], 11)
        self.assertEqual(s["evaluated"], 10)
        self.assertEqual(s["missing"], 1)
        self.assertEqual(s["correct"], 1)
        self.assertEqual(len(report["missing"]), 1)
        missing = report["missing"][0]
        self.assertEqual(missing["id"], "m3")
        self.assertFalse(missing["evaluated"])
        self.assertEqual(missing["missing_reason"], "sem previsão")
        self.assertEqual(len(report["errors"]), 9)

        dims = report["dimensions"]
        self.assertEqual(dims["direct_speech"]["correct"], 0)
        self.assertEqual(dims["indirect_speech"]["correct"], 0)
        self.assertEqual(dims["indirect_speech"]["type_correct"], 1)
        self.assertEqual(dims["indirect_speech"]["voice_correct"], 1)
        self.assertEqual(dims["emotion"]["correct"], 1)
        self.assertEqual(dims["cinema_sound"]["correct"], 0)
        self.assertEqual(dims["cinema_sound"]["sound_present_correct"], 0)
        self.assertEqual(dims["cinema_sound"]["sound_absent_correct"], 0)
        music = dims["cinema_music"]
        self.assertEqual(music["evaluated"], 2)
        self.assertEqual(music["missing"], 1)
        self.assertEqual(music["scene_correct"], 0)
        self.assertEqual(music["ambience_only_total"], 1)
        self.assertEqual(music["ambience_only_correct"], 0)
        self.assertEqual(music["silence_total"], 0)
        self.assertEqual(music["silence_correct"], 0)

    def test_aliases_and_silence_normalization(self):
        preds = {
            "d1": {"is_direct": True},
            "d2": {"is_direct": False},
            "i1": {"type": "narration", "voice": "narrator"},
            "i2": {"type": "narration", "character_id": "narrator"},
            "e1": {"emotion_id": "sad"},
            "e2": {"emotion": "JOYFUL"},
            "s1": {"has_sound": True},
            "s2": {"has_sound": False},
            "m1": {"music": {"music": "sad"}},
            "m2": {"has_music": False},
            "m3": {"music_style": "silence"},
        }
        report = av.score_literary(self.gold, preds)
        by_id = {row["id"]: row for row in report["details"]}
        self.assertTrue(by_id["d1"]["correct"])
        self.assertTrue(by_id["d2"]["correct"])
        self.assertTrue(by_id["i1"]["correct"])
        self.assertTrue(by_id["e1"]["correct"])
        self.assertTrue(by_id["e2"]["correct"])
        self.assertFalse(by_id["s1"]["correct"])  # has_sound sem nome do som
        self.assertTrue(by_id["s2"]["correct"])
        self.assertTrue(by_id["m1"]["correct"])
        self.assertTrue(by_id["m2"]["correct"])
        self.assertTrue(by_id["m3"]["correct"])
        self.assertEqual(by_id["m3"]["predicted_music"], "silence")
        self.assertEqual(report["summary"]["correct"], 10)
        self.assertEqual(report["summary"]["evaluated"], 11)

    def test_invalid_prediction_format_is_an_error_not_missing(self):
        report = av.score_literary(self.gold, {"d1": "dialogue"})
        s = report["summary"]
        self.assertEqual(s["evaluated"], 1)
        self.assertEqual(s["correct"], 0)
        row = next(r for r in report["details"] if r["id"] == "d1")
        self.assertTrue(row["evaluated"])
        self.assertFalse(row["correct"])
        self.assertIn("formato inválido", row["prediction_error"])
        self.assertEqual(s["missing"], 10)

    def test_unknown_prediction_and_no_ambiguous_book_fallback(self):
        report = av.score_literary(
            self.gold,
            {
                "inexistente": {"type": "dialogue"},
                "b": {"0": {"type": "dialogue"}},
            },
        )
        self.assertEqual(report["summary"]["evaluated"], 0)
        self.assertEqual(report["summary"]["correct"], 0)
        self.assertEqual(report["summary"]["missing"], 11)

    def test_baseline_derived_from_full_gold_not_coverage(self):
        gold = {
            "schema_version": 1,
            "books": {"b": {}},
            "cases": [
                _case("d1", "direct_speech", segment_index=0,
                      expected_direct=True, accepted_types=["dialogue"]),
                _case("d2", "direct_speech", segment_index=1,
                      expected_direct=True, accepted_types=["dialogue"]),
                _case("d3", "direct_speech", segment_index=2,
                      expected_direct=False, accepted_types=["dialogue_tag"]),
            ],
        }
        report = av.score_literary(gold, {"d3": {"type": "narration"}})
        dim = report["dimensions"]["direct_speech"]
        self.assertTrue(dim["baseline_rule"]["default_is_direct"])
        self.assertEqual(dim["evaluated"], 1)
        self.assertEqual(dim["baseline_correct"], 0)
        self.assertEqual(dim["baseline_accuracy"], 0.0)
        row = next(r for r in report["details"] if r["id"] == "d3")
        self.assertFalse(row["baseline_correct"])

    def test_silence_is_distinct_from_ambience_and_no_cue(self):
        preds = _all_correct_predictions()
        preds["m3"] = {"music": None}
        report = av.score_literary(self.gold, preds)
        row = next(r for r in report["details"] if r["id"] == "m3")
        self.assertFalse(row["correct"])
        music = report["dimensions"]["cinema_music"]
        self.assertEqual(music["ambience_only_correct"], 1)
        self.assertEqual(music["silence_correct"], 0)

        preds = _all_correct_predictions()
        preds["m2"] = {"music": "silence"}
        report = av.score_literary(self.gold, preds)
        row = next(r for r in report["details"] if r["id"] == "m2")
        self.assertFalse(row["correct"])
        music = report["dimensions"]["cinema_music"]
        self.assertEqual(music["ambience_only_correct"], 0)
        self.assertEqual(music["silence_correct"], 1)

    def test_malformed_fields_are_errors_not_silent_defaults(self):
        preds = {
            "d1": {"is_direct": "yes"},
            "s1": {"sounds": "door_close"},
            "s2": {"sounds": {"sound": "door_close"}},
            "m1": {"music": 123},
            "m2": {"music": {"foo": "bar"}},
        }
        report = av.score_literary(self.gold, preds)
        self.assertEqual(report["summary"]["evaluated"], 5)
        self.assertEqual(report["summary"]["correct"], 0)
        for cid in preds:
            row = next(r for r in report["details"] if r["id"] == cid)
            self.assertTrue(row["evaluated"], cid)
            self.assertFalse(row["correct"], cid)
            self.assertTrue(row["prediction_error"], cid)

    def test_report_roundtrip_does_not_resurrect_invalid_prediction(self):
        report = av.score_literary(
            self.gold, {"s2": {"sounds": {"sound": "door_close"}}},
            title="Inválido",
        )
        self.assertEqual(report["summary"]["correct"], 0)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "report.json"
            path.write_text(
                json.dumps(report, ensure_ascii=False), encoding="utf-8"
            )
            loaded = av.load_predictions(path)
        self.assertNotIn("s2", loaded)
        rescored = av.score_literary(self.gold, loaded)
        row = next(r for r in rescored["details"] if r["id"] == "s2")
        self.assertFalse(row["evaluated"])
        self.assertFalse(row["correct"])
        self.assertEqual(rescored["summary"]["correct"], 0)

    def test_render_markdown(self):
        report = av.score_literary(
            self.gold, _all_correct_predictions(), title="Relatório de teste"
        )
        md = av.render_markdown(report)
        self.assertIn("# Relatório de teste", md)
        self.assertIn("## Resumo", md)
        self.assertIn("## Discurso direto", md)
        self.assertIn("## Discurso indireto", md)
        self.assertIn("## Emoção", md)
        self.assertIn("## Cinema — sons", md)
        self.assertIn("## Cinema — música", md)
        self.assertIn("## Erros (0)", md)
        self.assertIn("Sem erros nos casos avaliados.", md)
        self.assertIn("## Limitações", md)
        self.assertIn("**Total**", md)

        wrong = dict(_all_correct_predictions())
        wrong.pop("m3")
        md_missing = av.render_markdown(
            av.score_literary(self.gold, wrong, title="Falhas")
        )
        self.assertIn("## Sem previsão (1)", md_missing)
        self.assertIn("## Erros (0)", md_missing)

    def test_load_predictions_from_saved_report(self):
        report = av.score_literary(
            self.gold, _all_correct_predictions(), title="Guardar"
        )
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "report.json"
            path.write_text(
                json.dumps(report, ensure_ascii=False), encoding="utf-8"
            )
            loaded = av.load_predictions(path)
        rescored = av.score_literary(self.gold, loaded)
        self.assertEqual(rescored["summary"]["evaluated"], 11)
        self.assertEqual(rescored["summary"]["correct"], 11)


@unittest.skipUnless(
    builder is not None,
    "build_literary_gold.py local ausente (evaluation/ está no .gitignore)",
)
class TestBuilderValidation(unittest.TestCase):
    SAN = [{"text": "Olá.", "type": "dialogue", "character_id": "ana"}]
    META = {"narrative_voice": "narrator", "analysis": "x"}

    def _raw(self, **overrides):
        raw = {
            "id": "lit-b-dir-0000",
            "dimension": "direct_speech",
            "segment_index": 0,
            "text": "Olá.",
            "text_sha1": hashlib.sha1("Olá.".encode("utf-8")).hexdigest(),
            "category": "fala_sem_tag",
            "evidence": "Fala direta curta.",
            "expected_direct": True,
            "accepted_types": ["dialogue"],
        }
        raw.update(overrides)
        return raw

    def _validate(self, raw, aligned=None, seen=None):
        return builder._validate_case(
            raw,
            book="b",
            meta=self.META,
            sanitized=self.SAN,
            kept=[0],
            characters={"ana": {"name": "Ana"}},
            sound_events_aligned=aligned,
            seen_ids=seen if seen is not None else set(),
        )

    def test_valid_case(self):
        case = self._validate(self._raw())
        self.assertEqual(case["id"], "lit-b-dir-0000")
        self.assertTrue(case["expected_direct"])
        self.assertEqual(case["raw_segment_index"], 0)
        self.assertEqual(
            case["text_sha1"],
            hashlib.sha1("Olá.".encode("utf-8")).hexdigest(),
        )

    def test_rejects_changed_text_hash(self):
        with self.assertRaises(SystemExit):
            self._validate(self._raw(text_sha1="0" * 40))

    def test_rejects_direct_true_without_dialogue(self):
        raw = self._raw(expected_direct=True, accepted_types=["narration"])
        with self.assertRaises(SystemExit):
            self._validate(raw)

    def test_rejects_invalid_emotion(self):
        raw = {
            "id": "lit-b-emo-0000",
            "dimension": "emotion",
            "segment_index": 0,
            "text": "Olá.",
            "text_sha1": hashlib.sha1("Olá.".encode("utf-8")).hexdigest(),
            "category": "fala",
            "evidence": "Evidência suficiente.",
            "expected_emotion": "feliz",
            "accepted_emotions": ["feliz"],
        }
        with self.assertRaises(SystemExit):
            self._validate(raw)

    def test_cinema_requires_aligned_events(self):
        raw = {
            "id": "lit-b-snd-0000",
            "dimension": "cinema_sound",
            "segment_index": 0,
            "text": "Olá.",
            "text_sha1": hashlib.sha1("Olá.".encode("utf-8")).hexdigest(),
            "category": "fala",
            "evidence": "Evidência suficiente.",
            "expected_sound": False,
            "accepted_sounds": [],
        }
        with self.assertRaises(SystemExit) as ctx:
            self._validate(raw, aligned=None)
        self.assertIn("sound_events", str(ctx.exception))
        with self.assertRaises(SystemExit):
            self._validate(raw, aligned=[])
        with self.assertRaises(SystemExit):
            self._validate(
                self._raw(
                    id="lit-b-snd-0001", dimension="cinema_sound",
                    expected_sound=False, accepted_sounds=["bell"],
                ),
                aligned=[{}],
            )

    def test_rejects_duplicate_id(self):
        seen = set()
        self._validate(self._raw(), seen=seen)
        with self.assertRaises(SystemExit):
            self._validate(self._raw(), seen=seen)


class TestAlignment(unittest.TestCase):
    def test_same_length_maps_kept(self):
        events = [{"a": 1}, {"a": 2}, {"a": 3}]
        aligned = av.align_sound_events(events, [1, 2, 3], [0, 2])
        self.assertEqual(aligned, [{"a": 1}, {"a": 3}])

    def test_events_aligned_to_sanitized_are_used_as_is(self):
        events = [{"a": 1}, {"a": 2}]
        aligned = av.align_sound_events(events, [1, 2, 3], [1, 2])
        self.assertEqual(aligned, events)

    def test_mismatch_returns_none(self):
        events = [{"a": 1}, {"a": 2}, {"a": 3}, {"a": 4}]
        self.assertIsNone(av.align_sound_events(events, [1, 2, 3], [0, 1, 2]))

    def test_none_or_empty_returns_none(self):
        self.assertIsNone(av.align_sound_events(None, [1], [0]))
        self.assertIsNone(av.align_sound_events([], [1], [0]))

    def test_bad_kept_index_returns_none(self):
        self.assertIsNone(av.align_sound_events([{"a": 1}], [1, 2], [0, 1]))

    def test_event_extractors(self):
        event = {
            "sounds": [
                {"sound": "door_close"},
                {"name": "Crying"},
                {"sound": "door_close"},
            ],
            "music": {"music": "sad"},
        }
        self.assertEqual(
            av._event_sounds(event), ["crying", "door_close"]
        )
        self.assertEqual(av._event_music_name(event), "sad")
        self.assertIsNone(av._event_music_name({"music": None}))
        self.assertEqual(av._event_music_name({"music": "silence"}), "silence")
        self.assertEqual(av._event_music_name({"music": "stop"}), "silence")
        self.assertEqual(av._event_music_name({"music": "Tense"}), "tense")


@unittest.skipUnless(
    GOLD_PATH.exists(),
    "literary_gold.json local ausente (evaluation/ está no .gitignore)",
)
class TestCachedAnalysesBaseline(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.gold = av.load_gold(GOLD_PATH)
        cls.collected = av.collect_predictions_from_analyses(cls.gold)
        cls.report = av.score_literary(
            cls.gold,
            cls.collected["predictions"],
            title="Teste da linha de base",
            mode="analyses",
            missing_reasons=cls.collected["missing_reasons"],
            audio_meta=cls.collected["audio_meta"],
            extra={"book_errors": cls.collected["book_errors"]},
        )

    def test_all_cases_evaluated_from_cached_analyses(self):
        s = self.report["summary"]
        self.assertEqual(s["total"], 111)
        self.assertEqual(s["evaluated"], 111)
        self.assertEqual(s["missing"], 0)
        self.assertEqual(self.collected["missing_reasons"], {})
        for dim in DIMENSIONS:
            self.assertEqual(self.report["dimensions"][dim]["evaluated"],
                             self.report["dimensions"][dim]["total"])
        self.assertEqual(
            self.collected["predictions"]["lit-contando-mus-0927"]["music"],
            "peaceful",
        )
        self.assertEqual(
            self.collected["predictions"]["lit-tragedia-snd-0067"]["sounds"],
            ["bell", "footsteps", "murmur"],
        )

    def test_silence_cases_have_no_explicit_cue_in_cached_analyses(self):
        self.assertIsNone(
            self.collected["predictions"]["lit-contando-mus-0073"]["music"]
        )
        self.assertIsNone(
            self.collected["predictions"]["lit-tragedia-mus-0264"]["music"]
        )

    def test_alignment_metadata(self):
        meta = self.collected["audio_meta"]
        self.assertTrue(meta["contando"]["sound_events_aligned"])
        self.assertTrue(meta["tragedia"]["sound_events_aligned"])
        self.assertFalse(meta["palavras"]["sound_events_aligned"])
        self.assertIsNone(meta["homem"]["sound_events_aligned"])
        # Palavras não tem casos de Cinema, por isso não há erro de leitura.
        self.assertEqual(self.collected["book_errors"], [])

    def test_saved_report_is_consistent(self):
        if not REPORT_JSON.is_file():
            self.skipTest("relatório da linha de base ainda não gerado")
        saved = json.loads(REPORT_JSON.read_text(encoding="utf-8"))
        self.assertEqual(saved["mode"], "analyses")
        self.assertEqual(saved["summary"]["total"], 111)
        self.assertEqual(saved["summary"]["evaluated"], 111)
        self.assertEqual(saved["summary"]["missing"], 0)
        self.assertEqual(
            saved["summary"]["correct"], self.report["summary"]["correct"]
        )
        self.assertAlmostEqual(
            saved["summary"]["accuracy"], self.report["summary"]["accuracy"]
        )
        self.assertAlmostEqual(
            saved["summary"]["baseline_accuracy"],
            self.report["summary"]["baseline_accuracy"],
        )
        for dim in DIMENSIONS:
            self.assertEqual(
                saved["dimensions"][dim]["correct"],
                self.report["dimensions"][dim]["correct"],
                dim,
            )
            self.assertEqual(
                saved["dimensions"][dim]["baseline_correct"],
                self.report["dimensions"][dim]["baseline_correct"],
                dim,
            )
        self.assertTrue(REPORT_MD.is_file())
        md = REPORT_MD.read_text(encoding="utf-8")
        self.assertIn("## Limitações", md)
        self.assertIn("## Erros (", md)


if __name__ == "__main__":
    unittest.main()
