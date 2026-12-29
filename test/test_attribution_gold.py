# test/test_attribution_gold.py
# ─── Testes do conjunto de ouro e do harness de atribuição ──────────────────
# Sem Ollama, sem EPUB e sem alterar analyses/.

import importlib.util
import json
import sys
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from core.speaker_attribution import _norm  # noqa: E402

GOLD_PATH = PROJECT_ROOT / "evaluation" / "attribution_gold" / "gold.json"

_spec = importlib.util.spec_from_file_location(
    "avaliar_atribuicao", PROJECT_ROOT / "tools" / "avaliar_atribuicao.py"
)
av = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(av)


def _case_by_id(gold, case_id):
    hits = [case for case in gold["cases"] if case["id"] == case_id]
    if len(hits) != 1:
        raise AssertionError(f"Esperava 1 caso com id {case_id!r}; encontrei {len(hits)}")
    return hits[0]


def _case(gold, book, paragraph, prefix):
    prefix_key = _norm(prefix)
    hits = [
        case for case in gold["cases"]
        if case["book"] == book
        and case["paragraph"] == paragraph
        and _norm(case["text"]).startswith(prefix_key)
    ]
    if len(hits) != 1:
        raise AssertionError(
            f"Esperava 1 caso para {book} par. {paragraph} {prefix!r}; "
            f"encontrei {len(hits)}"
        )
    return hits[0]


@unittest.skipUnless(
    GOLD_PATH.exists(),
    "gold.json local ausente (evaluation/ está no .gitignore)",
)
class TestGoldFile(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.gold = av.load_gold(GOLD_PATH)

    def test_counts(self):
        counts = self.gold["counts"]
        self.assertEqual(counts["seed_cases"], 483)
        self.assertEqual(counts["sample_cases"], 90)
        self.assertEqual(counts["sample_population"], 13777)
        self.assertEqual(counts["total"], 573)
        self.assertEqual(counts["scoreable"], 561)
        self.assertEqual(counts["excluded"], 12)
        self.assertEqual(counts["audit_errors"], 32)
        self.assertEqual(counts["by_split"]["changed_census"], 483)
        self.assertEqual(counts["by_split"]["global_sample"], 90)
        self.assertEqual(counts["by_category"]["dialogo_imaginado"], 8)
        self.assertEqual(counts["by_category"]["cast_gap"], 4)
        self.assertEqual(counts["by_category"]["nao_mudado"], 89)
        self.assertEqual(len(self.gold["cases"]), 573)
        for book in ("tragedia", "ruido", "mickey7"):
            self.assertIn(book, self.gold["books"])

    def test_tag_policy_and_reannotations(self):
        self.assertEqual(self.gold.get("tag_policy", {}).get("version"), 1)
        expected = (
            ("contando-s00108", "paul", "paul", "mixed_tag_speech"),
            ("contando-s01833", "narrator", "tanner_hughes", "pure_tag"),
            ("contando-s03717", "narrator", "casey", "pure_tag"),
            ("palavras-s00506", "narrator", "deanna", "pure_tag"),
            ("palavras-s02654", "narrator", None, "narration"),
            ("palavras-s04266", "catherine", "catherine", "mixed_tag_speech"),
            ("homem-s00035", "narrator", "dave_bowie", "pure_tag"),
            ("homem-s00854", "narrator", "vince_teague", "pure_tag"),
            ("ruido-s00125", "narrator", "adalheidur", "pure_tag"),
            ("ruido-s00309", "narrator", "elma", "pure_tag"),
            ("ruido-s00360", "narrator", "hendrik", "pure_tag"),
            ("ruido-s00629", "narrator", "saevar", "pure_tag"),
            ("mickey7-s00236", "mickey7", "gwen_johansen", "pure_tag"),
            ("mickey7-s00270", "mickey7", "mickey7", "pure_tag"),
        )
        for case_id, expected_id, tag_speaker, role in expected:
            case = _case_by_id(self.gold, case_id)
            self.assertEqual(case["expected_id"], expected_id, case_id)
            self.assertEqual(case["accepted_ids"], [expected_id], case_id)
            self.assertEqual(case.get("segment_role"), role, case_id)
            self.assertEqual(case.get("tag_speaker_id"), tag_speaker, case_id)

    def test_census_tag_audit(self):
        path = (
            PROJECT_ROOT
            / "evaluation"
            / "attribution_gold"
            / "reports"
            / "census_tag_audit.json"
        )
        if not path.exists():
            self.skipTest(
                "census_tag_audit.json local ausente (evaluation/ está no .gitignore)"
            )
        audit = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(audit["counts"]["cases"], 90)
        self.assertEqual(audit["counts"]["pure_tags"], 0)
        self.assertEqual(audit["counts"]["speech"], 90)
        self.assertEqual(audit["counts"]["reannotated"], 0)
        self.assertEqual(audit["counts"]["by_book"], {"contando": 48, "palavras": 42})
        self.assertTrue(
            all(case["segment_role"] == "speech" for case in audit["cases"])
        )

    def test_sample_cases_have_weights_and_labels(self):
        sample = [
            case for case in self.gold["cases"]
            if case.get("split") == "global_sample"
        ]
        self.assertEqual(len(sample), 90)
        scoreable = [case for case in sample if case["scoreable"]]
        self.assertEqual(len(scoreable), 89)
        for case in scoreable:
            self.assertTrue(case["expected_id"], case["id"])
            self.assertIn(case["expected_id"], case["accepted_ids"], case["id"])
            self.assertGreater(case["population_size"], 0, case["id"])
            self.assertGreater(case["stratum_sample_size"], 0, case["id"])
            self.assertGreater(case["sample_weight"], 0, case["id"])
            self.assertAlmostEqual(
                case["sample_weight"],
                case["population_size"] / case["stratum_sample_size"],
                places=6,
                msg=case["id"],
            )
            self.assertTrue(case["stratum"], case["id"])
        cast_gaps = [case for case in sample if not case["scoreable"]]
        self.assertEqual(len(cast_gaps), 1)
        self.assertEqual(cast_gaps[0]["id"], "ruido-s00602")
        self.assertEqual(cast_gaps[0]["category"], "cast_gap")

    def test_known_cases(self):
        c = _case(self.gold, "contando", 674, "Insetos?")
        self.assertEqual(c["baseline_id"], "narrator")
        self.assertEqual(c["expected_id"], "mitch")
        self.assertTrue(c["scoreable"])

        c = _case(self.gold, "contando", 1663, "Não, eu não me importo")
        self.assertEqual(c["baseline_id"], "tanner_hughes")
        self.assertEqual(c["expected_id"], "tanner_hughes")
        self.assertTrue(c["scoreable"])

        jenga = _case(self.gold, "contando", 1782, "Eu trouxe Jenga")
        self.assertEqual(jenga["expected_id"], "tanner_hughes")
        jogar = _case(self.gold, "contando", 1782, "Caso vocês queiram jogar")
        self.assertEqual(jogar["expected_id"], "tanner_hughes")

        c = _case(self.gold, "contando", 678, "Hum")
        self.assertIn("mitch", c["accepted_ids"])
        self.assertIn("jovem_jasper", c["accepted_ids"])

        c = _case(self.gold, "palavras", 207, "afinal de contas estava de férias")
        self.assertEqual(c["expected_id"], "narrator")
        self.assertTrue(c["scoreable"])

    def test_palavras_2314_expected_garrett(self):
        case = _case_by_id(self.gold, "palavras-2314")
        self.assertEqual(case["segment_index"], 2314)
        self.assertEqual(case["paragraph"], 1797)
        self.assertEqual(case["text"], "Não")
        self.assertEqual(case["expected_id"], "garrett")
        self.assertEqual(case["accepted_ids"], ["garrett"])
        self.assertTrue(case["scoreable"])

    def test_palavras_2314_is_fixed_in_build_script(self):
        spec = importlib.util.spec_from_file_location(
            "build_gold",
            PROJECT_ROOT / "evaluation" / "attribution_gold" / "build_gold.py",
        )
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        try:
            spec.loader.exec_module(module)
        finally:
            sys.modules.pop(spec.name, None)
        fixes = [
            c for c in module.SEGMENT_CORRECTIONS
            if c.book == "palavras" and c.segment_index == 2314
        ]
        self.assertEqual(len(fixes), 1)
        self.assertEqual(fixes[0].paragraph, 1797)
        self.assertEqual(fixes[0].expected, "Garrett")
        self.assertEqual(fixes[0].prefix, "Não")

    def test_excluded_cast_gaps_are_not_scored(self):
        for book, paragraph, prefix in (
            ("contando", 743, "Mateus capítulo 19"),
            ("contando", 746, "Marcos capítulo 9"),
            ("contando", 851, "Pare de criar problemas"),
        ):
            case = _case(self.gold, book, paragraph, prefix)
            self.assertFalse(case["scoreable"])
            self.assertEqual(case["category"], "cast_gap")
            self.assertIsNone(case["expected_id"])
            self.assertEqual(case["accepted_ids"], [])

    def test_prompt_fingerprint(self):
        self.assertEqual(
            self.gold["prompt_sha256"],
            av.prompt_fingerprint(),
            "O prompt 1–10 mudou desde a geração do ouro.",
        )

    def test_all_scoreable_have_expected(self):
        for case in self.gold["cases"]:
            if case["scoreable"]:
                self.assertTrue(case["expected_id"], case["id"])
                self.assertTrue(case["accepted_ids"], case["id"])
            else:
                self.assertTrue(case["note"], case["id"])


class TestScore(unittest.TestCase):
    def setUp(self):
        self.gold = {
            "schema_version": 1,
            "books": {"b": {}},
            "cases": [
                {
                    "id": "a", "book": "b", "paragraph": 1, "segment_index": 0,
                    "text": "A", "baseline_id": "narrator",
                    "expected_id": "ana", "accepted_ids": ["ana"],
                    "scoreable": True, "category": "correto",
                },
                {
                    "id": "c", "book": "b", "paragraph": 2, "segment_index": 1,
                    "text": "C", "baseline_id": "ana",
                    "expected_id": "bruno", "accepted_ids": ["bruno"],
                    "scoreable": True, "category": "turno",
                },
                {
                    "id": "d", "book": "b", "paragraph": 3, "segment_index": 2,
                    "text": "D", "baseline_id": "narrator",
                    "expected_id": "ana", "accepted_ids": ["ana", "bruno"],
                    "scoreable": True, "category": "ambigua",
                },
                {
                    "id": "e", "book": "b", "paragraph": 4, "segment_index": 3,
                    "text": "E", "baseline_id": "narrator",
                    "expected_id": None, "accepted_ids": [],
                    "scoreable": False, "category": "cast_gap",
                    "note": "sem id",
                },
            ],
        }

    def test_metrics_and_accepted_ids(self):
        report = av.score_cases(
            self.gold,
            {"a": "ana", "c": "ana", "d": "bruno"},
        )
        s = report["summary"]
        self.assertEqual(s["gold_total"], 4)
        self.assertEqual(s["scoreable"], 3)
        self.assertEqual(s["evaluated"], 3)
        self.assertEqual(s["correct"], 2)  # a + d (bruno é aceite)
        self.assertAlmostEqual(s["accuracy"], 2 / 3)
        self.assertEqual(s["baseline_correct"], 0)
        self.assertEqual(s["excluded"], 1)
        self.assertEqual(s["override_total"], 1)  # c: ana -> esperado bruno
        self.assertEqual(s["override_correct"], 0)
        self.assertEqual(s["from_narrator_total"], 2)
        self.assertEqual(s["from_narrator_correct"], 2)
        self.assertEqual(report["excluded_by_category"], {"cast_gap": 1})

    def test_prediction_by_book_index(self):
        report = av.score_cases(
            self.gold,
            {"b": {"0": "ana", "1": "ana", "2": "bruno"}},
        )
        self.assertEqual(report["summary"]["correct"], 2)

    def test_missing_prediction_is_not_a_silent_error(self):
        report = av.score_cases(self.gold, {"a": "ana"})
        s = report["summary"]
        self.assertEqual(s["evaluated"], 1)
        self.assertEqual(s["missing"], 2)
        self.assertAlmostEqual(s["coverage"], 1 / 3)

    def test_weighted_global_metric(self):
        gold = {
            "schema_version": 1,
            "books": {"b": {}},
            "cases": [
                {"id": "seed", "book": "b", "paragraph": 1,
                 "segment_index": 0, "text": "A", "baseline_id": "narrator",
                 "expected_id": "ana", "accepted_ids": ["ana"],
                 "scoreable": True, "category": "correto",
                 "split": "changed_census", "sample_weight": 1},
                {"id": "s1", "book": "b", "paragraph": 2,
                 "segment_index": 1, "text": "B", "baseline_id": "narrator",
                 "expected_id": "ana", "accepted_ids": ["ana"],
                 "scoreable": True, "category": "nao_mudado",
                 "split": "global_sample", "sample_weight": 10,
                 "population_size": 100, "stratum": "x"},
                {"id": "s2", "book": "b", "paragraph": 3,
                 "segment_index": 2, "text": "C", "baseline_id": "narrator",
                 "expected_id": "bruno", "accepted_ids": ["bruno"],
                 "scoreable": True, "category": "nao_mudado",
                 "split": "global_sample", "sample_weight": 10,
                 "population_size": 100, "stratum": "x"},
                {"id": "s3", "book": "b", "paragraph": 4,
                 "segment_index": 3, "text": "D", "baseline_id": "bruno",
                 "expected_id": "bruno", "accepted_ids": ["bruno"],
                 "scoreable": True, "category": "nao_mudado",
                 "split": "global_sample", "sample_weight": 10,
                 "population_size": 100, "stratum": "x"},
            ],
        }
        report = av.score_cases(
            gold,
            {"seed": "ana", "s1": "ana", "s2": "narrator", "s3": "bruno"},
        )
        s = report["summary"]
        self.assertEqual(s["estimator"], "weighted_horvitz_thompson")
        self.assertAlmostEqual(s["weighted_accuracy"], 21 / 31)
        self.assertAlmostEqual(s["accuracy"], 3 / 4)
        self.assertAlmostEqual(s["weighted_coverage"], 1.0)
        self.assertEqual(report["by_split"]["global_sample"]["correct"], 2)
        self.assertAlmostEqual(
            report["by_split"]["global_sample"]["weighted_accuracy"], 2 / 3
        )


class TestDeterministicReplay(unittest.TestCase):
    def test_small_fixture_with_tag(self):
        data = {
            "characters": {
                "narrator": {"name": "Narrador"},
                "ana": {"name": "Ana", "description": "voz feminina"},
            },
            "aliases": {},
            "segments": [
                {"text": "Não", "character_id": "narrator", "type": "dialogue"},
            ],
        }
        text = "— Não — disse Ana."
        gold = {
            "schema_version": 1,
            "books": {"tiny": {"analysis": "x", "book_file": "y"}},
            "cases": [{
                "id": "tiny-0",
                "book": "tiny",
                "paragraph": 1,
                "segment_index": 0,
                "text": "Não",
                "baseline_id": "narrator",
                "expected_id": "ana",
                "accepted_ids": ["ana"],
                "scoreable": True,
                "category": "correto",
            }],
        }
        report = av.replay_deterministic(
            gold,
            book_loader=lambda *_: (data, text),
            log_fn=lambda *_: None,
        )
        self.assertEqual(report["summary"]["evaluated"], 1)
        self.assertEqual(report["summary"]["correct"], 1)
        self.assertEqual(report["details"][0]["predicted"], "ana")


if __name__ == "__main__":
    unittest.main()
