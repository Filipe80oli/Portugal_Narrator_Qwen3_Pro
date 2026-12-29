# test/test_speaker_corrections.py
# ─── Correção assistida de falas que ficaram no narrador ────────────────────
# O botão "Corrigir Falas" revê apenas diálogos sem voz, mostra pré-visualização
# e só grava depois de confirmação. A análise original fica em .json.bak e o
# `book_hash`/aliases/eventos sonoros não são recalculados nem perdidos.

import json
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from core import analysis_audit, analysis_reviser  # noqa: E402
from core.analysis_cache import update_analysis_segments  # noqa: E402
from core.analysis_reviser import revise_analysis  # noqa: E402
from tools.auditar_analise import (  # noqa: E402
    _narrator_candidates as cli_narrator_candidates,
    main as audit_cli_main,
)
from ui.app import AudiobookController  # noqa: E402


CHARACTERS = {
    "narrator": {"name": "Narrador"},
    "ana": {"name": "Ana", "description": "voz feminina"},
    "bruno": {"name": "Bruno", "description": "voz masculina"},
}

SEGMENTS = [
    {"type": "dialogue", "text": "— Não sei nada.", "character_id": "narrator"},
    {"type": "dialogue", "text": "— Eu sei tudo.", "character_id": "ana"},
    {"type": "narration", "text": "A manhã nascia devagar.", "character_id": "narrator"},
    # Tag: o revisor não a deve tratar como fala a atribuir.
    {"type": "dialogue_tag", "text": "— disse ele, baixinho.", "character_id": "narrator"},
]


def _write_analysis(folder: Path, name: str = "livro.analysis.json") -> Path:
    data = {
        "version": "1.0",
        "book_file": str(folder / "livro.epub"),
        "book_hash": "a1b2c3d4e5f60718293a4b5c6d7e8f90",
        "created_at": "2026-01-01T00:00:00",
        "ollama_model": "modelo-teste",
        "characters": json.loads(json.dumps(CHARACTERS)),
        "segments": json.loads(json.dumps(SEGMENTS)),
        "aliases": {"ana": ["garota"]},
        "sound_events": [{"sounds": [], "music": None}],
    }
    path = folder / name
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


class TestNarratorOnlyRevision(unittest.TestCase):
    def test_filters_to_narrator_dialogue_and_returns_corrections(self):
        captured = []

        def fake_prompt(items, names, hints=None, contexts=None,
                        current_speakers=None):
            captured.extend(text for _local, text in items)
            return "prompt"

        def fake_batch(prompt, url, model, n_items=1, **kwargs):
            return {i: "Ana" for i in range(n_items)}

        with mock.patch(
            "core.analysis_reviser.build_speaker_prompt_batch", fake_prompt
        ), mock.patch(
            "core.analysis_reviser.get_ollama_response_batch", fake_batch
        ):
            revised, corrections, missing = revise_analysis(
                json.loads(json.dumps(SEGMENTS)),
                json.loads(json.dumps(CHARACTERS)),
                "http://127.0.0.1:11434",
                "modelo-teste",
                original_text="",
                max_segments=10,
                only_narrator=True,
                log_fn=lambda *_args, **_kwargs: None,
            )

        self.assertEqual(captured, ["— Não sei nada."])
        self.assertEqual(corrections, {0: "ana"})
        self.assertEqual(missing, [])
        self.assertEqual(revised[0]["character_id"], "ana")
        self.assertEqual(revised[1]["character_id"], "ana")
        self.assertEqual(revised[2]["character_id"], "narrator")
        self.assertEqual(revised[3]["character_id"], "narrator")

    def test_includes_dialogue_after_post_processing_removed_punctuation(self):
        segments = [
            {"type": "dialogue", "text": "Não sei nada.", "character_id": "narrator"},
            {"type": "dialogue", "text": "Sim.", "character_id": "narrator"},
            {"type": "narration", "text": "A noite caía.", "character_id": "narrator"},
        ]
        captured = []

        def fake_prompt(items, names, hints=None, contexts=None,
                        current_speakers=None):
            captured.extend(text for _local, text in items)
            return "prompt"

        def fake_batch(prompt, url, model, n_items=1, **kwargs):
            return {}

        with mock.patch(
            "core.analysis_reviser.build_speaker_prompt_batch", fake_prompt
        ), mock.patch(
            "core.analysis_reviser.get_ollama_response_batch", fake_batch
        ), mock.patch(
            "core.analysis_reviser.get_ollama_response", lambda *a, **k: ""
        ):
            _revised, _corrections, _missing = revise_analysis(
                segments,
                json.loads(json.dumps(CHARACTERS)),
                "http://127.0.0.1:11434",
                "modelo-teste",
                only_narrator=True,
                max_segments=10,
                log_fn=lambda *_args, **_kwargs: None,
            )

        self.assertEqual(captured, ["Não sei nada.", "Sim."])

    def test_without_flag_keeps_the_full_behaviour(self):
        # O modelo devolve "narrator" para todos exceto a fala da Ana (id 1),
        # que atribui ao Bruno. A fala da Ana é candidata e a correção é
        # aplicada; as que já tinham falante não passam a narrator.
        def fake_batch(prompt, url, model, n_items=1, **kwargs):
            return {
                i: ("Bruno" if i == 1 else "narrator")
                for i in range(n_items)
            }

        with mock.patch(
            "core.analysis_reviser.get_ollama_response_batch", fake_batch
        ):
            revised, corrections, _missing = revise_analysis(
                json.loads(json.dumps(SEGMENTS)),
                json.loads(json.dumps(CHARACTERS)),
                "http://127.0.0.1:11434",
                "modelo-teste",
                original_text="",
                max_segments=10,
                log_fn=lambda *_args, **_kwargs: None,
            )
        self.assertEqual(corrections, {1: "bruno"})
        self.assertEqual(revised[1]["character_id"], "bruno")


class TestFullRevisionDialogueFilter(unittest.TestCase):
    """A revisão geral (only_narrator=False) vê as falas pelo tipo.

    Com o Basalt o texto das falas chega sem as aspas/travessões originais;
    o filtro antigo exigia pontuação e só apanhava 1 de 32 falas.
    """

    def _run_capture(self, segments, answer="narrator", max_segments=200):
        captured = []

        def fake_prompt(items, names, hints=None, contexts=None,
                        current_speakers=None):
            captured.extend(text for _local, text in items)
            return "prompt"

        def fake_batch(prompt, url, model, n_items=1, **kwargs):
            return {i: answer for i in range(n_items)}

        with mock.patch(
            "core.analysis_reviser.build_speaker_prompt_batch", fake_prompt
        ), mock.patch(
            "core.analysis_reviser.get_ollama_response_batch", fake_batch
        ), mock.patch(
            "core.analysis_reviser.get_ollama_response", lambda *a, **k: ""
        ):
            revised, corrections, _missing = revise_analysis(
                json.loads(json.dumps(segments)),
                json.loads(json.dumps(CHARACTERS)),
                "http://127.0.0.1:11434",
                "modelo-teste",
                max_segments=max_segments,
                log_fn=lambda *_a, **_k: None,
            )
        return captured, revised, corrections

    def test_falas_tipadas_sem_aspas_nem_travessao_entram_na_revisao(self):
        segments = [
            {"type": "dialogue", "text": "Está ali, atrás do balcão.",
             "character_id": "ana"},
            {"type": "dialogue", "text": "Não incomoda nada.",
             "character_id": "narrator"},
            {"type": "dialogue", "text": "Sim.", "character_id": "narrator"},
            {"type": "narration", "text": "A manhã nascia devagar.",
             "character_id": "narrator"},
            {"type": "dialogue_tag", "text": "disse ele, baixinho.",
             "character_id": "narrator"},
            {"type": "thought", "text": "Talvez fosse melhor esperar.",
             "character_id": "narrator"},
            {"type": "letter", "text": "Meu caro amigo, escrevo-te agora.",
             "character_id": "narrator"},
        ]
        captured, _revised, _corrections = self._run_capture(segments)

        # As falas tipadas entram (as de 10+ caracteres); "Sim." é curta
        # demais, tal como com o Ollama. Narração, tag, pensamento e carta
        # sem pontuação de diálogo ficam de fora.
        self.assertEqual(captured, [
            "Está ali, atrás do balcão.",
            "Não incomoda nada.",
        ])

    def test_aspas_e_travessoes_continuam_a_entrar_como_antes(self):
        segments = [
            {"type": "dialogue", "text": "— Não incomoda nada.",
             "character_id": "ana"},
            {"type": "dialogue", "text": "«Vou escrever a verdade.»",
             "character_id": "narrator"},
            {"type": "narration", "text": 'Ele murmurou "não sei" e saiu.',
             "character_id": "narrator"},
            {"type": "dialogue_tag", "text": "— disse ele, baixinho.",
             "character_id": "narrator"},
            {"type": "narration", "text": "A manhã nascia devagar.",
             "character_id": "narrator"},
        ]
        captured, _revised, _corrections = self._run_capture(segments)
        self.assertEqual(captured, [
            "— Não incomoda nada.",
            "«Vou escrever a verdade.»",
            'Ele murmurou "não sei" e saiu.',
            "— disse ele, baixinho.",
        ])

    def test_revisao_corrige_fala_limpa_pelo_basalt(self):
        segments = [
            {"type": "dialogue",
             "text": "Está ali, atrás do balcão, escondido.",
             "character_id": "ana"},
        ]
        captured, revised, corrections = self._run_capture(
            segments, answer="Bruno"
        )
        self.assertEqual(captured, ["Está ali, atrás do balcão, escondido."])
        self.assertEqual(corrections, {0: "bruno"})
        self.assertEqual(revised[0]["character_id"], "bruno")

    def test_trinta_e_duas_falas_limpas_sao_todas_revistas(self):
        segments = [
            {"type": "dialogue", "text": f"Fala número {i} do capítulo.",
             "character_id": "narrator"}
            for i in range(32)
        ]
        captured, _revised, _corrections = self._run_capture(segments)
        self.assertEqual(len(captured), 32)

    def test_amostragem_uniforme_conta_falas_sem_pontuacao(self):
        segments = [
            {"type": "dialogue", "text": f"Fala limpa número {i}.",
             "character_id": "narrator"}
            for i in range(5)
        ]
        captured, _revised, _corrections = self._run_capture(
            segments, max_segments=2
        )
        self.assertEqual(captured, [
            "Fala limpa número 0.",
            "Fala limpa número 2.",
        ])


class TestRevisionContextAndGuard(unittest.TestCase):
    """A revisão recebe contexto e falante atual; falas não passam a narrator."""

    def _run(self, segments, answers="narrator", single_answer="", **extra):
        prompts: list[str] = []
        singles: list[str] = []

        def fake_batch(prompt, url, model, n_items=1, **kwargs):
            prompts.append(prompt)
            if callable(answers):
                return answers(n_items)
            return {i: answers for i in range(n_items)}

        def fake_single(prompt, url, model, **kwargs):
            singles.append(prompt)
            return single_answer

        with mock.patch.object(
            analysis_reviser, "get_ollama_response_batch", fake_batch
        ), mock.patch.object(
            analysis_reviser, "get_ollama_response", fake_single
        ):
            revised, corrections, _missing = revise_analysis(
                json.loads(json.dumps(segments)),
                json.loads(json.dumps(CHARACTERS)),
                "http://127.0.0.1:11434",
                "modelo-teste",
                max_segments=50,
                log_fn=lambda *_args, **_kwargs: None,
                **extra,
            )
        return revised, corrections, prompts, singles

    def test_prompt_recebe_contexto_e_falante_atual(self):
        segments = [
            {"type": "narration", "text": "A porta da livraria abriu-se.",
             "character_id": "narrator"},
            {"type": "dialogue", "text": "Boa tarde. Procuro a Ana.",
             "character_id": "bruno"},
            {"type": "dialogue", "text": "Sou eu. Em que posso ajudar?",
             "character_id": "ana"},
            {"type": "narration", "text": "Ele sorriu e fechou o caderno.",
             "character_id": "narrator"},
        ]
        _revised, _corrections, prompts, _singles = self._run(segments)
        self.assertEqual(len(prompts), 1)
        prompt = prompts[0]
        self.assertIn('0. "Boa tarde. Procuro a Ana."', prompt)
        self.assertIn("falante atual: Bruno", prompt)
        self.assertIn("falante atual: Ana", prompt)
        self.assertIn(
            '[0] (narration, narrator): "A porta da livraria abriu-se."', prompt
        )
        self.assertIn(
            '[3] (narration, narrator): "Ele sorriu e fechou o caderno."', prompt
        )
        # A regra antiga (sem aspas/travessão -> narrator) desapareceu; a nova
        # diz explicitamente para não usar narrator por falta de pontuação.
        self.assertNotIn('sem aspas/travessão, usa "narrator"', prompt)
        self.assertIn(
            'NÃO uses "narrator" só porque faltam aspas ou travessão', prompt
        )

    def test_fala_limpa_nao_passa_a_narrator(self):
        segments = [
            {"type": "dialogue", "text": "Não incomoda nada.",
             "character_id": "ana"},
            {"type": "dialogue", "text": "Está ali, atrás do balcão.",
             "character_id": "bruno"},
            # Segmento legado sem tipo, com pontuação de diálogo: a trava
            # também o protege de passar a narrator.
            {"type": "", "text": "«Não incomoda nada.»",
             "character_id": "ana"},
        ]
        revised, corrections, prompts, _singles = self._run(
            segments, answers="narrator"
        )
        self.assertEqual(len(prompts), 1)
        self.assertEqual(corrections, {})
        self.assertEqual(
            [seg["character_id"] for seg in revised], ["ana", "bruno", "ana"]
        )

    def test_tag_de_dialogo_continua_a_poder_ir_para_narrator(self):
        segments = [
            {"type": "dialogue_tag", "text": "— perguntou Ana, baixinho.",
             "character_id": "ana"},
        ]
        revised, corrections, _prompts, _singles = self._run(
            segments, answers="narrator"
        )
        self.assertEqual(corrections, {0: "narrator"})
        self.assertEqual(revised[0]["character_id"], "narrator")

    def test_modo_so_narrador_recebe_contexto_e_falante_atual(self):
        segments = [
            {"type": "narration", "text": "A porta abriu-se.",
             "character_id": "narrator"},
            {"type": "dialogue", "text": "Não incomoda nada.",
             "character_id": "narrator"},
        ]
        revised, corrections, prompts, _singles = self._run(
            segments, answers="Ana", only_narrator=True
        )
        self.assertEqual(corrections, {1: "ana"})
        self.assertEqual(revised[1]["character_id"], "ana")
        self.assertIn("falante atual: narrator", prompts[0])
        self.assertIn(
            '[0] (narration, narrator): "A porta abriu-se."', prompts[0]
        )

    def test_fala_no_narrador_continua_a_ser_atribuida(self):
        segments = [
            {"type": "dialogue", "text": "Está ali, atrás do balcão.",
             "character_id": "narrator"},
        ]
        revised, corrections, _prompts, _singles = self._run(
            segments, answers="Bruno"
        )
        self.assertEqual(corrections, {0: "bruno"})
        self.assertEqual(revised[0]["character_id"], "bruno")

    def test_fallback_individual_recebe_contexto_e_falante_atual(self):
        segments = [
            {"type": "narration", "text": "A porta abriu-se.",
             "character_id": "narrator"},
            {"type": "dialogue", "text": "Não incomoda nada.",
             "character_id": "ana"},
        ]
        revised, corrections, _prompts, singles = self._run(
            segments, answers=lambda _n: {}, single_answer="narrator"
        )
        self.assertEqual(len(singles), 1)
        self.assertIn("Falante atual: Ana.", singles[0])
        self.assertIn(
            '[0] (narration, narrator): "A porta abriu-se."', singles[0]
        )
        self.assertIn(
            'NÃO respondas "narrator" só porque não tem aspas', singles[0]
        )
        self.assertEqual(corrections, {})
        self.assertEqual(revised[1]["character_id"], "ana")

    def test_contexto_limita_a_dois_vizinhos_e_ignora_vazios(self):
        segments = [
            {"type": "narration", "text": "Primeiro.", "character_id": "narrator"},
            {"type": "dialogue", "text": "", "character_id": "narrator"},
            {"type": "dialogue", "text": "Segundo.", "character_id": "ana"},
            {"type": "dialogue", "text": "Terceiro.", "character_id": "bruno"},
            {"type": "dialogue", "text": "Quarto.", "character_id": "ana"},
            {"type": "dialogue", "text": "Quinto.", "character_id": "bruno"},
        ]
        context = analysis_reviser.build_segment_context(
            segments, 3, CHARACTERS
        )
        lines = context.splitlines()
        self.assertEqual(len(lines), 4)
        self.assertIn('[0] (narration, narrator): "Primeiro."', lines[0])
        self.assertIn('[2] (dialogue, Ana): "Segundo."', lines[1])
        self.assertIn('[4] (dialogue, Ana): "Quarto."', lines[2])
        self.assertIn('[5] (dialogue, Bruno): "Quinto."', lines[3])


class TestUpdateAnalysisSegments(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.path = _write_analysis(self.root)

    def tearDown(self):
        self.tmp.cleanup()

    def test_updates_segments_and_preserves_metadata(self):
        old = json.loads(self.path.read_text(encoding="utf-8"))
        new_segments = json.loads(json.dumps(old["segments"]))
        new_segments[0]["character_id"] = "ana"
        new_chars = json.loads(json.dumps(old["characters"]))
        new_chars["ana"]["name"] = "Ana Maria"

        returned = update_analysis_segments(
            str(self.path), new_segments, new_chars,
            note="correção assistida (1 fala)",
        )

        data = json.loads(self.path.read_text(encoding="utf-8"))
        self.assertEqual(returned, old["book_hash"])
        self.assertEqual(data["segments"][0]["character_id"], "ana")
        self.assertEqual(data["characters"]["ana"]["name"], "Ana Maria")
        self.assertEqual(data["book_hash"], old["book_hash"])
        self.assertEqual(data["book_file"], old["book_file"])
        self.assertEqual(data["aliases"], old["aliases"])
        self.assertEqual(data["sound_events"], old["sound_events"])
        self.assertIn("corrected_at", data)
        self.assertIn("correção", data["correction_note"])
        backup = self.path.with_suffix(".json.bak")
        self.assertTrue(backup.is_file())
        self.assertEqual(
            json.loads(backup.read_text(encoding="utf-8"))["segments"][0][
                "character_id"
            ],
            "narrator",
        )

    def test_missing_file_returns_none(self):
        self.assertIsNone(
            update_analysis_segments(str(self.root / "nao_existe.json"), [])
        )


class _CorrectionHost(AudiobookController):
    """Controlador mínimo para exercitar a correção assistida."""

    def __init__(self, analysis_path: str):
        self._correction_active = False
        self._audit_active = False
        self.current_analysis_file = analysis_path
        self.file_path = str(Path(analysis_path).parent / "livro.epub")
        self.characters = json.loads(json.dumps(CHARACTERS))
        self.segments = json.loads(json.dumps(SEGMENTS))
        self.aliases = {"ana": ["garota"]}
        self.model_name = "modelo-teste"
        self.ollama_base_url = "http://127.0.0.1:11434"
        self.user_settings = {}
        self._production_mode = "novela"
        self.logs: list[str] = []
        self.actions: list[tuple[str, bool]] = []
        self.progress: list[tuple[float, str]] = []
        self.dialogs: list[tuple[str, str]] = []
        self.answer = True
        self.rendered = 0

    def log(self, text: str):
        self.logs.append(text)

    def set_progress(self, value, label=""):
        self.progress.append((value, label))

    def ui_set_action_enabled(self, action, enabled):
        self.actions.append((action, enabled))

    def ui_after(self, ms, fn):
        fn()

    def ui_ask_yes_no(self, title, message):
        self.dialogs.append((title, message))
        return self.answer

    def ui_render_characters(self):
        self.rendered += 1

    def ui_show_warning(self, *args):
        self.logs.append("WARN: " + " | ".join(str(a) for a in args))

    def ui_show_info(self, *args):
        pass


class TestCorrectionController(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.path = _write_analysis(self.root)
        self._history_patch = mock.patch.object(
            analysis_audit, "AUDIT_HISTORY_DIR", self.root / "audit_history"
        )
        self._history_patch.start()
        self.host = _CorrectionHost(str(self.path))

    def tearDown(self):
        self._history_patch.stop()
        self.tmp.cleanup()

    def _fake_revise(self, corrections, revised_segments=None):
        revised = revised_segments or json.loads(json.dumps(self.host.segments))
        for idx, cid in corrections.items():
            revised[idx]["character_id"] = cid

        def fake(*args, **kwargs):
            return revised, corrections, []

        return fake

    def test_applies_only_after_confirmation_and_records_history(self):
        self.host.answer = True
        with mock.patch(
            "core.analysis_reviser.revise_analysis",
            self._fake_revise({0: "ana"}),
        ):
            self.host._run_speaker_corrections(str(self.path))

        data = json.loads(self.path.read_text(encoding="utf-8"))
        self.assertEqual(data["segments"][0]["character_id"], "ana")
        self.assertTrue(self.path.with_suffix(".json.bak").is_file())
        logs = "\n".join(self.host.logs)
        self.assertIn("Correções propostas: 1", logs)
        self.assertIn("1 fala(s) corrigida(s)", logs)
        self.assertIn("Auditoria automática", logs)
        self.assertEqual(self.host.rendered, 1)
        self.assertTrue(self.host.dialogs)
        # Histórico do livro tem o run da correção.
        runs = analysis_audit.load_audit_history(
            self.host.file_path, str(self.path), "a1b2c3d4e5f60718293a4b5c6d7e8f90"
        )
        self.assertEqual(len(runs), 1)
        self.assertEqual(runs[0]["model"], "modelo-teste (correção)")

    def test_cancel_keeps_the_analysis_untouched(self):
        self.host.answer = False
        before = self.path.read_text(encoding="utf-8")
        with mock.patch(
            "core.analysis_reviser.revise_analysis",
            self._fake_revise({0: "ana"}),
        ):
            self.host._run_speaker_corrections(str(self.path))

        self.assertEqual(self.path.read_text(encoding="utf-8"), before)
        self.assertFalse(self.path.with_suffix(".json.bak").exists())
        self.assertIn("descartadas", "\n".join(self.host.logs))
        self.assertEqual(self.host.segments[0]["character_id"], "narrator")

    def test_no_proposals_does_not_touch_the_file(self):
        before = self.path.read_text(encoding="utf-8")
        with mock.patch(
            "core.analysis_reviser.revise_analysis",
            self._fake_revise({}),
        ):
            self.host._run_speaker_corrections(str(self.path))

        self.assertEqual(self.path.read_text(encoding="utf-8"), before)
        self.assertIn("não propôs alterações", "\n".join(self.host.logs))

    def test_basalt_sem_memoria_avisa_no_registo_e_nao_diz_que_nao_ha_correcoes(self):
        from core import llm_backend as lb

        lb.configure({"llm_backend": "basalt", "basalt_model": "Muse Glimmer"})
        lb.reset_basalt_stats()
        self.addCleanup(lb.reset_configuration)
        self.addCleanup(lb.reset_basalt_stats)
        mensagem = (
            "RAM ran out loading (763 MiB free); use --resident-experts or "
            "--mmap-experts; the next request restarts it"
        )
        resposta = mock.Mock()
        resposta.status_code = 503
        resposta.text = json.dumps(
            {"error": {"type": "server_error", "message": mensagem}}
        )
        resposta.json.return_value = json.loads(resposta.text)
        before = self.path.read_text(encoding="utf-8")
        with mock.patch.object(lb.requests, "post", return_value=resposta):
            self.host._run_speaker_corrections(str(self.path))

        self.assertEqual(self.path.read_text(encoding="utf-8"), before)
        logs = "\n".join(self.host.logs)
        self.assertIn("Basalt não conseguiu carregar o modelo por falta de memória", logs)
        self.assertIn("não é que não haja correções", logs)
        self.assertNotIn("O modelo não propôs alterações", logs)
        self.assertNotIn("Nenhuma correção necessária", logs)
        self.assertEqual(self.host.progress[-1][0], 0.0)
        self.assertIn("Basalt sem memória", self.host.progress[-1][1])

    def test_public_action_disables_buttons_and_runs_in_background(self):
        self.host.answer = True
        with mock.patch(
            "core.analysis_reviser.revise_analysis",
            self._fake_revise({0: "ana"}),
        ):
            self.host.correct_speaker_attribution()

            deadline = time.time() + 5.0
            while self.host._correction_active and time.time() < deadline:
                time.sleep(0.01)

        self.assertFalse(self.host._correction_active)
        self.assertIn(("correct", False), self.host.actions)
        self.assertIn(("correct", True), self.host.actions)
        self.assertEqual(
            json.loads(self.path.read_text(encoding="utf-8"))["segments"][0][
                "character_id"
            ],
            "ana",
        )


class TestAuditListInController(unittest.TestCase):
    """A lista da auditoria trata primeiro; a proposta firme é aplicada."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.path = _write_analysis(self.root)
        self._history_patch = mock.patch.object(
            analysis_audit, "AUDIT_HISTORY_DIR", self.root / "audit_history"
        )
        self._history_patch.start()
        self.host = _CorrectionHost(str(self.path))
        self.host.answer = True
        self.host.characters["rui"] = {
            "name": "Rui", "description": "voz masculina",
        }
        self.host.segments = [
            {"type": "dialogue", "text": "— Uma bica, por favor.",
             "character_id": "ana"},
            {"type": "dialogue_tag", "text": "— pediu o Rui.",
             "character_id": "narrator"},
            {"type": "dialogue", "text": "— Não sei nada.",
             "character_id": "narrator"},
        ]

    def tearDown(self):
        self._history_patch.stop()
        self.tmp.cleanup()

    def test_proposta_firme_e_aplicada_e_o_resto_tem_prioridade(self):
        calls = {}

        def fake(segments, characters, url, model, **kwargs):
            calls.update(kwargs)
            return json.loads(json.dumps(segments)), {}, []

        with mock.patch("core.analysis_reviser.revise_analysis", fake):
            self.host._run_speaker_corrections(str(self.path))

        data = json.loads(self.path.read_text(encoding="utf-8"))
        self.assertEqual(data["segments"][0]["character_id"], "rui")
        self.assertEqual(data["segments"][2]["character_id"], "narrator")
        self.assertEqual(calls["priority_indices"], [2])
        logs = "\n".join(self.host.logs)
        self.assertIn("🎯 Auditoria:", logs)
        self.assertIn("falante: ana → rui", logs)
        self.assertIn("auditoria; indicação nomeia outro falante", logs)
        self.assertIn("1 fala(s) corrigida(s)", logs)

    def test_enfase_no_narrador_passa_a_narracao_sem_ir_ao_modelo(self):
        self.host.segments = [
            {"type": "narration", "text": "Chamavam-lhe o",
             "character_id": "narrator"},
            {"type": "dialogue", "text": "rei do bairro",
             "character_id": "narrator"},
            {"type": "narration", "text": "e ele gostava.",
             "character_id": "narrator"},
        ]
        self.host.raw_text = "Chamavam-lhe o «rei do bairro» e ele gostava."
        calls = {}

        def fake(segments, characters, url, model, **kwargs):
            calls.update(kwargs)
            return json.loads(json.dumps(segments)), {}, []

        with mock.patch("core.analysis_reviser.revise_analysis", fake):
            self.host._run_speaker_corrections(str(self.path))

        data = json.loads(self.path.read_text(encoding="utf-8"))
        self.assertEqual(data["segments"][1]["type"], "narration")
        self.assertEqual(data["segments"][1]["character_id"], "narrator")
        self.assertEqual(calls["exclude_indices"], [1])
        self.assertEqual(calls["priority_indices"], [])
        logs = "\n".join(self.host.logs)
        self.assertIn("Correções propostas: 1", logs)
        self.assertIn("→ narration (deixa de ser fala)", logs)
        self.assertIn("1 fala(s) corrigida(s)", logs)

    def test_gender_clash_fora_do_narrador_com_proposta_unica(self):
        # Única feminina do elenco é a Ana; «disse ela» na fala do Bruno.
        self.host.segments = [
            {"type": "dialogue", "text": "— Já vou.",
             "character_id": "bruno"},
            {"type": "dialogue_tag", "text": "— disse ela.",
             "character_id": "narrator"},
        ]
        calls = {}

        def fake(segments, characters, url, model, **kwargs):
            calls.update(kwargs)
            return json.loads(json.dumps(segments)), {}, []

        with mock.patch("core.analysis_reviser.revise_analysis", fake):
            self.host._run_speaker_corrections(str(self.path))

        data = json.loads(self.path.read_text(encoding="utf-8"))
        self.assertEqual(data["segments"][0]["character_id"], "ana")
        self.assertEqual(calls["priority_indices"], [])
        self.assertIn("Bruno → Ana", "\n".join(self.host.logs))

    def test_botao_arranca_so_com_proposta_da_auditoria(self):
        # Sem falas no narrador, mas com uma indicação que nomeia o Rui.
        self.host.segments = self.host.segments[:2]
        self.host.segments[0]["character_id"] = "ana"
        calls = {}

        def fake(segments, characters, url, model, **kwargs):
            calls.update(kwargs)
            return json.loads(json.dumps(segments)), {}, []

        with mock.patch("core.analysis_reviser.revise_analysis", fake):
            self.host.correct_speaker_attribution()
            deadline = time.time() + 5.0
            while self.host._correction_active and time.time() < deadline:
                time.sleep(0.01)

        self.assertFalse(self.host._correction_active)
        data = json.loads(self.path.read_text(encoding="utf-8"))
        self.assertEqual(data["segments"][0]["character_id"], "rui")
        self.assertEqual(calls["priority_indices"], [])
        self.assertNotIn("Não há falas no narrador", "\n".join(self.host.logs))


class TestNarratorCandidateFilter(unittest.TestCase):
    def test_ui_and_cli_accept_unpunctuated_dialogue(self):
        segments = [
            {"type": "dialogue", "text": "Não sei nada.", "character_id": "narrator"},
            {"type": "dialogue", "text": "Sim.", "character_id": "narrator"},
            {"type": "dialogue_tag", "text": "disse ele.", "character_id": "narrator"},
            {"type": "narration", "text": "A noite caía.", "character_id": "narrator"},
        ]
        host = object.__new__(AudiobookController)
        host.segments = segments

        self.assertEqual(len(host._narrator_candidates()), 2)
        self.assertEqual(len(cli_narrator_candidates(segments)), 2)


class TestCliCorrection(unittest.TestCase):
    """`tools/auditar_analise.py --corrigir` aplica o mesmo fluxo da GUI."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.path = _write_analysis(self.root)
        self._history_patch = mock.patch.object(
            analysis_audit, "AUDIT_HISTORY_DIR", self.root / "audit_history"
        )
        self._history_patch.start()
        self._migrate_patch = mock.patch(
            "tools.auditar_analise.migrate_legacy_histories", lambda: None
        )
        self._migrate_patch.start()
        # O motor `auto` do CLI segue o checklist real do utilizador; estes
        # testes são do método antigo (Ollama), por isso fixam-no desligado.
        self._gemini_patch = mock.patch(
            "tools.auditar_analise.load_gemini_settings",
            lambda *a, **k: {"enabled": False, "all_speakers": True},
        )
        self._gemini_patch.start()
        self.models: list[str] = []

    def tearDown(self):
        self._gemini_patch.stop()
        self._migrate_patch.stop()
        self._history_patch.stop()
        self.tmp.cleanup()

    def _fake_batch(self, prompt, url, model, n_items=1, **kwargs):
        self.models.append(model)
        return {0: "Ana"} if n_items else {}

    def _run(self, *extra, answer=None):
        patches = [
            mock.patch.object(analysis_reviser, "get_ollama_response_batch",
                              self._fake_batch),
            mock.patch.object(analysis_reviser, "get_ollama_response",
                              lambda *a, **k: ""),
        ]
        if answer is not None:
            patches.append(mock.patch("builtins.input", return_value=answer))
        for patch in patches:
            patch.start()
        try:
            return audit_cli_main([
                str(self.path), "--sem-texto", "--top", "3", *extra,
            ])
        finally:
            for patch in reversed(patches):
                patch.stop()

    def test_applies_after_confirmation_and_creates_backup(self):
        code = self._run("--corrigir", answer="s")

        data = json.loads(self.path.read_text(encoding="utf-8"))
        self.assertEqual(code, 0)
        self.assertEqual(data["segments"][0]["character_id"], "ana")
        self.assertEqual(data["aliases"], {"ana": ["garota"]})
        self.assertIn("CLI", data["correction_note"])
        self.assertTrue(self.path.with_suffix(".json.bak").is_file())
        self.assertEqual(self.models, ["modelo-teste"])
        runs = analysis_audit.load_audit_history(
            data["book_file"], str(self.path), data["book_hash"]
        )
        self.assertEqual(runs[-1]["model"], "modelo-teste (correção CLI)")

    def test_cancel_keeps_the_analysis_untouched(self):
        before = self.path.read_text(encoding="utf-8")
        code = self._run("--corrigir", answer="n")

        self.assertEqual(code, 0)
        self.assertEqual(self.path.read_text(encoding="utf-8"), before)
        self.assertFalse(self.path.with_suffix(".json.bak").exists())

    def test_without_interactive_confirmation_returns_error(self):
        before = self.path.read_text(encoding="utf-8")
        with mock.patch.object(
            analysis_reviser, "get_ollama_response_batch", self._fake_batch
        ), mock.patch.object(
            analysis_reviser, "get_ollama_response", lambda *a, **k: ""
        ), mock.patch("builtins.input", side_effect=EOFError):
            code = audit_cli_main([
                str(self.path), "--sem-texto", "--corrigir",
            ])

        self.assertEqual(code, 2)
        self.assertEqual(self.path.read_text(encoding="utf-8"), before)
        self.assertFalse(self.path.with_suffix(".json.bak").exists())

    def test_sem_confirmar_applies_without_prompting(self):
        with mock.patch("builtins.input", side_effect=AssertionError("não devia perguntar")):
            code = self._run("--corrigir", "--sem-confirmar")

        data = json.loads(self.path.read_text(encoding="utf-8"))
        self.assertEqual(code, 0)
        self.assertEqual(data["segments"][0]["character_id"], "ana")

    def test_no_proposals_leaves_the_file_untouched(self):
        def empty_batch(*args, **kwargs):
            return {}

        before = self.path.read_text(encoding="utf-8")
        with mock.patch.object(analysis_reviser, "get_ollama_response_batch",
                               empty_batch), mock.patch.object(
            analysis_reviser, "get_ollama_response", lambda *a, **k: ""
        ):
            code = audit_cli_main([
                str(self.path), "--sem-texto", "--corrigir", "--sem-confirmar",
            ])

        self.assertEqual(code, 0)
        self.assertEqual(self.path.read_text(encoding="utf-8"), before)
        self.assertFalse(self.path.with_suffix(".json.bak").exists())

    def test_basalt_sem_memoria_falha_com_aviso_no_cli(self):
        import contextlib
        import io
        from core import llm_backend as lb

        lb.configure({"llm_backend": "basalt", "basalt_model": "Muse Glimmer"})
        lb.reset_basalt_stats()
        self.addCleanup(lb.reset_configuration)
        self.addCleanup(lb.reset_basalt_stats)
        mensagem = (
            "RAM ran out loading (763 MiB free); use --resident-experts or "
            "--mmap-experts; the next request restarts it"
        )
        resposta = mock.Mock()
        resposta.status_code = 503
        resposta.text = json.dumps(
            {"error": {"type": "server_error", "message": mensagem}}
        )
        resposta.json.return_value = json.loads(resposta.text)
        before = self.path.read_text(encoding="utf-8")
        out = io.StringIO()
        err = io.StringIO()
        with mock.patch.object(
            lb, "load_user_settings",
            lambda: {"llm_backend": "basalt", "basalt_model": "Muse Glimmer"},
        ), mock.patch.object(lb.requests, "post", return_value=resposta), \
             contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = audit_cli_main([
                str(self.path), "--sem-texto", "--corrigir", "--sem-confirmar",
            ])

        self.assertEqual(code, 1)
        self.assertEqual(self.path.read_text(encoding="utf-8"), before)
        self.assertFalse(self.path.with_suffix(".json.bak").exists())
        saida = out.getvalue() + err.getvalue()
        self.assertIn("Basalt não conseguiu carregar o modelo por falta de memória", saida)
        self.assertIn("não é que não haja correções", saida)
        self.assertNotIn("O modelo não propôs alterações", saida)

    def test_model_override_and_limit_are_forwarded(self):
        self._run(
            "--corrigir", "--sem-confirmar",
            "--modelo", "outro:7b", "--max-segmentos", "1",
        )
        self.assertEqual(self.models, ["outro:7b"])

    def test_missing_analysis_returns_error(self):
        code = audit_cli_main([str(self.root / "nao_existe.json"), "--corrigir"])
        self.assertEqual(code, 2)

    def test_proposta_firme_da_auditoria_aplicada_no_cli(self):
        data = json.loads(self.path.read_text(encoding="utf-8"))
        data["segments"] = [
            {"type": "dialogue", "text": "— Uma bica, por favor.",
             "character_id": "ana"},
            {"type": "dialogue_tag", "text": "— pediu o Rui.",
             "character_id": "narrator"},
        ]
        data["characters"]["rui"] = {
            "name": "Rui", "description": "voz masculina",
        }
        self.path.write_text(
            json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8",
        )

        code = self._run("--corrigir", "--sem-confirmar")

        data = json.loads(self.path.read_text(encoding="utf-8"))
        self.assertEqual(code, 0)
        self.assertEqual(data["segments"][0]["character_id"], "rui")
        self.assertEqual(self.models, [])  # o modelo não foi preciso



class TestPriorityInRevision(unittest.TestCase):
    def test_prioridade_entra_antes_da_amostra(self):
        segments = [
            {"type": "dialogue", "text": f"Fala {i}.", "character_id": "narrator"}
            for i in range(6)
        ]
        captured = []

        def fake_prompt(items, names, hints=None, contexts=None,
                        current_speakers=None):
            captured.extend(text for _local, text in items)
            return "prompt"

        def fake_batch(prompt, url, model, n_items=1, **kwargs):
            return {}

        with mock.patch(
            "core.analysis_reviser.build_speaker_prompt_batch", fake_prompt
        ), mock.patch(
            "core.analysis_reviser.get_ollama_response_batch", fake_batch
        ), mock.patch(
            "core.analysis_reviser.get_ollama_response", lambda *a, **k: ""
        ):
            revise_analysis(
                segments,
                json.loads(json.dumps(CHARACTERS)),
                "http://127.0.0.1:11434",
                "modelo-teste",
                max_segments=3,
                only_narrator=True,
                priority_indices=[5],
                log_fn=lambda *_a, **_k: None,
            )

        self.assertEqual(len(captured), 3)
        self.assertIn("Fala 5.", captured)

    def test_pista_da_auditoria_entra_no_prompt(self):
        prompt = analysis_reviser.build_speaker_prompt_batch(
            [(0, "Uma bica, por favor.")], ["Ana", "Rui"],
            hints={0: "«pediu o Rui.» indica rui"},
        )
        self.assertIn("pista da auditoria: «pediu o Rui.» indica rui", prompt)

    def test_sem_pista_o_formato_nao_muda(self):
        prompt = analysis_reviser.build_speaker_prompt_batch(
            [(0, "Uma bica, por favor.")], ["Ana", "Rui"],
        )
        self.assertIn('0. "Uma bica, por favor."', prompt)
        self.assertNotIn("pista da auditoria", prompt)

    def test_pista_chega_ao_prompt_do_lote(self):
        segments = [
            {"type": "dialogue", "text": "Fala única.",
             "character_id": "narrator"},
        ]
        got = {}

        def fake_prompt(items, names, hints=None, contexts=None,
                        current_speakers=None):
            got["hints"] = hints
            return "prompt"

        def fake_batch(prompt, url, model, n_items=1, **kwargs):
            return {}

        with mock.patch(
            "core.analysis_reviser.build_speaker_prompt_batch", fake_prompt
        ), mock.patch(
            "core.analysis_reviser.get_ollama_response_batch", fake_batch
        ), mock.patch(
            "core.analysis_reviser.get_ollama_response", lambda *a, **k: ""
        ):
            revise_analysis(
                segments,
                json.loads(json.dumps(CHARACTERS)),
                "http://127.0.0.1:11434",
                "modelo-teste",
                max_segments=10,
                only_narrator=True,
                audit_hints={0: "pista x"},
                log_fn=lambda *_a, **_k: None,
            )
        self.assertEqual(got["hints"], {0: "pista x"})


if __name__ == "__main__":
    unittest.main()
