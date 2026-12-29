#!/usr/bin/env python
# tools/auditar_analise.py
# ─── Auditoria de uma análise guardada (.analysis.json) ─────────────────────
#
# Versão de linha de comandos de `core.analysis_audit` (a mesma auditoria que
# o botão "Auditar Análise" da app mostra na janela de log).
#
# Uso:
#   python tools/auditar_analise.py                 # análise mais recente
#   python tools/auditar_analise.py caminho.json    # análise específica
#   python tools/auditar_analise.py --sem-texto     # não reler o livro
#   python tools/auditar_analise.py --motor gemini  # + propostas da API Gemini
#   python tools/auditar_analise.py --motor cloudflare  # Workers AI (GLM-4.7-Flash)
#   python tools/auditar_analise.py --motor openrouter  # GLM-5.3:free
#   python tools/auditar_analise.py --corrigir      # revê falas (motor das defs)
#   python tools/auditar_analise.py --corrigir --motor gemini --todas
#   python tools/auditar_analise.py --corrigir --motor ollama   # método antigo
#   python tools/auditar_analise.py --corrigir --sem-confirmar  # aplica já
#
# Sem --corrigir é só leitura. Com --corrigir, revê as falas (no narrador com
# o Ollama; no âmbito do checklist com o Gemini), mostra a pré-visualização,
# pede confirmação e só então grava (deixando a versão anterior em .json.bak).
#
# O motor `auto` (por omissão) segue o checklist das definições
# (`usar_gemini_auditoria` em config/user_settings.json): ligado usa a API
# Gemini; desligado usa o método antigo (Ollama local). A chave Gemini vem de
# `gemini_api_key` ou da variável de ambiente GEMINI_API_KEY.

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from config.settings import (  # noqa: E402
    BASALT_MODEL_DEFAULT, DEFAULT_OLLAMA_MODEL, GEMINI_MODEL_DEFAULT, OLLAMA_BASE_URL,
)
from core import llm_backend  # noqa: E402
from core.analysis_audit import (  # noqa: E402
    audit_analysis, collect_issues, correction_plan, latest_analysis_path,
    migrate_legacy_histories,
)
from core.analysis_cache import load_analysis, update_analysis_segments  # noqa: E402
from core.gemini_audit import (  # noqa: E402
    GeminiError, apply_gemini_corrections, audit_with_gemini,
    candidate_indexes, format_gemini_preview, format_gemini_result,
    load_gemini_settings,
)

CORRECTION_MAX_SEGMENTS = 300


def _setup_stdout() -> None:
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass


def _narrator_candidates(segments: list) -> list[dict]:
    """Mesmo critério do botão "Corrigir Falas" da GUI.

    O pós-processamento remove travessões e aspas do texto, por isso o tipo
    (`dialogue`) é o sinal que identifica uma fala, não a pontuação.
    """
    return [
        seg for seg in segments
        if isinstance(seg, dict)
        and str(seg.get("character_id") or "narrator") in ("", "narrator")
        and str(seg.get("type") or "").lower() in ("", "dialogue")
        and str(seg.get("text") or "").strip()
    ]


def _preview(corrections: dict, segments: list, characters: dict,
             limit: int = 12) -> str:
    lines = [f"Correções propostas: {len(corrections)}"]
    shown = 0
    for idx, new_id in corrections.items():
        if shown >= limit:
            break
        seg = segments[idx] if 0 <= idx < len(segments) else {}
        text = " ".join(str(seg.get("text") or "").split())
        if len(text) > 90:
            text = text[:89] + "…"
        cdata = characters.get(new_id) or {}
        name = cdata.get("name", new_id) if isinstance(cdata, dict) else new_id
        lines.append(f"  • [{idx}] {name}: «{text}»")
        shown += 1
    if len(corrections) > shown:
        lines.append(f"  … e mais {len(corrections) - shown}")
    return "\n".join(lines)


def _confirm(count: int, path: Path) -> bool | None:
    """True = aplicar, False = recusado, None = sem confirmação possível."""
    try:
        answer = input(
            f"\nAplicar {count} correção(ões) a {path.name}? "
            "A versão anterior fica em .json.bak. [s/N] "
        )
    except EOFError:
        print(
            "Nada foi aplicado: não há confirmação interativa. "
            "Usa --sem-confirmar para aplicar num script.",
            file=sys.stderr,
        )
        return None
    return answer.strip().lower() in {"s", "sim", "y", "yes"}


def _motor_escolhido(args) -> str:
    motor = str(getattr(args, "motor", "auto") or "auto").strip().lower()
    if motor in ("gemini", "cloudflare", "openrouter", "ollama"):
        return motor
    cfg = load_gemini_settings()
    return "gemini" if cfg.get("enabled") else "ollama"


def _ai_engine(args) -> str:
    """Motor efetivo da auditoria IA: o de --motor ou o das definições."""
    motor = str(getattr(args, "motor", "auto") or "auto").strip().lower()
    if motor in ("gemini", "cloudflare", "openrouter"):
        return motor
    from core.cloud_audit import load_cloud_settings

    try:
        return str((load_cloud_settings() or {}).get("engine") or "auto")
    except Exception:
        return "auto"


def _ai_ask(args):
    """Devolve (ask, rótulo, engine) para a auditoria IA com fallback.

    Com ``--motor gemini`` devolve ``(None, None, "gemini")``: a chamada segue
    direta para `audit_with_gemini` (comportamento antigo, também é o que os
    testes injetam ao substituir `audit_with_gemini`). Nos outros casos o
    pedido é feito por `core.cloud_audit.make_ai_ask`, que tenta os motores
    por ordem e devolve o modelo usado em cada lote.
    """
    engine = _ai_engine(args)
    if engine == "gemini":
        return None, None, "gemini"
    from core.cloud_audit import load_cloud_settings, make_ai_ask

    cloud_cfg = load_cloud_settings()
    if engine in ("auto", "cloudflare", "openrouter"):
        cloud_cfg["engine"] = engine
    ask, label = make_ai_ask(cloud_cfg=cloud_cfg, log_fn=print)
    audit_engine = "multi" if engine == "auto" else engine
    return ask, label, audit_engine


def _gemini_scope(args) -> str:
    if getattr(args, "todas", False):
        return "todos"
    if getattr(args, "so_narrador", False):
        return "narrador"
    cfg = load_gemini_settings()
    return "todos" if cfg.get("all_speakers", True) else "narrador"


def _gemini_model(args) -> str:
    explicit = str(getattr(args, "gemini_modelo", "") or "").strip()
    if explicit:
        return explicit
    cfg = load_gemini_settings()
    return cfg.get("model") or GEMINI_MODEL_DEFAULT


def _corrigir_ollama(path: Path, args) -> int:
    data = load_analysis(str(path))
    if not isinstance(data, dict):
        print(f"ERRO: não foi possível ler a análise: {path}", file=sys.stderr)
        return 1

    segments = data.get("segments")
    characters = data.get("characters")
    if not isinstance(segments, list) or not segments:
        print("ERRO: a análise não tem segmentos para corrigir.", file=sys.stderr)
        return 1
    if not isinstance(characters, dict) or not characters:
        print("ERRO: a análise não tem elenco (characters) para atribuir falas.",
              file=sys.stderr)
        return 1

    # Lista estruturada da auditoria: propostas firmes de falante aplicam-se
    # já; as de tipo (ênfase/discurso indirecto) passam a narração e não vão
    # ao modelo; os restantes segmentos apontados são revistos primeiro.
    issues = collect_issues(segments, characters, data.get("aliases") or {})
    plan = correction_plan(issues)
    firm = {
        idx: cid for idx, cid in plan["firm"].items()
        if 0 <= idx < len(segments)
        and cid != segments[idx].get("character_id")
    }
    retype = {
        idx: new_type for idx, new_type in plan["retype"].items()
        if 0 <= idx < len(segments)
        and (segments[idx].get("type") != new_type
             or segments[idx].get("character_id") != "narrator")
    }
    exclude = sorted(set(firm) | set(retype))
    priority = [idx for idx in plan["priority"] if idx not in exclude]
    hints = {idx: text for idx, text in plan["hints"].items()
             if idx not in exclude}
    pending = len(_narrator_candidates(segments))
    if not pending and not firm and not retype:
        print("\n✅ Não há falas no narrador para corrigir.")
        return 0
    if issues:
        print(
            f"🎯 Auditoria: {len(issues)} problema(s); {len(firm)} proposta(s) "
            f"firme(s), {len(retype)} para narração e "
            f"{len(priority)} segmento(s) prioritário(s)."
        )

    # Motor local: o das definições ("ollama" por omissão, ou "basalt").
    # Com `--motor ollama` explícito usa-se sempre o Ollama.
    settings = llm_backend.load_user_settings()
    if getattr(args, "motor", "auto") == "ollama":
        settings = dict(settings, llm_backend="ollama")
    llm_backend.configure(settings)
    if llm_backend.active_backend() == llm_backend.BASALT:
        cfg = llm_backend.configuration()
        model = args.modelo or cfg.get("basalt_model") or ""
        if not model:
            # Automático (`basalt_model` vazio): o 1.º modelo que o
            # servidor listar; sem servidor, o nome por omissão (com um
            # só modelo carregado o Basalt aceita qualquer nome).
            try:
                models = llm_backend.list_models(cfg["basalt_base_url"])
            except Exception:  # noqa: BLE001 — servidor em baixo
                models = []
            model = (models or [BASALT_MODEL_DEFAULT])[0]
        motor_label = llm_backend.backend_label()
    else:
        model = args.modelo or str(data.get("ollama_model") or DEFAULT_OLLAMA_MODEL)
        motor_label = "Ollama"
    limit = max(1, int(args.max_segmentos))
    if pending:
        print(
            f"\n🛠️ A rever {min(limit, pending)} de {pending} fala(s) no narrador "
            f"com {model}…"
        )
    else:
        print(
            "\n🛠️ A aplicar propostas da auditoria "
            "(sem falas no narrador para rever)…"
        )

    # Import tardio: os testes e a CLI conseguem substituir a função no módulo
    # de origem, tal como a GUI faz.
    from core.analysis_reviser import revise_analysis

    memory_errors_before = llm_backend.basalt_memory_snapshot()
    try:
        revised, corrections, _missing = revise_analysis(
            segments,
            characters,
            args.ollama_url,
            model,
            original_text="",  # só interessa a atribuição de falas
            max_segments=limit,
            only_narrator=True,
            log_fn=print,
            priority_indices=priority,
            audit_hints=hints,
            exclude_indices=exclude,
        )
    except Exception as exc:
        print(f"ERRO na revisão com {motor_label}: {exc}", file=sys.stderr)
        return 1
    memory_failed = llm_backend.basalt_memory_failed_since(memory_errors_before)

    combined = dict(corrections)
    for idx, cid in firm.items():
        if 0 <= idx < len(revised) and cid != revised[idx].get("character_id"):
            combined[idx] = cid
    for idx, cid in combined.items():
        if 0 <= idx < len(revised):
            revised[idx]["character_id"] = cid
    applied_retype: dict[int, str] = {}
    for idx, new_type in retype.items():
        if 0 <= idx < len(revised):
            revised[idx]["type"] = new_type
            revised[idx]["character_id"] = "narrator"
            combined.pop(idx, None)
            applied_retype[idx] = new_type
    corrections = combined
    total_changes = len(corrections) + len(applied_retype)

    if not corrections and not applied_retype:
        if memory_failed:
            print(
                "ERRO: o Basalt não carregou o modelo por falta de memória; "
                "nada foi alterado.",
                file=sys.stderr,
            )
            return 1
        print("\n✅ O modelo não propôs alterações às falas no narrador.")
        return 0

    if corrections:
        print("\n" + _preview(
            corrections, segments, characters, limit=max(1, int(args.top)),
        ))
    for idx, new_type in applied_retype.items():
        seg = revised[idx] if 0 <= idx < len(revised) else {}
        text = " ".join(str(seg.get("text") or "").split())
        if len(text) > 90:
            text = text[:89] + "…"
        print(f"  • [{idx}] → {new_type} (deixa de ser fala): «{text}»")
    if not args.sem_confirmar:
        confirmed = _confirm(total_changes, path)
        if confirmed is None:
            return 2
        if not confirmed:
            print("↩️ Correções descartadas; a análise ficou intacta.")
            return 0

    book_hash = update_analysis_segments(
        str(path), revised, characters,
        note=f"correção assistida CLI ({total_changes} falas)",
    )
    if book_hash is None:
        print("ERRO: não foi possível gravar a análise; nada foi alterado.",
              file=sys.stderr)
        return 1

    remaining = len(_narrator_candidates(revised))
    print(f"\n✅ {total_changes} fala(s) corrigida(s) e guardada(s) em {path.name}.")
    print(f"   Backup: {path.with_suffix('.json.bak').name}")

    # Regista a passagem no histórico, tal como a GUI faz, para a próxima
    # auditoria mostrar a evolução do narrador.
    try:
        from core.analysis_audit import summarize_and_record

        summary = summarize_and_record(
            characters, revised, data.get("aliases") or {},
            book_file=str(data.get("book_file") or ""),
            analysis_path=str(path),
            book_hash=book_hash,
            model=f"{model} (correção CLI)",
        )
        if summary:
            print(summary)
    except Exception as exc:
        print(f"   AVISO: resumo de auditoria não registado: {exc}", file=sys.stderr)
    if remaining:
        print(
            f"   Ainda há {remaining} fala(s) no narrador; corre --corrigir "
            "outra vez para rever as restantes."
        )
    if not book_hash:
        print("   Nota: a análise não tinha book_hash; o restante metadata foi preservado.")
    return 0


def _gemini_audit_only(path: Path, args) -> int:
    """Auditoria Gemini sem gravar: mostra as propostas no fim do relatório."""
    data = load_analysis(str(path))
    if not isinstance(data, dict) or not isinstance(data.get("segments"), list):
        print(f"AVISO: não foi possível ler a análise para a auditoria Gemini: {path}",
              file=sys.stderr)
        return 1
    cfg = load_gemini_settings()
    scope = _gemini_scope(args)
    ask, ai_label, audit_engine = _ai_ask(args)
    model = _gemini_model(args) if ask is None else (ai_label or _gemini_model(args))
    rotulo = "Gemini" if audit_engine == "gemini" else "IA"
    extra = {"ask_fn": ask, "engine": audit_engine} if ask is not None else {}
    try:
        res = audit_with_gemini(
            data["segments"], data.get("characters") or {},
            data.get("aliases") or {},
            scope=scope,
            api_key=cfg.get("api_key") or None,
            model=model,
            max_segmentos=max(1, int(args.max_segmentos)),
            **extra,
        )
    except GeminiError as exc:
        print(f"\n⚠️ Auditoria {rotulo} não disponível: {exc}")
        return 1
    except Exception as exc:
        print(f"\n⚠️ Auditoria {rotulo} falhou: {exc}")
        return 1
    print("\n" + format_gemini_result(
        res, top=max(1, int(args.top)),
        characters=data.get("characters") or {},
    ))
    if res.corrections:
        print(
            "   💡 Aplica estas propostas com --corrigir (pré-visualização + "
            "confirmação; backup .json.bak)."
        )
    return 0


def _corrigir_gemini(path: Path, args) -> int:
    data = load_analysis(str(path))
    if not isinstance(data, dict):
        print(f"ERRO: não foi possível ler a análise: {path}", file=sys.stderr)
        return 1
    segments = data.get("segments")
    characters = data.get("characters")
    aliases = data.get("aliases") if isinstance(data.get("aliases"), dict) else {}
    if not isinstance(segments, list) or not segments:
        print("ERRO: a análise não tem segmentos para corrigir.", file=sys.stderr)
        return 1
    if not isinstance(characters, dict) or not characters:
        print("ERRO: a análise não tem elenco (characters) para atribuir falas.",
              file=sys.stderr)
        return 1

    scope = _gemini_scope(args)
    total = len(candidate_indexes(segments, characters, scope, 10 ** 9))
    if not total:
        print("\n✅ Não há falas para corrigir no âmbito escolhido.")
        return 0

    cfg = load_gemini_settings()
    ask, ai_label, audit_engine = _ai_ask(args)
    rotulo = "Gemini" if audit_engine == "gemini" else "IA"
    motor_frase = "o Gemini" if rotulo == "Gemini" else "a IA"
    model = _gemini_model(args) if ask is None else (ai_label or _gemini_model(args))
    limit = max(1, int(args.max_segmentos))
    scope_label = "todas as falas" if scope == "todos" else "só no narrador"
    print(
        f"\n🛠️ A rever {min(limit, total)} de {total} fala(s) com {rotulo} "
        f"({model}, {scope_label})…"
    )
    # Lista estruturada da auditoria: os segmentos apontados entram primeiro;
    # as propostas de tipo (ênfase/discurso indirecto) não vão ao modelo.
    issue_plan = correction_plan(collect_issues(segments, characters, aliases))
    type_changes = {
        idx: new_type for idx, new_type in issue_plan["retype"].items()
        if 0 <= idx < len(segments)
        and (segments[idx].get("type") != new_type
             or segments[idx].get("character_id") != "narrator")
    }
    priority_indexes = [
        idx for idx in issue_plan["priority"] if idx not in type_changes
    ]
    extra = {"ask_fn": ask, "engine": audit_engine} if ask is not None else {}
    try:
        res = audit_with_gemini(
            segments, characters, aliases, scope=scope,
            api_key=cfg.get("api_key") or None, model=model,
            max_segmentos=limit,
            priority_indexes=priority_indexes,
            exclude_indexes=sorted(type_changes),
            **extra,
        )
    except GeminiError as exc:
        print(f"ERRO: {exc}", file=sys.stderr)
        return 1
    except Exception as exc:
        print(f"ERRO na revisão com {rotulo}: {exc}", file=sys.stderr)
        return 1

    print("\n" + format_gemini_result(
        res, top=max(1, int(args.top)), characters=characters,
    ))
    if res.errors and not res.calls_ok:
        print(f"ERRO: {motor_frase} não respondeu; nada foi alterado.", file=sys.stderr)
        return 1
    if not res.corrections and not type_changes:
        print(f"\n✅ {motor_frase.capitalize()} não propôs alterações às falas.")
        return 0

    if res.corrections:
        print("\n" + format_gemini_preview(
            res, characters, limit=max(1, int(args.top)),
        ))
    for idx, new_type in type_changes.items():
        seg = segments[idx] if 0 <= idx < len(segments) else {}
        text = " ".join(str(seg.get("text") or "").split())
        if len(text) > 90:
            text = text[:89] + "…"
        print(f"  • [{idx}] → {new_type} (deixa de ser fala): «{text}»")
    total_changes = len(res.corrections) + len(type_changes)
    if not args.sem_confirmar:
        confirmed = _confirm(total_changes, path)
        if confirmed is None:
            return 2
        if not confirmed:
            print("↩️ Correções descartadas; a análise ficou intacta.")
            return 0

    segments_for_apply = [dict(s) if isinstance(s, dict) else s for s in segments]
    for idx, new_type in type_changes.items():
        if 0 <= idx < len(segments_for_apply):
            segments_for_apply[idx]["type"] = new_type
            segments_for_apply[idx]["character_id"] = "narrator"
    gemini_corrections = {
        idx: cid for idx, cid in res.corrections.items()
        if idx not in type_changes
    }
    revised, book_hash, summary = apply_gemini_corrections(
        str(path), segments_for_apply, characters, gemini_corrections,
        aliases=aliases,
        note=f"correção assistida {rotulo} CLI ({total_changes} falas)",
        book_file=str(data.get("book_file") or ""),
        history_model=f"{model} (correção {rotulo} CLI)",
    )
    if book_hash is None:
        print("ERRO: não foi possível gravar a análise; nada foi alterado.",
              file=sys.stderr)
        return 1

    remaining = len(candidate_indexes(revised, characters, scope, 10 ** 9))
    print(f"\n✅ {total_changes} fala(s) corrigida(s) e guardada(s) em {path.name}.")
    print(f"   Backup: {path.with_suffix('.json.bak').name}")
    if summary:
        print(summary)
    if remaining:
        print(
            f"   Ainda há {remaining} fala(s) no âmbito escolhido; corre "
            "--corrigir outra vez para rever as restantes."
        )
    return 0


def _corrigir(path: Path, args) -> int:
    """Aplica o motor escolhido (checklist das definições ou --motor)."""
    if _motor_escolhido(args) in ("gemini", "cloudflare", "openrouter"):
        return _corrigir_gemini(path, args)
    return _corrigir_ollama(path, args)


def main(argv: list[str] | None = None) -> int:
    _setup_stdout()
    parser = argparse.ArgumentParser(
        description="Audita (e opcionalmente corrige) uma análise de falas."
    )
    parser.add_argument(
        "analysis", nargs="?",
        help="caminho do .analysis.json (por omissão: o mais recente em analyses/)",
    )
    parser.add_argument(
        "--top", type=int, default=12,
        help="máximo de itens por secção (por omissão: 12)",
    )
    parser.add_argument(
        "--sem-texto", action="store_true",
        help="não reler o livro para contar referências por descrição",
    )
    parser.add_argument(
        "--corrigir", action="store_true",
        help="revê as falas e aplica as correções após confirmação",
    )
    parser.add_argument(
        "--sem-confirmar", action="store_true",
        help="com --corrigir, aplica sem perguntar (para scripts)",
    )
    parser.add_argument(
        "--max-segmentos", type=int, default=CORRECTION_MAX_SEGMENTS,
        help=("falas a rever por passagem com --corrigir "
              f"(por omissão: {CORRECTION_MAX_SEGMENTS})"),
    )
    parser.add_argument(
        "--motor",
        choices=("auto", "gemini", "cloudflare", "openrouter", "ollama"),
        default="auto",
        help=("motor da auditoria/correção: auto segue o checklist e o motor "
              "das definições; gemini usa a API Gemini; cloudflare usa o "
              "Cloudflare Workers AI (GLM-4.7-Flash) e, se falhar, o "
              "OpenRouter; openrouter usa o GLM-5.3:free; ollama é o método "
              "local (Ollama ou Basalt, conforme as definições; com "
              "--motor ollama força o Ollama)"),
    )
    parser.add_argument(
        "--gemini-modelo", default="",
        help=("modelo Gemini (por omissão: o das definições ou "
              f"{GEMINI_MODEL_DEFAULT})"),
    )
    parser.add_argument(
        "--todas", action="store_true",
        help="com o motor Gemini, revê todas as falas (não só as do narrador)",
    )
    parser.add_argument(
        "--so-narrador", action="store_true",
        help="com o motor Gemini, revê só as falas que estão no narrador",
    )
    parser.add_argument(
        "--modelo", default="",
        help="modelo do motor local (por omissão: o das definições ou o guardado na análise)",
    )
    parser.add_argument(
        "--ollama-url", default=OLLAMA_BASE_URL,
        help=f"endereço do Ollama (por omissão: {OLLAMA_BASE_URL})",
    )
    args = parser.parse_args(argv)

    path = Path(args.analysis) if args.analysis else latest_analysis_path()
    if path is None:
        print(
            "ERRO: nenhuma análise encontrada; indica o caminho do .analysis.json.",
            file=sys.stderr,
        )
        return 2

    # Históricos antigos (chave = caminho) passam a chave por conteúdo antes
    # de o relatório procurar a evolução.
    try:
        migrate_legacy_histories()
    except Exception as exc:
        print(f"AVISO: migração do histórico falhou: {exc}", file=sys.stderr)

    code, report = audit_analysis(
        str(path), top=args.top, read_text=not args.sem_texto,
    )
    print(report)

    if code != 0:
        return code

    motor = _motor_escolhido(args)
    if not args.corrigir:
        if motor in ("gemini", "cloudflare", "openrouter"):
            # A auditoria com IA é um extra: uma falha da API não estraga o
            # relatório de regras que já saiu.
            _gemini_audit_only(path, args)
        return 0

    return _corrigir(path, args)


if __name__ == "__main__":
    raise SystemExit(main())
