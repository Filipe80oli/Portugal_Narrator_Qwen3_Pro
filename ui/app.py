# ui/app.py
# ── Janela principal — suporta modos Narrador / Novela / Cinema ──────────────
# Integração Lógica Alexandria: Pós-processamento universal, deteção avançada
# de discurso, resolução de coreferência por turnos, pausas dinâmicas por capítulo
# e cache com validação de texto.
import os
import queue
import re
import json
import asyncio
import shutil
import threading
import logging
import time
import subprocess
from core.subprocess_utils import no_window_kwargs
import sys
from pathlib import Path
from datetime import datetime
import tkinter as tk
from tkinter import filedialog, messagebox
import customtkinter as ctk

from config.settings import (
    TEMP_DIR, OLLAMA_BASE_URL, DEFAULT_NARRATOR, DEFAULT_OLLAMA_MODEL,
    ANALYSIS_DIR, COVERS_DIR, OUTPUT_DIR, VOICES_DIR,
    PRODUCTION_MODES, PRODUCTION_MODE_IDS,
    TTS_ENGINE_DEFAULT, TTS_CHARS_PER_SECOND, TTS_PACE_MAX, TTS_PACE_MIN,
    BANK_ANCHOR_WORKERS, VOICE_BANK_AUTO_INDEX,
)
from core.extractor import extract_text
from core.analysis_cache import (
    get_analysis_path, compute_book_hash,
    save_analysis, load_analysis, update_analysis_character_paths,
    update_analysis_characters, update_analysis_segments, update_analysis_meta,
    update_analysis_f0_calibration,
)
from core import llm_backend
from core.ollama_analyzer import (
    get_ollama_models,
    split_into_blocks, sanitize_segments, sanitize_segments_with_indices,
    analyze_block, extract_aliases,
    NameMapper, resolve_generic_ids,
)
from core.post_processor import post_process_analysis_universal, fix_known_errors
from core.speaker_attribution import attribute_dialogue
from core.voice_profile import (
    character_gender, character_voice_mode,
    normalize_character_voices, VOICE_MODES,
)
from core.book_meta import book_stem, last_dir, remember_dir, split_title_author
from core.book_chapters import (
    chapter_marks, estimate_chapter_marks, format_hms, read_chapter_titles,
    titles_path_for, write_chapter_titles,
)
from core.analysis_audit import (
    audit_analysis, latest_analysis_path, migrate_legacy_histories,
    summarize_and_record,
)
from core.pauses import apply_pauses, pause_config, pause_seconds
from core.chapter_splitter import split_chapters, DEFAULT_CHAPTER_MAX_CHARS
from core.incremental_cache import (
    load_chapter, save_chapter, load_phase1, save_phase1,
    load_aliases, save_aliases, clear_book_cache, cache_size,
    prune_cache, flush_lru, periodic_lru_flush,
    reset_cache_metrics, get_cache_metrics,
    record_cache_history, load_cache_history,
    CACHE_MAX_AGE_DAYS, CACHE_MAX_SIZE_MB,
)
from tts.engines import (
    ENGINE_QWEN, ENGINE_VOXCPM, ENGINE_XTTS,
    create_engine, engine_label, engine_short, voice_state_rank,
)
from tts.exporter import create_m4b, safe_filename
from tts.audio_validator import (
    QUALITY_REJECTED, QUALITY_WARNING, build_quality_report,
    write_quality_report,
)
from tts.loudness import (
    normalize_file, summarize_results, leveling_limits, noisy_results,
    loudness_enabled, target_lufs_from_settings,
)
from tts.temp_cleanup import clean_temp_audio, persist_voice_assets
from cinema.sound_analyzer import (
    SoundAnalysisStopped, analyze_sounds_batch,
)
from cinema.sound_db import get_db
from cinema.sound_downloader import (
    download_missing, download_sound, is_downloadable,
)
from cinema.timeline import (
    apply_voice_variants, audio_duration, backfill_sfx_offsets,
    build_cinema_timeline, cue_timing, save_timeline, segment_time_scale,
    summarize_timeline,
)
from cinema.voice_effects import (
    apply_voice_effects, collect_effect_specs, effect_path, strip_events_effects,
)
from core.ollama_utils import wait_for_model_async

logger = logging.getLogger(__name__)


def _align_sound_events(raw_events, raw_segments, kept_indices):
    """Alinha ``sound_events`` com os segmentos que sobreviveram a sanitize.

    Os eventos são paralelos aos segmentos gravados: se ``sanitize_segments``
    descartar algum, os eventos seguintes têm de seguir os mesmos índices.
    Com comprimentos diferentes (dados já parciais) devolve a lista como está.
    """
    if not raw_events or len(raw_events) != len(raw_segments or []):
        return raw_events
    if any(i >= len(raw_events) for i in kept_indices):
        # Listas aninhadas: os eventos não têm um índice por segmento achatado.
        return raw_events
    return [raw_events[i] for i in kept_indices]


def _close_async_loop(loop) -> None:
    """Fecha um event loop e o executor das threads de ``asyncio.to_thread``.

    ``_run_generation`` e ``_run_sound_analysis`` criam um loop novo por
    execução; sem isto ficavam abertos o loop e uma thread do executor.
    """
    try:
        loop.run_until_complete(loop.shutdown_asyncgens())
        shutdown = getattr(loop, "shutdown_default_executor", None)
        if shutdown is not None:
            loop.run_until_complete(shutdown())
    except Exception:
        pass
    finally:
        loop.close()

# Frequência do ticker que mantém o rótulo de métricas atualizado durante
# a análise (inclui as escritas feitas pelo flush periódico do LRU).
_CACHE_METRICS_REFRESH_SECONDS = 1.0
# Máximo de falas no narrador revistas por uma correção assistida. Cada lote
# tem 8 segmentos; 300 ≈ 38 pedidos ao Ollama (minutos, não horas).
_CORRECTION_MAX_SEGMENTS = 300
# Rede de segurança para caches criados antes de `analysis_seconds`: ~200
# caracteres de texto por segundo de Ollama (27B numa GPU média). Entradas
# novas guardam a duração real e não passam por esta estimativa.
_CACHE_FALLBACK_CHARS_PER_SECOND = 200.0


def _append_audio_entry(seq: list, entries: list, path, segment_index: int,
                        kind: str) -> None:
    """Acrescenta um ficheiro à sequência e regista a sua posição lógica.

    A timeline Cinema precisa de saber que voz/pausa pertence a cada segmento;
    os ficheiros em `seq` servem para o concat demuxer, os `entries` para
    calcular os tempos absolutos.
    """
    seq.append(str(path))
    if entries is not None:
        entries.append({
            "path": str(path),
            "segment_index": int(segment_index),
            "kind": kind,
        })


def _segment_quality_info(engine, segment_index: int) -> dict:
    """Lê o estado de qualidade do segmento no motor (sem falhar se não houver)."""
    getter = getattr(engine, "segment_quality", None) if engine is not None else None
    if not callable(getter):
        return {}
    try:
        info = getter(segment_index)
    except Exception as exc:  # noqa: BLE001
        logger.debug("Falha ao ler qualidade do segmento %s: %s", segment_index, exc)
        return {}
    return info if isinstance(info, dict) else {}


def _quality_issues_for_export(engine, segments, characters, audio_entries,
                               failed) -> tuple[list[dict], list[dict]]:
    """Separa avisos (áudio utilizável) e rejeitados para o relatório final."""
    segments = segments if isinstance(segments, list) else []
    characters = characters if isinstance(characters, dict) else {}

    def _describe(index: int) -> tuple[str, str, str]:
        seg = (
            segments[index]
            if 0 <= index < len(segments) and isinstance(segments[index], dict)
            else {}
        )
        cid = str(seg.get("character_id") or "narrator")
        cdata = characters.get(cid)
        name = str(cdata.get("name") or cid) if isinstance(cdata, dict) else cid
        text = str(seg.get("text") or "").strip().replace("\n", " ")
        if len(text) > 120:
            text = text[:117] + "..."
        return cid, name, text

    def _reasons(info: dict) -> list[str]:
        return [
            str(reason).strip()
            for reason in (info.get("reasons") or [])
            if str(reason).strip()
        ]

    warnings: list[dict] = []
    seen: set[int] = set()
    for entry in audio_entries or []:
        if not isinstance(entry, dict) or entry.get("kind") != "voice":
            continue
        try:
            index = int(entry.get("segment_index", -1))
        except (TypeError, ValueError):
            continue
        if index < 0 or index in seen:
            continue
        seen.add(index)
        info = _segment_quality_info(engine, index)
        if str(info.get("status") or "") != QUALITY_WARNING:
            continue
        reasons = _reasons(info) or ["aviso de qualidade"]
        cid, name, text = _describe(index)
        warnings.append({
            "segment_index": index,
            "segment_number": index + 1,
            "character_id": cid,
            "character": name,
            "text": text,
            "reasons": reasons,
            "reason": "; ".join(reasons),
        })

    rejected: list[dict] = []
    seen_failed: set[int] = set()
    for raw_index in failed or []:
        try:
            index = int(raw_index)
        except (TypeError, ValueError):
            continue
        if index in seen_failed:
            continue
        seen_failed.add(index)
        info = _segment_quality_info(engine, index)
        reasons = _reasons(info)
        if str(info.get("status") or "") != QUALITY_REJECTED:
            reasons = ["segmento não gerado ou rejeitado na validação"]
        elif not reasons:
            reasons = ["rejeitado na validação"]
        cid, name, text = _describe(index)
        rejected.append({
            "segment_index": index,
            "segment_number": index + 1,
            "character_id": cid,
            "character": name,
            "text": text,
            "reasons": reasons,
            "reason": "; ".join(reasons),
        })
    return warnings, rejected


def _truncate_at_sentence_boundary(text: str, max_chars: int) -> str:
    """
    Corta o texto perto de max_chars, mas recuando até ao fim da frase
    completa mais próxima (., !, ? ou quebra de parágrafo), para que o
    modo de teste não produza um último segmento a meio de uma palavra
    ou frase (ex: "...antes mesmo de ganhar um tos").

    Se não encontrar um limite de frase razoável perto do corte (ex:
    texto sem pontuação normal nos últimos 20% da janela), usa o corte
    exato como fallback, para não arriscar devolver um texto minúsculo.
    """
    if len(text) <= max_chars:
        return text

    window = text[:max_chars]

    # Procurar o último fim de frase (. ! ?) seguido de espaço/quebra, seguido do fim da string
    best_cut = -1
    for match in re.finditer(r'[.!?]["\'”’)]?\s', window):
        best_cut = match.end()

    # Aceitar o corte só se não perdermos mais de 20% da janela pedida
    # (evita cortar demasiado cedo em textos com pouca pontuação, ex: listas)
    min_acceptable = int(max_chars * 0.8)
    if best_cut >= min_acceptable:
        return text[:best_cut].rstrip()

    # Fallback: procurar a última quebra de parágrafo dentro da janela
    last_para = window.rfind('\n\n')
    if last_para >= min_acceptable:
        return text[:last_para].rstrip()

    # Último recurso: corte exato (comportamento anterior)
    return window


def _segmentos_revisao_bloco(texto: str, numero: int) -> list[dict]:
    """Segmentos de recurso para um bloco que falhou na análise.

    O texto original do bloco fica em narração, dividido em pedaços naturais
    (até 800 caracteres) e marcado com `needs_review`, para o utilizador
    rever. Assim um bloco teimoso não perde texto nem impede o livro.
    """
    from core.ollama_analyzer import split_into_blocks

    partes = [p.strip() for p in
              split_into_blocks(str(texto or ""), max_chars=800) if p.strip()]
    if not partes and str(texto or "").strip():
        partes = [str(texto).strip()]
    motivo = f"Bloco {numero} falhou na análise; texto original em narração."
    return [{
        "text": parte,
        "character_id": "narrator",
        "emotion": "neutral",
        "type": "narration",
        "pace": 1.0,
        "pause_ms": 0,
        "needs_review": True,
        "review_reason": motivo,
    } for parte in partes]


# Descrições dos modos para a UI
MODE_DESCRIPTIONS = {
    "narrator": (
        "Uma única voz narra todo o texto. "
        "Ideal para leituras simples, poesia ou documentários."
    ),
    "novela": (
        "Cada personagem tem a sua própria voz. "
        "O Ollama identifica automaticamente quem fala em cada segmento."
    ),
    "cinema": (
        "Novela completa com vozes múltiplas + efeitos sonoros + música. "
        "O Ollama deteta os sons descritos no texto e adiciona-os no momento exato."
    ),
}


def _remover_duplicados_consecutivos(segments: list) -> tuple[list, int]:
    """Remove só o mesmo segmento repetido logo a seguir (artefacto do modelo).

    Mantém sempre as quebras de capítulo/cena (texto vazio) e as falas curtas
    repetidas de propósito («— Não.» / «— Não.»); só remove duplicados
    consecutivos longos (≥ 40 caracteres).
    """
    unique = []
    removed = 0
    for seg in segments or []:
        if not isinstance(seg, dict):
            continue
        text = str(seg.get("text") or "").strip()
        if not text or seg.get("is_chapter_break") or seg.get("is_scene_break"):
            unique.append(seg)
            continue
        prev = unique[-1] if unique else None
        prev_text = (str(prev.get("text") or "").strip()
                     if isinstance(prev, dict) else "")
        if prev_text == text and len(text) >= 40:
            removed += 1
            continue
        unique.append(seg)
    return unique, removed


class AudiobookController:
    """Lógica completa da aplicação, sem depender de um toolkit gráfico.

    Cada front-end (Tk em ``ui.app``, Qt em ``ui.qt_app``) herda desta classe
    e implementa os métodos ``ui_*`` — são o único contacto com os widgets.
    Assim a análise, a geração, o cache e o modo Cinema ficam num só sítio.
    """

    def __init__(self):
        # Tkinter/Qt só podem ser tocados na thread principal. A geração e a
        # análise correm em threads próprias e os motores TTS em to_thread();
        # sem esta fila, um self.log() vindo dessas threads rebentava (no Tk
        # com "main thread is not in main loop"). Cada front-end drena-a no
        # seu próprio loop de eventos.
        self._ui_queue: queue.Queue = queue.Queue()

        self.ollama_base_url = OLLAMA_BASE_URL
        self.ollama_url = f"{self.ollama_base_url}/api/generate"
        self.model_name = DEFAULT_OLLAMA_MODEL
        self.file_path = ""
        self.cover_path = ""
        # Título/autor do livro, já separados do nome do ficheiro. Vivem no
        # controlador (e não só nos widgets) para as threads de análise/geração
        # os poderem ler sem tocar em Qt/Tkinter.
        self.book_title = ""
        self.book_author = ""
        self.temp_dir = TEMP_DIR

        self.characters = {}
        self.segments = []
        self.raw_text = ""
        # Hash do texto INTEGRAL (antes do truncamento do modo de teste).
        # O cache incremental tem de sobreviver a test_mode → análise completa.
        self._full_text_hash = ""
        self.current_analysis_file = None
        self.sound_events = []
        self._sound_download_active = False
        self._sounds_active = False
        self._voices_active = False
        self._audit_active = False
        self._correction_active = False
        self._analysis_active = False
        self._generation_active = False
        self._models_loading = False
        self.aliases = {}
        self.user_settings = {}

        self.tts = create_engine(
            TTS_ENGINE_DEFAULT, temp_dir=self.temp_dir,
            log_fn=lambda msg: self.log(msg),
        )
        self.voice_cache = {}
        self._stop_event = threading.Event()
        self._production_mode = "novela"

        # Estado do ticker que atualiza as métricas do cache em tempo real.
        self._cache_metrics_book_hash = ""
        self._cache_metrics_total_chapters = 0
        self._cache_metrics_thread: threading.Thread | None = None
        self._cache_metrics_stop = threading.Event()
        # Última retoma registada para o livro em análise. É lida no início
        # para o painel mostrar a comparação sem confundir com a execução atual.
        self._cache_previous_run: dict | None = None

    def _post_init(self):
        """Arranque que só faz sentido depois de a janela existir."""
        # Históricos da versão anterior (chave = caminho) passam para a chave
        # do hash do conteúdo. Sem ficheiros antigos é só um glob.
        try:
            migrated = migrate_legacy_histories()
            if migrated:
                self.log(
                    f"🗂️ {migrated} histórico(s) de auditoria migrado(s) "
                    "para a chave por conteúdo."
                )
        except Exception as exc:
            logger.warning("Migração do histórico de auditoria falhou: %s", exc)

        # ── CARREGAR E APLICAR DEFINIÇÕES (inclui modelo) ────────────────────
        from ui.settings_window import load_settings
        self.user_settings = load_settings()
        self._init_tts_engine()
        # `probe_ollama=False`: não se fala com o Ollama na thread da GUI.
        # /api/tags tem 10 s de timeout e, com o servidor desligado,
        # `ensure_ollama_server()` chega a esperar 15 s — a janela ficava
        # congelada logo a abrir. O probe trata disso em segundo plano.
        self._apply_settings(self.user_settings, probe_ollama=False)

        self.log(f"🚀 Aplicação iniciada. Modelo: {self.model_name}")
        self.log(f"⚙️ Definições: block_size={self.user_settings.get('max_block_size', 8000)}")

        self._start_ollama_probe()

        # Índice do banco de vozes: quando o catálogo mudou, refaz-se em
        # segundo plano (desligável nas Definições); desligado, fica o aviso.
        self._check_voice_bank_index()

    def _start_ollama_probe(self) -> None:
        """Confirma o motor ativo e atualiza os modelos fora da thread da GUI."""
        anterior = getattr(self, "_ollama_probe_thread", None)
        if anterior is not None and anterior.is_alive():
            # Já há um probe a correr (p. ex. o do Ollama) e o motor pode
            # ter mudado: repete-se com as definições novas quando acabar.
            self._ollama_probe_again = True
            return
        self._ollama_probe_again = False
        thread = threading.Thread(target=self._ollama_probe_worker,
                                  name="ollama-probe", daemon=True)
        self._ollama_probe_thread = thread
        thread.start()

    def _ollama_probe_worker(self) -> None:
        """Arranca/confirma o servidor Ollama e lê a lista de modelos (thread).

        Tudo o que pode demorar (HTTP com timeout, arranque do `ollama serve`)
        acontece aqui; a janela já está visível e continua a responder.
        """
        from core.ollama_utils import ensure_ollama_server

        try:
            disponivel = ensure_ollama_server(self.ollama_base_url)
        except Exception as exc:                                 # noqa: BLE001
            logger.warning("Verificação do servidor de análise falhou: %s", exc)
            disponivel = False

        if not disponivel:
            label = llm_backend.backend_label()
            if llm_backend.active_backend() == llm_backend.BASALT:
                cfg = llm_backend.configuration()
                if not str(cfg.get("basalt_install_dir") or "").strip():
                    detalhe = (
                        llm_backend.basalt_missing_install_message() + "\n"
                        "Também podes iniciar o servidor à mão.\n"
                        f"Endereço: {cfg['basalt_base_url']}\n"
                        "Registo do arranque: logs\\basalt.log"
                    )
                else:
                    detalhe = (
                        f"Endereço: {cfg['basalt_base_url']}\n"
                        "Confirma que o servidor Basalt está a correr "
                        "(bin\\basalt.exe serve --config basalt_config.json, ou "
                        "bin\\basalt.exe serve models\\NOME.basalt sem config) ou "
                        "o endereço nas Definições (Ctrl+,).\n"
                        "Registo do arranque: logs\\basalt.log"
                    )
            else:
                detalhe = (
                    "Certifica-te que o Ollama está instalado e que o comando "
                    "'ollama' funciona no terminal."
                )
            self.ui_after(1000, lambda l=label, d=detalhe: self.ui_show_error(
                f"Erro {l}",
                f"Não foi possível conectar ou arrancar o servidor {l}.\n\n{d}",
            ))
        else:
            try:
                self.refresh_models()
                self._ensure_saved_model_available()
                self._warn_basalt_context()
            except Exception:                                    # noqa: BLE001
                logger.exception("Atualização dos modelos falhou")

        if getattr(self, "_ollama_probe_again", False):
            # O motor mudou enquanto este probe corria: repetir já com o novo.
            self._ollama_probe_again = False
            self._ollama_probe_thread = None
            self._start_ollama_probe()

    def _ensure_saved_model_available(self) -> None:
        """Troca para o primeiro modelo disponível se o guardado não existir.

        Corre depois do probe, já com `available_models` lido do servidor:
        no arranque o modelo guardado é usado sem confirmar a lista.
        Com o Basalt, o id transitório do ficheiro (`NOME.basalt`) que
        `/v1/models` mostra logo a seguir ao arranque é trocado aqui pelo id
        estável do servidor, antes de escolher o modelo (o mesmo vale a um
        `NOME.basalt` que tenha ficado guardado nas definições).
        """
        saved = llm_backend.model_from_settings(self.user_settings)
        if not self.available_models:
            return
        if llm_backend.active_backend() == llm_backend.BASALT:
            saved = self._settle_basalt_available_models(saved)
        if saved and saved in self.available_models:
            if saved != self.model_name:
                self.model_name = saved
                self.ui_after(0, lambda m=saved: self.ui_set_model(m))
            return
        self.model_name = self.available_models[0]
        if saved:
            # Com o Basalt automático (`basalt_model` vazio) não há aviso:
            # fica o 1.º modelo que o servidor listou.
            self.log(f"⚠️ Modelo '{saved}' não disponível. A usar "
                     f"'{self.model_name}'.")
        self.ui_after(0, lambda m=self.model_name: self.ui_set_model(m))

    def _settle_basalt_available_models(self, saved: str = "") -> str:
        """Troca o id transitório do Basalt (`NOME.basalt`) pelo id estável.

        Logo depois de o servidor Basalt arrancar, `/v1/models` lista o nome
        do ficheiro (`NOME.basalt`) durante ~2 s e só depois o id estável (o
        nome do modelo ou o alias do config). O probe (e o botão de atualizar
        modelos) chama isto antes de escolher o modelo: o seletor, o
        `self.model_name` e o cache ficam logo com o id estável, sem esperar
        pela análise.

        Só se troca por um id confirmado pelo servidor. Devolve o modelo
        guardado a usar: se era o id transitório, passa a ser o id estável que
        o substituiu (para não dar o aviso de modelo em falta).
        """
        models = list(self.available_models)
        transient = [m for m in models if llm_backend.is_transient_basalt_id(m)]
        saved_transient = bool(saved) and llm_backend.is_transient_basalt_id(saved)
        if not transient and not saved_transient:
            return saved
        preferred = saved or (models[0] if models else "")
        confirmed = llm_backend.confirmed_basalt_model_id(
            preferred, wait=llm_backend.BASALT_ID_WAIT,
        )
        if not confirmed:
            return saved
        new_models: list[str] = []
        for m in models:
            if llm_backend.is_transient_basalt_id(m):
                m = confirmed
            if m not in new_models:
                new_models.append(m)
        self.available_models = new_models
        replaced = list(transient)
        if saved_transient and saved not in replaced:
            replaced.append(saved)
        for old in replaced:
            if old != confirmed:
                self.log(f"🔁 Modelo Basalt: id '{old}' → '{confirmed}'.")
        if new_models != models:
            self.ui_after(0, lambda ms=list(new_models): self.ui_set_models(ms))
        if saved_transient and saved != confirmed:
            return confirmed
        return saved

    def _check_voice_bank_index(self) -> None:
        """Mantém o índice do banco a par do catálogo, sem bloquear o arranque.

        A indexação é incremental e confere o áudio por impressão digital:
        só as vozes novas ou alteradas são medidas (~0,3 s no banco de 143
        vozes). A primeira indexação de um catálogo novo é que é pesada
        (~80 s), por isso o trabalho corre sempre numa thread e o resultado
        aparece no registo quando termina. Com `voice_bank_auto_index`
        desligado, só avisa.
        """
        try:
            from tts import voice_bank

            if not voice_bank.indice_desatualizado():
                return
            auto = self.user_settings.get("voice_bank_auto_index",
                                          VOICE_BANK_AUTO_INDEX)
            if not auto:
                aviso = voice_bank.aviso_indice_desatualizado()
                if aviso:
                    self.log(aviso)
                return
        except Exception as exc:                                 # noqa: BLE001
            logger.debug("Verificação do índice do banco falhou: %s", exc)
            return

        anterior = getattr(self, "_bank_reindex_thread", None)
        if anterior is not None and anterior.is_alive():
            return
        self.log("🔄 Catálogo de vozes mudou — a reindexar em segundo plano…")
        thread = threading.Thread(target=self._reindex_voice_bank_worker,
                                  name="voice-bank-index", daemon=True)
        self._bank_reindex_thread = thread
        thread.start()

    def _reindex_voice_bank_worker(self) -> None:
        """Corre o `--indexar` e conta no registo o que mudou (thread)."""
        from tts import voice_bank

        linhas: list[str] = []
        try:
            antes = len(voice_bank.vozes(forcar=True))
            total = voice_bank.reindexar(log_fn=linhas.append)
        except Exception as exc:                                 # noqa: BLE001
            logger.warning("Reindexação do banco de vozes falhou: %s", exc)
            self.log(
                "⚠️ Não foi possível reindexar o banco de vozes: "
                f"{exc}. Corre `python tools/banco_vozes.py --indexar`."
            )
            return
        if not total:
            self.log(
                "⚠️ O banco de vozes não tem catálogo legível para indexar. "
                "Vê o README_VOZES_BANCO.md."
            )
            return

        depois = len(voice_bank.vozes(forcar=True))
        diferenca = depois - antes
        extra = ""
        if diferenca > 0:
            extra = f" (+{diferenca} nova(s))"
        elif diferenca < 0:
            extra = f" ({diferenca} removida(s))"
        self.log(f"✅ Banco de vozes reindexado: {depois} voz(es){extra}.")
        for linha in linhas:
            if "⚠️" in linha or "·" in linha:
                self.log(linha)

    def shutdown(self):
        """Interrompe a geração em curso e liberta modelos em VRAM."""
        try:
            self._stop_event.set()
        except Exception:
            pass
        try:
            if self.tts is not None:
                self.tts.release()
        except Exception as exc:
            logger.debug("Falha ao libertar o motor TTS no fecho: %s", exc)
        self._stop_cache_metrics_ticker()
        try:
            flush_lru()
        except Exception as exc:
            logger.debug("Falha ao gravar LRU do cache no fecho: %s", exc)

    # ═══════════════════════════════════════════════════════════════════════════
    # PONTOS DE EXTENSÃO DA GUI
    # A lógica nunca toca em widgets: estes métodos são implementados por cada
    # front-end (Tk em AudiobookApp, Qt em QtAudiobookWindow).
    # ═══════════════════════════════════════════════════════════════════════════
    def ui_after(self, ms: int, fn):
        """Agenda `fn` na thread da GUI, daqui a `ms` milissegundos."""
        raise NotImplementedError

    def ui_set_progress(self, value: float, label: str):
        raise NotImplementedError

    def ui_set_cache_metrics(self, text: str):
        """Opcional: mostra as métricas do cache no painel de análise."""
        pass

    def ui_set_speed_label(self, text: str):
        raise NotImplementedError

    def ui_set_mode_description(self, text: str):
        raise NotImplementedError

    def ui_show_character_panel(self, visible: bool):
        raise NotImplementedError

    def ui_show_sound_panel(self, visible: bool):
        raise NotImplementedError

    def ui_set_models(self, models: list):
        raise NotImplementedError

    def ui_set_model(self, model: str):
        raise NotImplementedError

    def ui_get_model(self) -> str:
        raise NotImplementedError

    def ui_get_speed(self) -> float:
        raise NotImplementedError

    def ui_set_title(self, title: str):
        raise NotImplementedError

    def ui_get_title(self) -> str:
        raise NotImplementedError

    def ui_get_author(self) -> str:
        raise NotImplementedError

    def ui_set_author(self, author: str):
        """Opcional: mostra o autor separado do título do ficheiro."""
        pass

    def ui_set_cover(self, path: str):
        """Opcional: mostra a miniatura da capa do livro (path vazio limpa)."""
        pass

    def ui_apply_voice_modes(self, mode: str):
        """Opcional: põe todos os combos de modo de voz no valor pedido.

        Uma alteração à lista inteira tem de chegar primeiro aos widgets: o
        redesenho do painel relê os campos para não perder edições, e sem isto
        os combos antigos voltavam a escrever «design»/«clone» por cima.
        """
        pass

    def ui_set_file_info(self, text: str):
        raise NotImplementedError

    def ui_set_sounds_db(self, text: str):
        raise NotImplementedError

    def ui_set_action_enabled(self, action: str, enabled: bool):
        """action: analyze | load | generate | stop | sounds | audit"""
        raise NotImplementedError

    def ui_render_characters(self):
        raise NotImplementedError

    def ui_render_sounds(self):
        raise NotImplementedError

    def ui_read_character_values(self):
        """Copia nome/descrição/modo de voz dos widgets para self.characters."""

    def ui_read_sound_values(self) -> list:
        """Devolve sound_events com as edições feitas no painel de sons."""
        return list(self.sound_events)

    def ui_ask_yes_no(self, title: str, message: str) -> bool:
        raise NotImplementedError

    def ui_confirm_export_incomplete(self, title: str, message: str) -> bool:
        """Confirma exportar um M4B com segmentos em falta.

        A resposta por omissão é "Não" e a pergunta não expira: exportar um
        livro incompleto tem de ser uma escolha explícita.
        """
        raise NotImplementedError

    def ui_show_chapters(self, chapters: list, exact: bool):
        """Mostra os capítulos previstos (título, início e duração).

        `exact` diz se os instantes vêm de uma exportação já feita (timeline
        guardada) ou se são estimados a partir do texto.
        """
        raise NotImplementedError

    def ui_show_warning(self, title: str, message: str):
        raise NotImplementedError

    def ui_show_error(self, title: str, message: str):
        raise NotImplementedError

    def ui_show_info(self, title: str, message: str):
        raise NotImplementedError

    def ui_choose_book(self) -> str:
        raise NotImplementedError

    def ui_choose_cover(self) -> str:
        raise NotImplementedError

    def ui_choose_analysis(self) -> str:
        raise NotImplementedError

    def ui_choose_cast_sheet_path(self, default_name: str) -> str:
        """Pede o destino da folha de elenco (CSV)."""
        raise NotImplementedError

    def set_production_mode(self, mode_id: str):
        """Muda o modo de produção e sincroniza a apresentação da GUI."""
        if mode_id not in PRODUCTION_MODE_IDS:
            return
        self._production_mode = mode_id
        self.ui_set_mode_description(MODE_DESCRIPTIONS.get(mode_id, ""))
        self.ui_show_character_panel(mode_id != "narrator")
        self.ui_show_sound_panel(mode_id == "cinema")

    def _init_tts_engine(self):
        """Cria (ou troca) o motor de síntese sem tocar na análise do Ollama."""
        engine_id = self.user_settings.get("tts_engine") or TTS_ENGINE_DEFAULT
        if self.tts is not None and getattr(self.tts, "engine_id", None) == engine_id:
            return
        if self.tts is not None:
            try:
                self.tts.release()
            except Exception as exc:
                logger.debug("Falha ao libertar motor anterior: %s", exc)
        self.tts = create_engine(
            engine_id, temp_dir=self.temp_dir,
            log_fn=lambda msg: self.log(msg),
        )
        self.log(f"🎙️ Motor TTS: {engine_label(engine_id)}")
        # O chip de cada voz diz qual o motor que a vai sintetizar: trocar de
        # motor (Definições) tem de atualizar o painel de personagens.
        # `__dict__` em vez de getattr: num widget Tk ainda sem `tk`, o
        # getattr entra em recursão no `__getattr__` do tkinter.
        if self.__dict__.get("characters") and self.__dict__.get("char_widgets") is not None:
            self.ui_after(0, self._display_characters)

    def _apply_settings(self, new_settings, probe_ollama: bool = True):
        """Aplica as definições do utilizador aos módulos relevantes.

        Com `probe_ollama=False` não se contacta o servidor nesta thread: usa-se
        o modelo guardado e a lista real chega depois pelo probe do arranque.
        """
        import core.ollama_analyzer as oa

        # ── APLICAR TIMEOUTS E TAMANHO DO BLOCO ──────────────────────────────
        oa.MAX_BLOCK_SIZE = new_settings.get("max_block_size", oa.MAX_BLOCK_SIZE)
        oa.TIMEOUT_SMALL = new_settings.get("ollama_timeout_small", 180)
        oa.TIMEOUT_MEDIUM = new_settings.get("ollama_timeout_medium", 480)
        oa.TIMEOUT_LARGE = new_settings.get("ollama_timeout_large", 900)

        self.user_settings = new_settings
        self._init_tts_engine()

        # ── MOTOR DE ANÁLISE (Ollama ou Basalt) ─────────────────────────────
        llm_backend.configure(new_settings)

        # ── ATUALIZAR MODELO ──────────────────────────────────────────────────────
        saved_model = llm_backend.model_from_settings(new_settings)
        fallback_model = llm_backend.fallback_model(new_settings)
        is_basalt = llm_backend.active_backend() == llm_backend.BASALT

        if probe_ollama and is_basalt:
            # O servidor Basalt pode não estar a correr (acabou de ser
            # escolhido, p. ex.): não se bloqueia a GUI à espera do HTTP.
            # O probe em segundo plano confirma/arranca o servidor, relê
            # /v1/models e aplica o modelo guardado (ou o 1.º, se automático).
            self.model_name = saved_model or fallback_model
            self.available_models = [self.model_name]
            self._start_ollama_probe()
        elif probe_ollama:
            # Garantir que a lista de modelos está atualizada (motor ativo)
            self.available_models = get_ollama_models(self.ollama_base_url)
            if not self.available_models:
                self.available_models = [fallback_model]

            # Verificar se o modelo guardado está disponível
            if saved_model and saved_model in self.available_models:
                self.model_name = saved_model
            else:
                if saved_model:
                    self.log(f"⚠️ Modelo '{saved_model}' não disponível. A usar '{self.available_models[0]}'.")
                self.model_name = self.available_models[0]
        else:
            self.model_name = saved_model or fallback_model
            self.available_models = [self.model_name]

        # Atualizar a combobox da UI (se já existir)
        self.ui_set_models(self.available_models)
        self.ui_set_model(self.model_name)

        self.log(f"✅ Definições aplicadas: modelo={self.model_name}, "
                f"motor={llm_backend.backend_label()}, "
                f"block_size={new_settings.get('max_block_size', 8000)}, "
                f"batch_size={new_settings.get('ollama_batch_size', 1)}")

        # ── RECALCULAR PAUSAS ────────────────────────────────────────────────
        # Os valores por tipo de fronteira/cena vivem nas definições; ao
        # guardar, os segmentos já carregados passam a usar os novos valores.
        if getattr(self, "segments", None):
            apply_pauses(self.segments, self.user_settings)
            self.log("⏸️ Pausas recalculadas com os novos valores.")

    # ═══════════════════════════════════════════════════════════════════════════
    # UI - HELPERS partilhados
    # ═══════════════════════════════════════════════════════════════════════════
    def _warn_basalt_context(self) -> None:
        """Avisa se o `max-context` do Basalt for pequeno para os blocos."""
        if llm_backend.active_backend() != llm_backend.BASALT:
            return
        settings = getattr(self, "user_settings", None) or {}
        aviso = llm_backend.basalt_context_warning(
            llm_backend.basalt_health(),
            settings.get("max_block_size", 8000),
        )
        if aviso and aviso != getattr(self, "_basalt_context_warning", ""):
            self._basalt_context_warning = aviso
            self.log(aviso)

    def log(self, text: str):
        """Enfileira uma linha de log (seguro a partir de qualquer thread)."""
        self._ui_queue.put(("log", text))

    def set_progress(self, value: float, label: str = ""):
        """Enfileira progresso (seguro a partir de qualquer thread)."""
        self._ui_queue.put(("progress", (value, label)))

    # ═══════════════════════════════════════════════════════════════════════════
    # METADADOS DO LIVRO (título, autor, capa) E DIRETÓRIOS RECENTES
    # ═══════════════════════════════════════════════════════════════════════════
    def dialog_dir(self, kind: str = "book") -> str:
        """Pasta onde abrir um diálogo: a última usada nesse tipo de ficheiro."""
        fallback = ANALYSIS_DIR if kind == "analysis" else ""
        return last_dir(kind, fallback)

    def remember_path(self, path, kind: str = "book") -> None:
        """Memoriza a pasta de um ficheiro acabado de abrir."""
        remember_dir(path, kind)

    def set_book_identity(self, name: str) -> tuple[str, str]:
        """Separa título e autor de um nome tipo "Título - Autor" e mostra-os."""
        title, author = split_title_author(name)
        self.book_title = title
        self.book_author = author
        self.ui_set_title(title)
        self.ui_set_author(author)
        return title, author

    def _persist_book_meta(self) -> None:
        """Grava título/autor/capa na análise carregada (sem tocar no resto)."""
        path = self.current_analysis_file
        if not path or not Path(path).is_file():
            return
        try:
            saved = update_analysis_meta(
                str(path), title=getattr(self, "book_title", ""),
                author=getattr(self, "book_author", ""),
                cover_path=getattr(self, "cover_path", ""),
            )
            if saved:
                logger.info("Metadados do livro guardados em %s", Path(path).name)
        except Exception as exc:
            logger.warning("Não foi possível guardar os metadados do livro: %s", exc)

    def set_cover(self, src_path: str, persist: bool = True) -> str:
        """Copia a capa para analyses/covers/ e mostra a miniatura.

        A cópia é o que faz a capa sobreviver ao load da análise noutro dia (e
        à limpeza de temp_audio_chunks/). Devolve o caminho guardado.
        """
        source = str(src_path or "").strip()
        if not source:
            self.cover_path = ""
            self.ui_set_cover("")
            if persist:
                self._persist_book_meta()
            return ""

        src = Path(source)
        if not src.is_file():
            self.ui_show_warning("Capa", f"O ficheiro {src.name} já não existe.")
            return self.cover_path

        try:
            COVERS_DIR.mkdir(parents=True, exist_ok=True)
            if self.file_path:
                origem = Path(self.file_path).stem
            elif self.current_analysis_file:
                origem = book_stem(self.current_analysis_file)
            else:
                origem = "livro"
            stem = safe_filename(origem or "livro")[:80]
            suffix = src.suffix.lower() or ".png"
            if src.parent.resolve() == COVERS_DIR.resolve():
                # Já é uma capa guardada (a carregar uma análise): reutiliza-se
                # em vez de duplicar o ficheiro com outro nome.
                target = src
            else:
                target = COVERS_DIR / f"{stem}{suffix}"
                if target.resolve() != src.resolve():
                    shutil.copy2(src, target)
            anterior = self.cover_path
            self.cover_path = str(target)
            # Substituiu uma capa com outra extensão: a antiga ficaria órfã.
            if (anterior and anterior != self.cover_path
                    and Path(anterior).parent == COVERS_DIR
                    and Path(anterior).is_file()
                    and Path(anterior).name.startswith(stem)):
                Path(anterior).unlink(missing_ok=True)
        except OSError as exc:
            self.log(f"❌ Não foi possível guardar a capa: {exc}")
            return self.cover_path

        self.ui_set_cover(self.cover_path)
        if persist:
            self._persist_book_meta()
        return self.cover_path

    # ═══════════════════════════════════════════════════════════════════════════
    # UI - SELEÇÃO DE FICHEIROS
    # ═══════════════════════════════════════════════════════════════════════════
    def select_file(self):
        file = self.ui_choose_book()
        if file:
            self.remember_path(file, "book")
            self.file_path = file
            # BUG CORRIGIDO: o texto/segmentos do livro anterior ficavam em
            # memória. _load_analysis_data() só extrai o texto se raw_text
            # estiver vazio, pelo que carregar a análise do livro novo podia
            # validar o hash contra o livro antigo e calcular o namespace de
            # cache a partir do texto errado.
            self.raw_text = ""
            self._full_text_hash = ""
            self.segments = []
            self.characters = {}
            self.sound_events = []
            self.aliases = {}
            self.current_analysis_file = None
            reset_cache_metrics()
            self._cache_metrics_book_hash = ""
            self._cache_metrics_total_chapters = 0
            self._cache_previous_run = None
            self.ui_after(0, lambda: self.ui_set_cache_metrics(""))

            # Livro novo: a capa do anterior não lhe pertence, e o título
            # passa a ser só a parte antes do autor.
            self.set_cover("", persist=False)
            self.set_book_identity(Path(file).stem)
            self.ui_set_file_info(f"📖 {os.path.basename(file)}")

            analysis_path = get_analysis_path(file)
            if analysis_path.exists():
                self.log(f"💡 Análise anterior detetada: {analysis_path.name}")
                if self.ui_ask_yes_no("Análise Encontrada",
                                       f"Já existe uma análise para este livro.\n\n"
                                       f"Ficheiro: {analysis_path.name}\n"
                                       f"Data: {datetime.fromtimestamp(analysis_path.stat().st_mtime).strftime('%Y-%m-%d %H:%M')}\n\n"
                                       f"Queres carregar esta análise?"):
                    self._load_analysis_data(str(analysis_path))

    def select_cover(self):
        file = self.ui_choose_cover()
        if file:
            self.remember_path(file, "cover")
            self.set_cover(file)

    def _open_sounds_folder(self):
        from config.settings import SOUNDS_DIR
        SOUNDS_DIR.mkdir(exist_ok=True)
        if sys.platform == "win32":
            subprocess.Popen(["explorer", str(SOUNDS_DIR)])
        elif sys.platform == "darwin":
            subprocess.Popen(["open", str(SOUNDS_DIR)])
        else:
            subprocess.Popen(["xdg-open", str(SOUNDS_DIR)])
        from cinema.sound_db import get_db
        db = get_db()
        db.reload()
        self.ui_set_sounds_db(f"DB: {db.total} sons disponíveis")

    def refresh_models(self):
        """Relê a lista de modelos (seguro a partir de qualquer thread)."""
        models = get_ollama_models(self.ollama_base_url)
        if not models:
            models = [llm_backend.fallback_model()]
        self.available_models = models
        if llm_backend.active_backend() == llm_backend.BASALT:
            # O id transitório do ficheiro (`NOME.basalt`) não entra no
            # seletor: troca-se logo pelo id estável do servidor.
            self._settle_basalt_available_models()
        models = list(self.available_models)
        # A combobox pertence à GUI: no probe isto corre fora da thread certa.
        self.ui_after(0, lambda: self.ui_set_models(list(models)))
        self.log(f"✅ Modelos {llm_backend.backend_label()} atualizados: {len(models)}")

    # ═══════════════════════════════════════════════════════════════════════════
    # CARREGAR ANÁLISE
    # ═══════════════════════════════════════════════════════════════════════════
    def _load_analysis_data(self, analysis_path: str, data: dict | None = None):
        """Carrega uma análise para a memória e para a UI.

        `data` evita reler o JSON quando o chamador já o tem (o botão 🗂️
        abre-o para saber o livro associado): reler 3 MB e voltar a fazer
        `json.load` era trabalho repetido a cada carga.
        """
        data = data if data is not None else load_analysis(analysis_path)
        if not data:
            self.ui_show_error("Erro", "Não foi possível carregar a análise.")
            return

        reset_cache_metrics()
        self._cache_metrics_book_hash = ""
        self._cache_metrics_total_chapters = 0
        self._cache_previous_run = None
        self.current_analysis_file = analysis_path
        self.ui_after(0, lambda: self.ui_set_cache_metrics(""))

        # Sincronizar o livro associado à análise. Sem isto, carregar uma
        # análise de outro livro mantinha self.file_path no livro errado e a
        # verificação de hash comparava textos de livros diferentes.
        book_file = data.get("book_file", "")
        if book_file and Path(book_file).exists() and Path(book_file) != Path(self.file_path):
            self.file_path = book_file
            self.raw_text = ""
            self._full_text_hash = ""
            self.ui_set_file_info(f"📖 {os.path.basename(book_file)}")

        # Título/autor/capa gravados na análise (ou, em análises antigas, o
        # nome do livro decomposto na hora). O autor nunca é inventado: sem
        # separador fiável fica vazio e o campo continua editável.
        title = str(data.get("title") or "").strip()
        author = str(data.get("author") or "").strip()
        if not title:
            # Análise antiga: deriva do livro; sem livro, do nome do próprio
            # .analysis.json (nunca deixa o título do livro anterior no ecrã).
            base_name = (Path(self.file_path).stem if self.file_path
                         else book_stem(analysis_path))
            title, split_author = split_title_author(base_name)
            author = author or split_author
        self.book_title = title
        self.book_author = author
        self.ui_set_title(title)
        self.ui_set_author(author)
        # Análise antiga sem capa: se o utilizador já escolheu uma para ESTE
        # livro (antes de carregar a análise), não se deita fora; de outro
        # livro, limpa-se para não mostrar a capa errada.
        cover = str(data.get("cover_path") or "")
        if not cover:
            book_file = str(data.get("book_file") or "")
            same_book = bool(
                book_file and self.file_path
                and Path(book_file).resolve() == Path(self.file_path).resolve()
            )
            cover = self.cover_path if same_book else ""
        self.set_cover(cover, persist=False)

        if self.file_path and "book_hash" in data:
            # Se o texto do livro já está em memória (mesma sessão), o hash já
            # foi calculado: reler o EPUB/PDF inteiro só para o confirmar era
            # o que tornava a carga lenta — e acontecia outra vez logo abaixo
            # para preencher `raw_text`.
            current_hash = self._full_text_hash if self.raw_text else ""
            if not current_hash:
                current_text = extract_text(self.file_path)
                self.raw_text = current_text
                current_hash = compute_book_hash(current_text)
                self._full_text_hash = current_hash
            if current_hash != data["book_hash"]:
                self.log("⚠️ AVISO: O conteúdo do livro mudou desde a análise!")
                if not self.ui_ask_yes_no("Conteúdo Alterado", "O conteúdo do livro mudou. Continuar com a análise antiga?"):
                    return

        self.characters = data.get("characters", {})
        # Vozes normalizadas já ao carregar: sotaque português de Portugal
        # (só uma personagem explicitamente brasileira mantém o sotaque do
        # Brasil), sem frases ocas ("sotaque não especificado") e sem o nome
        # entre parênteses. Análises antigas ficam corrigidas sem obrigar a
        # reanalisar o livro.
        fixed_voices = normalize_character_voices(self.characters)
        raw_segments = data.get("segments", []) or []
        raw_events = data.get("sound_events", []) or []
        self.segments, kept_indices = sanitize_segments_with_indices(raw_segments)
        # sanitize_segments pode descartar segmentos: os sound_events seguem
        # os mesmos índices (senão todos os sons seguintes desalinham).
        raw_events = _align_sound_events(raw_events, raw_segments, kept_indices)
        # As pausas dependem das definições atuais, não do que foi gravado:
        # assim mudar os valores na UI aplica-se a análises antigas sem reanalisar.
        apply_pauses(self.segments, self.user_settings)
        self.aliases = data.get("aliases", {})
        self.current_analysis_file = analysis_path
        # Vozes de um banco anterior (ids que já não existem no catálogo):
        # reatribui ao abrir, para a análise ficar coerente com o banco atual.
        migradas = self._migrate_bank_voices()
        notas = []
        if fixed_voices:
            self.log(
                f"🇵🇹 {fixed_voices} entrada(s) de voz normalizadas (PT-PT e género)."
            )
            notas.append(f"{fixed_voices} entrada(s) de voz normalizadas "
                         "(PT-PT, género)")
        if migradas:
            notas.append(f"{len(migradas)} voz(es) de um banco anterior "
                         "reatribuídas")
        if notas:
            try:
                if update_analysis_characters(
                    analysis_path, self.characters,
                    note="; ".join(notas),
                ):
                    self.log(
                        f"💾 Vozes atualizadas em {Path(analysis_path).name} "
                        "(backup .json.bak)."
                    )
            except Exception as exc:
                logger.warning("Não foi possível guardar as vozes: %s", exc)
        # O narrador pode ter efeitos sonoros e música, mas nunca efeitos de
        # voz: os que estiverem gravados em análises antigas são removidos.
        self.sound_events, sem_voz = strip_events_effects(
            self.segments, raw_events
        )
        if sem_voz:
            self.log(
                f"🧹 {sem_voz} efeito(s) de voz removidos do narrador "
                "(o narrador não usa efeitos de voz)."
            )
        self._place_sound_offsets()

        if self.file_path and not self.raw_text:
            self.raw_text = extract_text(self.file_path)
        if self.raw_text and not self._full_text_hash:
            # Em modo de teste `raw_text` pode estar truncado: só o hash do
            # texto integral (acima) serve para comparar com `book_hash`.
            self._full_text_hash = compute_book_hash(self.raw_text)

        self.log(f"📂 Análise carregada: {Path(analysis_path).name}")
        self.log(f"   📊 {len(self.characters)} personagens, {len(self.segments)} segmentos")
        self.log(f"   🔗 {len(self.aliases)} conjuntos de aliases")

        self.ui_after(0, self._display_characters)
        self.ui_after(0, self._display_sound_events)
        self.ui_after(0, lambda: self.ui_set_action_enabled("generate", True))

    def load_analysis_from_file(self):
        file = self.ui_choose_analysis()
        if file:
            self.remember_path(file, "analysis")
            d = None
            try:
                with open(file, "r", encoding="utf-8") as f:
                    d = json.load(f)
                book_file = d.get("book_file", "")
                if book_file and Path(book_file).exists() and not self.file_path:
                    self.file_path = book_file
                    self.ui_set_file_info(f"📖 {os.path.basename(book_file)}")
            except Exception:
                d = None
            self._load_analysis_data(file, d)

    # ═══════════════════════════════════════════════════════════════════════════
    # AUDITORIA DA ANÁLISE (falas, termos ambíguos, duplicados)
    # ═══════════════════════════════════════════════════════════════════════════
    def audit_analysis(self):
        """Audita a análise carregada e escreve o relatório na janela de log.

        A releitura do livro é lenta, por isso corre numa thread de fundo e o
        resultado vai para o log pela fila habitual (seguro entre threads).
        Sem análise carregada usa a mais recente de analyses/.
        """
        if self._audit_active:
            self.log("⏳ Já há uma auditoria em curso.")
            return

        path = self.current_analysis_file
        if not path or not Path(path).is_file():
            path = latest_analysis_path()
        if not path:
            self.log("⚠️ Nenhuma análise encontrada em analyses/. "
                     "Analisa um livro ou carrega uma análise primeiro.")
            return

        self._audit_active = True
        self.ui_set_action_enabled("audit", False)
        threading.Thread(
            target=self._run_audit, args=(str(path),), daemon=True
        ).start()

    def _log_audit_summary(self):
        """Regista o resumo automático da análise acabada de concluir.

        Usa os dados já em memória (sem reler o livro nem o JSON) e nunca
        interrompe a análise: uma falha na auditoria é só um aviso.
        """
        try:
            # O mesmo hash de conteúdo que `save_analysis` grava na análise:
            # o histórico acompanha o livro mesmo que o ficheiro seja movido
            # ou renomeado.
            book_hash = compute_book_hash(self.raw_text) if self.raw_text else ""
            summary = summarize_and_record(
                self.characters, self.segments, self.aliases,
                book_file=self.file_path,
                analysis_path=self.current_analysis_file,
                book_hash=book_hash,
                model=self.model_name,
            )
            if summary:
                self.log(summary)
        except Exception as exc:
            logger.warning("Resumo de auditoria falhou: %s", exc)

    def _run_gemini_audit_in_log(self, analysis_path: str):
        """Acrescenta ao log a auditoria com IA (só propostas; não grava).

        Só corre quando o checklist `usar_gemini_auditoria` está ligado nas
        definições. As propostas são depois aplicadas com «🛠️ Corrigir
        Falas» (pré-visualização + confirmação + backup .json.bak). Usa o
        Gemini e, como alternativa, o Cloudflare Workers AI / OpenRouter
        (core/cloud_audit.py), com o mesmo checklist e janela de cena.
        """
        from core.cloud_audit import audit_with_ai, describe_engine, load_cloud_settings
        from core.gemini_audit import (
            GeminiError, format_gemini_result, load_gemini_settings,
        )
        settings = getattr(self, "user_settings", {}) or {}
        cfg = load_gemini_settings(settings)
        if not cfg.get("enabled"):
            return
        cloud_cfg = load_cloud_settings(settings)
        motor = describe_engine(
            cloud_cfg.get("engine"), gemini_model=cfg.get("model") or "",
            cloud_cfg=cloud_cfg,
        )
        data = load_analysis(analysis_path)
        if not isinstance(data, dict) or not isinstance(data.get("segments"), list):
            self.log("⚠️ Auditoria IA: não foi possível ler a análise.")
            return
        scope = "todos" if cfg.get("all_speakers") else "narrador"
        try:
            self.log(
                f"🤖 Auditoria IA ({motor}): a rever as "
                + ("todas as falas" if scope == "todos" else "falas no narrador")
                + " com a cena à volta…"
            )
            res = audit_with_ai(
                data["segments"], data.get("characters") or {},
                data.get("aliases") or {},
                scope=scope,
                max_segmentos=_CORRECTION_MAX_SEGMENTS,
                user_settings=settings,
                log_fn=self.log,
            )
            self.log(format_gemini_result(
                res, characters=data.get("characters") or {},
            ))
            if res.corrections:
                self.log(
                    "💡 Aplica estas propostas com 🛠️ Corrigir Falas "
                    "(só grava depois de confirmares; backup .json.bak)."
                )
        except GeminiError as exc:
            self.log(f"⚠️ Auditoria IA não disponível: {exc}")
        except Exception as exc:
            logger.exception("Falha na auditoria de IA")
            self.log(f"⚠️ Auditoria IA falhou: {exc}")

    def _run_gemini_corrections(self, analysis_path: str):
        """Correção assistida com a API Gemini (checklist ligado).

        Revê as falas com a cena à volta (todas ou só as do narrador, conforme
        `gemini_auditar_todas`), mostra as propostas com motivo e confiança e
        só grava depois de confirmação. A versão anterior fica em .json.bak.
        """
        from core.cloud_audit import audit_with_ai, describe_engine, load_cloud_settings
        from core.gemini_audit import (
            GeminiError, apply_gemini_corrections, candidate_indexes,
            format_gemini_result, load_gemini_settings,
        )
        settings = getattr(self, "user_settings", {}) or {}
        cfg = load_gemini_settings(settings)
        cloud_cfg = load_cloud_settings(settings)
        motor = describe_engine(
            cloud_cfg.get("engine"), gemini_model=cfg.get("model") or "",
            cloud_cfg=cloud_cfg,
        )
        data = load_analysis(analysis_path)
        if not isinstance(data, dict) or not isinstance(data.get("segments"), list):
            self.log("❌ Não foi possível ler a análise; nada foi alterado.")
            self.set_progress(0.0, "")
            self._finish_correction()
            return
        segments = data["segments"]
        characters = data.get("characters") if isinstance(data.get("characters"), dict) else {}
        aliases = data.get("aliases") if isinstance(data.get("aliases"), dict) else {}
        scope = "todos" if cfg.get("all_speakers") else "narrador"
        # Lista estruturada da auditoria: os segmentos que ela aponta entram
        # primeiro na revisão com IA, mesmo quando o limite é atingido.
        from core.analysis_audit import correction_plan

        audit_issues = self._collect_audit_issues(
            segments=segments, characters=characters, aliases=aliases,
            book_file=str(data.get("book_file") or ""),
        )
        plan = correction_plan(audit_issues)
        type_changes = {
            idx: new_type for idx, new_type in plan["retype"].items()
            if 0 <= idx < len(segments)
            and (segments[idx].get("type") != new_type
                 or segments[idx].get("character_id") != "narrator")
        }
        exclude_indexes = sorted(type_changes)
        priority_indexes = [
            idx for idx in plan["priority"] if idx not in type_changes
        ]
        if audit_issues:
            self.log(
                f"🎯 Auditoria: {len(audit_issues)} problema(s); "
                f"{len(priority_indexes)} segmento(s) indicados para rever "
                "primeiro."
            )
        total = len(candidate_indexes(segments, characters, scope, 10 ** 9))
        if not total:
            self.log("✅ Não há falas para corrigir no âmbito escolhido.")
            self.set_progress(1.0, "Nenhuma fala para corrigir.")
            self._finish_correction()
            return
        limit = min(_CORRECTION_MAX_SEGMENTS, total)
        self.log(
            f"🛠️ A rever {limit} de {total} fala(s) com IA ({motor}, "
            + ("todas as falas" if scope == "todos" else "só no narrador")
            + ")… (pode demorar alguns minutos)"
        )
        self.set_progress(0.05, "A corrigir falas com IA…")
        try:
            res = audit_with_ai(
                segments, characters, aliases, scope=scope,
                max_segmentos=_CORRECTION_MAX_SEGMENTS,
                user_settings=settings,
                log_fn=self.log,
                priority_indexes=priority_indexes,
                exclude_indexes=exclude_indexes,
            )
        except GeminiError as exc:
            self.log(f"❌ Auditoria IA não disponível: {exc}")
            self.set_progress(0.0, "")
            self._finish_correction()
            return
        except Exception as exc:
            logger.exception("Falha na correção de IA de falas")
            self.log(f"❌ Correção IA falhou: {exc}")
            self.set_progress(0.0, "")
            self._finish_correction()
            return

        if res.errors and not res.calls_ok:
            self.log("❌ A IA não respondeu: " + "; ".join(res.errors[:3]))
            self.set_progress(0.0, "")
            self._finish_correction()
            return
        if not res.corrections and not type_changes:
            self.log(format_gemini_result(res, characters=characters))
            self.log("✅ A IA não propôs alterações às falas.")
            self.set_progress(1.0, "Nenhuma correção necessária.")
            self._finish_correction()
            return

        self.log(format_gemini_result(res, characters=characters))
        total_changes = len(res.corrections) + len(type_changes)
        self.log(self._format_correction_preview(
            res.corrections, details=res.details,
            segments=segments, characters=characters,
            type_changes=type_changes or None,
        ))
        self.set_progress(0.9, "À espera de confirmação…")
        if not self._confirm_corrections(total_changes):
            self.log("↩️ Correções descartadas; a análise ficou intacta.")
            self.set_progress(1.0, "Correção cancelada.")
            self._finish_correction()
            return

        segments_for_apply = [
            dict(s) if isinstance(s, dict) else s for s in segments
        ]
        for idx, new_type in type_changes.items():
            if 0 <= idx < len(segments_for_apply):
                segments_for_apply[idx]["type"] = new_type
                segments_for_apply[idx]["character_id"] = "narrator"
        gemini_corrections = {
            idx: cid for idx, cid in res.corrections.items()
            if idx not in type_changes
        }
        revised, book_hash, summary = apply_gemini_corrections(
            analysis_path, segments_for_apply, characters, gemini_corrections,
            aliases=aliases,
            note=f"correção assistida IA ({total_changes} falas)",
            book_file=data.get("book_file") or getattr(self, "file_path", ""),
            history_model=f"{res.model or motor} (correção IA)",
        )
        if book_hash is None:
            self.log("❌ Não foi possível gravar a análise; alterações não aplicadas.")
            self.set_progress(0.0, "")
            self._finish_correction()
            return

        self.segments = revised
        self.ui_after(0, self._display_characters)
        self.log(
            f"✅ {total_changes} fala(s) corrigida(s) e guardada(s). "
            "Backup: .json.bak."
        )
        if summary:
            self.log(summary)
        self.set_progress(1.0, "Correção de falas concluída.")
        self._finish_correction()

    def _hint_gemini_off(self):
        """Explica porque a IA não foi usada quando já há uma chave."""
        settings = getattr(self, "user_settings", {}) or {}
        if settings.get("usar_gemini_auditoria"):
            return
        from core.cloud_audit import load_cloud_settings
        from core.gemini_audit import load_gemini_settings

        cfg = load_gemini_settings(settings)
        if cfg.get("api_key"):
            where = (
                "no ambiente" if cfg.get("api_key_source") == "ambiente"
                else "guardada"
            )
            self.log(
                f"ℹ️ A chave Gemini está {where}, mas o checklist «Usar API "
                "Gemini para auditar e corrigir vozes» está desligado; a usar o "
                "método antigo (Ollama). Liga-o em Definições (Ctrl+,) → "
                "Auditoria da análise com Gemini e Guarda."
            )
            return
        cloud = load_cloud_settings(settings)
        if not (cloud.get("cloudflare_ready") or cloud.get("openrouter_api_key")):
            return
        where = (
            "no ambiente"
            if "ambiente" in (
                cloud.get("cloudflare_api_token_source"),
                cloud.get("openrouter_api_key_source"),
            )
            else "guardada"
        )
        self.log(
            f"ℹ️ Há uma chave Cloudflare/OpenRouter {where}, mas o checklist "
            "«Usar API Gemini para auditar e corrigir vozes» está desligado; "
            "a usar o método antigo (Ollama). Liga-o em Definições (Ctrl+,) → "
            "Auditoria da análise com Gemini e Guarda."
        )

    def _run_audit(self, analysis_path: str):
        name = Path(analysis_path).name
        self.log(f"🔎 A auditar {name}… (inclui reler o livro para contar referências)")
        try:
            code, report = audit_analysis(analysis_path)
            if code == 0:
                self.log(f"📊 AUDITORIA — {name}\n{report}")
                self.log("✅ Auditoria concluída.")
                self._run_gemini_audit_in_log(analysis_path)
                self._hint_gemini_off()
                self.log(
                    "💡 As falas que continuam no narrador podem ser revistas "
                    "com 🛠️ Corrigir Falas (só grava depois de confirmares)."
                )
            else:
                self.log(f"⚠️ {report}")
        except Exception as exc:
            logger.exception("Falha na auditoria da análise")
            self.log(f"❌ Erro na auditoria: {exc}")
        finally:
            self._audit_active = False
            self.ui_after(0, lambda: self.ui_set_action_enabled("audit", True))

    # ═══════════════════════════════════════════════════════════════════════
    # CORREÇÃO ASSISTIDA DE FALAS NO NARRADOR
    # ═══════════════════════════════════════════════════════════════════════
    def _collect_audit_issues(self, *, with_book: bool = True,
                              segments=None, characters=None, aliases=None,
                              book_file: str | None = None) -> list[dict]:
        """Lista estruturada da auditoria: número, problema e correção proposta.

        É a mesma lista de `core.analysis_audit.collect_issues` (a que o
        relatório mostra no «Plano de correção»). `with_book=True` relê o
        livro para apanhar aspas de ênfase, discurso indirecto e texto em
        falta; `with_book=False` só olha para os segmentos (rápido, para a
        thread da GUI).
        """
        try:
            from core.analysis_audit import _load_book_text, collect_issues

            if characters is None:
                characters = getattr(self, "characters", {}) or {}
            if segments is None:
                segments = getattr(self, "segments", []) or []
            if aliases is None:
                aliases = getattr(self, "aliases", {}) or {}
            book_text = None
            if with_book:
                book_text = str(getattr(self, "raw_text", "") or "")
                if not book_text:
                    path = book_file or str(getattr(self, "file_path", "") or "")
                    book_text, _note = _load_book_text(path)
            return collect_issues(
                segments, characters, aliases, book_text=book_text or None,
            )
        except Exception as exc:
            logger.warning("Auditoria para a correção falhou: %s", exc)
            return []

    def _narrator_candidates(self) -> list[dict]:
        """Falas que continuam sem voz (mesmo critério do revisor).

        Depois do pós-processamento o texto das falas já não tem o travessão
        nem as aspas, por isso o tipo (`dialogue`) é o sinal fiável — não a
        pontuação.
        """
        return [
            seg for seg in self.segments
            if str(seg.get("character_id") or "narrator") in ("", "narrator")
            and str(seg.get("type") or "").lower() in ("", "dialogue")
            and str(seg.get("text") or "").strip()
        ]

    def correct_speaker_attribution(self):
        """Revê as falas mal atribuídas e propõe correções (não grava já).

        Motor conforme o checklist das definições: com `usar_gemini_auditoria`
        ligado usa a auditoria com IA (core.cloud_audit: Gemini e, como
        alternativa, Cloudflare Workers AI / OpenRouter, com a cena à volta e o
        checklist de critérios); desligado fica o método antigo (Ollama,
        core.analysis_reviser, só falas no narrador). Mostra as propostas e só
        grava depois de confirmação; a análise original fica sempre em
        `.json.bak`. As vozes concretas não mudam — só o `character_id` dos
        segmentos.
        """
        if self._correction_active:
            self.log("⏳ Já há uma correção de falas em curso.")
            return
        if (getattr(self, "_analysis_active", False)
                or getattr(self, "_generation_active", False)):
            self.log("⏳ Espera que a análise/geração termine antes de corrigir falas.")
            return
        if self._audit_active:
            self.log("⏳ Espera pela auditoria em curso antes de corrigir falas.")
            return

        analysis = self.current_analysis_file
        if not analysis or not Path(analysis).is_file():
            self.ui_show_warning(
                "Atenção",
                "Carrega uma análise guardada antes de corrigir falas.",
            )
            return

        settings = getattr(self, "user_settings", {}) or {}
        pending = len(self._narrator_candidates())
        # Propostas firmes da auditoria (indicação que nomeia outro falante;
        # «disse ela/ele» com um único candidato do género): o botão também
        # arranca quando só há estas, mesmo sem falas no narrador. A leitura
        # do livro fica para a thread de fundo.
        from core.analysis_audit import correction_plan
        quick_plan = correction_plan(
            self._collect_audit_issues(with_book=False)
        )
        audit_proposals = len(quick_plan["firm"])
        gemini_all = (
            bool(settings.get("usar_gemini_auditoria"))
            and bool(settings.get("gemini_auditar_todas", True))
        )
        if not pending and not audit_proposals and not gemini_all:
            self.log("✅ Não há falas no narrador para corrigir.")
            return
        if not settings.get("usar_gemini_auditoria"):
            self._hint_gemini_off()

        self._correction_active = True
        for action in ("correct", "analyze", "generate", "audit", "sounds"):
            self.ui_set_action_enabled(action, False)
        threading.Thread(
            target=self._run_speaker_corrections,
            args=(str(analysis),),
            daemon=True,
        ).start()

    def _finish_correction(self):
        self._correction_active = False

        def restore():
            for action in ("correct", "analyze", "generate", "audit", "sounds"):
                self.ui_set_action_enabled(action, True)

        self.ui_after(0, restore)

    def _format_correction_preview(self, corrections: dict,
                                   details: list | None = None,
                                   segments: list | None = None,
                                   characters: dict | None = None,
                                   type_changes: dict | None = None) -> str:
        segments = self.segments if segments is None else segments
        characters = self.characters if characters is None else characters
        type_changes = type_changes or {}
        by_id = {
            d.get("id"): d for d in (details or []) if isinstance(d, dict)
        }
        total = len(corrections) + len(type_changes)
        lines = [f"🛠️ Correções propostas: {total} (pré-visualização)"]
        shown = 0
        for idx, new_id in corrections.items():
            if shown >= 12:
                break
            seg = segments[idx] if 0 <= idx < len(segments) else {}
            text = " ".join(str(seg.get("text") or "").split())
            if len(text) > 90:
                text = text[:89] + "…"
            cdata = characters.get(new_id) or {}
            name = cdata.get("name", new_id) if isinstance(cdata, dict) else new_id
            detail = by_id.get(idx) or {}
            if detail:
                old = str(detail.get("de") or "")
                old_data = characters.get(old) or {}
                old_name = (
                    old_data.get("name", old) if isinstance(old_data, dict) else old
                )
                extra = (
                    f" ({detail.get('confianca') or '?'}; "
                    f"{detail.get('motivo') or 'sem motivo'})"
                )
                lines.append(
                    f"   • [{idx}] {old_name} → {name}: «{text}»{extra}"
                )
            else:
                lines.append(f"   • {name}: «{text}»")
            shown += 1
        if len(corrections) > shown:
            lines.append(f"   … e mais {len(corrections) - shown}")
        type_shown = 0
        for idx, new_type in type_changes.items():
            if type_shown >= 12:
                break
            seg = segments[idx] if 0 <= idx < len(segments) else {}
            text = " ".join(str(seg.get("text") or "").split())
            if len(text) > 90:
                text = text[:89] + "…"
            detail = by_id.get(idx) or {}
            extra = (
                f" ({detail.get('confianca') or '?'}; "
                f"{detail.get('motivo') or 'sem motivo'})"
                if detail else ""
            )
            lines.append(
                f"   • [{idx}] → {new_type} (deixa de ser fala): «{text}»{extra}"
            )
            type_shown += 1
        if len(type_changes) > type_shown:
            lines.append(f"   … e mais {len(type_changes) - type_shown}")
        return "\n".join(lines)

    def _confirm_corrections(self, count: int) -> bool:
        """Pede confirmação na thread da GUI e espera pela resposta."""
        result = {"value": False}
        done = threading.Event()

        def ask():
            try:
                result["value"] = self.ui_ask_yes_no(
                    "Aplicar correções",
                    f"Aplicar {count} correção(ões) à análise carregada?\n\n"
                    "As vozes escolhidas mantêm-se. É criado um backup "
                    ".json.bak antes de gravar.",
                )
            finally:
                done.set()

        self.ui_after(0, ask)
        done.wait(600)
        return bool(result["value"])

    def _run_speaker_corrections(self, analysis_path: str):
        settings = getattr(self, "user_settings", {}) or {}
        if settings.get("usar_gemini_auditoria"):
            self._run_gemini_corrections(analysis_path)
            return

        from core.analysis_audit import correction_plan
        from core.analysis_reviser import revise_analysis

        # Lista estruturada da auditoria: as propostas firmes de falante
        # (indicação que nomeia outro falante; «disse ela/ele» com um único
        # candidato do género) aplicam-se como correção proposta; as de tipo
        # (ênfase/discurso indirecto) passam a narração e não vão ao modelo;
        # os restantes segmentos apontados são revistos primeiro, antes da
        # amostra do livro.
        issues = self._collect_audit_issues(with_book=True)
        plan = correction_plan(issues)
        firm = {
            idx: cid for idx, cid in plan["firm"].items()
            if 0 <= idx < len(self.segments)
            and cid != self.segments[idx].get("character_id")
        }
        retype = {
            idx: new_type for idx, new_type in plan["retype"].items()
            if 0 <= idx < len(self.segments)
            and (self.segments[idx].get("type") != new_type
                 or self.segments[idx].get("character_id") != "narrator")
        }
        exclude = sorted(set(firm) | set(retype))

        def _candidato_no_narrador(idx: int) -> bool:
            if not (0 <= idx < len(self.segments)):
                return False
            seg = self.segments[idx]
            return (
                str(seg.get("character_id") or "narrator") in ("", "narrator")
                and str(seg.get("type") or "").lower() in ("", "dialogue")
                and str(seg.get("text") or "").strip() != ""
            )

        priority = [idx for idx in plan["priority"] if _candidato_no_narrador(idx)]
        hints = {
            idx: text for idx, text in plan["hints"].items()
            if _candidato_no_narrador(idx)
        }
        if issues:
            self.log(
                f"🎯 Auditoria: {len(issues)} problema(s); {len(firm)} proposta(s) "
                f"firme(s), {len(retype)} para narração e "
                f"{len(priority)} segmento(s) prioritário(s)."
            )

        candidates_total = len(self._narrator_candidates())
        excluded_candidates = sum(
            1 for idx in exclude if _candidato_no_narrador(idx)
        )
        total = max(0, candidates_total - excluded_candidates)
        if total:
            limit = min(_CORRECTION_MAX_SEGMENTS, total)
            self.log(
                f"🛠️ A rever {limit} de {total} fala(s) no narrador com "
                f"{self.model_name}… (pode demorar alguns minutos)"
            )
        elif firm or retype:
            self.log(
                "🛠️ A aplicar propostas da auditoria "
                "(sem falas no narrador para rever)…"
            )
        self.set_progress(0.05, "A corrigir falas no narrador…")
        from core import llm_backend
        memory_errors_before = llm_backend.basalt_memory_snapshot()
        try:
            revised, corrections, _missing = revise_analysis(
                self.segments,
                self.characters,
                self.ollama_base_url,
                self.model_name,
                original_text="",  # não interessa aqui detetar omissões de texto
                max_segments=_CORRECTION_MAX_SEGMENTS,
                only_narrator=True,
                log_fn=self.log,
                num_ctx=int(self.user_settings.get("ollama_num_ctx", 0) or 8192),
                priority_indices=priority,
                audit_hints=hints,
                exclude_indices=exclude,
            )
        except Exception as exc:
            logger.exception("Falha na correção assistida de falas")
            self.log(f"❌ Correção falhou: {exc}")
            self.set_progress(0.0, "")
            self._finish_correction()
            return

        memory_failed = llm_backend.basalt_memory_failed_since(memory_errors_before)
        # Propostas firmes da auditoria juntam-se às do modelo.
        combined = dict(corrections)
        for idx, cid in firm.items():
            if 0 <= idx < len(revised) and cid != revised[idx].get("character_id"):
                combined[idx] = cid
        for idx, cid in combined.items():
            if 0 <= idx < len(revised):
                revised[idx]["character_id"] = cid
        # Propostas de tipo (ênfase/discurso indirecto): deixam de ser fala.
        type_changes: dict[int, str] = {}
        for idx, new_type in retype.items():
            if 0 <= idx < len(revised):
                revised[idx]["type"] = new_type
                revised[idx]["character_id"] = "narrator"
                combined.pop(idx, None)
                type_changes[idx] = new_type
        if not combined and not type_changes:
            if memory_failed:
                # O aviso detalhado já foi escrito no registo por
                # `revise_analysis`; aqui só se evita o falso «não há
                # correções».
                self.set_progress(0.0, "Basalt sem memória para carregar o modelo.")
                self._finish_correction()
                return
            self.log("✅ O modelo não propôs alterações às falas no narrador.")
            self.set_progress(1.0, "Nenhuma correção necessária.")
            self._finish_correction()
            return

        changed = set(combined) | set(type_changes)
        details = [
            {
                "id": int(item["segment"]),
                "de": self.segments[int(item["segment"])].get("character_id", ""),
                "confianca": "auditoria",
                "motivo": (f"{item['label']}: {item['detail']} "
                           f"({item['proposed_change']})"),
            }
            for item in issues
            if item.get("segment") is not None and int(item["segment"]) in changed
        ]
        corrections = combined
        total_changes = len(corrections) + len(type_changes)
        self.log(self._format_correction_preview(
            corrections, details=details or None,
            type_changes=type_changes or None,
        ))
        self.set_progress(0.9, "À espera de confirmação…")
        if not self._confirm_corrections(total_changes):
            self.log("↩️ Correções descartadas; a análise ficou intacta.")
            self.set_progress(1.0, "Correção cancelada.")
            self._finish_correction()
            return

        book_hash = update_analysis_segments(
            analysis_path, revised, self.characters,
            note=f"correção assistida ({total_changes} falas)",
        )
        if book_hash is None:
            self.log("❌ Não foi possível gravar a análise; alterações não aplicadas.")
            self.set_progress(0.0, "")
            self._finish_correction()
            return

        self.segments = revised
        self.ui_after(0, self._display_characters)
        self.log(
            f"✅ {total_changes} fala(s) corrigida(s) e guardada(s). "
            "Backup: .json.bak."
        )
        try:
            summary = summarize_and_record(
                self.characters, self.segments, self.aliases,
                book_file=self.file_path,
                analysis_path=analysis_path,
                book_hash=book_hash,
                model=f"{self.model_name} (correção)",
            )
            if summary:
                self.log(summary)
        except Exception as exc:
            logger.warning("Resumo de auditoria após correção falhou: %s", exc)
        self.set_progress(1.0, "Correção de falas concluída.")
        self._finish_correction()

    @staticmethod
    def _split_narrator_paragraphs(raw_text: str) -> list[str]:
        """Parágrafos do modo Narrador, com os longos partidos por frases.

        Um parágrafo de milhares de caracteres (capítulo sem quebras, ou EPUB
        com um único <p>) não pode ser um único segmento TTS. Parágrafos até
        800 caracteres ficam intactos; os maiores são divididos por frases e
        agrupados em blocos de até 600 caracteres.
        """
        paragraphs = [p.strip() for p in str(raw_text or "").split("\n\n")
                      if p.strip()]
        result: list[str] = []
        for paragraph in paragraphs:
            if len(paragraph) > 800:
                result.extend(split_into_blocks(paragraph, max_chars=600))
            else:
                result.append(paragraph)
        return result

    def _smart_segment_splitter(self, segments: list) -> list:
        """Pós-processamento inteligente para separar discurso direto de narração."""
        refined_segments = []
        for seg in segments:
            if not isinstance(seg, dict):
                refined_segments.append(seg)
                continue
            if seg.get("needs_review"):
                # Texto reposto por falha de análise: fica como narração.
                refined_segments.append(seg)
                continue

            text = seg.get("text", "").strip()
            character_id = seg.get("character_id", "narrator")
            emotion = seg.get("emotion", "neutral")

            try:
                pace = float(seg.get("pace", 1.0))
            except (ValueError, TypeError):
                pace = 1.0

            try:
                pause_ms = int(seg.get("pause_ms", 0))
            except (ValueError, TypeError):
                pause_ms = 0

            refined_segments.extend(self._split_discourse_and_narration(
                text, character_id, emotion, pace, pause_ms,
                seg_type=str(seg.get("type") or "narration").strip().lower(),
            ))

        return self._detect_and_insert_chapter_pauses(refined_segments)

    def _infer_emotion_from_context(self, full_text: str, quote_position: int, quote_text: str) -> str:
        """Inferir emoção a partir de verbos dicendi, pontuação e palavras‑chave."""
        context_window = 200
        start = max(0, quote_position - context_window)
        end = min(len(full_text), quote_position + len(quote_text) + context_window)
        context = full_text[start:end]

        # 1. Verbos dicendi + emoção implícita
        verb_map = {
            r'\bgritou\b': 'angry',
            r'\bberrou\b': 'angry',
            r'\btrovejou\b': 'angry',
            r'\bsussurrou\b': 'whisper',
            r'\bcochichou\b': 'whisper',
            r'\bmurmurou\b': 'whisper',
            r'\bexclamou\b': 'joyful',
            r'\bsoluçou\b': 'sad',
            r'\bdisse com lágrimas\b': 'sad',
            r'\btremia\b': 'fearful',
            r'\bcom medo\b': 'fearful',
            r'\bcalmamente\b': 'calm',
            r'\bserenamente\b': 'calm',
            r'\bnervosamente\b': 'tense',
            r'\bhesitante\b': 'tense',
            r'\bcom raiva\b': 'angry',
            r'\birado\b': 'angry',
        }
        for pattern, emotion in verb_map.items():
            if re.search(pattern, context, re.IGNORECASE):
                return emotion

        # 2. Pontuação no próprio diálogo
        if '!!' in quote_text or '! !' in quote_text:
            return 'joyful' if 'alegria' in context.lower() or 'feliz' in context.lower() else 'angry'
        if '...' in quote_text and len(quote_text) < 50:
            return 'sad'
        if '?' in quote_text:
            return 'tense'

        # 3. Palavras de intensidade
        intensidade = {
            r'\boh\b|\bauau\b|\buau\b': 'joyful',
            r'\bai\b|\bmeu deus\b': 'fearful',
            r'\bcaramba\b|\bdiabo\b': 'angry',
        }
        for pattern, emotion in intensidade.items():
            if re.search(pattern, context, re.IGNORECASE):
                return emotion

        return 'neutral'

    @staticmethod
    def _quote_looks_like_speech(text: str, start: int, end: int,
                                 body: str) -> bool:
        """Aspas a meio de uma frase são ênfase, não fala (PT).

        «Chamavam-lhe o «rei do bairro» e ele gostava» tem aspas, mas o trecho
        não tem sinais de fala nem indicação: fica narração. O critério é o do
        parser de discurso directo (`core.direct_speech._looks_like_speech`),
        para o splitter e o parser não terem duas regras diferentes.
        """
        try:
            from core.direct_speech import _looks_like_speech
        except Exception:  # pragma: no cover - import defensivo
            return True
        if _looks_like_speech(body):
            return True
        if len(body.split()) >= 5 and re.search(r"[.,!?;:]", body):
            return True
        verbs = (r"(?:disse|disse-lhe|perguntou|respondeu|exclamou|gritou|"
                 r"murmurou|sussurrou|continuou|acrescentou|afirmou|declarou|"
                 r"resmungou|explodiu|replicou|retorquiu|começou)")
        before = text[max(0, start - 40):start]
        after = text[end:end + 30]
        if re.search(rf"\b{verbs}\s*[:,]?\s*$", before, re.IGNORECASE):
            return True
        if re.match(rf"\s*[,;:—–-]?\s*{verbs}\b", after, re.IGNORECASE):
            return True
        return False

    def _split_discourse_and_narration(self, text: str, character_id: str, emotion: str, pace: float, pause_ms: int,
                                       seg_type: str = "narration") -> list:
        """
        Separa discurso direto de narração. Suporta Aspas, Guillemets e Travessões (PT).

        `type` é propagado: core.pauses.classify_pause() decide a pausa pelo
        tipo (turn/tag/paragraph/line). A versão anterior reconstruía todos os
        segmentos sem esta chave, o que fazia todo o diálogo ser tratado como
        narração e perdia as pausas de troca de falante.
        """
        if seg_type not in ("narration", "dialogue", "dialogue_tag",
                            "thought", "letter", "title"):
            seg_type = "narration"

        def _seg(part_text: str, part_cid: str, part_emotion: str,
                 part_pause: int, part_type: str) -> dict:
            return {"text": part_text, "character_id": part_cid,
                    "emotion": part_emotion, "type": part_type,
                    "pace": pace, "pause_ms": part_pause}

        # Pensamento, carta e título não se dividem por marcadores de fala:
        # partir o texto mudaria o tipo de toda a sequência.
        if seg_type in ("thought", "letter", "title"):
            return [_seg(text, character_id, emotion, pause_ms, seg_type)]

        # Se não for narrador e não houver marcadores de fala, devolve o segmento intacto
        if character_id != "narrator" and not re.search(r'["«»“”]|—', text):
            return [_seg(text, character_id, emotion, pause_ms, seg_type)]

        # Apenas o narrador é dividido em partes (narração + diálogo)
        if character_id == "narrator":
            result = []
            quote_pattern = re.compile(r'(["«“])(.*?)(["»”])', re.DOTALL)
            # Travessão no início da linha ou depois de dois-pontos/frase:
            # "Ele disse: — Vou sair." também é fala.
            dash_pattern = re.compile(
                r'(?:^|\n|(?<=[:.!?…])\s*)\s*—\s*(.*?)\s*(?:—|\n|$)',
                re.DOTALL)

            all_matches = []
            # Encontrar aspas/guillemets
            for m in quote_pattern.finditer(text):
                if not self._quote_looks_like_speech(
                    text, m.start(), m.end(), m.group(2).strip()
                ):
                    continue
                all_matches.append({
                    'start': m.start(),
                    'end': m.end(),
                    'text': m.group(2).strip(),
                    'type': 'quote'
                })
            # Encontrar travessões (que não estejam dentro de aspas)
            for m in dash_pattern.finditer(text):
                if not any(m.start() >= om['start'] and m.start() < om['end'] for om in all_matches):
                    all_matches.append({
                        'start': m.start(),
                        'end': m.end(),
                        'text': m.group(1).strip(),
                        'type': 'dash'
                    })

            all_matches.sort(key=lambda x: x['start'])

            # Se não houver diálogo, devolve o texto tal como veio
            if not all_matches:
                return [_seg(text, "narrator", emotion, pause_ms, seg_type)]

            last_end = 0
            for match in all_matches:
                # --- Texto antes do diálogo (narração) ---
                before = text[last_end:match['start']].strip()
                if before:
                    # A primeira pausa pode ser mais longa (início do bloco), as restantes mais curtas
                    pause_before = pause_ms if not result else 150
                    result.append(_seg(before, "narrator", emotion,
                                       pause_before, "narration"))

                # --- Diálogo ---
                dialog_text = match['text']
                if dialog_text:
                    # 1. Inferir emoção a partir do contexto
                    inferred_emotion = self._infer_emotion_from_context(text, match['start'], dialog_text)

                    # 2. Se o Ollama já atribuiu uma emoção explícita (não‑neutral), prevalece
                    if emotion not in ['neutral', '']:
                        inferred_emotion = emotion

                    # 3. Identificar o falante
                    speaker = self._identify_speaker_from_context(text, dialog_text, match['start'], result)

                    # 4. Adicionar segmento de fala
                    speech = _seg(dialog_text, speaker,
                                  self._adjust_emotion_for_discourse(inferred_emotion),
                                  300, "dialogue")
                    speech["pace"] = pace * 1.05   # ligeiramente mais rápido para fala
                    result.append(speech)

                last_end = match['end']

            # --- Texto após o último diálogo (narração ou tag) ---
            # "— Fala — disse ele, saindo." → o resto é a tag da fala, não
            # narração: a pausa que se segue é a de tag ("disse ele"), não a
            # de mudança de parágrafo.
            after = text[last_end:].strip()
            if after:
                tag_words = re.compile(
                    r'\b(?:disse|respondeu|perguntou|gritou|murmurou|sussurrou|'
                    r'exclamou|replicou|comentou|continuou|sugeriu|concordou|'
                    r'pediu|insistiu|observou|acrescentou|prosseguiu|chamou)\b',
                    re.IGNORECASE,
                )
                after_type = "dialogue_tag" if tag_words.search(after) else "narration"
                result.append(_seg(after, "narrator", emotion, 200, after_type))

            return result if result else [_seg(text, "narrator", emotion, pause_ms, seg_type)]

        # Caso seja uma personagem com marcadores de fala (fallback seguro)
        return [_seg(text, character_id, emotion, pause_ms, seg_type)]

    def _identify_speaker_from_context(self, full_text: str, quote_text: str, quote_position: int, current_result: list) -> str:
        """Identifica quem fala usando verbos dicendi, aliases e contexto."""
        search_window = 300
        start = max(0, quote_position - search_window)
        end = min(len(full_text), quote_position + len(quote_text) + search_window)
        context = full_text[start:end]

        # 1. Procurar verbos dicendi + nome
        dicendi_verbs = ["disse", "exclamou", "respondeu", "gritou", "sussurrou",
                         "afirmou", "perguntou", "murmurou", "berrou", "cochichou",
                         "declarou", "retrucou", "anunciou", "continuou", "acrescentou", "comentou"]

        # Construir mapa de personagens
        char_map = {cid: cdata.get("name", "").lower() for cid, cdata in self.characters.items()}
        name_to_id = {v: k for k, v in char_map.items() if v}

        # Procurar padrões como "disse <Nome>" ou "<Nome> disse" (qualquer personagem conhecida)
        for cid, cdata in self.characters.items():
            if cid == "narrator":
                continue
            name = cdata.get("name", "")
            if not name:
                continue
            if re.search(r'\b' + re.escape(name) + r'\b', context, re.IGNORECASE):
                for verb in dicendi_verbs:
                    pattern = rf'(?:{re.escape(name)}\s+{verb}|{verb}\s+{re.escape(name)})'
                    if re.search(pattern, context, re.IGNORECASE):
                        return cid

        # 2. Usar o NameMapper para termos genéricos
        if self.aliases:
            mapper = NameMapper(self.aliases)
            # Procurar por termos genéricos no contexto
            generic_terms = ["pai", "mãe", "mae", "senhor", "senhora", "rapaz", "rapariga", "ele", "ela", "eles", "elas"]
            for generic in generic_terms:
                if re.search(r'\b' + re.escape(generic) + r'\b', context, re.IGNORECASE):
                    mapped = mapper.map_generic(generic, context)
                    if mapped != "narrator":
                        return mapped

        # 3. Se houver uma personagem no último segmento (alternância de turnos)
        for seg in reversed(current_result):
            if seg.get("character_id") and seg["character_id"] != "narrator":
                return seg["character_id"]

        return "narrator"

    def _adjust_emotion_for_discourse(self, base_emotion: str) -> str:
        """Ajusta a emoção para discurso direto, mantendo a inferida."""
        # Se já temos uma emoção não‑neutral, mantém‑na
        if base_emotion not in ['neutral', '']:
            return base_emotion
        # Caso contrário, usa 'calm' como padrão para fala
        return 'calm'

    @staticmethod
    def _break_segment(kind: str, cfg: dict) -> dict:
        """Segmento vazio de pausa (capítulo, título ou cena)."""
        return {
            "text": "", "character_id": "narrator",
            "emotion": "neutral", "type": "narration", "pace": 1.0,
            "pause_ms": int(cfg.get(kind, 0)),
            "break_kind": kind,
            "is_chapter_break": kind in ("chapter", "title"),
            "is_scene_break": kind == "scene",
        }

    @staticmethod
    def _is_break(seg) -> bool:
        return bool(isinstance(seg, dict)
                    and (seg.get("is_chapter_break") or seg.get("is_scene_break")))

    @staticmethod
    def _is_dialogue_tag(seg) -> bool:
        """Etiqueta de diálogo ("murmurou ele."): fica na análise, não no áudio."""
        return bool(isinstance(seg, dict)
                    and str(seg.get("type") or "").strip().lower() == "dialogue_tag")

    def _detect_and_insert_chapter_pauses(self, segments: list) -> list:
        """
        Deteta cabeçalhos de capítulo e insere pausas explícitas.

        As pausas vêm das definições (capítulo/título), não de valores fixos:
        antes eram 3000/1500 ms cravados no código.
        """
        cfg = pause_config(getattr(self, "user_settings", None))
        chapter_pattern = re.compile(r'(?i)^\s*(cap[ií]tulo\s+[ivx\d]+|parte\s+[ivx\d]+|livro\s+[ivx\d]+)\s*[:\-]?\s*(.*?)$', re.MULTILINE)
        refined_segments = []
        for seg in segments:
            text = seg.get("text", "")
            match = chapter_pattern.search(text)
            if match and len(text.strip()) < 150:
                # Não duplicar quebras já existentes, nem abrir o audiobook
                # com 3s de silêncio antes do primeiro título.
                if refined_segments and not self._is_break(refined_segments[-1]):
                    refined_segments.append(self._break_segment("chapter", cfg))
                refined_segments.append(seg)
                refined_segments.append(self._break_segment("title", cfg))
            else:
                refined_segments.append(seg)
        return refined_segments

    def _pause_audio(self, seg: dict) -> str | None:
        """WAV de silêncio para a pausa explícita do segmento (None se 0 ms)."""
        seconds = pause_seconds(seg)
        if seconds <= 0:
            return None
        ms = int(round(seconds * 1000))
        return str(self.tts.create_silence(seconds, f"s_pause_{ms}.wav"))

    # ═══════════════════════════════════════════════════════════════════════════
    # INICIAR ANÁLISE
    # ═══════════════════════════════════════════════════════════════════════════
    def start_analysis(self):
        if not self.file_path:
            self.ui_show_warning("Atenção", "Seleciona um livro primeiro.")
            return
        self._capture_book_meta()
        self._analysis_active = True
        self._stop_event.clear()
        self.ui_set_action_enabled("analyze", False)
        self.ui_set_action_enabled("generate", False)
        self.ui_set_action_enabled("correct", False)
        self.ui_set_action_enabled("stop", True)
        threading.Thread(target=self._run_analysis, daemon=True).start()

    def _run_analysis(self):
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        started = time.perf_counter()
        status = "completed"
        try:
            self._start_cache_metrics_ticker()
            # Numa retoma longa, os acessos ao cache ficam pendentes em
            # memória. Gravá-los periodicamente em background limita a perda
            # de ordenação se a aplicação for encerrada de forma abrupta.
            # 0 nas definições desativa o flush periódico (o final mantém-se).
            interval = (self.user_settings or {}).get(
                "cache_lru_flush_interval"
            )
            with periodic_lru_flush(interval):
                loop.run_until_complete(self._analyze_book())
        except Exception as e:
            status = "error"
            logger.error(f"Erro na análise: {e}")
            self.log(f"❌ Erro: {e}")
        finally:
            self._stop_cache_metrics_ticker()
            try:
                loop.close()
            except Exception as exc:
                logger.debug("Falha ao fechar o event loop: %s", exc)
            if status == "completed" and self._stop_event.is_set():
                status = "stopped"
            self._record_cache_history(status, time.perf_counter() - started)
            self.ui_after(0, self._on_analysis_finished)

    def _on_analysis_finished(self):
        self._analysis_active = False
        self.ui_set_action_enabled("analyze", True)
        self.ui_set_action_enabled("correct", True)
        self.ui_set_action_enabled("stop", False)

    async def _analyze_book(self):
        """
        Analisa o livro completo usando Ollama.
        """
        from ui.settings_window import load_settings
        import core.ollama_analyzer as oa

        # O modelo escolhido na janela manda: carregar o perfil DELE (bloco,
        # contexto, tokens, timeouts) antes de aplicar o que quer que seja.
        self.model_name = self.ui_get_model() or llm_backend.fallback_model()

        reset_cache_metrics()
        self._cache_metrics_book_hash = ""
        self._cache_metrics_total_chapters = 0
        self._cache_previous_run = None
        self.ui_after(0, lambda: self.ui_set_cache_metrics(
            "📦 Cache: a analisar..."
        ))

        # ── CARREGAR DEFINIÇÕES DO UTILIZADOR ────────────────────────────────
        # No Basalt não há perfis por alias: usa-se o perfil do último modelo
        # Ollama guardado. O alias Basalt não passa por `ollama_model` (é o
        # modelo do outro motor).
        if llm_backend.active_backend() == llm_backend.BASALT:
            self.user_settings = load_settings()
        else:
            self.user_settings = load_settings(self.model_name)
        llm_backend.configure(self.user_settings)
        self.log(f"⚙️ Definições carregadas para {self.model_name} "
                f"({llm_backend.backend_label()}): "
                f"block_size={self.user_settings.get('max_block_size', 6000)}, "
                f"batch_size={self.user_settings.get('ollama_batch_size', 3)}")

        # ── APLICAR TIMEOUTS, TAMANHO DO BLOCO E BATCH_SIZE ────────────────
        oa.TIMEOUT_SMALL = self.user_settings.get("ollama_timeout_small", 180)
        oa.TIMEOUT_MEDIUM = self.user_settings.get("ollama_timeout_medium", 480)
        oa.TIMEOUT_LARGE = self.user_settings.get("ollama_timeout_large", 900)
        oa.MAX_BLOCK_SIZE = self.user_settings.get("max_block_size", 6000)

        # ── WARMUP INTELIGENTE ──────────────────────────────────────────────
        from core.ollama_utils import wait_for_model_async

        self.log(f"🔥 A verificar/carregar o modelo {llm_backend.backend_label()}...")
        warmup_timeout = self.user_settings.get("ollama_warmup_timeout", 300)

        model_ready = await wait_for_model_async(
            self.ollama_base_url,
            self.model_name,
            max_wait=warmup_timeout,
            check_interval=3,
            progress_callback=self.set_progress,
            # Mesmo contexto que a análise usa (Ollama recarrega o modelo
            # quando num_ctx muda — num 27B são ~2 min deitados fora).
            num_ctx=int(self.user_settings.get("ollama_num_ctx", 0) or 16384),
        )

        if not model_ready:
            self.log("⚠️ Modelo não carregou a tempo – continuando mesmo assim (pode demorar mais)")
        else:
            self.log("✅ Modelo pronto para análise.")

        # Basalt: o contexto é o `max-context` do servidor (o `num_ctx` não
        # é enviado). Avisar cedo se for pequeno para os blocos configurados.
        self._warn_basalt_context()

        # Basalt: rede de segurança. O probe já troca o id do ficheiro
        # (`NOME.basalt`) pelo id estável em `_ensure_saved_model_available`;
        # aqui volta a confirmar-se depois do warmup (o modelo pode ter sido
        # recarregado). O cache é indexado pelo id do modelo.
        if llm_backend.active_backend() == llm_backend.BASALT:
            settled = llm_backend.settle_basalt_model_name(self.model_name)
            if settled and settled != self.model_name:
                self.log(f"🔁 Modelo Basalt: id '{self.model_name}' → '{settled}'.")
                self.model_name = settled
                self.ui_after(0, lambda m=settled: self.ui_set_model(m))

        # ── EXTRAIR TEXTO ──────────────────────────────────────────────────────
        self.log("📖 A extrair texto do livro...")
        self.set_progress(0.05, "A extrair texto...")
        self.raw_text = extract_text(self.file_path)
        if not self.raw_text:
            self.log("❌ Texto vazio.")
            return
        # Hash do livro completo, antes de o modo de teste truncar o texto:
        # assim uma análise de teste e a análise completa partilham cache.
        self._full_text_hash = compute_book_hash(self.raw_text)

        # ══════════════════════════════════════════════════════════════════════
        # ️ MODO DE TESTE (controlado pela definição)
        # ══════════════════════════════════════════════════════════════════════
        test_mode = self.user_settings.get('test_mode', False)
        if test_mode:
            self.log("⚠️ MODO DE TESTE ATIVO: A limitar o livro...")
            chapter_pattern = re.compile(
                r'(?i)^\s*(cap[ií]tulo|chapter|parte|part|livro|book)\s+[ivx\d]+',
                re.MULTILINE
            )
            matches = list(chapter_pattern.finditer(self.raw_text))
            if len(matches) >= 4:
                self.raw_text = self.raw_text[:matches[3].start()]
                self.log("✂️ Texto truncado com sucesso. A analisar apenas os 3 primeiros capítulos.")
            else:
                self.raw_text = _truncate_at_sentence_boundary(self.raw_text, 30000)
                self.log(f"✂️ Capítulos não detetados. Texto truncado para {len(self.raw_text)} caracteres (no fim da frase mais próxima).")
        else:
            self.log("📖 Modo de análise completa (desativado).")

        mode = self._production_mode

        # ══════════════════════════════════════════════════════════════════════
        # MODO NARRADOR
        # ══════════════════════════════════════════════════════════════════════
        if mode == "narrator":
            self.characters = {"narrator": DEFAULT_NARRATOR.copy()}
            paragraphs = self._split_narrator_paragraphs(self.raw_text)
            self.segments = apply_pauses(self._detect_and_insert_chapter_pauses([
                {"text": p, "character_id": "narrator",
                 "emotion": "neutral", "type": "narration",
                 "pace": 1.0, "pause_ms": 0}
                for p in paragraphs
            ]), self.user_settings)
            self.log(f"✨ Modo Narrador: {len(self.segments)} parágrafos.")
            saved = save_analysis(
                self.file_path, self.raw_text, self.characters, self.segments,
                self.model_name,
            )
            if saved:
                self.current_analysis_file = saved
                self._save_book_meta_after(saved)
                self.log(f"💾 Análise guardada: {Path(saved).name}")
            self._log_audit_summary()
            self.ui_after(0, self._display_characters)
            self.ui_after(0, lambda: self.ui_set_action_enabled("generate", True))
            self.ui_after(0, lambda: self.ui_set_cache_metrics(
                "📦 Cache: modo Narrador (não usado)"
            ))
            self.set_progress(1.0, "Análise concluída! Configura as vozes e clica em GERAR.")
            return

        # ══════════════════════════════════════════════════════════════════════
        # MODO NOVELA / CINEMA - ANÁLISE COMPLETA
        # ══════════════════════════════════════════════════════════════════════
        # ── LIMPEZA AUTOMÁTICA DO CACHE INCREMENTAL ────────────────────────
        # Remove variantes de prompt/formato que já não podem ser lidas,
        # caches sem uso há demasiado tempo e excesso de quota (LRU).
        # Nunca interrompe a análise.
        self._prune_incremental_cache()

        # 1. CRIAR BLOCOS (USANDO O TAMANHO DAS DEFINIÇÕES)
        max_block = self.user_settings.get("max_block_size", 6000)
        if max_block > 25000:
            self.log("⚠️ max_block_size > 25000 pode exceder VRAM. A limitar para 25000.")
            max_block = 25000

        # ── BATCH_SIZE ─────────────────────────────────────────────────────────
        # ATENÇÃO: o Ollama processa pedidos sequencialmente (single-threaded).
        # Um batch_size > 1 não acelera — os pedidos ficam em fila e o timeout
        # começa a contar desde o início, garantindo falhas nos últimos do batch.
        # Para blocos grandes (>4000 chars): forçar batch_size=1.
        # Para blocos pequenos: permitir no máximo 2.
        user_batch_size = self.user_settings.get("ollama_batch_size", 1)
        if max_block > 4000:
            batch_size = 1
            if user_batch_size > 1:
                self.log(f"⚠️ batch_size limitado a 1 (blocos grandes + Ollama single-threaded).")
        else:
            batch_size = min(user_batch_size, 2)

        # ── CAPÍTULOS — unidade do cache incremental ─────────────────────
        # Cada capítulo é analisado e guardado individualmente; uma análise
        # interrompida retoma exatamente no primeiro capítulo em falta.
        chapters = split_chapters(self.raw_text, max_chars=DEFAULT_CHAPTER_MAX_CHARS)
        if not chapters:
            self.log("❌ Não foi possível dividir o texto em capítulos.")
            return
        chapter_blocks = [split_into_blocks(ch.text, max_chars=max_block) for ch in chapters]

        # SE MODO DE TESTE ESTIVER ATIVO, LIMITAR O NÚMERO DE BLOCOS PARA TESTE RÁPIDO
        if test_mode:
            kept_chapters, kept_blocks, total = [], [], 0
            for chapter, chunk_blocks in zip(chapters, chapter_blocks):
                if total >= 50:
                    break
                kept_chapters.append(chapter)
                kept_blocks.append(chunk_blocks)
                total += len(chunk_blocks)
            if len(kept_chapters) < len(chapters):
                self.log(f"⚠️ MODO DE TESTE: limitado aos primeiros {total} blocos "
                         f"({len(kept_chapters)} capítulos).")
                chapters, chapter_blocks = kept_chapters, kept_blocks

        total_blocks = sum(len(b) for b in chapter_blocks)
        book_hash = self._full_text_hash or compute_book_hash(self.raw_text)
        self._cache_metrics_book_hash = book_hash
        self._cache_metrics_total_chapters = len(chapters)
        # A comparação é sempre com a retoma anterior, não com a execução
        # atual (que só entra no histórico no fim de _run_analysis).
        history = load_cache_history(book_hash, limit=1)
        self._cache_previous_run = history[-1] if history else None
        cached_segments = [
            load_chapter(book_hash, ch, self.model_name, max_block) for ch in chapters
        ]
        n_cached_chapters = sum(1 for segs in cached_segments if segs is not None)

        self.log(f"📚 {len(chapters)} capítulo(s), {total_blocks} bloco(s) "
                 f"(máx. {max_block} chars, batch_size={batch_size}).")
        if n_cached_chapters:
            self.log(f"📦 Cache incremental: {n_cached_chapters}/{len(chapters)} capítulos já "
                     f"analisados — esses blocos não voltam ao Ollama.")
        else:
            self.log("📦 Cache incremental: nada deste livro/modelo em cache.")
        self._refresh_cache_metrics(book_hash, len(chapters))

        # ══════════════════════════════════════════════════════════════════
        # FASE 1 — DESCOBERTA DE PERSONAGENS (varredura do texto completo)
        # ══════════════════════════════════════════════════════════════════
        # Passa o texto completo (ou truncado para modo de teste) ao modelo
        # para identificar TODAS as personagens com discurso direto ANTES
        # de começar a segmentação. Assim cada bloco da Fase 2 já recebe
        # o elenco completo — personagens que só aparecem no capítulo 15
        # são conhecidas quando se processa o capítulo 1.
        self.log("🔎 Fase 1: a obter o elenco com discurso direto em todo o texto...")
        self.set_progress(0.12, "Fase 1: a descobrir personagens...")

        # O elenco depende do texto efetivamente enviado à descoberta — em
        # modo de teste são 3 capítulos, sem modo de teste é o livro todo. O
        # cache guarda os dois separados: sem esta chave, uma descoberta
        # truncada era reutilizada pela análise completa e as personagens do
        # resto do livro nunca apareciam.
        phase1_scope = compute_book_hash(self.raw_text)
        all_characters = load_phase1(
            book_hash, self.model_name, scope=phase1_scope
        )
        if all_characters:
            self.log(f"📦 Fase 1 recuperada do cache: {len(all_characters) - 1} personagem(ns).")
            self.set_progress(0.30, "Fase 1: cache")
        else:
            def _phase1_progress(frac, msg):
                self.set_progress(0.12 + frac * 0.18, msg)

            phase1_started = time.perf_counter()
            try:
                all_characters = await oa.discover_characters(
                    self.ollama_url,
                    self.model_name,
                    self.raw_text,       # texto completo (já truncado se modo de teste)
                    max_retries=2,
                    user_settings=self.user_settings,
                    progress_callback=_phase1_progress
                )
            except llm_backend.LLMUnreachableError:
                self._stop_event.set()
                self.log(
                    f"❌ Fase 1: sem ligação ao servidor "
                    f"{llm_backend.backend_label()} — análise interrompida. "
                    "Nada foi guardado em cache; volta a tentar quando o "
                    "servidor estiver ligado."
                )
                return
            phase1_seconds = time.perf_counter() - phase1_started
            save_phase1(
                book_hash, self.model_name, all_characters,
                duration_seconds=phase1_seconds, scope=phase1_scope,
            )

            n_discovered = len(all_characters) - 1  # excluir narrator
            self.log(f"✅ Fase 1 concluída: {n_discovered} personagem(s) identificada(s).")
            for cid, c in all_characters.items():
                if cid != "narrator" and isinstance(c, dict):
                    self.log(f"   · {cid}: {c.get('name', cid)}")
        self._refresh_cache_metrics(book_hash, len(chapters))

        # ══════════════════════════════════════════════════════════════════
        # FASE 2 — SEGMENTAÇÃO, CAPÍTULO A CAPÍTULO (cache incremental)
        # ══════════════════════════════════════════════════════════════════
        # known_chars já está completo desde a Fase 1; não acumular mais
        # personagens dos resultados da Fase 2 (só recolher segmentos).
        all_segments = []
        done_blocks = 0
        prev_tail = ""
        fallback_blocks = []
        backend_lost = False

        for ci, (chapter, chapter_chunks) in enumerate(zip(chapters, chapter_blocks)):
            if self._stop_event.is_set():
                break

            cached = cached_segments[ci]
            if cached is not None:
                all_segments.extend(cached)
                done_blocks += len(chapter_chunks)
                if chapter_chunks:
                    prev_tail = chapter_chunks[-1][-1200:]
                self.set_progress(0.30 + 0.55 * (done_blocks / max(1, total_blocks)),
                                  f"Fase 2: capítulo {ci+1}/{len(chapters)} (cache)")
                continue

            self.log(f"📖 Capítulo {ci+1}/{len(chapters)}: {chapter.title} "
                     f"({len(chapter_chunks)} bloco(s), {len(chapter.text)} chars)...")
            chapter_segments = []
            had_error = False
            stopped = False
            chapter_started = time.perf_counter()

            for i in range(0, len(chapter_chunks), batch_size):
                if self._stop_event.is_set():
                    stopped = True
                    break
                batch = chapter_chunks[i:i + batch_size]
                batch_tasks = []

                for j, block in enumerate(batch):
                    block_index = i + j
                    global_number = done_blocks + block_index + 1
                    self.set_progress(
                        0.30 + 0.55 * ((done_blocks + block_index) / max(1, total_blocks)),
                        f"Fase 2: bloco {global_number}/{total_blocks}...")
                    self.log(f"🔍 Bloco {global_number}/{total_blocks} ({len(block)} chars)...")
                    # Contexto: bloco anterior dentro do capítulo; no primeiro
                    # bloco, o fim do capítulo anterior (mesmo que venha do cache).
                    if block_index > 0:
                        context = chapter_chunks[block_index - 1]
                    else:
                        context = prev_tail

                    task = analyze_block(
                        self.ollama_url,
                        self.model_name,
                        block,
                        context,
                        all_characters,   # elenco completo desde a Fase 1
                        self.aliases,
                        user_settings=self.user_settings
                    )
                    batch_tasks.append((block_index, block, task))

                batch_results = await asyncio.gather(
                    *[task for _, _, task in batch_tasks], return_exceptions=True
                )

                for (block_index, block, _), result in zip(batch_tasks, batch_results):
                    global_number = done_blocks + block_index + 1
                    if isinstance(result, dict) and result.get("_unreachable"):
                        backend_lost = True
                        motivo = str(result.get("_error") or "sem ligação ao motor")
                        self.log(
                            f"❌ Bloco {global_number}: {motivo}. Servidor "
                            f"{llm_backend.backend_label()} indisponível — "
                            "análise interrompida. Os capítulos concluídos "
                            "sem revisão ficam em cache; os restantes serão "
                            "refeitos quando o servidor estiver ligado."
                        )
                        self._stop_event.set()
                        break
                    if isinstance(result, Exception):
                        self.log(f"⚠️ Erro no bloco {global_number}: {result} — "
                                 "texto original em narração, marcado para revisão.")
                        fallback_blocks.append(global_number)
                        chapter_segments.extend(
                            _segmentos_revisao_bloco(block, global_number))
                        continue
                    if result and isinstance(result, dict):
                        raw_segs = result.get("segments", [])
                        had_retry = result.get("_had_retry", False)
                        if (result.get("_failed") or not isinstance(raw_segs, list)
                                or not raw_segs):
                            if result.get("_failed"):
                                motivo = str(result.get("_error") or "").strip()
                                detalhe = f" ({motivo})" if motivo else ""
                                self.log(f"⛔ Bloco {global_number}: falhou na análise"
                                         f"{detalhe} — texto original em narração, "
                                         "marcado para revisão.")
                            else:
                                self.log(f"⛔ Bloco {global_number}: sem segmentos — "
                                         "texto original em narração, marcado para revisão.")
                            fallback_blocks.append(global_number)
                            chapter_segments.extend(
                                _segmentos_revisao_bloco(block, global_number))
                            continue
                        block_len = len(block)
                        n_segs = len(raw_segs)
                        # Alertar se o Ollama devolveu poucos segmentos para o tamanho do bloco
                        # (heurística: esperamos ≥1 segmento por 500 chars).
                        # DISTINÇÃO IMPORTANTE: esta contagem baixa por si só não significa
                        # perda de dados — um bloco muito narrativo (pouco diálogo) produz
                        # legitimamente poucos segmentos longos. Só é motivo de preocupação
                        # real quando `had_retry` é True, ou seja, quando o próprio
                        # analyze_block precisou de repetir o pedido por JSON truncado,
                        # timeout, ou erro — nesses casos sim há perda de conteúdo.
                        expected_min = max(1, block_len // 500)
                        if n_segs < expected_min and had_retry:
                            self.log(f"   ⚠️ Bloco {global_number}: apenas {n_segs} segmento(s) para {block_len} chars, "
                                     f"e houve retry (JSON truncado/timeout) — possível perda real de conteúdo.")
                        elif n_segs < expected_min:
                            self.log(f"   ℹ️ Bloco {global_number}: {n_segs} segmento(s) para {block_len} chars "
                                     f"(sem retry — provavelmente trecho pouco dialogado, não é erro).")
                        else:
                            self.log(f"   ✅ Bloco {global_number}: {n_segs} segmentos extraídos.")

                        if isinstance(raw_segs, list):
                            chapter_segments.extend(raw_segs)
                    else:
                        self.log(f"⛔ Bloco {global_number}: resposta vazia — "
                                 "texto original em narração, marcado para revisão.")
                        fallback_blocks.append(global_number)
                        chapter_segments.extend(
                            _segmentos_revisao_bloco(block, global_number))

                if backend_lost:
                    break

            if backend_lost:
                break

            if stopped:
                self.log(f"⛔ Capítulo {ci+1} interrompido — não foi guardado. "
                         "Os capítulos anteriores estão em cache.")
                break

            tem_revisao = any(
                isinstance(seg, dict) and seg.get("needs_review")
                for seg in chapter_segments
            )
            if chapter_segments and not tem_revisao:
                chapter_seconds = time.perf_counter() - chapter_started
                save_chapter(
                    book_hash, chapter, self.model_name, max_block,
                    chapter_segments, duration_seconds=chapter_seconds,
                )
                cached_segments[ci] = chapter_segments
                self.log(f"💾 Capítulo {ci+1}/{len(chapters)} guardado em cache "
                         f"({len(chapter_segments)} segmentos).")
            elif tem_revisao:
                # O texto de recurso não entra na cache: a próxima análise
                # volta a tentar este capítulo (os outros ficam em cache).
                self.log(f"⚠️ Capítulo {ci+1} tem texto de recurso marcado para "
                         "revisão — NÃO fica em cache, para poder ser reanalisado.")
            else:
                self.log(f"⚠️ Capítulo {ci+1} ficou sem segmentos — "
                         "NÃO guardado em cache.")

            all_segments.extend(chapter_segments)
            done_blocks += len(chapter_chunks)
            if chapter_chunks:
                prev_tail = chapter_chunks[-1][-1200:]

        if backend_lost:
            return

        if self._stop_event.is_set():
            self.log("⛔ Análise interrompida pelo utilizador. Retoma mais tarde: "
                     "os capítulos concluídos não são reprocessados.")
            return

        # 3. SANITIZAÇÃO
        self.log("🧹 A sanitizar segmentos...")
        all_segments = sanitize_segments(all_segments)

        # 4. PÓS‑PROCESSAMENTO UNIVERSAL
        self.log("🔄 A aplicar pós-processamento universal...")
        from core.post_processor import post_process_analysis_universal

        chars, segs = post_process_analysis_universal(
            all_characters,
            all_segments,
            normalize=True,
            merge_duplicates=True,
            enhance_descriptions=True
        )
        self.characters = chars
        # Quebras de capítulo explícitas ANTES das pausas: a inserção muda
        # índices, e tem de acontecer antes de o cache de áudio ser mapeado.
        # Análises antigas não são mexidas ao carregar (os índices já têm WAVs).
        self.segments = apply_pauses(
            self._detect_and_insert_chapter_pauses(segs), self.user_settings)
        kinds = {}
        for seg in self.segments:
            if isinstance(seg, dict):
                kinds[seg.get("pause_kind", "line")] = kinds.get(seg.get("pause_kind", "line"), 0) + 1
        self.log("⏸️ Pausas: " + ", ".join(f"{k}={v}" for k, v in sorted(kinds.items())))

        # 5. GARANTIR NARRADOR
        if "narrator" not in self.characters:
            self.characters["narrator"] = DEFAULT_NARRATOR.copy()

        # 6. EXTRAIR ALIASES (cache por elenco final)
        cached_aliases = load_aliases(book_hash, self.characters, self.model_name)
        if cached_aliases is not None:
            self.aliases = cached_aliases
            self.log(f"📦 Aliases recuperados do cache ({len(self.aliases)} conjuntos).")
        else:
            self.log("🔗 A extrair aliases para mapear termos genéricos...")
            aliases_started = time.perf_counter()
            self.aliases = await extract_aliases(
                self.ollama_url,
                self.model_name,
                self.raw_text,
                self.characters,
                user_settings=self.user_settings
            )
            aliases_seconds = time.perf_counter() - aliases_started
            save_aliases(
                book_hash, self.characters, self.model_name, self.aliases,
                duration_seconds=aliases_seconds,
            )
            self.log(f"   📝 {len(self.aliases)} conjuntos de aliases extraídos")
        self._refresh_cache_metrics(book_hash, len(chapters))

        # 7. RESOLVER CONFLITOS DE ALIASES
        from core.post_processor import resolve_alias_conflicts
        self.aliases = resolve_alias_conflicts(self.aliases)
        self.log(f"   🧹 Aliases após remoção de conflitos: {len(self.aliases)} conjuntos")

        # 8. RESOLVER IDs GENÉRICOS
        if self.aliases:
            self.log("🔄 A resolver IDs genéricos (pai, mãe, etc.)...")
            self.segments = resolve_generic_ids(self.segments, self.characters, self.aliases)
            self.log(f"   ✅ {len(self.segments)} segmentos processados")

        # 9. SPLITTER INTELIGENTE
        self.log("✂️ A aplicar splitter inteligente...")
        self.segments = self._smart_segment_splitter(self.segments)

        # 10. DEDUPLICAÇÃO DE SEGMENTOS
        # Remove só o mesmo segmento emitido duas vezes seguidas pelo Ollama
        # (artefacto de geração) e longo. As quebras de capítulo/cena (texto
        # vazio) e as repetições curtas de propósito («— Não.») são texto.
        self.segments, removed = _remover_duplicados_consecutivos(self.segments)
        self.log(f"   🧹 Segmentos únicos: {len(self.segments)} ({removed} duplicados consecutivos removidos)")

        # 11. BLINDAGEM FINAL
        for seg in self.segments:
            if seg.get("character_id") not in self.characters:
                seg["character_id"] = "narrator"

        # ══════════════════════════════════════════════════════════════════════
        # 🔄 REVISÃO AUTOMÁTICA DE ATRIBUIÇÃO DE FALAS (usando Ollama)
        # ══════════════════════════════════════════════════════════════════════
        if self.user_settings.get('auto_revise', True):
            try:
                from core import llm_backend
                from core.analysis_reviser import revise_analysis
                self.log("🔄 A aplicar revisão automática de atribuição de falas e verificação de omissões...")
                memory_errors_before = llm_backend.basalt_memory_snapshot()
                self.segments, corrections, missing = revise_analysis(
                    self.segments,
                    self.characters,
                    self.ollama_base_url,
                    self.model_name,
                    original_text=self.raw_text,
                    max_segments=200,
                    log_fn=self.log,
                    num_ctx=int(self.user_settings.get("ollama_num_ctx", 0) or 8192),
                )
                memory_failed = llm_backend.basalt_memory_failed_since(
                    memory_errors_before
                )
                if corrections:
                    self.log(f"   ✅ Aplicadas {len(corrections)} correções de falas.")
                elif memory_failed:
                    # O aviso detalhado já foi escrito por `revise_analysis`.
                    pass
                else:
                    self.log("   ✅ Nenhuma correção de falas necessária.")
                if missing:
                    self.log(f"   ⚠️ Foram detetados {len(missing)} possíveis omissões de texto.")
            except Exception as e:
                self.log(f"   ⚠️ Revisão automática falhou: {e}")

        # ── LIMPEZA FINAL: remover personagens que ficaram sem segmentos ───────
        # BUG CORRIGIDO: a limpeza de personagens sem segmentos associados corre
        # dentro de post_process_analysis_universal, que é chamada ANTES da
        # revise_analysis. Como revise_analysis pode reatribuir o character_id
        # de um segmento (correção de falas), uma personagem que tinha só 1
        # segmento pode ficar sem nenhum depois da revisão — e como não havia
        # nenhuma limpeza final, essa personagem "fantasma" (0 segmentos)
        # sobrevivia até ao ficheiro guardado.
        used_ids_final = {seg.get("character_id") for seg in self.segments if seg.get("character_id")}
        orphaned = [cid for cid in self.characters if cid != "narrator" and cid not in used_ids_final]
        if orphaned:
            # Manter, não apagar: uma personagem descoberta sem falas indica
            # que a atribuição falhou (foi o que aconteceu com Glen). Apagar
            # o registo fazia o erro desaparecer sem aviso. O utilizador vê
            # a personagem na lista e pode corrigir/atribuir voz.
            self.log(f"   ⚠️ Personagens sem segmentos após a revisão final (mantidas para revisão): {orphaned}")

        # ── VERIFICAÇÃO INVERSA: segmentos com character_id "fantasma" ─────────
        # Rede de segurança complementar à anterior: garante que NENHUM segmento
        # referencia um character_id que não existe (ou já deixou de existir) em
        # self.characters. Isto protege contra qualquer id sintético/inesperado
        # que possa surgir em qualquer ponto do pipeline (ex: uma personagem
        # nunca validada contra a lista real da Fase 1) — sem isto, esse id
        # ficaria a apontar para "ninguém", produzindo falas atribuídas a uma
        # personagem que não existe no ficheiro final.
        unknown_cid_count = 0
        for seg in self.segments:
            if seg.get("character_id") not in self.characters:
                unknown_cid_count += 1
                seg["character_id"] = "narrator"
        if unknown_cid_count:
            self.log(f"   🧹 {unknown_cid_count} segmento(s) com character_id inexistente repostos para 'narrator'.")

        self.log(f"✨ Análise concluída: {len(self.characters)} personagens, {len(self.segments)} segmentos.")

        # 11b. CORREÇÕES ESTRUTURAIS FINAIS (split fala/tag, hífen de diálogo)
        # IMPORTANTE: corre aqui, DEPOIS de resolve_generic_ids, do smart splitter
        # e da revise_analysis (Ollama), porque esses passos podem reintroduzir
        # texto do original ainda com "-"/"—" por dividir. Se isto corresse só
        # dentro de post_process_analysis_universal (passo 4), a normalização
        # de hífen e o split fala/tag não sobreviviam até ao ficheiro final.
        self.log("✂️ A aplicar correções estruturais finais (hífen/travessão, fala vs. tag)...")
        self.segments = fix_known_errors(self.segments, self.characters)
        # O split fala/tag cria segmentos novos (sem pausa própria): recalcular
        # aqui para que o JSON guardado já tenha pause_ms/pause_kind finais.
        apply_pauses(self.segments, self.user_settings)
        self.log(f"   ✅ {len(self.segments)} segmentos após correções estruturais.")

        # 11c. ATRIBUIÇÃO DETERMINÍSTICA DE FALAS
        # O Ollama separa bem fala/tag, mas erra o falante quando o parágrafo
        # não tem "disse X": cai em "narrator" e a maior parte do livro fica
        # numa só voz. Aqui relemos o texto original e corrigimos por tag e
        # alternância, sem nova chamada ao modelo. Personagens nomeadas nas
        # tags que faltam no elenco são criadas (Casey, Mitch, Jasper...).
        self.log("🗣️ A atribuir falas por tags e alternância...")
        attribution = attribute_dialogue(
            self.segments, self.raw_text, self.characters, self.aliases
        )
        if attribution.changed or attribution.created:
            detail = ""
            if attribution.created:
                detail = ": " + ", ".join(sorted(set(attribution.created)))
            self.log(
                f"   ✅ {attribution.tagged} fala(s) por tag, "
                f"{attribution.gendered} por concordância de género, "
                f"{attribution.ordered} pela ordem do diálogo, "
                f"{attribution.alternated} por alternância; "
                f"{attribution.speech_total - attribution.still_narrator}"
                f"/{attribution.speech_total} falas com voz definida; "
                f"{len(attribution.created)} personagem(ns) nova(s){detail}"
            )
        else:
            self.log("   ℹ️ Nenhuma fala reatribuída.")

        # 11d. FASE 2 — PERSONAGENS COM DISCURSO DIRETO
        # Depois de a segmentação dizer quem fala e de as tags nomearem quem
        # fala, sabemos quem tem mesmo discurso direto no livro. É esta a
        # lista que a Fase 3 apresenta primeiro ao modelo, em vez do elenco
        # inteiro (onde figuras de uma frase competem com o protagonista).
        # E 11e. FASE 3 — ATRIBUIÇÃO COM JANELA LOCAL
        # O modelo deixa de ver o livro todo: cada fala é decidida com os
        # parágrafos à volta (por omissão ±50 — o parágrafo 1000 vê 950–1050).
        if self.user_settings.get("context_attribution", True):
            try:
                from core.contextual_attribution import (
                    attribute_with_context, characters_with_direct_speech,
                )
                speech_cast = characters_with_direct_speech(
                    self.segments, self.characters, self.raw_text, self.aliases
                )
                preview = ", ".join(speech_cast[:8])
                if len(speech_cast) > 8:
                    preview += f" e mais {len(speech_cast) - 8}"
                self.log(
                    f"🎭 Fase 2 — personagens com discurso direto: "
                    f"{len(speech_cast)} ({preview})"
                )
                radius = int(self.user_settings.get("context_paragraphs", 50) or 50)
                self.set_progress(0.93, "Fase 3: atribuição contextual")
                self.log(
                    f"🧭 Fase 3 — a atribuir falas com janelas de ±{radius} parágrafos..."
                )
                ctx = attribute_with_context(
                    self.segments,
                    self.raw_text,
                    self.characters,
                    self.aliases,
                    ollama_url=self.ollama_base_url,
                    model_name=self.model_name,
                    radius=radius,
                    num_ctx=int(self.user_settings.get("ollama_num_ctx", 0) or 8192),
                    timeout=int(self.user_settings.get("ollama_timeout_medium", 480)),
                    log_fn=self.log,
                )
                if ctx.changed:
                    self.log(
                        f"   ✅ Fase 3: {ctx.assigned} fala(s) saíram do narrador, "
                        f"{ctx.overridden} corrigida(s) no falante dominante; "
                        f"{ctx.jobs} janela(s), {ctx.turns} falas analisadas."
                    )
                elif ctx.jobs:
                    self.log(
                        f"   ℹ️ Fase 3: {ctx.jobs} janela(s) analisadas, "
                        "nenhuma fala alterada."
                    )
                else:
                    self.log("   ℹ️ Fase 3: nada a atribuir.")
            except Exception as e:
                self.log(f"   ⚠️ Atribuição contextual falhou: {e}")

        # 11f. BLOCOS QUE FALHARAM NA ANÁLISE
        # O texto desses blocos entrou como narração marcada para revisão; a
        # atribuição das fases anteriores não os troca de voz no ficheiro.
        if fallback_blocks:
            for seg in self.segments:
                if isinstance(seg, dict) and seg.get("needs_review"):
                    seg["character_id"] = "narrator"
                    seg["type"] = "narration"
            self.log(
                f"⚠️ {len(fallback_blocks)} bloco(s) falharam na análise e ficaram "
                "com o texto original em narração, marcados para revisão "
                f"(needs_review): {', '.join(str(n) for n in fallback_blocks)}."
            )

        # 12. GUARDAR ANÁLISE
        saved = save_analysis(
            self.file_path, self.raw_text, self.characters, self.segments,
            self.model_name,
        )
        if saved:
            self.current_analysis_file = saved
            self._save_book_meta_after(saved)
            self.log(f"💾 Análise guardada: {Path(saved).name}")

            if self.aliases:
                try:
                    with open(saved, 'r', encoding='utf-8') as f:
                        data = json.load(f)
                    data['aliases'] = self.aliases
                    with open(saved, 'w', encoding='utf-8') as f:
                        json.dump(data, f, ensure_ascii=False, indent=2)
                    self.log(f"   🔗 Aliases adicionados ao ficheiro de análise.")
                except Exception as e:
                    self.log(f"   ⚠️ Não foi possível guardar aliases: {e}")

        # Resumo automático da auditoria (sem reler o livro): fica no log de
        # cada análise concluída, mesmo quando a gravação falhou.
        self._log_audit_summary()

        # 12b. APLICAR QUOTA AO CACHE (a análise já está guardada)
        self._prune_incremental_cache()
        self._refresh_cache_metrics(book_hash, len(chapters))

        # 13. ATUALIZAR UI
        self.ui_after(0, self._display_characters)
        self.ui_after(0, self._display_sound_events)
        self.ui_after(0, lambda: self.ui_set_action_enabled("generate", True))
        self.set_progress(1.0, "Análise concluída! Configura as vozes e clica em GERAR.")

        if mode == "cinema":
            self.ui_after(500, self.start_sound_analysis)

    # ═══════════════════════════════════════════════════════════════════════════
    # FASE 1b: ANÁLISE DE SONS (apenas Cinema)
    # ═══════════════════════════════════════════════════════════════════════════
    def start_sound_analysis(self):
        if not self.segments:
            self.ui_show_warning("Atenção", "Analisa o livro primeiro.")
            return
        self._stop_event.clear()
        self._sounds_active = True
        for action in ("sounds", "analyze", "generate", "correct", "voices"):
            self.ui_set_action_enabled(action, False)
        self.ui_set_action_enabled("stop", True)
        threading.Thread(target=self._run_sound_analysis, daemon=True).start()

    def _finish_sound_analysis(self):
        def restore():
            self._sounds_active = False
            for action in ("sounds", "analyze", "generate", "correct", "voices"):
                self.ui_set_action_enabled(action, True)
            self.ui_set_action_enabled("stop", False)

        self.ui_after(0, restore)

    def _sound_checkpoint_path(self):
        """Checkpoint ao lado da análise, para retomar depois de parar/crash."""
        analysis = getattr(self, "current_analysis_file", None)
        if not analysis:
            return None
        return Path(str(analysis) + ".sounds.partial.json")

    def _run_sound_analysis(self):
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        try:
            loop.run_until_complete(self._analyze_sounds())
        except SoundAnalysisStopped:
            # O analisador já registou o ponto de paragem e guardou o checkpoint.
            pass
        except Exception as e:
            logger.error(f"Erro na análise de sons: {e}")
            self.log(f"❌ Erro sons: {e}")
        finally:
            _close_async_loop(loop)
            self._finish_sound_analysis()

    async def _analyze_sounds(self):
        analysis_file = self.current_analysis_file
        db = get_db()
        self.log(f"🔊 A analisar sons em {len(self.segments)} segmentos... (DB: {db.total} sons)")
        self.ui_set_sounds_db(f"DB: {db.total} sons disponíveis")

        raw_events = await analyze_sounds_batch(
            self.ollama_url, self.model_name, self.segments,
            progress_fn=self.set_progress,
            num_ctx=int(self.user_settings.get("ollama_num_ctx", 0) or 0) or None,
            checkpoint_path=self._sound_checkpoint_path(),
            log_fn=self.log,
            should_stop=self._stop_event.is_set,
            keep_checkpoint=True,
        )
        if self.current_analysis_file != analysis_file:
            # Outra análise foi carregada durante o trabalho: estes eventos
            # são dos segmentos antigos e não podem substituir os novos.
            self.log(
                "⚠️ A análise carregada mudou durante a análise de sons: "
                "o resultado foi ignorado."
            )
            self.set_progress(1.0, "Análise de sons concluída (resultado ignorado).")
            return
        self.sound_events, sem_voz = strip_events_effects(
            self.segments, raw_events
        )
        if sem_voz:
            self.log(
                f"🧹 {sem_voz} efeito(s) de voz removidos do narrador "
                "(o narrador não usa efeitos de voz)."
            )
        self._place_sound_offsets()

        total_sfx = sum(len(e.get("sounds", [])) for e in self.sound_events)
        total_music = sum(1 for e in self.sound_events if e.get("music"))
        self.log(f"✅ Sons detetados: {total_sfx} efeitos, {total_music} momentos musicais.")

        if analysis_file:
            target = Path(analysis_file)
            tmp = target.with_suffix(".json.tmp")
            try:
                with open(target, "r", encoding="utf-8") as f:
                    data = json.load(f)
                data["sound_events"] = self.sound_events
                # Escrita atómica + backup: uma falha a meio nunca deixa
                # a análise (milhares de segmentos) truncada.
                with open(tmp, "w", encoding="utf-8") as f:
                    json.dump(data, f, ensure_ascii=False, indent=2)
                try:
                    if target.exists():
                        shutil.copy2(target, target.with_suffix(".json.bak"))
                except OSError:
                    pass
                os.replace(tmp, target)
                self.log("💾 Eventos sonoros guardados na análise.")
                checkpoint = self._sound_checkpoint_path()
                if checkpoint is not None and checkpoint.exists():
                    try:
                        checkpoint.unlink()
                    except OSError:
                        pass
            except Exception as e:
                # O checkpoint fica: repetir a análise retoma em vez de recomeçar.
                try:
                    tmp.unlink(missing_ok=True)
                except OSError:
                    pass
                self.log(f"⚠️ Erro ao guardar sons: {e}")

        self.ui_after(0, self._display_sound_events)
        self.set_progress(1.0, "Análise de sons concluída!")

    # ═══════════════════════════════════════════════════════════════════════════
    # ÂNCORAS DE VOZ (regerar as que ficaram com a descrição antiga)
    # ═══════════════════════════════════════════════════════════════════════════
    def anchor_is_stale(self, cdata: dict) -> bool:
        """True se a âncora apontada foi gerada para OUTRA descrição de voz."""
        checker = getattr(self.tts, "is_anchor_stale", None)
        return bool(checker(cdata)) if callable(checker) else False

    def anchor_needs_regeneration(self, cdata: dict) -> bool:
        """Sem referência utilizável, ou âncora gerada para outra descrição.

        Uma âncora é o WAV de referência da voz, gerado a partir da descrição
        (género, idade, tom). Quando a descrição muda — edição no painel ou a
        normalização das vozes para PT-PT — a âncora antiga deixa de
        representar a voz pedida e tem de ser substituída.
        """
        if not isinstance(cdata, dict):
            return False
        ref = str(cdata.get("ref_audio") or "")
        if not ref or not Path(ref).is_file():
            return True
        return self.anchor_is_stale(cdata)

    def bank_voice_pending(self, cid: str, cdata: dict) -> bool:
        """True se o banco já tem voz para a personagem e a âncora ainda é outra.

        A voz do banco é uma gravação PT-PT copiada para a âncora da
        personagem. Uma personagem com âncora antiga (gerada por descrição,
        antes de o banco ter voz para ela) só troca de voz quando essa cópia é
        refeita: sem esta pergunta, a geração seguia com a voz velha enquanto o
        painel dizia «voz do banco». Quem decide é o banco (`voice_bank.pendente`),
        para a pergunta e a cópia não divergirem.
        """
        try:
            from tts import voice_bank

            return voice_bank.pendente(cid, cdata)
        except Exception as exc:                                 # noqa: BLE001
            logger.warning("Banco de vozes (%s): %s", cid, exc)
            return False

    def _attribute_bank_voices(self) -> int:
        """Dá a cada personagem a sua voz do banco (sem carregar modelos).

        Tem de correr ANTES de o cache ser consultado: a voz entra na chave do
        cache (`_segment_voice_key`), e uma voz nova tem de contar como «por
        gerar». Sem isto, um livro já gerado com o banco vazio continuava com o
        áudio das vozes antigas — o atalho «tudo em cache» nem chegava a olhar
        para o banco, e a voz nova só aparecia depois de apagar o cache à mão.
        """
        atribuir = getattr(self.tts, "atribuir_vozes", None)
        if not callable(atribuir):
            return 0
        try:
            return int(atribuir(self.characters) or 0)
        except Exception as exc:                                 # noqa: BLE001
            logger.warning("Atribuição das vozes do banco falhou: %s", exc)
            return 0

    def _migrate_bank_voices(self) -> dict[str, tuple[str, str]]:
        """Reatribui vozes guardadas que já não existem no banco atual.

        Uma análise antiga guarda ids do banco de então. Ao trocar de catálogo
        (ex.: `voices/banco` → `voices/banco_de_vozes`) esses ids deixam de
        existir e a personagem ficava sem voz até alguém carregar em 🎲. Aqui a
        análise é corrigida ao abrir: as vozes automáticas recebem uma voz do
        banco atual e as escolhas manuais órfãs também são reatribuídas, mas
        continuam marcadas como manuais (`bank_voice_manual`), para o algoritmo
        não voltar a trocá-las. Só uma personagem sem voz possível no banco
        fica como estava, e o relatório diz que precisa de escolha manual.

        Devolve ``{cid: (voz_antiga, voz_nova)}``; a chamada é que decide se
        grava e como mostra o relatório.
        """
        motor = str(getattr(getattr(self, "tts", None), "engine_id", "")
                     or "").lower()
        if motor not in (ENGINE_QWEN, ENGINE_XTTS, ENGINE_VOXCPM):
            return {}
        from tts import voice_bank

        try:
            if not voice_bank.disponivel():
                return {}
            atuais = {str(v.get("id")) for v in voice_bank.vozes()}
        except Exception as exc:                                 # noqa: BLE001
            logger.warning("Migração de vozes do banco falhou: %s", exc)
            return {}

        antigas = {
            cid: str(cdata.get("bank_voice") or "")
            for cid, cdata in (self.characters or {}).items()
            if isinstance(cdata, dict) and cdata.get("bank_voice")
            and str(cdata["bank_voice"]) not in atuais
        }
        if not antigas:
            return {}

        manuais = {
            cid for cid in antigas
            if isinstance(self.characters.get(cid), dict)
            and self.characters[cid].get("bank_voice_manual")
        }
        try:
            atribuicoes = voice_bank.atribuir_elenco(self.characters)
        except Exception as exc:                                 # noqa: BLE001
            logger.warning("Reatribuição das vozes antigas falhou: %s", exc)
            return {}

        trocas: dict[str, tuple[str, str]] = {}
        for cid, velha in antigas.items():
            cdata = self.characters.get(cid)
            nova = str(atribuicoes.get(cid) or "")
            if not isinstance(cdata, dict) or not nova or nova == velha:
                continue
            cdata["bank_voice"] = nova
            cdata["bank_stamp"] = ""
            cdata["voice_source"] = "bank"
            # A âncora antiga é da voz anterior: deixá-la apontada fazia o
            # painel dizer «pronta» com o áudio velho. Fica «por preparar» até
            # a cópia da voz nova ser feita no próximo ▶/GERAR.
            cdata["ref_audio"] = ""
            cdata["ref_text"] = ""
            if not str(cdata.get("voice_mode") or "").strip():
                cdata["voice_mode"] = "clone"
            trocas[cid] = (velha, nova)

        if trocas or manuais:
            self._report_bank_voice_migration(trocas, manuais)
        return trocas

    def _report_bank_voice_migration(self, trocas: dict[str, tuple[str, str]],
                                     manuais: set[str]) -> None:
        """Relatório curto no log das vozes trocadas ao abrir a análise."""
        if trocas:
            self.log(
                f"🔄 Catálogo atual: {len(trocas)} voz(es) de um banco "
                "anterior reatribuída(s)."
            )
            for cid, (velha, nova) in list(trocas.items())[:8]:
                cdata = self.characters.get(cid) or {}
                nome = str(cdata.get("name") or cid)
                self.log(f"   • {nome}: {velha} → {nova}")
            if len(trocas) > 8:
                self.log(f"   • … e mais {len(trocas) - 8} personagem(ns).")
            self.log(
                "   As âncoras novas são copiadas no próximo ▶/GERAR "
                "(ou em 🎲 Vozes automáticas)."
            )
        resolvidas = {cid for cid in manuais if cid in trocas}
        if resolvidas:
            self.log(
                f"   🎚️ {len(resolvidas)} escolha(s) manual(is) apontavam para "
                "vozes que já não existem no banco — ficam fixas na voz nova; "
                "revê com «🎚️ por personagem» se quiseres outra."
            )
        orfas = manuais - resolvidas
        if orfas:
            self.log(
                f"   🎚️ {len(orfas)} escolha(s) manual(is) continuam sem voz "
                "no banco — escolhe outra com «🎚️ por personagem»."
            )

    def characters_needing_anchors(self,
                                   personagens: dict) -> tuple[dict[str, dict], int]:
        """Personagens cuja âncora de voz tem de ser (re)escrita agora.

        São duas as razões: a âncora está em falta/obsoleta, ou o banco já
        escolheu outra voz para a personagem e a cópia dela ainda não está no
        disco (ver `bank_voice_pending`). Devolve
        ``(personagens, quantas vão receber voz nova do banco)`` — o segundo
        número é só para o log dizer ao utilizador o que está a acontecer.
        """
        precisa: dict[str, dict] = {}
        do_banco = 0
        for cid, cdata in (personagens or {}).items():
            if not isinstance(cdata, dict):
                continue
            if str(cdata.get("voice_mode") or "").strip().lower() == "design":
                # Modo design ESCOLHIDO: a voz sai da descrição em cada
                # segmento, por isso gerar âncoras seria trabalho (e VRAM)
                # deitado fora. Sem modo gravado mantém-se o percurso antigo
                # (banco → referência PT-PT → âncora), que as análises atuais
                # esperam.
                continue
            if self.anchor_needs_regeneration(cdata):
                precisa[cid] = cdata
            elif self.bank_voice_pending(cid, cdata):
                precisa[cid] = cdata
                do_banco += 1
        return precisa, do_banco

    def voice_status_for(self, cid: str, cdata: dict) -> dict:
        """Estado da voz da personagem (âncora + motor) para o painel.

        Cada motor sabe como escolhe a voz (âncora por descrição, âncora fixa
        ou catálogo). Aqui junta-se o motor ativo e a etiqueta que as duas
        GUIs mostram no painel de personagens; `text` é o que aparece no chip.
        """
        status = getattr(self.tts, "voice_status", None)
        raw: dict = {}
        if callable(status):
            try:
                raw = status(cid, cdata) or {}
            except Exception as exc:
                logger.warning("Estado da voz de %s falhou: %s", cid, exc)
        if not isinstance(raw, dict):
            raw = {}
        if not raw.get("label"):
            raw = {
                "state": raw.get("state") or "desconhecido",
                "label": "",
                "color": raw.get("color") or "#8888a8",
                "detail": raw.get("detail") or (
                    f"Motor {engine_label(getattr(self.tts, 'engine_id', ''))} "
                    "não reporta o estado da voz."
                ),
            }

        engine_id = str(getattr(self.tts, "engine_id", "") or "")
        short = engine_short(engine_id)
        label = str(raw.get("label") or "")
        return {
            "state": str(raw.get("state") or "desconhecido"),
            "label": label,
            "color": str(raw.get("color") or "#8888a8"),
            "detail": str(raw.get("detail") or ""),
            "engine": engine_id,
            "engine_short": short,
            # O chip mostra o estado e o motor que vai usar esta voz.
            "text": f"{label} · {short}" if label else "",
        }

    def characters_by_voice_status(self) -> list[tuple[str, dict, dict]]:
        """Elenco com o estado da voz, ordenado do problema para o que está bem.

        Devolve ``[(cid, cdata, status)]`` na ordem de gravidade do estado
        (obsoleta, em falta, por criar, …, pronta), para as vozes que precisam
        de atenção aparecerem no topo do painel em vez de se procurarem a
        fazer scroll. Dentro do mesmo estado a ordem é a do elenco (ordem de
        aparecimento no livro): com todas as vozes prontas — o caso normal
        depois de gerar — o painel fica exatamente na ordem da análise.
        """
        rows = [
            (cid, cdata, self.voice_status_for(cid, cdata))
            for cid, cdata in self.characters.items()
            if isinstance(cdata, dict)
        ]
        # `sort` é estável: o que empata no estado mantém a ordem do elenco.
        rows.sort(key=lambda row: voice_state_rank(row[2].get("state", "")))
        return rows

    def voice_group_header(self, status: dict, count: int) -> str:
        """Texto do cabeçalho de um grupo de vozes com o mesmo estado."""
        label = str(status.get("label") or status.get("state") or "").strip()
        return f"{label} — {count}"

    def stale_anchor_characters(self) -> list[str]:
        """IDs das personagens cuja âncora já não serve.

        Duas razões: a descrição mudou (a âncora foi gerada para outra voz) ou
        a voz medida está fora da faixa do género e da idade (um homem a 217 Hz
        soa a mulher/criança; uma mulher a 134 Hz soa a homem). A medição só
        acontece aqui — é uma ação explícita do utilizador, não corre em cada
        geração. Vozes do banco ficam de fora: foram escolhidas por categoria.
        """
        from tts.f0_calibration import ancora_fora_da_faixa

        stale = []
        for cid, cdata in self.characters.items():
            if not isinstance(cdata, dict) or not cdata.get("ref_audio"):
                continue
            if str(cdata.get("voice_mode") or "").strip().lower() == "design":
                continue
            if self.anchor_is_stale(cdata) or ancora_fora_da_faixa(cdata):
                stale.append(cid)
        return stale

    def regenerate_voice_anchors(self):
        """Recria as âncoras de voz das personagens cuja descrição mudou.

        A âncora é gerada a partir da descrição: se esta for editada ou
        normalizada (como na passagem das vozes para PT-PT), a âncora antiga
        tem de ser largada, senão o áudio continuava com as características
        velhas. Corre numa thread e grava os novos caminhos na análise.
        """
        if self._voices_active:
            self.log("⏳ Já há uma regeneração de âncoras em curso.")
            return
        if (getattr(self, "_analysis_active", False)
                or getattr(self, "_generation_active", False)
                or getattr(self, "_correction_active", False)
                or getattr(self, "_sounds_active", False)):
            self.log("⏳ Espera que a análise/geração/sons termine antes de regerar âncoras.")
            return
        if not self.characters:
            self.ui_show_warning(
                "Atenção", "Carrega uma análise antes de regerar âncoras."
            )
            return
        if not getattr(self.tts, "supports_voice_design", False):
            self.log(
                f"⚠️ O motor {engine_label(getattr(self.tts, 'engine_id', ''))} "
                "não gera âncoras por descrição — nada a regerar."
            )
            return

        # Ler descrições/nomes dos widgets na thread da UI (Tkinter não é
        # thread-safe) antes de partir para a thread de trabalho.
        self.ui_read_character_values()
        stale = self.stale_anchor_characters()
        if not stale:
            self.log(
                "✅ Nenhuma âncora desatualizada: todas correspondem às "
                "descrições de voz atuais."
            )
            return

        self.log(f"🔁 {len(stale)} âncora(s) de voz a regerar "
                 f"(descrição alterada ou voz fora do género/idade):")
        from tts.f0_calibration import (
            ancora_fora_da_faixa, faixa_f0, genero_e_idade,
        )
        for cid in stale:
            cdata = self.characters.get(cid) or {}
            motivo = ""
            if ancora_fora_da_faixa(cdata):
                faixa = faixa_f0(*genero_e_idade(cdata)) or (0.0, 0.0)
                motivo = (f" — voz fora da faixa "
                          f"{faixa[0]:.0f}-{faixa[1]:.0f} Hz")
            self.log(f"   • {cid}: {Path(str(cdata.get('ref_audio') or '')).name}"
                     f"{motivo}")

        self._voices_active = True
        self._stop_event.clear()
        for action in ("analyze", "generate", "correct", "audit", "sounds", "voices"):
            self.ui_set_action_enabled(action, False)
        self.ui_set_action_enabled("stop", True)
        threading.Thread(
            target=self._run_anchor_regeneration, args=(stale,), daemon=True
        ).start()

    def _run_anchor_regeneration(self, stale: list[str]):
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        try:
            loop.run_until_complete(self._regenerate_anchors(stale))
        except Exception as exc:
            logger.exception("Falha ao regerar âncoras de voz")
            self.log(f"❌ Falha ao regerar âncoras: {exc}")
        finally:
            loop.close()
            self._finish_anchor_regeneration()

    def _finish_anchor_regeneration(self):
        def restore():
            self._voices_active = False
            for action in ("analyze", "generate", "correct", "audit", "sounds", "voices"):
                self.ui_set_action_enabled(action, True)
            self.ui_set_action_enabled("stop", False)

        self.ui_after(0, restore)

    def prepare_bank_anchors(self, cids: list[str]) -> None:
        """Prepara já as âncoras das vozes do banco acabadas de atribuir.

        «Vozes automáticas» escolhe as vozes, mas a cópia da gravação para a
        âncora só acontecia no ▶/GERAR seguinte; até lá o painel ficava em
        «voz do banco (por preparar)». Aqui a cópia é feita em segundo plano,
        sem carregar o VoiceDesign: o banco já tem a gravação. As cópias correm
        em paralelo (até `BANK_ANCHOR_WORKERS` de cada vez) para um elenco
        grande ficar pronto mais depressa.
        """
        alvos = [str(cid) for cid in (cids or [])
                 if str(cid) in getattr(self, "characters", {})]
        if not alvos:
            return
        if getattr(self, "_voices_active", False):
            self.log("⏳ Já há uma preparação/regeração de âncoras em curso.")
            return
        if (getattr(self, "_analysis_active", False)
                or getattr(self, "_generation_active", False)
                or getattr(self, "_correction_active", False)
                or getattr(self, "_sounds_active", False)):
            self.log(
                "⏳ Espera que a análise/geração/sons termine antes de "
                "preparar as âncoras."
            )
            return

        self._voices_active = True
        self._stop_event.clear()
        for action in ("analyze", "generate", "correct", "audit", "sounds", "voices"):
            self.ui_set_action_enabled(action, False)
        self.ui_set_action_enabled("stop", True)
        threading.Thread(
            target=self._run_bank_anchor_preparation,
            args=(alvos,), daemon=True,
        ).start()

    def _run_bank_anchor_preparation(self, cids: list[str]):
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        try:
            loop.run_until_complete(self._prepare_bank_anchors(cids))
        except Exception as exc:                                 # noqa: BLE001
            logger.exception("Falha ao preparar âncoras do banco")
            self.log(f"❌ Falha ao preparar âncoras do banco: {exc}")
        finally:
            loop.close()
            self._finish_anchor_regeneration()

    async def _prepare_bank_anchors(self, cids: list[str]) -> None:
        total = len(cids)
        workers = max(1, int(BANK_ANCHOR_WORKERS or 1))
        self.log(
            f"⚓ A preparar {total} âncora(s) de voz do banco "
            f"({min(workers, total)} em paralelo)…"
        )
        semaforo = asyncio.Semaphore(workers)
        travo = asyncio.Lock()
        feitas = 0
        sem_voz_do_banco: list[str] = []
        copia_do_banco = getattr(self.tts, "copy_bank_anchor", None)

        async def copiar(cid: str, cdata: dict) -> bool:
            """Uma âncora: só disco, em thread (o VoiceDesign fica de fora)."""
            if callable(copia_do_banco):
                await asyncio.to_thread(copia_do_banco, cid, cdata)
            else:
                # Motor sem o atalho: a via normal, como antes (pode ser mais
                # lenta, mas o resultado é o mesmo).
                await self.tts.ensure_anchor(cid, cdata)
            ref = str(cdata.get("ref_audio") or "")
            return bool(ref) and Path(ref).is_file()

        async def preparar(cid: str) -> None:
            nonlocal feitas
            cdata = self.characters.get(cid)
            tem_voz = isinstance(cdata, dict) and bool(cdata.get("bank_voice"))
            pronta = False
            if tem_voz and not self._stop_event.is_set():
                async with semaforo:
                    if not self._stop_event.is_set():
                        pronta = await copiar(cid, cdata)
            async with travo:
                feitas += 1
                posicao = feitas
                if pronta:
                    self.log(
                        f"   ⚓ {posicao}/{total} {cid} → "
                        f"{Path(str(cdata.get('ref_audio'))).name}"
                    )
                elif tem_voz and not self._stop_event.is_set():
                    sem_voz_do_banco.append(cid)
            self.set_progress(
                posicao / total, f"Âncora {posicao}/{total}: {cid}"
            )

        # Todos os cids entram de uma vez; o semáforo é que limita quantos
        # estão realmente a copiar. Um elenco grande não abre centenas de
        # threads de uma vez.
        await asyncio.gather(*(preparar(cid) for cid in cids))

        if sem_voz_do_banco and not self._stop_event.is_set():
            # O banco não resolveu estas personagens: a cadeia normal do motor
            # ainda pode usar a referência PT-PT ou o VoiceDesign. Fica uma de
            # cada vez porque pode carregar o modelo (não é seguro em
            # paralelo).
            self.log(
                f"🎨 {len(sem_voz_do_banco)} sem âncora do banco — a tentar a "
                "referência PT-PT/VoiceDesign (uma de cada vez)…"
            )
            for cid in sem_voz_do_banco:
                if self._stop_event.is_set():
                    break
                cdata = self.characters.get(cid)
                if not isinstance(cdata, dict):
                    continue
                try:
                    await self.tts.ensure_anchor(cid, cdata)
                except Exception as exc:                         # noqa: BLE001
                    logger.warning("Âncora do banco de %s falhou: %s", cid, exc)

        prontas = 0
        for cid in cids:
            cdata = self.characters.get(cid)
            ref = (str(cdata.get("ref_audio") or "")
                   if isinstance(cdata, dict) else "")
            if ref and Path(ref).is_file():
                prontas += 1
            elif not self._stop_event.is_set():
                self.log(
                    f"   ⚠️ {cid}: âncora não ficou pronta "
                    "(usará VoiceDesign na próxima geração)."
                )

        if prontas:
            self._persist_anchor_paths()
        if self._stop_event.is_set():
            self.set_progress(prontas / total, "Preparação interrompida.")
            self.log(
                f"⏸️ Preparação interrompida: {prontas}/{total} âncora(s) "
                "pronta(s)."
            )
        else:
            self.set_progress(1.0, "Âncoras do banco preparadas.")
            self.log(
                f"✅ Âncoras do banco: {prontas}/{total} "
                f"(falhas: {total - prontas})."
            )
        # O painel mostra o estado da voz: passa de «por preparar» a pronto.
        self.ui_after(0, self._display_characters)

    async def _regenerate_anchors(self, stale: list[str]):
        from tts.vram_manager import log_vram

        # As âncoras antigas saem do disco: sem isto ficariam a ser movidas
        # para voices/<livro>/ na exportação seguinte, alimentando a voz velha.
        discard = getattr(self.tts, "discard_stale_anchor", None)
        removed: list[str] = []
        if callable(discard):
            for cid in stale:
                cdata = self.characters.get(cid)
                if isinstance(cdata, dict):
                    removed.extend(discard(cid, cdata) or [])

        # As vozes do banco são atribuídas ao elenco de uma só vez (sem
        # repetições) e o VoiceDesign só é carregado se alguma personagem ainda
        # precisar dele — com o banco, a maioria das âncoras nem toca no modelo.
        prepare = getattr(self.tts, "prepare_anchors", None)
        if callable(prepare):
            atribuidas = await prepare(self.characters)
            if atribuidas:
                self.log(f"🎙️ {atribuidas} voz(es) do banco de vozes "
                         "atribuídas ao elenco (uma por personagem).")
        else:
            self.log("⚓ A carregar o VoiceDesign para regerar as âncoras...")
            await self.tts.load_voicedesign()

        total = len(stale)
        done = failed = 0
        for i, cid in enumerate(stale, 1):
            if self._stop_event.is_set():
                self.log(f"⏸️ Regeração de âncoras interrompida em {i-1}/{total}.")
                break
            self.set_progress(i / total, f"Âncora {i}/{total}: {cid}")
            cdata = self.characters.get(cid)
            if not isinstance(cdata, dict):
                continue
            try:
                await self.tts.ensure_anchor(cid, cdata)
            except Exception as exc:
                logger.warning("Âncora de %s falhou: %s", cid, exc)
            if cdata.get("ref_audio"):
                done += 1
                self.log(
                    f"   ⚓ {i}/{total} {cid} → {Path(str(cdata['ref_audio'])).name}"
                )
            else:
                failed += 1
                self.log(
                    f"   ⚠️ {i}/{total} {cid}: âncora não ficou pronta "
                    "(usará VoiceDesign por segmento)."
                )

        self.tts.release_voicedesign()
        log_vram(self.log)
        if removed:
            self.log(f"🧹 Âncora(s) antiga(s) removida(s): {len(removed)}.")
            for path in removed:
                logger.info("Âncora removida: %s", path)
        self.log(f"✅ Âncoras regeradas: {done}/{total} (falhas: {failed}).")
        self.set_progress(1.0, "Âncoras regeradas.")
        self._persist_anchor_paths()
        # O painel mostra o estado da voz: passa a ✅ nas âncoras regeradas.
        self.ui_after(0, self._display_characters)
        if done:
            self.log(
                "💡 O áudio em cache destas falas fica inválido (a chave de "
                "cache inclui a descrição) e é regerado na próxima geração."
            )

    def _persist_f0_calibration(self, resultados: dict | None) -> int:
        """Guarda na análise o deslocamento de F0 aplicado a cada personagem.

        É o que permite ao ▶ reutilizar exatamente o mesmo desvio do M4B. Não
        falha a geração: sem análise guardada (ou sem alterações), devolve 0 e
        o preview volta a medir a amostra para o alvo.
        """
        path = self.__dict__.get("current_analysis_file")
        if not path and getattr(self, "file_path", ""):
            candidate = get_analysis_path(self.file_path)
            if candidate.exists():
                path = str(candidate)
        if not path or not Path(path).is_file() or not resultados:
            return 0
        characters = getattr(self, "characters", {}) or {}
        calibracoes = {}
        for cid in resultados:
            cdata = characters.get(cid) if isinstance(characters, dict) else None
            if not isinstance(cdata, dict):
                continue
            cal = cdata.get("f0_calibracao")
            if isinstance(cal, dict):
                calibracoes[cid] = cal
        if not calibracoes:
            return 0
        try:
            saved = update_analysis_f0_calibration(str(path), calibracoes)
        except Exception as exc:                                 # noqa: BLE001
            logger.warning("Não foi possível guardar a calibração de F0: %s", exc)
            return 0
        if saved:
            self.log(
                f"💾 F0 final guardado em {Path(path).name} "
                f"({saved} personagem(ns)); o ▶ reutiliza o mesmo deslocamento."
            )
        return saved

    def _persist_anchor_paths(self):
        """Guarda na análise os caminhos das âncoras novas (com backup)."""
        analysis = self.current_analysis_file
        if not analysis or not Path(analysis).is_file():
            return
        try:
            if update_analysis_characters(
                str(analysis), self.characters,
                note="âncoras de voz regeradas (descrição alterada)",
            ):
                self.log(
                    f"💾 Vozes atualizadas em {Path(analysis).name} (backup .json.bak)."
                )
        except Exception as exc:
            logger.warning("Não foi possível guardar as âncoras na análise: %s", exc)

    # ═══════════════════════════════════════════════════════════════════════════
    # FASE 2: EXIBIR PERSONAGENS / SONS
    # ═══════════════════════════════════════════════════════════════════════════
    def _display_characters(self):
        if self._production_mode == "narrator":
            return
        self.ui_render_characters()

    def _display_sound_events(self):
        if self._production_mode != "cinema" or not self.sound_events:
            return
        self.ui_render_sounds()

    # ── Instantes dos efeitos sonoros (pré-visualização no painel) ──────
    def _preview_speed(self) -> float:
        """Velocidade global atual (slider), clampada como o motor a aplica."""
        try:
            speed = float(self.ui_get_speed())
        except Exception:
            speed = 1.0
        if not (speed > 0) or speed != speed:  # <=0 ou NaN
            return 1.0
        return max(TTS_PACE_MIN, min(TTS_PACE_MAX, speed))

    def _preview_voice_seconds(self, index: int, seg: dict,
                               speed: float) -> float | None:
        """Duração real do WAV do segmento, se já estiver gerado a esta velocidade.

        O sidecar do segmento guarda a chave de voz com a velocidade usada na
        geração; comparar a chave atual (a esta velocidade) é o que impede o
        painel de medir um ficheiro gerado a 0.8x e mostrá-lo como se fosse
        desta velocidade.
        """
        tts = self.__dict__.get("tts")
        if tts is None or not hasattr(tts, "segment_cache_path"):
            return None
        try:
            if not tts.is_segment_cached(
                index, str(seg.get("text", "")),
                self._segment_voice_key(seg, speed),
            ):
                return None
            seconds = audio_duration(tts.segment_cache_path(index))
        except Exception as exc:  # cache ilegível não pode partir o painel
            logger.debug("Duração do segmento %s indisponível: %s", index, exc)
            return None
        return seconds if seconds > 0 else None

    def _build_sound_preview(self, speed: float) -> dict:
        """Janelas temporais da narração a esta velocidade (ver sound_cue_preview)."""
        entries = []
        scales: dict[int, float] = {}
        exact_by_index: dict[int, bool] = {}
        measured = 0
        estimated = 0
        exact_prefix = True

        tts = self.__dict__.get("tts")
        if tts is not None and hasattr(tts, "set_book_namespace"):
            # Sem isto, `segment_cache_path` pode apontar para a pasta de outro
            # livro (a app acabada de arrancar não sabe o namespace) e a
            # pré-visualização mediria ficheiros alheios.
            try:
                tts.set_book_namespace(
                    self._book_namespace(),
                    sample_texts=[str(seg.get("text", ""))
                                  for seg in self.segments
                                  if isinstance(seg, dict)],
                )
            except Exception as exc:
                logger.debug("Namespace do cache indisponível: %s", exc)

        for index, seg in enumerate(self.segments):
            if not isinstance(seg, dict) or self._is_dialogue_tag(seg):
                continue
            scale = segment_time_scale(seg, speed)
            scales[index] = scale
            text = str(seg.get("text", "")).strip()
            if text and not self._is_break(seg):
                seconds = self._preview_voice_seconds(index, seg, speed)
                if seconds is None:
                    # Estimativa de leitura do motor (15 caracteres por
                    # segundo a pace 1.0); escalada pelo pace do segmento e
                    # pela velocidade global, como o áudio real.
                    exact_prefix = False
                    estimated += 1
                    seconds = max(
                        0.05, len(text) / TTS_CHARS_PER_SECOND * scale
                    )
                else:
                    measured += 1
                entries.append({
                    # Entradas sintéticas: a duração vem sempre explícita, o
                    # caminho é só a etiqueta do segmento na matriz.
                    "path": f"<segmento {index}>",
                    "segment_index": index,
                    "kind": "voice",
                    "duration": float(seconds),
                })
            try:
                pause_s = float(pause_seconds(seg) or 0.0)
            except Exception:
                pause_s = 0.0
            if pause_s > 0:
                entries.append({
                    "path": f"<pausa {index}>",
                    "segment_index": index,
                    "kind": "pause",
                    "duration": pause_s,
                })
            exact_by_index[index] = exact_prefix

        timeline = build_cinema_timeline(
            self.segments, [], entries,
            sfx_resolver=lambda _name: None,
            music_resolver=lambda _name: None,
            log_fn=lambda _message: None,
            narration_speed=speed,
        )
        windows = {}
        for window in timeline.get("segments", []):
            index = window.get("index")
            windows[index] = {
                **window,
                "scale": scales.get(index, 1.0),
                "exact": bool(exact_by_index.get(index, False)),
            }
        return {
            "speed": speed,
            "windows": windows,
            "total_seconds": float(timeline.get("total_seconds", 0.0) or 0.0),
            "measured": measured,
            "estimated": estimated,
        }

    def _place_sound_offsets(self) -> int:
        """Coloca os efeitos na palavra da ação (análises antigas sem offset).

        A análise guardava o som e a posição, mas não o instante: os cues
        "during" caíam todos no início do segmento, e um tiro disparado a meio
        da frase ouvia-se antes de ela começar. O instante sai do texto
        (`cinema/sound_triggers.py`) e é escrito nos eventos logo no
        carregamento, para o painel mostrar o mesmo que o M4B vai tocar.
        """
        try:
            colocados = backfill_sfx_offsets(self.segments, self.sound_events)
            # Análise antiga guardou o som genérico ("scream") para toda a
            # gente: o sujeito da frase decide a variante (grito de mulher,
            # de homem, de criança).
            variantes = apply_voice_variants(self.segments, self.sound_events)
        except Exception as exc:                     # nunca impede o load
            logger.warning("Não foi possível colocar os sons no texto: %s", exc)
            return 0
        if colocados:
            self.log(f"🎯 {colocados} efeito(s) presos à palavra da ação.")
        if variantes:
            self.log(f"🗣️ {variantes} som(ns) de voz com a variante de quem o faz "
                     "(homem/mulher/criança).")
        return colocados

    def sound_cue_preview(self) -> dict:
        """Janelas da narração onde cada efeito sonoro vai cair.

        A matriz é construída pela MESMA função do exportador
        (`build_cinema_timeline`), com as durações reais dos segmentos já
        gerados à velocidade atual e, para os que ainda faltam, com a
        estimativa de leitura. Um segmento estimado — e todos os que vêm
        depois dele — marcam `exact=False`, porque o instante absoluto deixa
        de ser garantido.
        """
        speed = self._preview_speed()
        key = (id(self.segments), len(self.segments), round(speed, 3))
        cached = self.__dict__.get("_sound_preview")
        if cached and cached[0] == key:
            return cached[1]
        context = self._build_sound_preview(speed)
        self._sound_preview = (key, context)
        return context

    def _preview_source_seconds(self, name: str) -> float:
        """Duração do ficheiro do som (0.0 se não existir na pasta de sons)."""
        name = str(name or "").strip()
        if not name:
            return 0.0
        cache = self.__dict__.get("_sound_preview_sources")
        if cache is None:
            cache = {}
            self._sound_preview_sources = cache
        if name not in cache:
            try:
                path = get_db().find_effect(name)
                cache[name] = audio_duration(path) if path else 0.0
            except Exception:
                cache[name] = 0.0
        return cache[name]

    def sound_cue_instant(self, segment_index: int, *, name: str = "",
                          duration: float = 0.0, position: str = "during",
                          offset_s: float = 0.0,
                          context: dict | None = None) -> dict | None:
        """Instante (s) em que este cue cai na narração, com o offset indicado.

        Usa a regra de colocação do exportador (`cue_timing`), pelo que o
        número mostrado no painel é o que o M4B vai reproduzir. O offset é
        contado em segundos do texto natural e escalado pela velocidade — a
        mesma palavra a 0.8x está mais tarde e mais longa.
        """
        context = context if context is not None else self.sound_cue_preview()
        try:
            window = (context.get("windows") or {}).get(int(segment_index))
        except (TypeError, ValueError):
            window = None
        if not window:
            return None
        try:
            info = cue_timing(
                window,
                position=str(position or "during"),
                offset_s=offset_s,
                duration=max(0.0, float(duration or 0.0)),
                scale=float(window.get("scale", 1.0) or 1.0),
                source_seconds=self._preview_source_seconds(name),
                name=str(name or ""),
            )
        except (TypeError, ValueError) as exc:
            logger.debug("Instante indisponível para o segmento %s: %s",
                         segment_index, exc)
            return None
        info["exact"] = bool(window.get("exact"))
        info["narration_seconds"] = float(context.get("total_seconds", 0.0) or 0.0)
        info["speed"] = float(context.get("speed", 1.0) or 1.0)
        info["segment_index"] = int(segment_index)
        info["position"] = str(position or "during")
        return info

    def _invalidate_sound_preview(self):
        """Esquece as janelas em cache (geração/download mudaram o áudio)."""
        self._sound_preview = None
        self._sound_preview_sources = None

    def _refresh_sound_instants(self):
        """Recolhe o painel e volta a mostrar os instantes (thread da GUI).

        Depois de gerar, as durações deixam de ser estimadas: os instantes
        passam a exatos e o painel tem de o refletir. As edições escritas nos
        widgets são recolhidas primeiro para não se perderem no redesenho.
        """
        self._invalidate_sound_preview()
        try:
            events = self.ui_read_sound_values()
        except Exception as exc:
            logger.debug("Painel de sons indisponível: %s", exc)
            events = None
        if events:
            self.sound_events = events
        self._display_sound_events()

    # ── Download de sons em falta ─────────────────────────────────────
    def start_missing_sound_download(self):
        """Procura e descarrega sons/estilos que não existem em sounds/."""
        if self._sound_download_active:
            self.log("⏳ Já há um download de sons em curso.")
            return
        events = self.ui_read_sound_values() or self.sound_events
        if not events:
            self.ui_show_warning("Atenção", "Analisa os sons primeiro.")
            return

        db = get_db()
        names = []
        seen = set()
        for event in events:
            music = event.get("music") if isinstance(event, dict) else None
            if isinstance(music, dict):
                name = str(music.get("music") or music.get("sound") or "").strip()
                key = (name.casefold(), "music")
                if (name and key not in seen
                        and is_downloadable(name, "music")
                        and db.find_music(name) is None):
                    seen.add(key)
                    names.append((name, "music"))
            sounds = event.get("sounds", []) if isinstance(event, dict) else []
            for sound in sounds or []:
                name = str((sound or {}).get("sound") or "").strip()
                key = (name.casefold(), "sfx")
                if (name and key not in seen
                        and is_downloadable(name, "sfx")
                        and db.find_effect(name) is None):
                    seen.add(key)
                    names.append((name, "sfx"))

        if not names:
            self.log("✅ Todos os sons e estilos de música já existem na pasta.")
            self.ui_show_info("Sons", "Não há sons em falta para descarregar.")
            return

        if not self.ui_ask_yes_no(
            "Descarregar sons em falta",
            f"Foram encontrados {len(names)} sons/estilos sem ficheiro local.\n\n"
            "Serão procurados no Openverse (CC0 / CC BY) e guardados em sounds/. "
            "CC BY exige atribuição; o registo fica em ATTRIBUTIONS.jsonl.\n\n"
            "Isto pode demorar alguns minutos. Continuar?",
        ):
            return

        self._sound_download_active = True
        self.sound_events = events
        self.log(f"⬇️ A descarregar todos os {len(names)} som(ns) em falta...")
        threading.Thread(
            target=self._run_missing_sound_download,
            args=(names,), daemon=True,
        ).start()

    def download_sound_by_name(self, name: str, kind: str = "sfx"):
        """Descarrega um som individual (botão ⬇️ ao lado do evento)."""
        name = str(name or "").strip()
        if not name:
            return
        if not is_downloadable(name, kind):
            self.ui_show_warning(
                "Som", "Este nome não corresponde a um som reproduzível."
            )
            return
        if self._sound_download_active:
            self.log("⏳ Já há um download de sons em curso.")
            return
        self._sound_download_active = True
        threading.Thread(
            target=self._run_single_sound_download,
            args=(name, kind), daemon=True,
        ).start()

    def _run_single_sound_download(self, name: str, kind: str):
        try:
            result = download_sound(name, kind, log_fn=self.log)
            if result.get("status") == "exists":
                self.log(f"✅ '{name}' já existia na pasta de sons.")
        except Exception as exc:
            logger.debug("Download individual falhou: %s", exc)
            self.log(f"⚠️ Não foi possível descarregar '{name}': {exc}")
        finally:
            self._after_sound_download()

    def _run_missing_sound_download(self, names: list[tuple[str, str]]):
        try:
            results = download_missing(
                names, limit=0, pause_s=0.45, log_fn=self.log,
            )
            downloaded = sum(1 for r in results if r.get("status") == "downloaded")
            errors = sum(1 for r in results if r.get("status") == "error")
            self.log(
                f"📥 Downloads concluídos: {downloaded} novo(s), {errors} falha(s)."
            )
            for result in results:
                if result.get("status") == "error":
                    self.log(f"   ⚠️ {result.get('name')}: {result.get('error')}")
        except Exception as exc:
            logger.exception("Erro no download de sons: %s", exc)
            self.log(f"❌ Download de sons: {exc}")
        finally:
            self._after_sound_download()

    def _after_sound_download(self):
        """Recarrega o índice e atualiza o painel depois de qualquer download."""
        try:
            # Um som novo tem duração própria: os instantes passam a poder
            # levar em conta o limite ao áudio que existe.
            self._invalidate_sound_preview()
            db = get_db()
            db.reload()
            total = db.total
            self.ui_after(
                0, lambda: self.ui_set_sounds_db(
                    f"DB: {total} sons disponíveis"
                )
            )
            self.ui_after(0, self._display_sound_events)
        finally:
            self._sound_download_active = False

    # ═══════════════════════════════════════════════════════════════════════════
    # FASE 3: GERAR AUDIOBOOK
    # ═══════════════════════════════════════════════════════════════════════════
    def _snapshot_ui_state(self):
        """
        Lê os valores editáveis da GUI na thread principal.

        BUG CORRIGIDO: _generate_audiobook corre numa thread de trabalho mas
        lia self.speed_slider/speed/entry_title/_desc_entry/_name_var
        diretamente. Nem Tkinter nem Qt são thread-safe; agora os valores são
        copiados aqui, antes de lançar a thread.
        """
        try:
            self._gen_speed = max(0.5, min(2.0, float(self.ui_get_speed())))
        except Exception:
            self._gen_speed = 1.0
        self._gen_title = (self.ui_get_title() or "Audiobook").strip()
        self._gen_author = (self.ui_get_author() or "IA").strip()
        self._gen_model = self.ui_get_model() or self.model_name
        self._capture_book_meta()

        self.ui_read_character_values()

        try:
            self._gen_sound_events, _ = strip_events_effects(
                self.segments, self.ui_read_sound_values()
            )
        except Exception:
            self._gen_sound_events, _ = strip_events_effects(
                self.segments, self.sound_events
            )

    def _save_book_meta_after(self, saved) -> None:
        """Acrescenta título/autor/capa a uma análise acabada de gravar.

        Separado de `save_analysis` para os frontends/testes que substituem
        essa função com a assinatura de 5 argumentos continuarem a funcionar.
        """
        if not saved:
            return
        title = getattr(self, "book_title", "")
        author = getattr(self, "book_author", "")
        cover = getattr(self, "cover_path", "")
        if not (title or author or cover):
            return
        try:
            update_analysis_meta(
                str(saved), title=title, author=author, cover_path=cover,
            )
        except Exception as exc:
            logger.warning("Não foi possível guardar os metadados do livro: %s", exc)

    def _capture_book_meta(self):
        """Copia título/autor dos widgets para o controlador (thread da GUI).

        A geração e a análise correm fora da thread da GUI e não podem ler
        QLineEdit/Entry; estes valores passam a estar disponíveis em
        `book_title`/`book_author` para `save_analysis`.
        """
        try:
            title = (self.ui_get_title() or "").strip()
            author = (self.ui_get_author() or "").strip()
        except Exception:
            return
        if title:
            self.book_title = title
        self.book_author = author

    def _book_hash(self) -> str:
        """Hash estável do livro (texto em memória ou caminho do ficheiro)."""
        if self.raw_text:
            return compute_book_hash(self.raw_text)
        if self.file_path:
            return compute_book_hash(str(Path(self.file_path).resolve()))
        return ""

    # ── capítulos previstos (antes de exportar o M4B) ──────────────────────
    def chapter_titles_path(self) -> Path | None:
        """Ficheiro com os títulos de capítulo corrigidos deste livro."""
        return titles_path_for(getattr(self, "current_analysis_file", "") or "")

    def _saved_cinema_timeline(self) -> dict | None:
        """Timeline Cinema já exportada para este livro (instantes exatos)."""
        try:
            book_hash = self._book_hash()
        except Exception:                                        # noqa: BLE001
            book_hash = ""
        if not book_hash:
            return None
        best = None
        try:
            candidates = sorted(OUTPUT_DIR.glob("*.cinema.json"))
        except OSError:
            return None
        for path in candidates:
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
                stamp = path.stat().st_mtime
            except (OSError, ValueError):
                continue
            if not isinstance(data, dict) or data.get("book_hash") != book_hash:
                continue
            # Entre várias exportações do mesmo livro, a mais completa é a que
            # descreve o audiobook; um ensaio de 20 min não pode dar tempos
            # curtos na pré-visualização (o mtime só desempata).
            try:
                total = float(data.get("total_seconds") or 0.0)
            except (TypeError, ValueError):
                total = 0.0
            score = (total, stamp)
            if best is None or score > best[0]:
                best = (score, data)
        return best[1] if best else None

    def preview_chapters(self) -> tuple[list[dict], bool]:
        """Capítulos previstos e se os instantes são exatos.

        Com uma timeline Cinema já exportada deste livro, os tempos são os
        reais; sem ela, são estimados a partir do texto — sempre antes de
        qualquer geração, para a divisão ser revista sem gastar GPU.
        """
        segments = getattr(self, "segments", None) or []
        if not segments:
            return [], False
        book = str(getattr(self, "file_path", "") or "")
        timeline = self._saved_cinema_timeline()
        if timeline:
            chapters = chapter_marks(timeline, segments, book)
            if chapters:
                return chapters, True
        chapters = estimate_chapter_marks(
            segments, book, speed=self._preview_speed()
        )
        return chapters, False

    def show_chapters(self):
        """Abre a lista de capítulos prevista (ação da GUI)."""
        chapters, exact = self.preview_chapters()
        if not chapters:
            self.ui_show_warning(
                "Capítulos",
                "Sem capítulos para este livro: não há índice utilizável nem "
                "cabeçalhos de secção narrados. O M4B sai na mesma, sem faixa "
                "de capítulos.",
            )
            return
        self.ui_show_chapters(chapters, exact)

    def save_chapter_titles(self, titles: list) -> bool:
        """Guarda títulos corrigidos; são aplicados na próxima exportação."""
        path = self.chapter_titles_path()
        if path is None:
            self.ui_show_warning(
                "Capítulos",
                "Guarda ou carrega a análise do livro antes de corrigir "
                "os títulos.",
            )
            return False
        if not write_chapter_titles(path, titles):
            self.ui_show_warning("Capítulos",
                                 "Não foi possível guardar os títulos.")
            return False
        self.log(f"🔖 Títulos de capítulos guardados em {path.name} "
                 "(aplicados na próxima exportação).")
        return True

    def _chapter_titles_for_export(self) -> list | None:
        """Títulos corrigidos, ou None quando não há correções guardadas."""
        path = self.chapter_titles_path()
        titles = read_chapter_titles(path) if path is not None else []
        return titles or None

    @staticmethod
    def _format_cache_bytes(size: int) -> str:
        size = max(0, int(size or 0))
        if size >= 1_000_000:
            return f"{size / 1_000_000:.1f} MB"
        if size >= 1_000:
            return f"{size / 1_000:.0f} KB"
        return f"{size} B"

    @staticmethod
    def _format_saved_seconds(seconds: float) -> str:
        """Formata a poupança de Ollama para o painel de análise."""
        try:
            seconds = max(0.0, float(seconds or 0))
        except (TypeError, ValueError):
            seconds = 0.0
        if seconds < 1:
            return "≈ menos de 1 s"
        if seconds < 60:
            return f"≈ {seconds:.0f} s"
        if seconds < 3600:
            return f"≈ {seconds / 60:.0f} min"
        return f"≈ {seconds / 3600:.1f} h"

    @staticmethod
    def _cache_saved_seconds(metrics: dict, source_chars: int = 0) -> float:
        """Tempo poupado pelo cache, incluindo a estimativa de caches antigos."""
        try:
            saved = max(0, int(metrics.get("saved_ms", 0) or 0)) / 1000.0
        except (TypeError, ValueError):
            saved = 0.0
        fallback_chars = max(0, int(metrics.get("unmeasured_chapter_chars", 0) or 0))
        source_chars = max(0, int(source_chars or 0))
        if metrics.get("unmeasured_phase1_hits", 0):
            fallback_chars += source_chars
        if metrics.get("unmeasured_alias_hits", 0):
            fallback_chars += min(source_chars, 5000)
        return saved + fallback_chars / _CACHE_FALLBACK_CHARS_PER_SECOND

    @staticmethod
    def _format_signed_hits(value: int) -> str:
        if value > 0:
            return f"+{value} {'hit' if value == 1 else 'hits'}"
        if value < 0:
            value = abs(value)
            return f"−{value} {'hit' if value == 1 else 'hits'}"
        return "0 hits"

    @staticmethod
    def _format_signed_seconds(value: float) -> str:
        try:
            value = float(value or 0)
        except (TypeError, ValueError):
            return "0 s"
        if abs(value) < 0.5:
            return "0 s"
        sign = "+" if value > 0 else "−"
        return sign + AudiobookController._format_saved_seconds(
            abs(value)
        ).removeprefix("≈ ")

    def _cache_previous_text(self, previous: dict, hits: int,
                             saved_seconds: float) -> str:
        """Linha de comparação com a retoma anterior do mesmo livro."""
        try:
            prev_hits = max(0, int(previous.get("hits", 0) or 0))
            prev_saved = previous.get("saved_seconds")
            if prev_saved is None:
                prev_saved = max(
                    0, int(previous.get("saved_ms", 0) or 0)
                ) / 1000.0
            prev_saved = max(0.0, float(prev_saved or 0))
        except (TypeError, ValueError):
            prev_hits, prev_saved = 0, 0.0

        status = previous.get("status")
        status_txt = {
            "stopped": " (interrompida)",
            "error": " (falhou)",
        }.get(status, "")
        return (
            f"📊 Retoma anterior{status_txt}: {prev_hits} hits · "
            f"{self._format_saved_seconds(prev_saved)} · "
            f"Δ {self._format_signed_hits(hits - prev_hits)} / "
            f"{self._format_signed_seconds(saved_seconds - prev_saved)}"
        )

    def _cache_metrics_text(self, book_hash: str, total_chapters: int = 0) -> str:
        """Resumo legível dos hits, tamanho, escritas e tempo poupado no cache."""
        # Consulta só o índice: o LRU pendente não muda bytes nem ficheiros e
        # deve continuar a ser gravado em lote (ou pelo flush periódico).
        files, total_bytes = cache_size(book_hash, flush=False)
        metrics = get_cache_metrics()
        chapter_hits = metrics["chapter_hits"]
        if total_chapters:
            details = [f"{chapter_hits}/{total_chapters} capítulos"]
        else:
            details = [f"{chapter_hits} capítulos"]
        if metrics["phase1_hits"]:
            details.append("fase 1")
        if metrics["alias_hits"]:
            details.append("aliases")

        hits = metrics["hits"]
        writes = metrics["sqlite_writes"]
        rows = metrics["sqlite_rows"]
        text = (
            f"📦 Cache: {hits} {'hit' if hits == 1 else 'hits'} "
            f"({' + '.join(details)}) · "
            f"{files} {'ficheiro' if files == 1 else 'ficheiros'} · "
            f"{self._format_cache_bytes(total_bytes)} · "
            f"{writes} {'escrita' if writes == 1 else 'escritas'} SQLite "
            f"({rows} {'linha' if rows == 1 else 'linhas'})"
        )
        # Tempo medido nas análises que criaram as entradas. Para caches
        # antigos não há `analysis_seconds`; usa-se o volume de texto como
        # estimativa conservadora (capítulos exatos, Fase 1 pelo texto atual
        # e aliases pelo excerto de 5000 chars que o prompt envia).
        source_chars = len(getattr(self, "raw_text", "") or "")
        saved_seconds = self._cache_saved_seconds(metrics, source_chars)

        if hits:
            text += (
                f"\n⏱️ Tempo de Ollama poupado: "
                f"{self._format_saved_seconds(saved_seconds)}"
            )

        previous = getattr(self, "_cache_previous_run", None)
        if previous:
            text += "\n" + self._cache_previous_text(
                previous, hits, saved_seconds
            )
        return text

    def _record_cache_history(self, status: str, duration_seconds: float):
        """Persiste a fotografia desta retoma, sem nunca parar a análise."""
        book_hash = self._cache_metrics_book_hash
        if not book_hash:
            return
        try:
            files, total_bytes = cache_size(book_hash, flush=False)
            metrics = get_cache_metrics()
            source_chars = len(getattr(self, "raw_text", "") or "")
            entry = record_cache_history(
                book_hash, metrics,
                total_chapters=self._cache_metrics_total_chapters,
                cache_files=files,
                cache_bytes=total_bytes,
                model_name=self.model_name,
                status=status,
                duration_seconds=duration_seconds,
                saved_seconds=self._cache_saved_seconds(
                    metrics, source_chars
                ),
            )
            if entry:
                self.log("📊 Histórico de cache desta retoma guardado.")
        except Exception as exc:
            logger.debug("Falha ao guardar histórico do cache: %s", exc)

    def _refresh_cache_metrics(self, book_hash: str, total_chapters: int = 0):
        """Calcula e envia as métricas para o painel, na thread da GUI."""
        try:
            text = self._cache_metrics_text(book_hash, total_chapters)
        except Exception as exc:
            logger.debug("Falha ao calcular métricas do cache: %s", exc)
            return
        try:
            self.ui_after(0, lambda: self.ui_set_cache_metrics(text))
        except Exception as exc:
            logger.debug("Falha ao agendar métricas do cache: %s", exc)

    def _start_cache_metrics_ticker(self,
                                    interval: float = _CACHE_METRICS_REFRESH_SECONDS):
        """Atualiza o rótulo das métricas enquanto a análise está a correr."""
        self._stop_cache_metrics_ticker()
        try:
            seconds = float(interval)
        except (TypeError, ValueError):
            seconds = _CACHE_METRICS_REFRESH_SECONDS
        if seconds <= 0:
            seconds = _CACHE_METRICS_REFRESH_SECONDS

        stop = threading.Event()
        self._cache_metrics_stop = stop

        def _tick() -> None:
            while not stop.wait(seconds):
                try:
                    book_hash = self._cache_metrics_book_hash
                    if book_hash:
                        self._refresh_cache_metrics(
                            book_hash, self._cache_metrics_total_chapters
                        )
                except Exception as exc:
                    # Métricas são observabilidade; nunca param a análise.
                    logger.debug("Ticker de métricas do cache falhou: %s", exc)

        thread = threading.Thread(
            target=_tick, name="cache-metrics", daemon=True
        )
        try:
            thread.start()
        except RuntimeError as exc:
            logger.debug("Ticker de métricas não iniciado: %s", exc)
            self._cache_metrics_thread = None
        else:
            self._cache_metrics_thread = thread

    def _stop_cache_metrics_ticker(self):
        """Pára o ticker; idempotente e seguro durante o fecho."""
        self._cache_metrics_stop.set()
        thread = self._cache_metrics_thread
        self._cache_metrics_thread = None
        if thread is not None:
            thread.join(timeout=2.0)

    def _prune_incremental_cache(self):
        """Limpeza por variante/idade/quota (LRU); nunca quebra a análise."""
        try:
            pruned = prune_cache(
                self.user_settings.get("cache_max_age_days", CACHE_MAX_AGE_DAYS),
                self.user_settings.get("cache_max_size_mb", CACHE_MAX_SIZE_MB),
            )
            if pruned.get("files") or pruned.get("evicted"):
                evicted = pruned.get("evicted", 0)
                extra = f", {evicted} por quota" if evicted else ""
                self.log(
                    f"🧹 Cache incremental: {pruned['files']} ficheiro(s) "
                    f"removidos ({pruned['bytes'] / 1e6:.1f} MB{extra})."
                )
        except Exception as exc:
            logger.warning("Falha ao limpar cache incremental: %s", exc)

    def _incremental_book_hash(self) -> str:
        """Hash da obra completa — nunca do texto truncado pelo modo de teste."""
        if self._full_text_hash:
            return self._full_text_hash
        if self.file_path and Path(self.file_path).exists():
            try:
                return compute_book_hash(extract_text(self.file_path))
            except Exception as exc:
                logger.debug("Falha ao extrair texto para o hash do cache: %s", exc)
        return self._book_hash()

    def _book_namespace(self) -> str:
        """Identificador estável do livro para isolar o cache de áudio."""
        return self._book_hash()[:16] or "sem_livro"

    def clear_incremental_cache(self):
        """Apaga o cache incremental do livro atual (capítulos/Fase 1/aliases)."""
        book_hash = self._incremental_book_hash()
        if not book_hash:
            self.ui_show_warning("Atenção", "Seleciona ou analisa um livro primeiro.")
            return

        files, total_bytes = cache_size(book_hash)
        if not files:
            self.log("🧹 Não há cache incremental para este livro.")
            return

        if not self.ui_ask_yes_no(
            "Limpar cache incremental",
            f"Remover {files} ficheiro(s) ({total_bytes / 1e6:.1f} MB) do cache deste livro?\n\n"
            "A próxima análise volta a chamar o Ollama para todos os capítulos.",
        ):
            return

        removed = clear_book_cache(book_hash)
        self.log(f"🧹 Cache incremental removido: {removed} ficheiro(s).")
        reset_cache_metrics()
        self._refresh_cache_metrics(book_hash)

    def _segment_voice_key(self, seg: dict, speed: float | None = None) -> str:
        """
        Chave estável de voz para o cache de áudio.

        Tem de dar o MESMO resultado antes e depois de ensure_anchor() correr.
        As âncoras geradas pela app têm nome anchor_<cid>_<hash(descrição)>.wav:
        o caminho é derivado da descrição, por isso ignoramo-lo na chave e
        usamos a descrição. Caso contrário, a chave do primeiro scan (sem
        ref_audio) nunca batia com a chave gravada após a âncora existir, e
        todos os segmentos eram regenerados em cada execução.
        Um WAV escolhido pelo utilizador (ref_*) continua a entrar na chave,
        com mtime+tamanho, para invalidar o cache quando é substituído.

        `speed` permite calcular a chave para outra velocidade global sem
        tocar em `_gen_speed` (o painel de sons usa isto para saber se o áudio
        que está em cache é o desta velocidade).
        """
        mode = self._production_mode
        cid = seg.get("character_id", "narrator") if mode != "narrator" else "narrator"
        cdata = self.characters.get(cid) or self.characters.get("narrator") or {}

        # A voz de hoje depende do MODO: trocar «clone» ↔ «design» no painel
        # tem de invalidar o áudio em cache, senão ouvia-se sempre a voz antiga.
        # Só um «design» GRAVADO conta: sem modo, a chave tem de continuar a
        # bater antes/depois de ensure_anchor() preencher `ref_audio` (senão
        # todo o cache era regenerado em cada execução).
        tts = self.__dict__.get("tts")
        usar_design = (
            getattr(tts, "supports_voice_design", False)
            and str(cdata.get("voice_mode") or "").strip().lower() == "design"
        )

        ref = str(cdata.get("ref_audio") or "")
        if usar_design or (ref and Path(ref).name.startswith("anchor_")):
            ref = ""  # design, ou âncora = derivada da descrição

        # A voz do banco entra na chave pelo id: mudar de voz (no painel ou
        # porque a personagem mudou de categoria) tem de invalidar o áudio em
        # cache, tal como uma descrição nova.
        descricao = str(cdata.get("description", ""))
        voz_banco = str(cdata.get("bank_voice") or "")
        if voz_banco and (not usar_design or cdata.get("bank_voice_manual")):
            # Em design, só a escolha MANUAL muda o prompt (usa o `tts_prompt`
            # da voz); a atribuição automática continua a usar a descrição.
            descricao = f"{descricao}|banco:{voz_banco}"
        if usar_design:
            descricao = f"{descricao}|voz:design"

        if ref:
            try:
                st = Path(ref).stat()
                voice = f"{ref}|{st.st_mtime_ns}|{st.st_size}"
            except OSError:
                voice = ref
        else:
            voice = descricao

        # Emoção e pace por segmento também influenciam o áudio gerado
        # (o prompt do VoiceDesign inclui a emoção; o pace entra no atempo).
        # __dict__ evita o __getattr__ do Tkinter quando o método é testado
        # num objeto criado com __new__ (sem janela).
        engine = getattr(self.__dict__.get("tts"), "cache_tag", "qwen3")
        if speed is None:
            speed = getattr(self, '_gen_speed', 1.0)
        try:
            speed = float(speed)
        except (TypeError, ValueError):
            speed = 1.0
        return (f"{engine}|{mode}|{cid}|{voice}|{seg.get('emotion', 'neutral')}|"
                f"{float(seg.get('pace', 1.0) or 1.0):.2f}|"
                f"{speed:.2f}")

    def start_generation(self):
        if not self.segments:
            self.ui_show_warning("Atenção", "Analisa o livro primeiro.")
            return
        self._snapshot_ui_state()
        self._capture_book_meta()
        # Título/autor/capa editados depois da análise não podem ficar só na
        # memória: a próxima sessão abriria o livro com os valores antigos.
        self._persist_book_meta()
        self._generation_active = True
        self._stop_event.clear()
        self.ui_set_action_enabled("generate", False)
        self.ui_set_action_enabled("analyze", False)
        self.ui_set_action_enabled("correct", False)
        self.ui_set_action_enabled("stop", True)
        threading.Thread(target=self._run_generation, daemon=True).start()

    def _run_generation(self):
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        try:
            loop.run_until_complete(self._generate_audiobook())
        except Exception as e:
            logger.error(f"Erro na geração: {e}")
            self.log(f"❌ Erro: {e}")
        finally:
            _close_async_loop(loop)
            # A geração escreveu as durações reais onde antes só havia
            # estimativa: o painel de sons tem de voltar a calcular os
            # instantes.
            self._invalidate_sound_preview()
            if getattr(self, "_production_mode", "") == "cinema" \
                    and getattr(self, "sound_events", None):
                try:
                    # (thread de trabalho) os WAVs acabaram de ser escritos e a
                    # primeira leitura de cada um custa vários ms: medir aqui é
                    # invisível, enquanto no redesenho seria um congelamento.
                    self.sound_cue_preview()
                except Exception as exc:
                    logger.debug("Pré-visualização dos instantes falhou: %s", exc)
            self.ui_after(0, self._on_generation_finished)
            # O redesenho corre na thread da GUI, onde ler os widgets é seguro.
            self.ui_after(0, self._refresh_sound_instants)

    def _on_generation_finished(self):
        self._generation_active = False
        self.ui_set_action_enabled("generate", True)
        self.ui_set_action_enabled("analyze", True)
        self.ui_set_action_enabled("correct", True)
        self.ui_set_action_enabled("stop", False)
        if self._stop_event.is_set():
            self.log("⛔ Geração interrompida pelo utilizador.")

    def stop_generation(self):
        """Para a análise ou a geração na próxima fronteira segura."""
        self._stop_event.set()
        self.log("⛔ A parar após a etapa actual...")
        self.ui_set_action_enabled("stop", False)

    async def _generate_audiobook(self):
        from tts.vram_manager import unload_ollama, log_vram
        from config.settings import OLLAMA_UNLOAD_AFTER_ANALYSIS

        mode = self._production_mode
        speed = getattr(self, "_gen_speed", 1.0)
        self.log(f"🎬 Modo: {mode.upper()} | Velocidade: {speed:.2f}x")

        events = getattr(self, "_gen_sound_events", None)
        if events is None:
            events = self.sound_events
        voice_fx = sum(
            len(collect_effect_specs(event, self._segment_character_id(i)))
            for i, event in enumerate(events or []) if isinstance(event, dict)
        )
        if voice_fx:
            self.log(f"🎙️ Efeitos de voz detetados: {voice_fx} (aplicados à voz).")

        # Pausas explícitas: recalculadas aqui para apanhar alterações feitas
        # nas definições depois de a análise ter sido carregada. As etiquetas
        # dialogue_tag não são lidas: a pausa anterior passa a ser calculada
        # contra o segmento audível seguinte (troca de falante/parágrafo).
        apply_pauses(self.segments, self.user_settings,
                     ignore_types=("dialogue_tag",))
        # Etiquetas de diálogo ("murmurou ele.") ficam na análise como
        # dialogue_tag, mas não são lidas: o TTS não lhes gera voz nem pausa.
        tags_ignoradas = sum(
            1 for seg in self.segments if self._is_dialogue_tag(seg)
        )
        if tags_ignoradas:
            self.log(
                f"🔇 {tags_ignoradas} etiqueta(s) dialogue_tag não são lidas "
                "na geração de áudio."
            )
        total_pause = sum(
            pause_seconds(s) for s in self.segments
            if isinstance(s, dict) and not self._is_dialogue_tag(s)
        )
        self.log(f"⏸️ Pausas: {total_pause:.1f}s no total.")

        cache_dir = self.tts.set_book_namespace(
            self._book_namespace(),
            sample_texts=[seg.get("text", "") for seg in self.segments
                          if isinstance(seg, dict)],
        )

        if OLLAMA_UNLOAD_AFTER_ANALYSIS:
            unload_ollama(self.ollama_base_url, getattr(self, "_gen_model", self.model_name), self.log)
            log_vram(self.log)

        # Resultados do nivelamento de volume desta execução (um por segmento).
        # Fica aqui, antes do atalho "tudo em cache", para o resumo final
        # também cobrir o caminho em que nada é gerado.
        self._level_results = []

        self.log(f"🔍 A mapear segmentos em cache na pasta: {cache_dir}")
        total = len(self.segments)
        # Vozes do banco atribuídas ao elenco AQUI: a voz faz parte da chave do
        # cache, pelo que decidir a voz é o primeiro passo, antes de perguntar
        # ao cache o que já está pronto (ver `_attribute_bank_voices`).
        atribuidas = self._attribute_bank_voices()
        if atribuidas:
            self.log(f"🎙️ {atribuidas} voz(es) do banco de vozes atribuídas "
                     "ao elenco (uma por personagem).")

        cached_indices = set()
        chars_with_uncached_segments = set()

        # Chaves de voz calculadas UMA vez, antes de qualquer alteração a
        # self.characters (âncoras, sufixos de sotaque). Se forem recalculadas
        # depois, o fingerprint gravado no sidecar deixa de corresponder ao
        # que é validado na execução seguinte e tudo é regenerado.
        voice_keys = {
            i: self._segment_voice_key(seg)
            for i, seg in enumerate(self.segments) if isinstance(seg, dict)
        }

        for i, seg in enumerate(self.segments):
            if not isinstance(seg, dict):
                continue
            # Quebras não têm WAV de fala: o que precisam é do silêncio, que
            # é gerado na montagem da sequência. Não contam como "por gerar".
            if self._is_break(seg):
                cached_indices.add(i)
                continue
            # Etiquetas de diálogo não são lidas: contam como resolvidas
            # (não pedem voz nem preparação de personagem).
            if self._is_dialogue_tag(seg):
                cached_indices.add(i)
                continue
            if self.tts.is_segment_cached(i, seg.get("text", ""),
                                          voice_keys.get(i, "")):
                cached_indices.add(i)
            else:
                cid = seg.get("character_id", "narrator") if mode != "narrator" else "narrator"
                chars_with_uncached_segments.add(cid)

        n_cached = len(cached_indices)
        self.log(f"⚡ Cache: {n_cached}/{total} segmentos já prontos e válidos.")
        if n_cached == total:
            # BUG CORRIGIDO: este atalho chamava _concatenate_and_finish com
            # audio_seq=[] — a app dizia que ia concatenar e terminava sem
            # criar o .m4b nenhum. Agora monta a sequência a partir do cache;
            # no modo Cinema, a música/SFX é aplicada depois pela timeline.
            self.log("✅ Todos os segmentos em cache. A montar a sequência final...")
            audio_seq = []
            audio_entries = []
            for i, seg in enumerate(self.segments):
                if self._stop_event.is_set():
                    break
                if not isinstance(seg, dict):
                    continue
                if self._is_break(seg):
                    pause_wav = self._pause_audio(seg)
                    if pause_wav:
                        _append_audio_entry(
                            audio_seq, audio_entries, pause_wav, i, "pause"
                        )
                    continue
                if self._is_dialogue_tag(seg):
                    continue
                if i not in cached_indices:
                    continue
                wav = self._voice_with_effects(
                    i, str(self.tts.segment_cache_path(i))
                )
                self._level_voice(i, wav)
                _append_audio_entry(
                    audio_seq, audio_entries, wav, i, "voice"
                )
                pause_wav = self._pause_audio(seg)
                if pause_wav:
                    _append_audio_entry(
                        audio_seq, audio_entries, pause_wav, i, "pause"
                    )
            if self._stop_event.is_set():
                self.log(
                    "⛔ Geração interrompida: segmentos feitos guardados em cache. "
                    "Sem montagem final."
                )
                return
            await self._concatenate_and_finish(
                total, n_cached, [], audio_seq, audio_entries
            )
            return

        self.log(f"🧬 A preparar vozes APENAS para {len(chars_with_uncached_segments)} personagem(ns)...")
        max_chars = 200
        char_list = list(chars_with_uncached_segments)
        if len(char_list) > max_chars:
            if "narrator" in char_list:
                char_list = ["narrator"] + [c for c in char_list if c != "narrator"][:max_chars-1]
            else:
                char_list = char_list[:max_chars]

        chars_to_prepare = {}
        if mode == "narrator":
            chars_to_prepare = {"narrator": self.characters.get("narrator", DEFAULT_NARRATOR.copy())}
        else:
            for cid in char_list:
                if cid in self.characters:
                    # A descrição já foi copiada do widget na thread principal
                    # por _snapshot_ui_state(); não voltar a ler _desc_entry
                    # aqui (thread de trabalho — Tkinter não é thread-safe).
                    chars_to_prepare[cid] = self.characters[cid]

        # BUG CORRIGIDO: este bloco acrescentava "Voz portuguesa de Portugal..."
        # à descrição partilhada. Isso mudava a chave de cache e o hash da
        # âncora entre execuções (a análise guardada tem a descrição original),
        # forçando a regeneração de todas as âncoras e de todo o áudio. O
        # sotaque PT-PT já é imposto nos prompts de voz e de âncora.

        if getattr(self.tts, "supports_voice_design", True):
            # Uma referência apontada no JSON pode já não existir (cache
            # temporário limpo). Nesse caso a âncora tem de ser regenerada;
            # testar apenas `ref_audio` deixaria a personagem sem voz.
            chars_needing_anchors, do_banco = self.characters_needing_anchors(
                chars_to_prepare)
            if chars_needing_anchors:
                stale = sum(
                    1 for cdata in chars_needing_anchors.values()
                    if self.anchor_is_stale(cdata)
                )
                msg = f"⚓ Gerando âncoras para {len(chars_needing_anchors)} personagem(ns)..."
                if stale:
                    msg += f" ({stale} com a descrição de voz alterada)"
                if do_banco:
                    msg += f" ({do_banco} com voz nova do banco de vozes)"
                self.log(msg)
                prepare = getattr(self.tts, "prepare_anchors", None)
                if callable(prepare):
                    atribuidas = await prepare(self.characters)
                    if atribuidas:
                        self.log(
                            f"🎙️ {atribuidas} voz(es) do banco de vozes "
                            "atribuídas (uma por personagem)."
                        )
                else:
                    await self.tts.load_voicedesign()
                for cid, cdata in chars_needing_anchors.items():
                    if self._stop_event.is_set():
                        return
                    await self.tts.ensure_anchor(cid, cdata)

        needs_base = self.tts.needs_base(chars_to_prepare)
        needs_vd = self.tts.needs_voicedesign(chars_to_prepare)
        if self._stop_event.is_set():
            return

        if needs_base and not needs_vd:
            self.tts.release_voicedesign()
        if needs_base:
            await self.tts.load_base()
        if needs_vd:
            await self.tts.load_voicedesign()
        log_vram(self.log)

        self.log(f"🎙️ A gerar {total - n_cached} segmento(s)...")
        audio_sequence = []
        audio_entries = []
        failed_segments = []
        # Nivelamento das vozes: um resultado por segmento, resumido no fim.
        self._level_results = level_results = []
        if loudness_enabled(self.user_settings):
            self.log(f"🔊 Nivelamento de vozes ligado: alvo "
                     f"{target_lufs_from_settings(self.user_settings):.1f} "
                     f"LUFS por segmento.")

        # ── Geração em lotes por personagem (Qwen3-TTS) ─────────────────────
        # Segmentos fora do cache são agrupados pela voz que os lê (personagem
        # + referência, no clone; personagem + descrição/emoção, no design) e
        # gerados em chamadas com vários textos. A validação, a verificação de
        # F0 e o pós-processamento continuam por segmento no motor
        # (`clone_batch_with_emotion` / `generate_design_batch`); um item que o
        # lote não aprove é refeito pelo caminho individual. Só motores com
        # `supports_batch` (o Qwen3) usam lotes: nos outros (XTTS, VoxCPM2,
        # Kokoro) a voz escolhe-se dentro do motor, a partir de campos que os
        # itens do lote não levam (bank_voice / bank_voice_manual).
        batch_generated = set()
        batch_failed = set()
        pode_lotes = (
            bool(getattr(self.tts, "supports_batch", False))
            and callable(getattr(self.tts, "clone_batch_with_emotion", None))
            and callable(getattr(self.tts, "generate_design_batch", None))
        )
        if pode_lotes and n_cached < total:
            max_seg = max(1, int(getattr(self.tts, "batch_max_segments", 4) or 4))
            max_chars = max(1, int(getattr(self.tts, "batch_max_chars", 4000) or 4000))
            grupos = {}
            for i, seg in enumerate(self.segments):
                if (not isinstance(seg, dict) or self._is_break(seg)
                        or self._is_dialogue_tag(seg)):
                    continue
                if i in cached_indices:
                    continue
                text = seg.get("text", "").strip()
                if not text:
                    continue
                seg_cid = (seg.get("character_id", "narrator")
                           if mode != "narrator" else "narrator")
                cdata = self.characters.get(seg_cid, self.characters.get("narrator", {}))
                emotion = seg.get("emotion", "neutral")
                pace = float(seg.get("pace", 1.0)) * speed
                if getattr(self.tts, "supports_voice_design", True):
                    use_clone = self.voice_mode_of(cdata) == "clone"
                else:
                    use_clone = True
                if use_clone:
                    chave = (
                        "clone", seg_cid,
                        str(cdata.get("ref_audio") or ""),
                        str(cdata.get("ref_text") or ""),
                    )
                else:
                    chave = (
                        "design", seg_cid,
                        self._voice_description_for_tts(cdata),
                        str(emotion),
                        character_gender(cdata, seg_cid),
                    )
                grupos.setdefault(chave, []).append(
                    (i, text, seg_cid, cdata, emotion, pace)
                )
            pendentes = sum(len(v) for v in grupos.values())
            if pendentes:
                lotes = []
                for chave, membros in grupos.items():
                    atual, chars = [], 0
                    for membro in membros:
                        texto = membro[1]
                        if atual and (len(atual) >= max_seg
                                      or chars + len(texto) > max_chars):
                            lotes.append((chave, atual))
                            atual, chars = [], 0
                        atual.append(membro)
                        chars += len(texto)
                    if atual:
                        lotes.append((chave, atual))
                self.log(
                    f"🧩 Geração em lotes: {pendentes} segmento(s) em "
                    f"{len(lotes)} lote(s) (até {max_seg} por personagem)."
                )
                feitos = 0
                for n_lote, (chave, membros) in enumerate(lotes, 1):
                    if self._stop_event.is_set():
                        break
                    nome = membros[0][3].get("name", "?")
                    modo_voz = "clone" if chave[0] == "clone" else "design"
                    self.log(
                        f"  🧩 Lote {n_lote}/{len(lotes)}: {len(membros)} "
                        f"segmento(s) de {nome} ({modo_voz})"
                    )
                    itens = []
                    for (i, text, seg_cid, cdata, emotion, pace) in membros:
                        out_wav = str(self.tts.segment_cache_path(i))
                        if chave[0] == "clone":
                            ref_audio = cdata.get("ref_audio")
                            if self.voice_mode_of(cdata) != "clone":
                                ref_audio = None
                            itens.append({
                                "text": text,
                                "ref_audio": ref_audio,
                                "emotion": emotion,
                                "pace": pace,
                                "out_path": out_wav,
                                "ref_text": cdata.get("ref_text", ""),
                                "voice_description": self._voice_description_for_tts(cdata),
                                "cache_key": voice_keys.get(i, ""),
                                "character_id": seg_cid,
                                "tts_voice": cdata.get("tts_voice", ""),
                                "gender": character_gender(cdata, seg_cid),
                            })
                        else:
                            itens.append({
                                "text": text,
                                "description": self._voice_description_for_tts(cdata),
                                "emotion": emotion,
                                "pace": pace,
                                "out_path": out_wav,
                                "cache_key": voice_keys.get(i, ""),
                                "gender": character_gender(cdata, seg_cid),
                            })
                    try:
                        if chave[0] == "clone":
                            resultados = await asyncio.to_thread(
                                self.tts.clone_batch_with_emotion, itens
                            )
                        else:
                            resultados = await asyncio.to_thread(
                                self.tts.generate_design_batch, itens
                            )
                    except Exception as exc:
                        self.log(
                            f"   ⚠️ Lote falhou por completo ({exc}); "
                            "a repetir um a um."
                        )
                        resultados = [None] * len(itens)
                    if (not isinstance(resultados, (list, tuple))
                            or len(resultados) != len(itens)):
                        resultados = [None] * len(itens)
                    for (i, text, seg_cid, cdata, emotion, pace), ok in zip(
                            membros, resultados):
                        out_wav = self.tts.segment_cache_path(i)
                        if ok:
                            batch_generated.add(i)
                            self.tts.save_segment_metadata(i, text, str(out_wav), True)
                        elif ok is False:
                            batch_failed.add(i)
                            failed_segments.append(i)
                            try:
                                Path(out_wav).unlink(missing_ok=True)
                            except Exception:
                                pass
                    feitos += len(membros)
                    self.set_progress(
                        min(0.99, (len(cached_indices) + feitos) / max(1, total)),
                        f"Geração em lotes {feitos}/{pendentes}",
                    )
                self.log(
                    f"🧩 Lotes: {len(batch_generated)} gerado(s), "
                    f"{len(batch_failed)} falhado(s)."
                )
        base_progresso = (
            min(0.99, (len(cached_indices) + len(batch_generated)) / max(1, total))
            if pode_lotes else 0.0
        )

        for i, seg in enumerate(self.segments):
            if self._stop_event.is_set():
                break
            self.set_progress(
                max(i / total, base_progresso) if base_progresso else i / total,
                f"Segmento {i+1}/{total}",
            )
            if not isinstance(seg, dict):
                continue

            if self._is_break(seg):
                pause_wav = self._pause_audio(seg)
                if pause_wav:
                    _append_audio_entry(
                        audio_sequence, audio_entries, pause_wav, i, "pause"
                    )
                continue

            if self._is_dialogue_tag(seg):
                continue

            if i in batch_generated:
                out_wav = str(self.tts.segment_cache_path(i))
                if not self._validate_audio_file(out_wav, i+1):
                    failed_segments.append(i)
                    continue
                final_wav = self._voice_with_effects(i, out_wav)
                self._level_voice(i, final_wav)
                _append_audio_entry(
                    audio_sequence, audio_entries, final_wav, i, "voice"
                )
                pause_wav = self._pause_audio(seg)
                if pause_wav:
                    _append_audio_entry(
                        audio_sequence, audio_entries, pause_wav, i, "pause"
                    )
                continue

            if i in batch_failed:
                continue

            if i in cached_indices:
                cached_wav = self._voice_with_effects(
                    i, str(self.tts.segment_cache_path(i))
                )
                self._level_voice(i, cached_wav)
                _append_audio_entry(
                    audio_sequence, audio_entries, cached_wav, i, "voice"
                )
                pause_wav = self._pause_audio(seg)
                if pause_wav:
                    _append_audio_entry(
                        audio_sequence, audio_entries, pause_wav, i, "pause"
                    )
                continue

            text = seg.get("text", "").strip()
            if not text:
                continue

            emotion = seg.get("emotion", "neutral")
            pace = float(seg.get("pace", 1.0)) * speed
            seg_cid = seg.get("character_id", "narrator") if mode != "narrator" else "narrator"
            cdata = self.characters.get(seg_cid, self.characters.get("narrator", {}))
            out_wav = self.tts.segment_cache_path(i)
            name = cdata.get("name", "?")

            self.log(f"  [{i+1}] {name} ({emotion}): {text[:40]}...")

            if getattr(self.tts, "supports_voice_design", True):
                use_clone = self.voice_mode_of(cdata) == "clone"
                if use_clone and self.tts.model_base is None:
                    await self.tts.load_base()
                elif not use_clone and self.tts.model_design is None:
                    await self.tts.load_voicedesign()

            # Em «design» a referência guardada não é entregue ao motor: é
            # isto que faz a escolha do painel valer na síntese e no cache.
            ref_audio = (cdata.get("ref_audio")
                         if self.voice_mode_of(cdata) == "clone" else None)
            success = await asyncio.to_thread(
                self.tts.clone_with_emotion, text, ref_audio,
                emotion, pace, str(out_wav),
                cdata.get("ref_text", ""),
                self._voice_description_for_tts(cdata),
                cache_key=voice_keys.get(i, ""),
                character_id=seg_cid,
                tts_voice=cdata.get("tts_voice", ""),
                # "Voz neutra" é tom, não género: o género do elenco (descrição,
                # campo `gender`, nome ou ID) decide o timbre da voz.
                gender=character_gender(cdata, seg_cid),
                # O XTTS re-deriva a voz do banco pela descrição; sem estes
                # campos ignorava a escolha manual (e até a voz já atribuída).
                bank_voice=str(cdata.get("bank_voice") or ""),
                bank_voice_manual=bool(cdata.get("bank_voice_manual")),
            )

            if success:
                self.tts.save_segment_metadata(i, text, str(out_wav), True)

                final_wav = str(out_wav)
                if self._validate_audio_file(final_wav, i+1):
                    final_wav = self._voice_with_effects(i, final_wav)
                    self._level_voice(i, final_wav)
                    _append_audio_entry(
                        audio_sequence, audio_entries, final_wav, i, "voice"
                    )
                    pause_wav = self._pause_audio(seg)
                    if pause_wav:
                        _append_audio_entry(
                            audio_sequence, audio_entries, pause_wav, i, "pause"
                        )
                else:
                    failed_segments.append(i)
            else:
                failed_segments.append(i)
                try:
                    Path(out_wav).unlink(missing_ok=True)
                except:
                    pass

        self.tts.release_base()
        self.tts.release_voicedesign()
        log_vram(self.log)
        if self._stop_event.is_set():
            # Paragem pedida pelo utilizador: os segmentos já gerados ficam
            # em cache (WAV + .meta.json) para retomar depois. Não se chama a
            # montagem final: um M4B parcial não pode ser exportado nem o
            # cache pode ser limpo.
            self.log(
                "⛔ Geração interrompida: segmentos feitos guardados em cache. "
                "Sem montagem final."
            )
            return
        await self._concatenate_and_finish(
            total, n_cached, failed_segments, audio_sequence, audio_entries
        )

    def _segment_character_id(self, segment_index: int) -> str | None:
        """id da personagem do segmento (o narrador no modo Narrador).

        Devolve None quando não há segmento correspondente: sem dados não se
        filtra nada (o narrador real traz sempre ``character_id``).
        """
        if getattr(self, "_production_mode", "") == "narrator":
            return "narrator"
        segments = getattr(self, "segments", None)
        if not isinstance(segments, list) or not (0 <= segment_index < len(segments)):
            return None
        seg = segments[segment_index]
        if not isinstance(seg, dict):
            return None
        return str(seg.get("character_id") or "narrator")

    def _voice_with_effects(self, segment_index: int, source_wav: str) -> str:
        """Aplica eco/reverb à voz do segmento, sem alterar o cache base.

        O ficheiro com efeito é uma cópia temporária ao lado do WAV original;
        por isso o cache continua a poder ser reutilizado com outros efeitos
        ou sem efeito nenhum.
        """
        if getattr(self, "_production_mode", "") != "cinema":
            return str(source_wav)

        events = getattr(self, "_gen_sound_events", None)
        if events is None:
            events = getattr(self, "sound_events", None)
        if not isinstance(events, list) or not (0 <= segment_index < len(events)):
            return str(source_wav)

        # O narrador nunca leva efeitos de voz (só as personagens os podem ter).
        specs = collect_effect_specs(
            events[segment_index], self._segment_character_id(segment_index)
        )
        if not specs:
            return str(source_wav)

        source = Path(source_wav)
        if not source.is_file():
            return str(source_wav)
        destination = effect_path(source, specs)

        # Reutiliza a cópia se o WAV base não for mais recente.
        try:
            if (destination.is_file()
                    and destination.stat().st_size > 512
                    and destination.stat().st_mtime
                    >= source.stat().st_mtime):
                return str(destination)
        except OSError:
            pass

        if apply_voice_effects(source, destination, specs, self.log):
            names = ", ".join(spec["effect"] for spec in specs)
            self.log(f"🎙️ Efeito de voz no segmento {segment_index + 1}: {names}")
            return str(destination)
        return str(source_wav)

    def _level_voice(self, segment_index: int, wav_path: str) -> str:
        """Nivela o volume do segmento para o alvo comum (EBU R128).

        O nível do áudio gerado variava com o motor, a personagem e até com o
        texto: no mesmo livro havia falas a ~-20 LUFS e outras a ~-13 LUFS, e
        cada voz saía com uma "altura" média própria — o ouvinte tinha de mexer
        no volume a cada troca de fala. Aqui cada segmento passa a ter a MESMA
        loudness, por ganho constante: a dinâmica da interpretação não é tocada
        e o número de amostras não muda, por isso a matriz temporal do modo
        Cinema e as durações já medidas continuam válidas.

        A correção é feita no próprio ficheiro (escrita atómica), pelo que o
        cache de segmentos também fica nivelado: a exportação seguinte encontra
        o ganho abaixo da tolerância e não volta a escrever.
        """
        if not loudness_enabled(getattr(self, "user_settings", None)):
            return wav_path
        target = target_lufs_from_settings(getattr(self, "user_settings", None))
        try:
            result = normalize_file(wav_path, target_lufs=target)
        except Exception as exc:  # o nivelamento nunca trava uma geração
            self.log(f"⚠️ Nivelamento do segmento {segment_index + 1} falhou: {exc}")
            return wav_path

        results = getattr(self, "_level_results", None)
        if not isinstance(results, list):
            results = self._level_results = []
        results.append(result)

        # Só as correções audíveis vão para o log: com milhares de segmentos,
        # uma linha por segmento tornaria o log ilegível (o resumo final traz
        # a contagem e a amplitude dos ganhos).
        if result.applied and abs(result.gain_db) >= 1.0 and result.measured_lufs:
            achieved = result.measured_lufs + result.gain_db
            note = ""
            # Um segmento pode não chegar ao alvo (o pico não dá margem): fica
            # no log o motivo, em vez de um número que parece um erro.
            limits = leveling_limits(result, target_lufs=target)
            if limits:
                note = f" — {', '.join(limits)}"
            self.log(
                f"🔊 Segmento {segment_index + 1}: "
                f"{result.measured_lufs:.1f} → {achieved:.1f} LUFS "
                f"({result.gain_db:+.1f} dB){note}"
            )
        return wav_path

    async def _concatenate_and_finish(self, total: int, n_cached: int,
                                      failed: list, audio_seq: list,
                                      audio_entries: list | None = None):
        generated = total - n_cached - len(failed)
        self.log(f"📊 Gerados: {generated} | Cache: {n_cached} | Falhas: {len(failed)} | Total: {total}")
        level_results = getattr(self, "_level_results", None)
        if level_results:
            self.log(summarize_results(level_results))
            # Um fundo de ruído audível não se corrige com volume: o caminho é
            # regenerar esses segmentos. Fica dito, com os números à frente.
            noisy = noisy_results(
                level_results,
                target_lufs=target_lufs_from_settings(
                    getattr(self, "user_settings", None)
                ),
            )
            if noisy:
                pior = min(noisy, key=lambda r: r.floor_db or 0.0)
                self.log(
                    f"⚠️ {len(noisy)} segmento(s) com ruído de fundo audível "
                    f"(ex.: {Path(pior.path).name}, fundo "
                    f"{pior.floor_db:.1f} dBFS) — vale a pena regenerar."
                )
        elif not loudness_enabled(getattr(self, "user_settings", None)):
            self.log("🔊 Nivelamento de volume das vozes desligado nas definições.")
        if not audio_seq:
            return

        if failed:
            self.log(
                f"⚠️ {len(failed)} segmento(s) falharam e não estão no áudio. "
                "A cache fica guardada para poderes tentar de novo."
            )
            confirmed = bool(self.ui_confirm_export_incomplete(
                "Falhas na geração",
                f"{len(failed)} segmento(s) falharam.\n\n"
                "O M4B vai ser criado SEM esses segmentos. A cache fica "
                "guardada para poderes tentar de novo.\n\n"
                "Exportar mesmo assim?",
            ))
            if not confirmed:
                self.log(
                    "⛔ Exportação cancelada pelo utilizador: a cache fica "
                    "intacta para tentar de novo."
                )
                return

        # Relatório de qualidade: a existência do WAV não prova que o áudio
        # passou na validação. Avisos aceites na geração e segmentos rejeitados
        # ficam num JSON ao lado do M4B e são mostrados no diálogo final.
        quality_warnings, quality_rejected = _quality_issues_for_export(
            getattr(self, "tts", None),
            getattr(self, "segments", []),
            getattr(self, "characters", {}),
            audio_entries,
            failed,
        )
        report_title = getattr(self, "_gen_title", "Audiobook")
        quality_report_path = OUTPUT_DIR / (
            f"{safe_filename(report_title)}.qualidade.json"
        )
        quality_report_name = ""

        # A atribuição escolhe vozes SEPARADAS no banco, mas o Qwen3-TTS não
        # segue o F0 da referência de forma previsível: no ensaio, a voz de
        # 149 Hz da Kaitlyn saiu a 181 Hz, quase igual à de 206 Hz da Casey.
        # Este passo mede o F0 mediano de cada personagem no áudio já gerado e
        # aplica UM deslocamento por personagem (a entoação relativa mantém-se)
        # para a voz final ficar na altura da voz atribuída. Corre sobre cópias
        # `*_f0.wav`; o cache dos segmentos não é alterado.
        try:
            from tts.f0_calibration import calibrar_sequencia

            resultados_f0 = await asyncio.to_thread(
                calibrar_sequencia, audio_seq, audio_entries,
                self.segments, getattr(self, "characters", {}),
                log_fn=self.log,
                motor=str(getattr(getattr(self, "tts", None),
                                 "engine_id", "") or ""),
            )
            if resultados_f0:
                # O deslocamento final fica na análise para o ▶ o reutilizar
                # tal e qual; sem isto, a amostra era medida outra vez e podia
                # sair com um desvio diferente do M4B.
                await asyncio.to_thread(
                    self._persist_f0_calibration, resultados_f0
                )
        except Exception as exc:                                 # noqa: BLE001
            logger.warning("Calibração de F0 falhou: %s", exc)
            self.log(f"⚠️ Calibração de F0 indisponível: {exc}")

        title = getattr(self, "_gen_title", "Audiobook")
        author = getattr(self, "_gen_author", "IA")
        timeline = None

        # Cinema: os eventos por segmento só fazem sentido depois de todas as
        # durações serem conhecidas. A matriz temporal é aplicada UMA vez no
        # exportador, evitando a música que começava/parava em cada segmento.
        if getattr(self, "_production_mode", "") == "cinema" and audio_entries:
            events = getattr(self, "_gen_sound_events", None)
            if events is None:
                events = self.sound_events
            if events:
                try:
                    timeline = build_cinema_timeline(
                        self.segments, events, audio_entries, log_fn=self.log,
                        narration_speed=getattr(self, "_gen_speed", 1.0),
                    )
                    timeline["title"] = title
                    timeline["model"] = str(
                        getattr(self, "_gen_model", None)
                        or getattr(self, "model_name", "")
                    )
                    try:
                        timeline["book_hash"] = self._book_hash()
                    except Exception:
                        pass
                    timeline_path = OUTPUT_DIR / (
                        f"{safe_filename(title)}.cinema.json"
                    )
                    saved = save_timeline(timeline, timeline_path)
                    if saved:
                        self.log(
                            f"🗺️ Matriz temporal guardada: {Path(saved).name}"
                        )
                    self.log(summarize_timeline(timeline))
                except Exception as exc:
                    logger.exception("Falha ao construir a timeline Cinema: %s", exc)
                    self.log(f"⚠️ Timeline Cinema indisponível: {exc}")
                    timeline = None

        ok = await asyncio.to_thread(
            create_m4b, audio_seq, title, author, self.cover_path, self.log,
            timeline=timeline, segments=self.segments,
            book_file=str(getattr(self, "file_path", "") or ""),
            chapter_titles=self._chapter_titles_for_export(),
        )
        if ok:
            # O relatório corresponde ao M4B acabado de criar: grava-se com
            # avisos/rejeitados ou remove-se um relatório antigo de uma
            # exportação anterior que não tinha problemas.
            if quality_warnings or quality_rejected:
                report = build_quality_report(
                    quality_warnings, quality_rejected, total
                )
                try:
                    quality_report_name = Path(
                        write_quality_report(report, quality_report_path)
                    ).name
                    self.log(
                        f"⚠️ Qualidade: {len(quality_warnings)} segmento(s) com "
                        f"aviso, {len(quality_rejected)} rejeitado(s). "
                        f"Relatório: {quality_report_name}"
                    )
                except Exception as exc:  # noqa: BLE001
                    logger.warning("Relatório de qualidade não gravado: %s", exc)
                    self.log(
                        "⚠️ Não foi possível gravar o relatório de qualidade: "
                        f"{exc}"
                    )
            else:
                try:
                    quality_report_path.unlink(missing_ok=True)
                except OSError as exc:
                    logger.debug(
                        "Relatório de qualidade antigo não removido: %s", exc
                    )
            if failed:
                # Há falhas: o M4B está incompleto e a cache NUNCA é limpa.
                # O utilizador tem de poder regenerar só os segmentos em falta.
                self.log(
                    f"⚠️ M4B criado com {len(failed)} segmento(s) em falta; "
                    "temporários mantidos para poder regenerar."
                )
                qualidade_nota = ""
                if quality_warnings:
                    qualidade_nota = (
                        f"\n\n⚠️ {len(quality_warnings)} segmento(s) com aviso "
                        "de qualidade."
                    )
                if quality_report_name:
                    qualidade_nota += (
                        f"\nRelatório de qualidade: {quality_report_name}"
                    )
                message = (
                    f"Audiobook criado com {len(failed)} segmento(s) em falta:\n"
                    f"{title}.m4b\n\n"
                    "A cache foi mantida. Regenera os segmentos em falta e "
                    f"exporta de novo.{qualidade_nota}"
                )
                self.ui_after(
                    0,
                    lambda: self.ui_show_warning("Audiobook incompleto", message),
                )
            else:
                # Só depois de o M4B existir no disco é que os temporários podem
                # ser apagados. Se a exportação falhar, o cache fica intacto para
                # a próxima tentativa não obrigar a regenerar tudo.
                output_path = OUTPUT_DIR / f"{safe_filename(title)}.m4b"
                cleanup = {}
                if output_path.is_file():
                    cleanup = await asyncio.to_thread(
                        self._cleanup_temp_after_export
                    )
                else:
                    self.log(
                        f"⚠️ M4B não encontrado em {output_path}; "
                        "temporários mantidos."
                    )

                parts = []
                if cleanup.get("files"):
                    parts.append("🧹 Temporários apagados.")
                if cleanup.get("moved") or cleanup.get("reused"):
                    parts.append("💾 Vozes guardadas em voices/.")
                suffix = ""
                if parts and not cleanup.get("errors"):
                    suffix = "\n\n" + "\n".join(parts)
                qualidade_nota = ""
                if quality_warnings:
                    qualidade_nota = (
                        f"\n\n⚠️ {len(quality_warnings)} segmento(s) com aviso "
                        "de qualidade."
                    )
                    if quality_report_name:
                        qualidade_nota += (
                            f"\nRelatório: {quality_report_name}"
                        )
                message = (
                    f"Audiobook criado:\n{title}.m4b{suffix}{qualidade_nota}"
                )
                if quality_warnings:
                    self.ui_after(
                        0,
                        lambda: self.ui_show_warning(
                            "Audiobook criado com avisos", message
                        ),
                    )
                else:
                    self.ui_after(
                        0,
                        lambda: self.ui_show_info("Sucesso", message),
                    )

    def _cleanup_temp_after_export(self) -> dict:
        """Move as vozes persistentes e esvazia o temp_audio_chunks.

        As referências de voz e as âncoras são primeiro movidas para
        ``voices/<namespace>/``; só depois o conteúdo do temporário é apagado.
        Se uma referência não puder ser movida, fica no temporário e é
        preservada, para nunca se perder a voz antes de a cópia estar segura.
        """
        temp_dir = getattr(self, "temp_dir", None)
        if not temp_dir:
            return {}

        characters = getattr(self, "characters", {}) or {}
        keep_paths = []
        if isinstance(characters, dict):
            for cdata in characters.values():
                if isinstance(cdata, dict) and cdata.get("ref_audio"):
                    keep_paths.append(cdata["ref_audio"])

        # Preservar também âncoras/referências que existam no temporário mas
        # não estejam associadas às personagens carregadas (ex.: outro livro).
        # Sem isto, a limpeza apagaria vozes que ainda podem ser reutilizadas.
        try:
            temp_root = Path(temp_dir)
            if temp_root.is_dir():
                for pattern in ("anchor_*", "ref_*"):
                    for candidate in temp_root.rglob(pattern):
                        if candidate.is_file():
                            keep_paths.append(str(candidate))
        except OSError as exc:
            self.log(f"⚠️ Não foi possível procurar vozes no temporário: {exc}")

        try:
            namespace = getattr(getattr(self, "tts", None), "_namespace", "")
            voices_dir = getattr(self, "voices_dir", None) or VOICES_DIR
            mapping, moved = persist_voice_assets(
                keep_paths, temp_dir, voices_dir, namespace or "default",
                self.log,
            )

            if mapping and isinstance(characters, dict):
                for cdata in characters.values():
                    if not isinstance(cdata, dict):
                        continue
                    ref = cdata.get("ref_audio")
                    if not ref:
                        continue
                    key = str(ref)
                    try:
                        key = str(Path(key).resolve())
                    except OSError:
                        pass
                    new_path = mapping.get(key) or mapping.get(str(ref))
                    if new_path:
                        cdata["ref_audio"] = new_path
                self._persist_voice_paths(mapping)

            stats = clean_temp_audio(
                temp_dir, self.log, moved.get("failed", [])
            )
            stats["moved"] = moved.get("moved", 0)
            stats["reused"] = moved.get("reused", 0)
            stats["errors"] = (
                list(stats.get("errors", [])) + list(moved.get("errors", []))
            )
            return stats
        except Exception as exc:
            logger.exception("Falha ao limpar temporários de áudio: %s", exc)
            self.log(f"⚠️ Não foi possível limpar os temporários: {exc}")
            return {"files": 0, "errors": [str(exc)]}

    def _persist_voice_paths(self, mapping: dict):
        """Guarda no JSON de análise os novos caminhos das vozes movidas."""
        if not mapping:
            return
        analysis_path = getattr(self, "current_analysis_file", None)
        if not analysis_path and getattr(self, "file_path", ""):
            candidate = get_analysis_path(self.file_path)
            if candidate.exists():
                analysis_path = str(candidate)
        if not analysis_path:
            return
        changed = update_analysis_character_paths(analysis_path, mapping)
        if changed:
            self.log(
                f"💾 {changed} referência(s) de voz atualizadas em "
                f"{Path(analysis_path).name}."
            )

    def _validate_audio_file(self, file_path: str, segment_index: int) -> bool:
        try:
            import soundfile as sf
            path = Path(file_path)
            if not path.exists() or path.stat().st_size < 512:
                return False
            info = sf.info(str(path))
            duration = info.frames / info.samplerate if info.samplerate > 0 else 0.0
            return duration >= 0.05
        except Exception as e:
            self.log(f"   ⚠️ Erro ao validar {segment_index}: {e}")
            return False

    # ═══════════════════════════════════════════════════════════════════════════
    # VOZES — utilitários partilhados pelas duas GUIs
    # ═══════════════════════════════════════════════════════════════════════════
    def set_character_reference(self, char_id: str, src_path: str) -> str:
        """Converte um WAV escolhido para 24 kHz mono e associa-o à personagem."""
        out_path = self.temp_dir / f"ref_{char_id}_24k.wav"
        cmd = ['ffmpeg', '-y', '-i', src_path, '-ar', '24000', '-ac', '1',
               '-c:a', 'pcm_s16le', str(out_path)]
        subprocess.run(cmd, capture_output=True, check=True, timeout=30, **no_window_kwargs())
        cdata = self.characters.setdefault(char_id, {})
        cdata["ref_audio"] = str(out_path)
        cdata["voice_mode"] = "clone"
        # O WAV escolhido à mão substitui a voz do banco: sem limpar a escolha
        # antiga, o painel continuava a dizer «voz do banco» e o id entrava na
        # chave do cache de uma voz que já não é usada.
        cdata["bank_voice"] = ""
        cdata["bank_voice_manual"] = False
        cdata["bank_stamp"] = ""
        self.voice_cache.pop(char_id, None)
        return str(out_path)

    def _play_audio_file(self, path: str):
        try:
            subprocess.Popen(
                ['ffplay', '-nodisp', '-autoexit', '-loglevel', 'quiet', path],
                **no_window_kwargs(),
            )
        except Exception as exc:
            logger.debug("Falha ao reproduzir %s: %s", path, exc)

    def _preparar_voz_do_banco(self, char_id: str, cdata: dict) -> str:
        """Escreve a âncora da voz do banco desta personagem e devolve o WAV.

        A voz do banco só passa a existir em disco quando o motor copia a
        gravação para a âncora. Sem isto, pré-visualizar em modo «clonar voz»
        uma personagem sem .wav escolhido acabava no aviso «Seleciona um
        ficheiro .wav para clonagem» — apesar de o banco já ter a voz dela e
        de a geração a ir buscar. Assim a pré-visualização usa exatamente a
        mesma referência que a geração. Devolve "" quando não há banco, quando
        o banco não tem voz para esta personagem, ou quando o motor não
        prepara âncoras (aí o preview segue por descrição, como antes).
        """
        from tts import voice_bank

        if not voice_bank.disponivel():
            return ""
        em_uso = {
            str(outra.get("bank_voice"))
            for outra in self.characters.values()
            if isinstance(outra, dict) and outra.get("bank_voice")
        }
        escolhida = voice_bank.escolher(
            char_id, str(cdata.get("description") or ""),
            str(cdata.get("gender") or ""),
            idade=voice_bank.idade_valida(cdata.get("age")), em_uso=em_uso,
            voz_guardada=str(cdata.get("bank_voice") or ""),
            manual=bool(cdata.get("bank_voice_manual")),
        )
        if escolhida is None:
            return ""
        preparar = getattr(self.tts, "ensure_anchor", None)
        if not callable(preparar):
            return ""
        try:
            asyncio.run(preparar(char_id, cdata))
        except Exception as exc:                                 # noqa: BLE001
            logger.warning("Voz do banco de %s não ficou pronta: %s", char_id, exc)
        return str(cdata.get("ref_audio") or "")

    def _voice_description_for_tts(self, cdata: dict) -> str:
        """Descrição que o VoiceDesign recebe.

        Em modo design com uma voz do banco escolhida à mão (🎚️), usa o
        `tts_prompt` dessa voz: escolher a Matilde e pôr a personagem em design
        passa a gerar uma voz a partir da descrição da Matilde, em vez de
        ignorar a escolha e usar a descrição da personagem. Sem escolha manual,
        ou em clone, a descrição da personagem continua a mandar.
        """
        base = str(cdata.get("description") or "Voz neutra, português de Portugal.")
        if (character_voice_mode(cdata) == "design"
                and cdata.get("bank_voice_manual")):
            try:
                from tts import voice_bank

                entrada = voice_bank.entrada_por_id(
                    str(cdata.get("bank_voice") or "")
                )
                prompt = str((entrada or {}).get("tts_prompt") or "").strip()
                if prompt:
                    return prompt
            except Exception as exc:                             # noqa: BLE001
                logger.warning("Prompt da voz do banco indisponível: %s", exc)
        return base

    def voice_mode_of(self, cdata) -> str:
        """Modo de voz efetivo para o motor ativo.

        Só o Qwen3 tem VoiceDesign. Nos outros motores (Kokoro, XTTS, VoxCPM2) a voz é
        sempre fixa/clonada, e um «design» gravado no JSON não pode fazer a
        pré-visualização chamar uma função que o motor não tem.

        `__dict__` em vez de `self.tts`: num objeto Tk criado com `__new__`
        (testes) o `__getattr__` do tkinter entra em recursão.
        """
        tts = self.__dict__.get("tts")
        if not getattr(tts, "supports_voice_design", False):
            return "clone"
        return character_voice_mode(cdata)

    def set_all_voice_modes(self, mode: str) -> int:
        """Aplica «design» ou «clone» ao elenco inteiro de uma vez.

        As referências (voz do banco, WAV escolhido, âncora) ficam guardadas:
        a troca é reversível, e uma personagem continua a poder ser mudada
        individualmente depois. A escolha é gravada na análise carregada para
        sobreviver ao próximo arranque.
        """
        if mode not in VOICE_MODES:
            return 0
        alvos = [c for c in self.characters.values() if isinstance(c, dict)]
        if not alvos:
            self.log("⚠️ Não há personagens para alterar; carrega uma análise primeiro.")
            return 0

        for cdata in alvos:
            cdata["voice_mode"] = mode

        etiqueta = "design (descrição)" if mode == "design" else "clone (referência)"
        self.log(f"🎛️ {len(alvos)} voz(es) passaram a {etiqueta}.")
        if mode == "design" and not getattr(self.tts, "supports_voice_design", False):
            self.log(
                f"⚠️ O motor {engine_label(getattr(self.tts, 'engine_id', ''))} "
                "não tem VoiceDesign: a síntese continua por clonagem."
            )

        # Os combos passam primeiro para o valor pedido; o redesenho seguinte
        # relê os campos (para não perder descrições editadas) e encontra o
        # modo certo em vez de repor o antigo.
        self.ui_apply_voice_modes(mode)
        self.ui_after(0, self.ui_render_characters)

        self.persist_voices(
            f"modo de voz alterado para {mode} em todo o elenco"
        )
        return len(alvos)

    def export_cast_sheet(self) -> str:
        """Exporta a folha de elenco para revisão antes de gerar.

        Lê primeiro os campos editados no painel (nome/descrição/modo) para a
        folha refletir o que o utilizador está a ver, e não a última versão
        gravada em disco. Devolve o caminho escrito, ou "" se cancelar.
        """
        self.ui_read_character_values()
        if not self.characters:
            self.ui_show_warning(
                "Folha de elenco",
                "Carrega uma análise primeiro; ainda não há personagens "
                "para exportar.",
            )
            return ""

        from core.cast_sheet import escrever_csv, linhas_elenco

        try:
            linhas = linhas_elenco(
                self.characters,
                modo_de=self.voice_mode_of,
                estado_de=lambda cid, cdata: self.voice_status_for(
                    cid, cdata
                ).get("label", ""),
            )
        except Exception as exc:                              # noqa: BLE001
            logger.exception("Não foi possível preparar a folha de elenco")
            self.ui_show_error(
                "Folha de elenco",
                f"Não foi possível preparar a folha:\n{exc}",
            )
            return ""
        if not linhas:
            self.ui_show_warning(
                "Folha de elenco",
                "Não há personagens válidas para exportar.",
            )
            return ""

        try:
            titulo = str(self.ui_get_title() or "").strip()
        except Exception:                                     # noqa: BLE001
            titulo = ""
        titulo = titulo or str(getattr(self, "book_title", "") or "livro")
        nome = f"{safe_filename(titulo, 'livro')} - elenco.csv"

        caminho = self.ui_choose_cast_sheet_path(nome)
        if not caminho:
            return ""
        if not Path(caminho).suffix:
            caminho += ".csv"

        try:
            destino = escrever_csv(caminho, linhas)
        except Exception as exc:                              # noqa: BLE001
            logger.exception("Não foi possível escrever a folha de elenco")
            self.ui_show_error(
                "Folha de elenco",
                f"Não foi possível escrever o ficheiro:\n{exc}",
            )
            return ""

        self.remember_path(destino, "cast")
        self.log(
            f"📋 Folha de elenco: {len(linhas)} personagem(ns) -> {destino}"
        )
        self.ui_show_info(
            "Folha de elenco",
            f"{len(linhas)} personagem(ns) exportadas para:\n{destino}\n\n"
            "Revê a voz, a idade, o sotaque e o modo antes de gerar.",
        )
        return str(destino)

    def persist_voices(self, note: str = "vozes editadas") -> None:
        """Grava descrições/modos no .analysis.json sem bloquear a GUI.

        Sem isto, mudar uma voz no painel e fechar a app perdia a escolha: só
        uma geração completa a gravava.
        """
        path = self.__dict__.get("current_analysis_file")
        if not path or not Path(path).is_file():
            return

        def guardar():
            try:
                if update_analysis_characters(
                    str(path), self.characters, note=note,
                ):
                    self.log("💾 Vozes guardadas na análise.")
            except Exception as exc:
                logger.warning("Não foi possível guardar as vozes: %s", exc)

        threading.Thread(target=guardar, daemon=True).start()

    def load_voice_models(self):
        """Carrega os modelos que o painel de vozes precisa para pré-visualizar.

        Sem isto, o ▶ (e a geração) obrigavam a clicar em GERAR primeiro para
        o motor existir em VRAM. Aqui carrega-se só o que o elenco vai usar e
        o botão fica inativo enquanto decorre.
        """
        if self._models_loading:
            self.log("⏳ Os modelos de voz já estão a carregar.")
            return
        if not getattr(self.tts, "supports_voice_design", False):
            self.log(
                f"ℹ️ O motor {engine_label(getattr(self.tts, 'engine_id', ''))} "
                "carrega sozinho ao pré-visualizar/gerar."
            )
            return
        if not self.characters:
            self.ui_show_warning(
                "Modelo de voz", "Carrega uma análise antes de carregar os modelos."
            )
            return

        self._models_loading = True
        self.ui_set_action_enabled("models", False)
        threading.Thread(target=self._load_voice_models_worker, daemon=True).start()

    def _load_voice_models_worker(self):
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        try:
            loop.run_until_complete(self._load_voice_models())
        except Exception as exc:
            logger.exception("Falha ao carregar os modelos de voz")
            self.log(f"❌ Não foi possível carregar os modelos de voz: {exc}")
        finally:
            try:
                loop.close()
            except Exception:
                pass
            self._models_loading = False
            self.ui_after(0, lambda: self.ui_set_action_enabled("models", True))

    async def _load_voice_models(self):
        from tts.vram_manager import log_vram

        modos = {
            self.voice_mode_of(cdata)
            for cdata in self.characters.values() if isinstance(cdata, dict)
        }
        if not modos:
            modos = {"design"}
        self.log(
            "🎛️ A carregar modelos de voz (" + ", ".join(sorted(modos)) + ")…"
        )
        if "clone" in modos:
            await self.tts.load_base()
        if "design" in modos:
            await self.tts.load_voicedesign()
        log_vram(self.log)
        self.log("✅ Painel de vozes pronto — o ▶ já toca sem gerar o livro.")

    def _ensure_voice_model(self, use_clone: bool) -> None:
        """Carrega o modelo do modo pedido (thread de trabalho, sem UI)."""
        if not getattr(self.tts, "supports_voice_design", False):
            return
        if use_clone and getattr(self.tts, "model_base", None) is None:
            self.log("🎛️ A carregar o modelo Base (clonagem) para a pré-visualização…")
            asyncio.run(self.tts.load_base())
        elif not use_clone and getattr(self.tts, "model_design", None) is None:
            self.log("🎛️ A carregar o VoiceDesign para a pré-visualização…")
            asyncio.run(self.tts.load_voicedesign())

    def preview_character(self, char_id: str):
        """Gera e reproduz uma amostra da voz (chamar numa thread de trabalho)."""
        if (not getattr(self.tts, "supports_voice_design", False)
                and not self.tts.is_ready()):
            self.log("⚠️ O motor TTS ainda não está carregado (clica em GERAR uma vez).")
            return

        cdata = self.characters.get(char_id) or {}
        name = cdata.get("name", char_id)
        desc = self._voice_description_for_tts(cdata)
        modo = self.voice_mode_of(cdata)
        use_clone = modo == "clone"
        ref_audio = cdata.get("ref_audio") if use_clone else None
        if use_clone and not ref_audio:
            ref_audio = self._preparar_voz_do_banco(char_id, cdata)

        if use_clone and not ref_audio:
            self.ui_show_warning(
                "Atenção",
                f"«{name}» está em modo clone, mas ainda não tem referência.\n\n"
                "Escolhe um .wav, deixa o banco de vozes atribuir uma, ou "
                "muda a voz para design (descrição).",
            )
            return

        texto = f"Olá, eu sou o {name}. Esta é uma amostra da minha voz."
        out_path = self.temp_dir / f"preview_{char_id}.wav"
        self.log(f"▶ A gerar preview de {name} ({modo})…")
        try:
            # O modelo do modo pedido carrega sozinho: o painel funciona sem
            # obrigar a gerar o livro todo primeiro.
            self._ensure_voice_model(use_clone)
            if use_clone:
                gerado = self.tts.generate_clone(
                    texto, ref_audio, str(out_path),
                    ref_text=cdata.get("ref_text", ""),
                )
            else:
                gerado = self.tts.generate_design(
                    texto, desc, "neutral", str(out_path),
                    gender=character_gender(cdata, char_id),
                )
            # A amostra tem de soar como a voz que vai para o M4B. Se a
            # análise já tem o deslocamento final da personagem, o preview
            # aplica exatamente o mesmo; sem ele, mede a amostra para o F0 da
            # voz atribuída (a amostra é outro texto). Em design não há alvo
            # de referência e o M4B também não é calibrado.
            if gerado is not False and use_clone:
                try:
                    from tts.f0_calibration import calibrar_preview

                    calibrar_preview(
                        out_path, cdata, log_fn=self.log,
                        motor=str(getattr(self.tts, "engine_id", "") or ""),
                    )
                except Exception as exc:                         # noqa: BLE001
                    logger.warning("Calibração do preview falhou: %s", exc)
                    self.log(f"⚠️ Calibração do preview indisponível: {exc}")
            self._play_audio_file(str(out_path))
            self.log(f"✅ Preview de {name} gerado ({modo}).")
        except Exception as e:
            self.log(f"❌ Erro no preview: {e}")

# ═══════════════════════════════════════════════════════════════════════════════
# FRONT-END TKINTER / CUSTOMTKINTER
# Mantido como alternativa à GUI Qt (main_tk.py); partilha a mesma lógica.
# ═══════════════════════════════════════════════════════════════════════════════
class AudiobookApp(ctk.CTk, AudiobookController):
    """Janela Tkinter da aplicação."""

    _ACTION_WIDGETS = {
        "analyze": "btn_analyze",
        "load": "btn_load_analysis",
        "generate": "btn_generate",
        "stop": "btn_stop",
        "sounds": "btn_analyze_sounds",
        "audit": "btn_audit",
        "correct": "btn_correct",
        "voices": "btn_voices",
    }

    def __init__(self):
        ctk.CTk.__init__(self)
        AudiobookController.__init__(self)

        self.title("Portugal Narrator Pro")
        self.geometry("1100x1200")

        # Motor de análise guardado (Ollama/Basalt) antes de construir a
        # UI: `build_ollama_section` já pede a lista ao motor ativo.
        from ui.settings_window import load_settings
        llm_backend.configure(load_settings())
        self._build_ui()
        self._create_menu()
        self.protocol("WM_DELETE_WINDOW", self._on_close_app)
        self._drain_ui_queue()
        self._post_init()

    # ── construção da janela ────────────────────────────────────────────────
    def _create_menu(self):
        menu_bar = tk.Menu(self)
        self.config(menu=menu_bar)
        settings_menu = tk.Menu(menu_bar, tearoff=0)
        settings_menu.add_command(label="Definições", command=self._open_settings)
        settings_menu.add_separator()
        settings_menu.add_command(label="Limpar cache incremental",
                                  command=self.clear_incremental_cache)
        menu_bar.add_cascade(label="⚙️", menu=settings_menu)

    def _open_settings(self):
        from ui.settings_window import SettingsWindow, load_settings
        model = None
        if llm_backend.active_backend() != llm_backend.BASALT:
            model = self.ui_get_model() or self.model_name
        SettingsWindow(self, load_settings(model), self._apply_settings)

    def _build_ui(self):
        from ui.widgets import (
            build_header, build_file_section, build_production_mode_section,
            build_ollama_section, build_action_section, build_character_section,
            build_audio_controls, build_progress_section
        )
        from ui.sound_panel import build_sound_panel

        self.grid_columnconfigure(0, weight=1)
        build_header(self)
        build_file_section(self)
        build_production_mode_section(self)
        build_ollama_section(self)
        build_action_section(self)
        build_character_section(self)
        build_sound_panel(self)
        build_audio_controls(self)
        build_progress_section(self)

        self.set_production_mode(self._production_mode)

    def _on_production_mode_changed(self, selected_label: str):
        self.set_production_mode(PRODUCTION_MODE_IDS[PRODUCTION_MODES.index(selected_label)])

    def _on_close_app(self):
        self.shutdown()
        self.destroy()

    # ── fila de logs/progresso (thread principal) ───────────────────────────
    def _drain_ui_queue(self):
        try:
            while True:
                kind, payload = self._ui_queue.get_nowait()
                if kind == "log":
                    self._log_safe(payload)
                elif kind == "progress":
                    self._progress_safe(*payload)
        except queue.Empty:
            pass
        except tk.TclError:
            return
        try:
            self.after(50, self._drain_ui_queue)
        except tk.TclError:
            pass

    def _log_safe(self, text: str):
        self.textbox.insert("end", f"    > {text}\n")
        self.textbox.see("end")

    def _progress_safe(self, value: float, label: str):
        self.progress_bar.set(value)
        self.label_progress.configure(text=label)

    def update_speed_label(self, val):
        self.label_speed_val.configure(text=f"{float(val):.2f}x")

    # ── hooks de UI ─────────────────────────────────────────────────────────
    def ui_after(self, ms, fn):
        self.after(ms, fn)

    def ui_set_progress(self, value, label):
        self.progress_bar.set(value)
        self.label_progress.configure(text=label)

    def ui_set_cache_metrics(self, text):
        self.label_cache_metrics.configure(text=text)

    def ui_set_speed_label(self, text):
        self.label_speed_val.configure(text=text)

    def ui_set_mode_description(self, text):
        self.label_mode_desc.configure(text=text)

    def ui_show_character_panel(self, visible):
        if not hasattr(self, "char_scroll"):
            return
        if visible:
            self.char_scroll.pack(padx=20, fill="x", before=self.audio_frame)
            # Voltar de Narrador para Novela tem de mostrar o elenco já
            # analisado, não um painel vazio até se repetir a análise.
            if self.characters and not self.char_widgets:
                self.ui_render_characters()
        else:
            self.char_scroll.pack_forget()

    def ui_show_sound_panel(self, visible):
        if not hasattr(self, "sound_frame_outer"):
            return
        if visible:
            self.sound_frame_outer.pack(pady=5, padx=20, fill="x", before=self.audio_frame)
            if self.sound_events and self.sound_placeholder.winfo_exists():
                self.ui_render_sounds()
        else:
            self.sound_frame_outer.pack_forget()

    def ui_set_models(self, models):
        if not models:
            return
        self.model_combobox.configure(values=models)
        if self.model_combobox.get() not in models:
            self.model_combobox.set(models[0])

    def ui_set_model(self, model):
        self.model_combobox.set(model)

    def ui_get_model(self):
        try:
            return self.model_combobox.get()
        except Exception:
            return self.model_name

    def ui_get_speed(self):
        return float(self.speed_slider.get())

    def ui_set_title(self, title):
        self.entry_title.delete(0, tk.END)
        self.entry_title.insert(0, title)

    def ui_get_title(self):
        return self.entry_title.get()

    def ui_get_author(self):
        return self.entry_author.get()

    def ui_set_author(self, author):
        self.entry_author.delete(0, tk.END)
        self.entry_author.insert(0, author or "")

    def ui_set_cover(self, path):
        """A GUI Tk não tem miniatura: marca o botão para a capa escolhida."""
        self._cover_path = str(path or "")
        button = self.__dict__.get("btn_cover")
        if button is not None:
            try:
                button.configure(
                    text="🖼️ Capa ✓" if self._cover_path else "🖼️ Capa"
                )
            except Exception:
                pass

    def ui_apply_voice_modes(self, mode):
        """Põe os combos do painel Tk no modo pedido (antes do redesenho)."""
        for cdata in self.characters.values():
            if not isinstance(cdata, dict):
                continue
            var = cdata.get("_voice_mode")
            if var is not None:
                try:
                    var.set(mode)
                except Exception:
                    pass
            button = cdata.get("_wav_btn")
            if button is not None:
                try:
                    button.configure(
                        state="normal" if mode == "clone" else "disabled"
                    )
                except Exception:
                    pass

    def ui_set_file_info(self, text):
        self.label_file_info.configure(text=text, text_color="#3498db")

    def ui_set_sounds_db(self, text):
        self.label_sounds_db.configure(text=text)

    def ui_set_action_enabled(self, action, enabled):
        widget = getattr(self, self._ACTION_WIDGETS.get(action, ""), None)
        if widget is not None:
            widget.configure(state="normal" if enabled else "disabled")

    def ui_render_characters(self):
        from ui.character_panel import display_characters
        display_characters(self)

    def ui_render_sounds(self):
        from ui.sound_panel import display_sound_events
        display_sound_events(self, self.sound_events)

    def ui_read_character_values(self):
        for cdata in self.characters.values():
            if not isinstance(cdata, dict):
                continue
            for widget_key, data_key in (("_name_entry", "name"), ("_desc_entry", "description")):
                widget = cdata.get(widget_key)
                if widget is None:
                    continue
                try:
                    value = widget.get().strip()
                except Exception:
                    continue
                if value:
                    cdata[data_key] = value
            mode_var = cdata.get("_voice_mode")
            if mode_var is not None:
                try:
                    cdata["voice_mode"] = mode_var.get()
                except Exception:
                    pass

    def ui_read_sound_values(self):
        from ui.sound_panel import read_sound_panel_values
        return [read_sound_panel_values(ev) for ev in self.sound_events]

    def ui_ask_yes_no(self, title, message):
        if threading.current_thread() is threading.main_thread():
            return bool(messagebox.askyesno(title, message))
        result = {"value": False}
        done = threading.Event()

        def ask():
            try:
                result["value"] = bool(messagebox.askyesno(title, message))
            finally:
                done.set()

        self.after(0, ask)
        if not done.wait(300):
            return False
        return result["value"]

    def ui_confirm_export_incomplete(self, title, message):
        """Pergunta de exportação com falhas: "Não" por omissão, sem limite.

        Exportar um livro incompleto tem de ser uma escolha explícita: um
        Enter no diálogo não pode confirmar e a pergunta não expira.
        """
        def ask():
            return bool(messagebox.askyesno(
                title, message, default=messagebox.NO))

        if threading.current_thread() is threading.main_thread():
            return ask()
        result = {"value": False}
        done = threading.Event()

        def scheduled():
            try:
                result["value"] = ask()
            finally:
                done.set()

        self.after(0, scheduled)
        done.wait()
        return result["value"]

    def _dialog(self, fn, *args):
        """Mostra um diálogo na thread principal, venha de onde vier o pedido."""
        if threading.current_thread() is threading.main_thread():
            fn(*args)
        else:
            self.after(0, lambda: fn(*args))

    def ui_show_warning(self, title, message):
        self._dialog(messagebox.showwarning, title, message)

    def ui_show_error(self, title, message):
        self._dialog(messagebox.showerror, title, message)

    def ui_show_info(self, title, message):
        self._dialog(messagebox.showinfo, title, message)

    def ui_show_chapters(self, chapters, exact):
        """Lista de capítulos em janela própria (só leitura, na GUI Tk)."""
        def show():
            window = ctk.CTkToplevel(self)
            window.title("Capítulos do audiobook")
            window.geometry("640x580")
            note = (
                "Tempos exatos da última exportação Cinema deste livro."
                if exact else
                "Tempos estimados a partir do texto — os definitivos são "
                "medidos ao gerar."
            )
            ctk.CTkLabel(window, text=note, wraplength=600,
                         justify="left").pack(padx=14, pady=(12, 6), anchor="w")
            box = ctk.CTkTextbox(window, width=600, height=470)
            box.pack(padx=14, pady=(0, 12), fill="both", expand=True)

            lines = []
            total = 0.0
            for index, chapter in enumerate(chapters, start=1):
                start = float(chapter.get("start") or 0.0)
                end = float(chapter.get("end") or start)
                total += max(0.0, end - start)
                lines.append(f"{index:>3}. {chapter.get('title') or ''}")
                lines.append(
                    f"     {format_hms(start)}  ·  duração {format_hms(end - start)}"
                )
            lines.append("")
            lines.append(f"{len(chapters)} capítulos · total {format_hms(total)}")
            box.insert("1.0", "\n".join(lines))
            box.configure(state="disabled")

        self._dialog(show)

    def ui_choose_book(self):
        return filedialog.askopenfilename(
            initialdir=self.dialog_dir("book") or None,
            filetypes=[("Livros", "*.txt *.pdf *.epub *.mobi *.docx")],
        ) or ""

    def ui_choose_cover(self):
        return filedialog.askopenfilename(
            initialdir=self.dialog_dir("cover") or None,
            filetypes=[("Imagens", "*.jpg *.jpeg *.png *.webp *.bmp")],
        ) or ""
    def ui_choose_analysis(self):
        return filedialog.askopenfilename(
            title="Selecionar Análise",
            filetypes=[("Análises JSON", "*.analysis.json"), ("JSON", "*.json"), ("Todos", "*.*")],
            initialdir=self.dialog_dir("analysis") or str(ANALYSIS_DIR),
        ) or ""

    def ui_choose_cast_sheet_path(self, default_name):
        return filedialog.asksaveasfilename(
            title="Guardar folha de elenco",
            initialdir=self.dialog_dir("cast") or str(OUTPUT_DIR),
            initialfile=default_name,
            defaultextension=".csv",
            filetypes=[("Folha de elenco (CSV)", "*.csv"), ("Todos", "*.*")],
        ) or ""
