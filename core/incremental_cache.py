# core/incremental_cache.py
# ─── Cache incremental da análise (por capítulo) ────────────────────────────
#
# Objetivo: retomar um livro a meio sem voltar a chamar o Ollama para os
# capítulos já concluídos.
#
# O que é guardado, em `analyses/_chapters/<hash-do-livro>/`:
#   * um JSON por capítulo, com os segmentos em bruto devolvidos por
#     `analyze_block` (o pós-processamento global continua a correr no fim);
#   * a descoberta de personagens da Fase 1;
#   * os aliases extraídos para o elenco final.
#
# A chave inclui a versão do formato, o modelo, o tamanho do bloco e um
# fingerprint do código que constrói o prompt respetivo (calculado em
# `core.ollama_analyzer`). Mudar um prompt invalida automaticamente só os
# resultados desse tipo — sem depender de subir CACHE_VERSION à mão.
#
# ÍNDICE (SQLite, `analyses/_chapters/_index.sqlite3`):
#   * cada ficheiro tem uma linha com metadados, tamanho e `last_used_at`;
#   * o LRU das leituras é atualizado em lote (a cada `_LRU_FLUSH_EVERY`
#     entradas e antes de prune/clear/fecho), com o timestamp do momento da
#     leitura — menos escritas SQLite sem perder a ordem de utilização;
#   * durante análises longas, `periodic_lru_flush()` grava os pendentes em
#     background a cada `_LRU_PERIODIC_FLUSH_SECONDS`, limitando o que se
#     perde num encerramento abrupto;
#   * `prune_cache()` consulta o índice — já não percorre os JSON em cada
#     análise — e remove variantes antigas, entradas expiradas e, quando o
#     total excede `CACHE_MAX_SIZE_MB`, as menos recentemente usadas (LRU)
#     até voltar a caber;
#   * ficheiros antigos são importados uma única vez, quando o índice é
#     criado (ou recriado), para não perder cache de versões anteriores.
#
# CACHE_VERSION só precisa de subir quando muda o FORMATO do cache ou algo
# fora dos prompts que altere os resultados guardados.

from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import re
import shutil
import sqlite3
import threading
import time
from contextlib import closing, contextmanager
from datetime import datetime
from pathlib import Path

from config.settings import ANALYSIS_DIR
from core.ollama_analyzer import (
    ANALYZE_PROMPT_FINGERPRINT,
    DISCOVERY_PROMPT_FINGERPRINT,
    ALIASES_PROMPT_FINGERPRINT,
)

logger = logging.getLogger(__name__)

CACHE_VERSION = 1
CACHE_ROOT = ANALYSIS_DIR / "_chapters"
# Dias sem uso antes de um cache ser removido. 0 desativa a limpeza por idade.
CACHE_MAX_AGE_DAYS = 30
# Quota total do cache em MB. 0 desativa a limpeza por espaço.
CACHE_MAX_SIZE_MB = 2048
_TMP_MAX_AGE_HOURS = 1
_INDEX_NAME = "_index.sqlite3"
_INDEX_SCHEMA_VERSION = 1
_INDEX_INIT_LOCK = threading.Lock()

# LRU em lote: leituras durante a retoma só tocam no SQLite a cada N entradas
# (ou num flush explícito antes de prune/clear/cache_size).
_LRU_FLUSH_EVERY = 16
# Intervalo do flush periódico em background durante uma análise/retoma.
# Sem ele, os últimos acessos ficam em memória até ao prune/fecho e um
# encerramento abrupto perde a ordenação dessas entradas.
_LRU_PERIODIC_FLUSH_SECONDS = 30.0
_LRU_LOCK = threading.Lock()
_LRU_PENDING: dict[str, tuple] = {}
_LRU_ROOT: Path | None = None

# Histórico de retomas por livro. Fica fora dos diretórios de cache (e fora
# do índice SQLite) para sobreviver ao prune/clear do cache de um livro.
CACHE_HISTORY_LIMIT = 30
_HISTORY_LOCK = threading.Lock()

# Métricas reiniciadas no início de cada análise. Contam os hits do cache e
# as escritas do fluxo normal do índice (upserts + flush do LRU); as remoções
# de manutenção (prune/clear) ficam de fora para não poluir a leitura de uma
# retoma.
#
# `saved_ms` acumula a duração real das unidades reutilizadas (guardada no
# JSON pela análise que as criou). Entradas antigas, sem `analysis_seconds`,
# caem em `unmeasured_*`: a UI estima-as a partir dos caracteres do texto.
_METRICS_LOCK = threading.Lock()
_CACHE_METRICS = {
    "chapter_hits": 0,
    "phase1_hits": 0,
    "alias_hits": 0,
    "sqlite_writes": 0,
    "sqlite_rows": 0,
    "saved_ms": 0,
    "unmeasured_chapter_chars": 0,
    "unmeasured_phase1_hits": 0,
    "unmeasured_alias_hits": 0,
}


def reset_cache_metrics() -> None:
    """Reinicia os contadores usados pelo painel de análise."""
    with _METRICS_LOCK:
        for key in _CACHE_METRICS:
            _CACHE_METRICS[key] = 0


def get_cache_metrics() -> dict[str, int]:
    """Fotografia thread-safe dos contadores; inclui o total de hits."""
    with _METRICS_LOCK:
        snapshot = dict(_CACHE_METRICS)
    snapshot["hits"] = (
        snapshot["chapter_hits"]
        + snapshot["phase1_hits"]
        + snapshot["alias_hits"]
    )
    return snapshot


def _record_metric(name: str, amount: int = 1) -> None:
    if amount <= 0:
        return
    with _METRICS_LOCK:
        _CACHE_METRICS[name] += int(amount)


def _normalize_duration(value) -> float | None:
    """Duração positiva arredondada para ms; None se não for utilizável."""
    try:
        seconds = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(seconds) or seconds <= 0:
        return None
    rounded = round(seconds, 3)
    return rounded if rounded > 0 else None


def _record_hit_time(data: dict, fallback_chars: int = 0,
                     unmeasured_key: str | None = None) -> None:
    """Soma o tempo real de uma unidade vinda do cache.

    Caches anteriores à gravação de `analysis_seconds` não têm tempo medido;
    nesse caso guarda-se a matéria-prima (caracteres ou tipo de hit) para a
    UI fazer uma estimativa em vez de a esconder.
    """
    seconds = _normalize_duration(data.get("analysis_seconds"))
    if seconds is not None:
        saved_ms = int(round(seconds * 1000))
        if saved_ms > 0:
            _record_metric("saved_ms", saved_ms)
            return
    if fallback_chars > 0:
        _record_metric("unmeasured_chapter_chars", fallback_chars)
    if unmeasured_key:
        _record_metric(unmeasured_key)


# ─────────────────────────────────────────────────────────────────────────────
# Histórico de métricas por retoma
# ─────────────────────────────────────────────────────────────────────────────
def _history_path(book_hash: str) -> Path:
    # A extensão .jsonl mantém estes ficheiros fora de _migrate_index/prune,
    # que só varrem *.json.
    return CACHE_ROOT / "_history" / f"{(book_hash or 'sem_livro')[:24]}.jsonl"


def _trim_history(path: Path) -> None:
    """Mantém apenas as últimas `CACHE_HISTORY_LIMIT` retomas."""
    try:
        limit = max(1, int(CACHE_HISTORY_LIMIT))
    except (TypeError, ValueError):
        limit = 30
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError:
        return
    if len(lines) <= limit:
        return
    tmp = path.with_suffix(path.suffix + ".tmp")
    try:
        tmp.write_text(
            "\n".join(lines[-limit:]) + "\n", encoding="utf-8"
        )
        os.replace(tmp, path)
    except OSError as exc:
        logger.warning("Histórico de cache não compactado em %s: %s", path, exc)


def record_cache_history(
    book_hash: str,
    metrics: dict | None = None,
    *,
    total_chapters: int = 0,
    cache_files: int = 0,
    cache_bytes: int = 0,
    model_name: str = "",
    status: str = "completed",
    duration_seconds: float | None = None,
    saved_seconds: float | None = None,
) -> dict | None:
    """Acrescenta uma entrada de métricas ao histórico do livro.

    A entrada é autónoma: guarda os contadores, o tamanho do cache, a duração
    da execução e o tempo poupado já calculado, para comparações futuras não
    dependerem do texto/estado atual da aplicação.
    """
    snapshot = dict(metrics or get_cache_metrics())

    def _non_negative_int(value) -> int:
        try:
            return max(0, int(value or 0))
        except (TypeError, ValueError):
            return 0

    saved_ms = _non_negative_int(snapshot.get("saved_ms"))
    try:
        saved = float(saved_seconds) if saved_seconds is not None else saved_ms / 1000.0
    except (TypeError, ValueError):
        saved = saved_ms / 1000.0
    if not math.isfinite(saved) or saved < 0:
        saved = saved_ms / 1000.0

    entry = {
        "version": 1,
        "recorded_at": datetime.now().isoformat(timespec="seconds"),
        "book_hash": str(book_hash or ""),
        "model": str(model_name or ""),
        "status": str(status or "completed"),
        "total_chapters": _non_negative_int(total_chapters),
        "cache_files": _non_negative_int(cache_files),
        "cache_bytes": _non_negative_int(cache_bytes),
        "saved_seconds": round(saved, 3),
    }
    for key in _CACHE_METRICS:
        entry[key] = _non_negative_int(snapshot.get(key))
    entry["hits"] = _non_negative_int(
        snapshot.get("hits")
        if snapshot.get("hits") is not None
        else sum(entry[k] for k in ("chapter_hits", "phase1_hits", "alias_hits"))
    )

    duration = _normalize_duration(duration_seconds)
    if duration is not None:
        entry["duration_seconds"] = duration

    path = _history_path(book_hash)
    try:
        with _HISTORY_LOCK:
            path.parent.mkdir(parents=True, exist_ok=True)
            with open(path, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(entry, ensure_ascii=False) + "\n")
            _trim_history(path)
    except (OSError, TypeError, ValueError) as exc:
        logger.warning("Histórico de cache não gravado em %s: %s", path, exc)
        return None
    return entry


def load_cache_history(
    book_hash: str, limit: int = CACHE_HISTORY_LIMIT
) -> list[dict]:
    """Lê as últimas `limit` retomas, da mais antiga para a mais recente."""
    try:
        limit = int(limit)
    except (TypeError, ValueError):
        limit = CACHE_HISTORY_LIMIT
    if limit <= 0:
        return []

    path = _history_path(book_hash)
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError:
        return []

    entries = []
    for line in lines:
        try:
            entry = json.loads(line)
        except (TypeError, ValueError):
            continue
        if isinstance(entry, dict):
            entries.append(entry)
    return entries[-limit:]


def latest_cache_history(book_hash: str) -> dict | None:
    """Última retoma registada para o livro, ou None."""
    history = load_cache_history(book_hash, limit=1)
    return history[-1] if history else None


_UPSERT_SQL = """
INSERT INTO cache_entries
    (path, kind, book_hash, model, block_size, prompt, version,
     size, created_at, last_used_at)
VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
ON CONFLICT(path) DO UPDATE SET
    kind=excluded.kind,
    book_hash=excluded.book_hash,
    model=excluded.model,
    block_size=excluded.block_size,
    prompt=excluded.prompt,
    version=excluded.version,
    size=excluded.size,
    last_used_at=MAX(cache_entries.last_used_at, excluded.last_used_at)
"""

_VERSION_RE = re.compile(r'"version"\s*:\s*(\d+)')
_PROMPT_RE = re.compile(r'"prompt"\s*:\s*"([^"]{1,64})"')
_MODEL_RE = re.compile(r'"model"\s*:\s*"([^"]*)"')
_BLOCK_RE = re.compile(r'"block_size"\s*:\s*(\d+)')
_BOOK_RE = re.compile(r'"book_hash"\s*:\s*"([^"]*)"')

_SCHEMA = """
CREATE TABLE IF NOT EXISTS cache_entries (
    path TEXT PRIMARY KEY,
    kind TEXT NOT NULL,
    book_hash TEXT NOT NULL,
    model TEXT NOT NULL,
    block_size INTEGER NOT NULL,
    prompt TEXT NOT NULL,
    version INTEGER NOT NULL,
    size INTEGER NOT NULL,
    created_at REAL NOT NULL,
    last_used_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_cache_last_used ON cache_entries(last_used_at);
CREATE INDEX IF NOT EXISTS idx_cache_book ON cache_entries(book_hash);
"""


# ─────────────────────────────────────────────────────────────────────────────
# Utilitários
# ─────────────────────────────────────────────────────────────────────────────
def _md5(text: str) -> str:
    return hashlib.md5(text.encode("utf-8", errors="ignore")).hexdigest()


def _variant(model_name: str, block_size: int, prompt_fp: str) -> str:
    """Identifica tudo o que muda o resultado de uma unidade de cache."""
    raw = f"{CACHE_VERSION}|{model_name}|{int(block_size)}|{prompt_fp}"
    return _md5(raw)[:8]


def _book_dir(book_hash: str) -> Path:
    return CACHE_ROOT / ((book_hash or "sem_livro")[:24])


def _index_path() -> Path:
    return CACHE_ROOT / _INDEX_NAME


def _rel(path: Path) -> str:
    try:
        return path.relative_to(CACHE_ROOT).as_posix()
    except ValueError:
        return path.name


def _abs(rel_path: str) -> Path:
    return CACHE_ROOT / rel_path


def _write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(data, fh, ensure_ascii=False)
    os.replace(tmp, path)


def _save_json(path: Path, data: dict) -> Path | None:
    """Grava o cache sem nunca abortar a análise se o disco falhar."""
    try:
        _write_json(path, data)
    except OSError as exc:
        logger.warning("Cache incremental não gravado em %s: %s", path, exc)
        return None
    return path


def _read_json(path: Path) -> dict | None:
    try:
        with open(path, "r", encoding="utf-8") as fh:
            data = json.load(fh)
        return data if isinstance(data, dict) else None
    except (OSError, ValueError):
        return None


def _touch(path: Path) -> None:
    """Mantém o mtime coerente (fallback se o índice for recriado)."""
    try:
        os.utime(path, None)
    except OSError:
        pass


def characters_fingerprint(characters: dict) -> str:
    """
    Hash estável do elenco que interessa aos aliases.

    Ignora chaves internas da GUI (`_name_entry`, `_desc_entry`, ...), que
    contêm widgets e não são serializáveis de forma estável.
    """
    payload = {}
    for cid, cdata in (characters or {}).items():
        if not isinstance(cdata, dict) or str(cid).startswith("_"):
            continue
        payload[str(cid)] = [
            str(cdata.get("name", "")),
            str(cdata.get("description", "")),
        ]
    raw = json.dumps(payload, ensure_ascii=False, sort_keys=True)
    return _md5(raw)


def _kind_for_path(path: Path) -> str:
    if path.name.startswith("phase1_"):
        return "phase1"
    if path.name.startswith("aliases_"):
        return "aliases"
    return "chapter"


def _prompt_for_kind(kind: str) -> str:
    if kind == "phase1":
        return DISCOVERY_PROMPT_FINGERPRINT
    if kind == "aliases":
        return ALIASES_PROMPT_FINGERPRINT
    return ANALYZE_PROMPT_FINGERPRINT


def _cache_metadata(path: Path) -> dict:
    """Lê só o início do JSON (metadados), sem carregar os segmentos."""
    try:
        with open(path, "rb") as fh:
            head = fh.read(4096).decode("utf-8", "ignore")
    except OSError:
        return {}
    version_match = _VERSION_RE.search(head)
    prompt_match = _PROMPT_RE.search(head)
    model_match = _MODEL_RE.search(head)
    block_match = _BLOCK_RE.search(head)
    book_match = _BOOK_RE.search(head)
    return {
        "version": int(version_match.group(1)) if version_match else None,
        "prompt": prompt_match.group(1) if prompt_match else None,
        "model": model_match.group(1) if model_match else None,
        "block_size": int(block_match.group(1)) if block_match else None,
        "book_hash": book_match.group(1) if book_match else None,
    }


def _expected_variant(path: Path, meta: dict) -> str | None:
    """Variante que este ficheiro teria se fosse escrito pelo código atual."""
    model = meta.get("model")
    if not model:
        return None
    kind = _kind_for_path(path)
    if kind == "phase1":
        # O nome inclui o `scope` (hash do texto enviado à descoberta), que
        # não fica nos metadados do índice; verificar o nome a partir daqui
        # apagaria todo o cache da Fase 1 a cada prune. A validade é aferida
        # pelo fingerprint do prompt e pela idade.
        return None
    if kind != "chapter":
        return _variant(model, 0, _prompt_for_kind(kind))
    block_size = meta.get("block_size")
    if block_size is None:
        return None
    return _variant(model, block_size, ANALYZE_PROMPT_FINGERPRINT)


# ─────────────────────────────────────────────────────────────────────────────
# Índice SQLite
# ─────────────────────────────────────────────────────────────────────────────
def _migrate_index(conn: sqlite3.Connection) -> None:
    """Importa uma vez os JSON existentes quando o índice é criado."""
    try:
        schema_version = conn.execute("PRAGMA user_version").fetchone()[0]
    except sqlite3.Error:
        schema_version = 0
    if schema_version >= _INDEX_SCHEMA_VERSION:
        return

    rows = []
    if CACHE_ROOT.is_dir():
        try:
            candidates = CACHE_ROOT.rglob("*.json")
        except OSError:
            candidates = []
        for path in candidates:
            try:
                if not path.is_file():
                    continue
                stat = path.stat()
                meta = _cache_metadata(path)
                kind = _kind_for_path(path)
                rows.append((
                    _rel(path), kind, str(meta.get("book_hash") or ""),
                    str(meta.get("model") or ""),
                    int(meta.get("block_size") or 0),
                    str(meta.get("prompt") or ""),
                    int(meta.get("version") or 0),
                    stat.st_size, stat.st_mtime, stat.st_mtime,
                ))
            except OSError:
                continue

    with conn:
        if rows:
            conn.executemany(
                "INSERT OR REPLACE INTO cache_entries "
                "(path, kind, book_hash, model, block_size, prompt, version, "
                " size, created_at, last_used_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                rows,
            )
        conn.execute(f"PRAGMA user_version = {_INDEX_SCHEMA_VERSION}")

    if rows:
        logger.info("Índice do cache incremental criado: %d entrada(s).", len(rows))


def _connect() -> sqlite3.Connection:
    CACHE_ROOT.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(_index_path()), timeout=10)
    try:
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA synchronous=NORMAL")
        conn.executescript(_SCHEMA)
        with _INDEX_INIT_LOCK:
            _migrate_index(conn)
    except sqlite3.Error:
        conn.close()
        raise
    return conn


def _entry_row(
    path: Path,
    kind: str,
    book_hash: str,
    model: str,
    block_size: int,
    prompt: str,
    version: int = CACHE_VERSION,
    last_used_at: float | None = None,
) -> tuple:
    try:
        size = path.stat().st_size
    except OSError:
        size = 0
    now = time.time()
    last_used = now if last_used_at is None else float(last_used_at)
    return (
        _rel(path), kind, book_hash or "", model or "",
        int(block_size or 0), prompt or "", int(version),
        int(size), now, last_used,
    )


def _index_upsert(
    path: Path,
    kind: str,
    book_hash: str,
    model: str,
    block_size: int,
    prompt: str,
    version: int = CACHE_VERSION,
    last_used_at: float | None = None,
) -> None:
    """Regista/atualiza a entrada; falhas do índice nunca quebram a análise."""
    row = _entry_row(
        path, kind, book_hash, model, block_size, prompt,
        version, last_used_at,
    )
    try:
        with closing(_connect()) as conn:
            with conn:
                conn.execute(_UPSERT_SQL, row)
    except (sqlite3.Error, OSError) as exc:
        logger.warning("Índice do cache não atualizado (%s): %s", path, exc)
    else:
        _record_metric("sqlite_writes")
        _record_metric("sqlite_rows")


def _index_set_last_used(path: Path, when: float) -> None:
    """Força o timestamp (manutenção/testes); não usado no fluxo normal."""
    try:
        with closing(_connect()) as conn:
            with conn:
                conn.execute(
                    "UPDATE cache_entries SET last_used_at = ? WHERE path = ?",
                    (float(when), _rel(path)),
                )
    except (sqlite3.Error, OSError) as exc:
        logger.warning("LRU do cache não ajustado (%s): %s", path, exc)


def _mark_used(
    path: Path,
    kind: str,
    book_hash: str,
    model: str,
    block_size: int,
    prompt: str,
) -> None:
    """Adia a atualização do LRU; o timestamp é o do momento da leitura."""
    global _LRU_ROOT
    row = _entry_row(path, kind, book_hash, model, block_size, prompt)
    with _LRU_LOCK:
        if _LRU_ROOT != CACHE_ROOT:
            _LRU_PENDING.clear()
            _LRU_ROOT = CACHE_ROOT
        # Duas leituras do mesmo ficheiro podem chegar fora de ordem; guarda
        # sempre o timestamp mais recente (row[9] = last_used_at).
        previous = _LRU_PENDING.get(row[0])
        if previous is None or row[9] >= previous[9]:
            _LRU_PENDING[row[0]] = row
        should_flush = len(_LRU_PENDING) >= _LRU_FLUSH_EVERY
    if should_flush:
        flush_lru()


def flush_lru() -> int:
    """Grava em lote os acessos pendentes; devolve quantas entradas gravou."""
    global _LRU_ROOT
    with _LRU_LOCK:
        if _LRU_ROOT != CACHE_ROOT:
            _LRU_PENDING.clear()
            _LRU_ROOT = CACHE_ROOT
        rows = list(_LRU_PENDING.values())
        _LRU_PENDING.clear()
    if not rows:
        return 0
    try:
        with closing(_connect()) as conn:
            with conn:
                conn.executemany(_UPSERT_SQL, rows)
    except (sqlite3.Error, OSError) as exc:
        logger.warning("LRU do cache não gravado em lote: %s", exc)
        with _LRU_LOCK:
            if _LRU_ROOT == CACHE_ROOT:
                for row in rows:
                    _LRU_PENDING.setdefault(row[0], row)
        return 0
    _record_metric("sqlite_writes")
    _record_metric("sqlite_rows", len(rows))
    return len(rows)


@contextmanager
def periodic_lru_flush(interval: float | None = None):
    """Grava o LRU em background enquanto durar o bloco.

    Durante uma retoma longa, os acessos pendentes ficam em memória até ao
    próximo lote (16) ou ao prune. Este contexto acorda a cada `interval`
    segundos e grava-os, limitando o que se perde num encerramento abrupto.
    No fim faz sempre um flush final, mesmo que o bloco levante uma exceção.
    `interval <= 0` desativa apenas o flush periódico (o final mantém-se).
    """
    if interval is None:
        seconds = _LRU_PERIODIC_FLUSH_SECONDS
    else:
        try:
            seconds = float(interval)
        except (TypeError, ValueError):
            seconds = _LRU_PERIODIC_FLUSH_SECONDS

    stop = threading.Event()
    thread: threading.Thread | None = None
    if seconds > 0:
        def _flush_loop() -> None:
            while not stop.wait(seconds):
                try:
                    flush_lru()
                except Exception as exc:
                    # A manutenção do cache nunca pode matar a thread.
                    logger.warning("LRU periódico não gravado: %s", exc)

        thread = threading.Thread(
            target=_flush_loop,
            name="lru-periodic-flush",
            daemon=True,
        )
        try:
            thread.start()
        except RuntimeError as exc:
            # Sem thread continua a haver flush no fim; a análise não para.
            logger.warning("LRU periódico não iniciado: %s", exc)
            thread = None

    try:
        yield
    finally:
        stop.set()
        if thread is not None:
            thread.join(timeout=max(1.0, min(10.0, seconds + 1.0)))
        try:
            flush_lru()
        except Exception as exc:
            logger.warning("LRU final não gravado: %s", exc)


def _unlink_cache_file(path: Path, removed: dict[str, int]) -> bool:
    """Apaga o ficheiro e, se o diretório ficar vazio, o diretório."""
    try:
        size = path.stat().st_size
    except OSError:
        size = 0
    try:
        path.unlink()
    except FileNotFoundError:
        pass
    except OSError:
        return False
    else:
        removed["files"] += 1
        removed["bytes"] += size

    if path.parent != CACHE_ROOT:
        try:
            path.parent.rmdir()
            removed["dirs"] += 1
        except OSError:
            pass
    return True


# ─────────────────────────────────────────────────────────────────────────────
# Capítulos
# ─────────────────────────────────────────────────────────────────────────────
def _chapter_path(book_hash: str, chapter, model_name: str, block_size: int) -> Path:
    chapter_hash = _md5(chapter.text)
    variant = _variant(model_name, block_size, ANALYZE_PROMPT_FINGERPRINT)
    return _book_dir(book_hash) / (
        f"{int(chapter.index):04d}_{chapter_hash[:10]}_{variant}.json"
    )


def load_chapter(book_hash: str, chapter, model_name: str, block_size: int) -> list | None:
    """Segmentos já analisados para este capítulo, ou None se não houver."""
    path = _chapter_path(book_hash, chapter, model_name, block_size)
    data = _read_json(path)
    if not data:
        return None
    if data.get("version") != CACHE_VERSION:
        return None
    if data.get("chapter_hash") != _md5(chapter.text):
        return None
    if data.get("model") != model_name:
        return None
    try:
        if int(data.get("block_size", -1)) != int(block_size):
            return None
    except (TypeError, ValueError):
        return None
    segments = data.get("segments")
    if not isinstance(segments, list):
        return None
    _touch(path)
    _mark_used(
        path, "chapter", book_hash, model_name, block_size,
        ANALYZE_PROMPT_FINGERPRINT,
    )
    _record_metric("chapter_hits")
    _record_hit_time(data, fallback_chars=len(chapter.text))
    return segments


def save_chapter(
    book_hash: str, chapter, model_name: str, block_size: int, segments: list,
    duration_seconds: float | None = None,
) -> Path | None:
    path = _chapter_path(book_hash, chapter, model_name, block_size)
    payload = {
        "version": CACHE_VERSION,
        "book_hash": book_hash,
        "chapter_index": int(chapter.index),
        "chapter_title": chapter.title,
        "chapter_hash": _md5(chapter.text),
        "model": model_name,
        "block_size": int(block_size),
        "prompt": ANALYZE_PROMPT_FINGERPRINT,
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "segments": segments,
    }
    duration = _normalize_duration(duration_seconds)
    if duration is not None:
        payload["analysis_seconds"] = duration
    saved = _save_json(path, payload)
    if saved:
        _index_upsert(
            saved, "chapter", book_hash, model_name, block_size,
            ANALYZE_PROMPT_FINGERPRINT,
        )
    return saved


def count_cached_chapters(book_hash: str, chapters: list, model_name: str, block_size: int) -> int:
    return sum(
        1 for chapter in chapters
        if load_chapter(book_hash, chapter, model_name, block_size) is not None
    )


# ─────────────────────────────────────────────────────────────────────────────
# Fase 1 — descoberta de personagens
# ─────────────────────────────────────────────────────────────────────────────
def _phase1_path(book_hash: str, model_name: str, scope: str = "") -> Path:
    # O elenco depende do TEXTO enviado à descoberta, não só do livro: uma
    # análise em modo de teste vê 3 capítulos e a análise completa vê o livro
    # todo. Sem `scope`, a descoberta truncada era reutilizada pela análise
    # completa (as personagens do resto do livro nunca eram descobertas e o
    # modelo inventava descritores para quem falava).
    variant = _variant(
        model_name, 0, f"{DISCOVERY_PROMPT_FINGERPRINT}|{scope}"
    )
    return _book_dir(book_hash) / f"phase1_{variant}.json"


def load_phase1(book_hash: str, model_name: str, scope: str = "") -> dict | None:
    """Elenco descoberto para `scope` (hash do texto enviado à Fase 1)."""
    path = _phase1_path(book_hash, model_name, scope)
    data = _read_json(path)
    if not data or data.get("version") != CACHE_VERSION:
        return None
    if data.get("model") != model_name:
        return None
    characters = data.get("characters")
    if not isinstance(characters, dict) or not characters:
        return None
    _touch(path)
    _mark_used(
        path, "phase1", book_hash, model_name, 0, DISCOVERY_PROMPT_FINGERPRINT,
    )
    _record_metric("phase1_hits")
    _record_hit_time(data, unmeasured_key="unmeasured_phase1_hits")
    return characters


def save_phase1(book_hash: str, model_name: str, characters: dict,
                duration_seconds: float | None = None,
                scope: str = "") -> Path | None:
    """Guarda o elenco descoberto a partir de `scope` (texto da Fase 1)."""
    path = _phase1_path(book_hash, model_name, scope)
    payload = {
        "version": CACHE_VERSION,
        "book_hash": book_hash,
        "model": model_name,
        "prompt": DISCOVERY_PROMPT_FINGERPRINT,
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "characters": characters,
    }
    duration = _normalize_duration(duration_seconds)
    if duration is not None:
        payload["analysis_seconds"] = duration
    saved = _save_json(path, payload)
    if saved:
        _index_upsert(
            saved, "phase1", book_hash, model_name, 0,
            DISCOVERY_PROMPT_FINGERPRINT,
        )
    return saved


# ─────────────────────────────────────────────────────────────────────────────
# Aliases
# ─────────────────────────────────────────────────────────────────────────────
def _aliases_path(book_hash: str, characters: dict, model_name: str) -> Path:
    fingerprint = characters_fingerprint(characters)[:12]
    variant = _variant(model_name, 0, ALIASES_PROMPT_FINGERPRINT)
    return _book_dir(book_hash) / f"aliases_{fingerprint}_{variant}.json"


def load_aliases(book_hash: str, characters: dict, model_name: str) -> dict | None:
    path = _aliases_path(book_hash, characters, model_name)
    data = _read_json(path)
    if not data or data.get("version") != CACHE_VERSION:
        return None
    if data.get("model") != model_name:
        return None
    if data.get("characters_fingerprint") != characters_fingerprint(characters):
        return None
    aliases = data.get("aliases")
    if not isinstance(aliases, dict):
        return None
    _touch(path)
    _mark_used(
        path, "aliases", book_hash, model_name, 0, ALIASES_PROMPT_FINGERPRINT,
    )
    _record_metric("alias_hits")
    _record_hit_time(data, unmeasured_key="unmeasured_alias_hits")
    return aliases


def save_aliases(book_hash: str, characters: dict, model_name: str, aliases: dict,
                 duration_seconds: float | None = None) -> Path | None:
    path = _aliases_path(book_hash, characters, model_name)
    payload = {
        "version": CACHE_VERSION,
        "book_hash": book_hash,
        "model": model_name,
        "prompt": ALIASES_PROMPT_FINGERPRINT,
        "characters_fingerprint": characters_fingerprint(characters),
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "aliases": aliases,
    }
    duration = _normalize_duration(duration_seconds)
    if duration is not None:
        payload["analysis_seconds"] = duration
    saved = _save_json(path, payload)
    if saved:
        _index_upsert(
            saved, "aliases", book_hash, model_name, 0,
            ALIASES_PROMPT_FINGERPRINT,
        )
    return saved


# ─────────────────────────────────────────────────────────────────────────────
# Gestão
# ─────────────────────────────────────────────────────────────────────────────
def clear_book_cache(book_hash: str) -> int:
    """Remove o cache incremental de um livro; devolve o nº de ficheiros."""
    flush_lru()
    directory = _book_dir(book_hash)
    try:
        count = sum(1 for _ in directory.glob("*.json")) if directory.is_dir() else 0
    except OSError:
        count = 0

    try:
        with closing(_connect()) as conn:
            with conn:
                conn.execute(
                    "DELETE FROM cache_entries WHERE book_hash = ?",
                    (book_hash or "",),
                )
    except (sqlite3.Error, OSError) as exc:
        logger.warning("Índice do cache não limpo para %s: %s", book_hash, exc)

    shutil.rmtree(directory, ignore_errors=True)
    return count


def cache_size(book_hash: str, flush: bool = True) -> tuple[int, int]:
    """(nº de ficheiros, bytes ocupados) do cache deste livro, pelo índice.

    As leituras de LRU pendentes não alteram tamanho nem número de ficheiros;
    `flush=False` permite consultar o índice para métricas sem forçar já o
    lote pendente.
    """
    if flush:
        flush_lru()
    try:
        with closing(_connect()) as conn:
            row = conn.execute(
                "SELECT COUNT(*), COALESCE(SUM(size), 0) "
                "FROM cache_entries WHERE book_hash = ?",
                (book_hash or "",),
            ).fetchone()
        return int(row[0]), int(row[1])
    except (sqlite3.Error, OSError) as exc:
        logger.warning("Índice do cache indisponível: %s", exc)

    # Fallback: só quando o índice falha.
    directory = _book_dir(book_hash)
    if not directory.is_dir():
        return 0, 0
    files = list(directory.glob("*.json"))
    return len(files), sum(f.stat().st_size for f in files if f.is_file())


# ─────────────────────────────────────────────────────────────────────────────
# Limpeza automática (índice + LRU + quota)
# ─────────────────────────────────────────────────────────────────────────────
def prune_cache(
    max_age_days: int | None = None, max_size_mb: float | None = None
) -> dict[str, int]:
    """
    Limpa o cache usando o índice, sem varrer os JSON.

    Remove entradas quando:
      * a versão do formato é antiga (nunca mais são encontradas pelo load);
      * o nome já não corresponde à variante calculada a partir dos próprios
        metadados (modelo/bloco) e do prompt atual (idem);
      * têm um fingerprint de prompt conhecido e diferente do atual (idem);
      * não são usadas há mais de `max_age_days` (0 desativa a idade).

    Depois, se `max_size_mb` > 0 e o total exceder a quota, remove as entradas
    menos recentemente usadas até caber. Caches de outros modelos/blocos com o
    prompt atual são mantidos enquanto couberem na quota.
    """
    if max_age_days is None:
        max_age_days = CACHE_MAX_AGE_DAYS
    try:
        max_age_days = int(max_age_days)
    except (TypeError, ValueError):
        max_age_days = CACHE_MAX_AGE_DAYS

    if max_size_mb is None:
        max_size_mb = CACHE_MAX_SIZE_MB
    try:
        quota_bytes = int(float(max_size_mb) * 1024 * 1024)
        if quota_bytes < 0:
            quota_bytes = 0
    except (TypeError, ValueError):
        quota_bytes = int(CACHE_MAX_SIZE_MB * 1024 * 1024)

    # Os acessos pendentes têm de entrar antes de decidir o que é LRU.
    flush_lru()

    removed = {"files": 0, "bytes": 0, "dirs": 0, "evicted": 0}
    now = time.time()
    cutoff = now - max_age_days * 86400 if max_age_days > 0 else None

    try:
        with closing(_connect()) as conn:
            rows = conn.execute(
                "SELECT path, kind, model, block_size, prompt, version, "
                "       last_used_at FROM cache_entries"
            ).fetchall()

            stale_paths = []
            for rel_path, kind, model, block_size, prompt, version, last_used in rows:
                path = _abs(rel_path)
                if not path.is_file():
                    stale_paths.append(rel_path)
                    if path.parent != CACHE_ROOT:
                        try:
                            path.parent.rmdir()
                            removed["dirs"] += 1
                        except OSError:
                            pass
                    continue

                stale = version < CACHE_VERSION
                if not stale and version == CACHE_VERSION:
                    expected = _expected_variant(
                        path, {"model": model, "block_size": block_size}
                    )
                    if expected is not None \
                            and path.stem.rsplit("_", 1)[-1] != expected:
                        stale = True
                if not stale and prompt \
                        and prompt != _prompt_for_kind(kind):
                    stale = True
                if not stale and cutoff is not None and last_used < cutoff:
                    stale = True

                if stale and _unlink_cache_file(path, removed):
                    stale_paths.append(rel_path)

            if stale_paths:
                with conn:
                    conn.executemany(
                        "DELETE FROM cache_entries WHERE path = ?",
                        [(rel,) for rel in stale_paths],
                    )

            # Quota: LRU até caber.
            if quota_bytes > 0:
                lru_rows = conn.execute(
                    "SELECT path, size FROM cache_entries "
                    "ORDER BY last_used_at ASC"
                ).fetchall()
                total = sum(int(size) for _, size in lru_rows)
                evicted = []
                for rel_path, size in lru_rows:
                    if total <= quota_bytes:
                        break
                    if _unlink_cache_file(_abs(rel_path), removed):
                        evicted.append(rel_path)
                        total -= int(size)
                        removed["evicted"] += 1
                if evicted:
                    with conn:
                        conn.executemany(
                            "DELETE FROM cache_entries WHERE path = ?",
                            [(rel,) for rel in evicted],
                        )
    except (sqlite3.Error, OSError) as exc:
        logger.warning("Limpeza do índice do cache falhou: %s", exc)

    # Temporários de escritas interrompidas (não são entradas do índice).
    tmp_cutoff = now - _TMP_MAX_AGE_HOURS * 3600
    try:
        tmp_files = list(CACHE_ROOT.rglob("*.tmp"))
    except OSError:
        tmp_files = []
    for path in tmp_files:
        try:
            if path.is_file() and path.stat().st_mtime < tmp_cutoff:
                _unlink_cache_file(path, removed)
        except OSError:
            continue

    # Diretórios de livro que ficaram vazios (sem varrer JSON).
    try:
        directories = [p for p in CACHE_ROOT.iterdir() if p.is_dir()]
    except OSError:
        directories = []
    for directory in directories:
        try:
            directory.rmdir()
            removed["dirs"] += 1
        except OSError:
            pass

    return removed
