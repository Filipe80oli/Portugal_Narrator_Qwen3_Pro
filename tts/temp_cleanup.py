# tts/temp_cleanup.py
# ─── Limpeza dos temporários de áudio depois de o M4B ser criado ───────────────
#
# A limpeza só deve ser chamada quando a exportação terminou com sucesso.
# As referências de voz e as âncoras são primeiro movidas para voices/;
# depois todo o conteúdo de temp_audio_chunks/ (segmentos, pausas, subpastas
# por livro, metadados e dono do cache) é apagado.

import hashlib
import logging
import re
import shutil
from pathlib import Path

logger = logging.getLogger(__name__)

# Só são removidos no fim, e apenas se tudo o resto foi apagado. Se ficarem
# segmentos residuais, estes metadados permitem ao motor detetar que o cache
# pertence a outro livro e não reutilizar áudio por engano.
_DEFERRED_NAMES = {"cache_owner.json", "segment_metadata.json"}


def _empty_stats() -> dict:
    return {"files": 0, "dirs": 0, "bytes": 0, "kept": 0, "errors": []}


def _sha1(path: Path) -> str:
    digest = hashlib.sha1()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _same_content(first: Path, second: Path) -> bool:
    try:
        if first.stat().st_size != second.stat().st_size:
            return False
        return _sha1(first) == _sha1(second)
    except OSError:
        return False


def _is_under(path: Path, root: Path) -> bool:
    """Compara também formas curtas/longas do caminho no Windows."""
    candidates = (
        (Path(path).absolute(), Path(root).absolute()),
        (Path(path).resolve(), Path(root).resolve()),
    )
    for candidate, base in candidates:
        try:
            candidate.relative_to(base)
            return True
        except (OSError, ValueError):
            continue
    return False


def persist_voice_assets(paths, temp_dir, voices_dir, namespace="default",
                         log_fn=None):
    """Move referências de voz e âncoras de ``temp_dir`` para ``voices_dir``.

    Devolve ``(mapping, stats)``. ``mapping`` liga o caminho antigo resolvido
    ao novo caminho, para a UI e o JSON de análise serem atualizados. Ficheiros
    que não possam ser movidos ficam em ``stats['failed']`` e o chamador deve
    preservá-los na limpeza seguinte.
    """
    log = log_fn or logger.info
    stats = {
        "moved": 0, "reused": 0, "skipped": 0,
        "failed": [], "errors": [],
    }
    mapping = {}

    try:
        temp_root = Path(temp_dir).resolve()
    except OSError:
        temp_root = Path(temp_dir).absolute()

    destination_root = Path(voices_dir)
    fallback_ns = re.sub(r"[^A-Za-z0-9_-]", "", str(namespace or ""))[:60]
    fallback_ns = fallback_ns or "default"

    def _destination_dir(source: Path) -> Path:
        """Usa o namespace da pasta book_<hash> onde o ficheiro está."""
        selected = fallback_ns
        parent = source.parent.name
        if parent.startswith("book_"):
            candidate = re.sub(
                r"[^A-Za-z0-9_-]", "", parent[len("book_"):]
            )[:60]
            if candidate:
                selected = candidate
        return destination_root / selected

    for path in paths or ():
        try:
            source = Path(path)
            if not source.is_file():
                stats["skipped"] += 1
                continue
            source_resolved = source.resolve()
        except OSError as exc:
            stats["skipped"] += 1
            logger.debug("Referência de voz ignorada (%s): %s", path, exc)
            continue

        if not _is_under(source_resolved, temp_root):
            stats["skipped"] += 1
            continue
        if source.is_symlink():
            stats["failed"].append(str(source))
            stats["errors"].append(
                f"{source}: link simbólico; mantido no temporário"
            )
            continue

        destination_dir = _destination_dir(source)
        try:
            destination_dir.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            stats["failed"].append(str(source))
            stats["errors"].append(f"{destination_dir}: {exc}")
            log(f"⚠️ Não foi possível criar {destination_dir}: {exc}")
            continue

        destination = destination_dir / source.name
        try:
            if destination.exists() and _same_content(source, destination):
                source.unlink()
                mapping[str(source_resolved)] = str(destination)
                stats["reused"] += 1
                continue

            if destination.exists():
                digest = _sha1(source)[:8]
                destination = destination_dir / f"{source.stem}_{digest}{source.suffix}"
                counter = 2
                while destination.exists() and not _same_content(source, destination):
                    destination = destination_dir / (
                        f"{source.stem}_{digest}_{counter}{source.suffix}"
                    )
                    counter += 1
                if destination.exists():  # já existe uma cópia igual
                    source.unlink()
                    mapping[str(source_resolved)] = str(destination)
                    stats["reused"] += 1
                    continue

            shutil.move(str(source), str(destination))
            mapping[str(source_resolved)] = str(destination)
            stats["moved"] += 1
        except (OSError, shutil.Error) as exc:
            stats["failed"].append(str(source))
            stats["errors"].append(f"{source}: {exc}")
            log(f"⚠️ Não foi possível mover {source.name}: {exc}")

    if stats["moved"] or stats["reused"]:
        log(
            f"💾 Vozes persistentes: {stats['moved']} movidas, "
            f"{stats['reused']} já existentes em {destination_root}."
        )
    if stats["errors"]:
        log(
            f"⚠️ {len(stats['errors'])} referência(s) de voz não puderam "
            "ser movidas e ficaram no temporário."
        )
    return mapping, stats


def clean_temp_audio(temp_dir, log_fn=None, keep_paths=()) -> dict:
    """Apaga o conteúdo de ``temp_dir`` sem remover a própria pasta.

    ``keep_paths`` protege ficheiros (e as pastas que os contêm) indicados
    pelo chamador. Devolve contagens para o chamador poder informar o
    utilizador. Falhas individuais são registadas e não interrompem a
    limpeza dos restantes ficheiros.
    """
    log = log_fn or logger.info
    stats = _empty_stats()

    root = Path(temp_dir)
    if not root.exists():
        return stats
    if not root.is_dir():
        stats["errors"].append(f"{root} não é uma pasta")
        return stats
    # Nunca limpar a raiz do sistema de ficheiros (proteção contra um
    # TEMP_DIR mal configurado).
    try:
        if root.resolve().parent == root.resolve():
            stats["errors"].append(f"Recusada a limpeza da raiz: {root}")
            return stats
    except OSError:
        pass

    keep = set()
    try:
        root_resolved = root.resolve()
    except OSError:
        root_resolved = root.absolute()
    for path in keep_paths or ():
        try:
            candidate = Path(path).resolve()
        except OSError:
            continue
        try:
            candidate.relative_to(root_resolved)
        except ValueError:
            continue
        if candidate.is_file():
            keep.add(candidate)
            stats["kept"] += 1

    def _record_error(path: Path, exc: OSError) -> None:
        stats["errors"].append(f"{path}: {exc}")
        if len(stats["errors"]) <= 5:
            log(f"⚠️ Não foi possível apagar {path.name}: {exc}")

    deferred = []

    def _walk(directory: Path) -> None:
        try:
            children = list(directory.iterdir())
        except OSError as exc:
            _record_error(directory, exc)
            return

        for child in children:
            try:
                resolved = child.resolve()
            except OSError:
                resolved = child.absolute()
            if resolved in keep:
                continue
            if (child.name in _DEFERRED_NAMES and child.is_file()
                    and not child.is_symlink()):
                deferred.append(child)
                continue

            # Num link simbólico não se entra: apaga-se apenas o link, para
            # nunca sair da pasta temporária.
            if child.is_symlink():
                try:
                    child.unlink()
                    stats["files"] += 1
                except OSError as exc:
                    _record_error(child, exc)
                continue

            if child.is_dir():
                _walk(child)
                try:
                    child.rmdir()
                    stats["dirs"] += 1
                except OSError:
                    # Normal quando a pasta ainda contém referências de voz
                    # preservadas; os erros reais já foram registados acima.
                    pass
                continue

            try:
                size = child.stat().st_size
            except OSError:
                size = 0
            try:
                child.unlink()
                stats["files"] += 1
                stats["bytes"] += size
            except OSError as exc:
                _record_error(child, exc)

    _walk(root)

    if not stats["errors"]:
        for path in deferred:
            try:
                size = path.stat().st_size
            except OSError:
                size = 0
            try:
                path.unlink()
                stats["files"] += 1
                stats["bytes"] += size
            except OSError as exc:
                _record_error(path, exc)

    if stats["files"]:
        log(
            f"🧹 Temporários de áudio apagados: {stats['files']} ficheiros, "
            f"{stats['bytes'] / (1024 * 1024):.1f} MB."
        )
    if stats["kept"]:
        log(f"💾 Referências de voz preservadas: {stats['kept']}.")
    if stats["errors"]:
        log(
            f"⚠️ {len(stats['errors'])} item(ns) temporários não puderam "
            "ser apagados e ficaram no disco."
        )
    return stats
