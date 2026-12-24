# tts/download_xtts.py
# ─── Descarrega os pesos do XTTS-v2 para models/XTTS-v2 ──────────────────────
#
# A rede até ao CDN do Hugging Face é lenta por ligação única; este script abre
# várias ligações Range ao mesmo tempo e retoma partes já completas. No fim
# confirma o sha256 de cada ficheiro contra a API do repositório.
#
# Uso:
#     python tts/download_xtts.py
#
# Os pesos são ~2,1 GB e ficam em models/ (ignorado pelo git).

from __future__ import annotations

import hashlib
import json
import shutil
import sys
import threading
import time
import urllib.request
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEST = PROJECT_ROOT / "models" / "XTTS-v2"
REPO = "tts-hub/XTTS-v2"
BASE = f"https://huggingface.co/{REPO}/resolve/main/"
FILES = [
    "config.json",
    "model.pth",
    "dvae.pth",
    "speakers_xtts.pth",
    "mel_stats.pth",
    "vocab.json",
]
CHUNK = 4 * 1024 * 1024


def is_complete(dest: Path | str | None = None) -> bool:
    """True se os seis pesos já existem e não estão vazios.

    A verificação é local e rápida: a integridade completa (sha256) é feita
    pelo próprio `download_xtts.py` quando é executado.
    """
    root = Path(dest) if dest is not None else DEST
    return all(
        (root / nome).is_file() and (root / nome).stat().st_size > 0
        for nome in FILES
    )


def log(msg: str) -> None:
    print(time.strftime("%H:%M:%S ") + msg, flush=True)


def _sizes() -> dict[str, int]:
    """Tamanho oficial de cada ficheiro (a API lista-o sem descarregar nada)."""
    url = f"https://huggingface.co/api/models/{REPO}/tree/main"
    with urllib.request.urlopen(url, timeout=60) as r:
        tree = json.load(r)
    return {f["path"]: f["size"] for f in tree if f.get("type") == "file"}


def download_part(url: str, path: Path, start: int, end: int) -> None:
    expected = end - start + 1
    for attempt in range(1, 16):
        have = path.stat().st_size if path.exists() else 0
        if have >= expected:
            return
        headers = {"Range": f"bytes={start + have}-{end}"}
        req = urllib.request.Request(url, headers=headers)
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                mode = "ab" if have else "wb"
                with open(path, mode) as fh:
                    while True:
                        chunk = r.read(256 * 1024)
                        if not chunk:
                            break
                        fh.write(chunk)
                        if fh.tell() >= expected:
                            return
        except Exception as exc:  # noqa: BLE001
            log(f"  ! {path.name} tentativa {attempt}: {type(exc).__name__}: {exc}")
            time.sleep(min(2 * attempt, 20))
    raise RuntimeError(f"falhou {path.name}")


def fetch(name: str, size: int) -> Path:
    url = BASE + name
    dest = DEST / name
    if size and dest.exists() and dest.stat().st_size == size:
        log(f"= {name} já completo")
        return dest

    if size < 8 * CHUNK:
        for attempt in range(1, 8):
            try:
                with urllib.request.urlopen(url, timeout=60) as r:
                    dest.write_bytes(r.read())
                log(f"+ {name}")
                return dest
            except Exception as exc:  # noqa: BLE001
                log(f"  ! {name} tentativa {attempt}: {exc}")
                time.sleep(2 * attempt)
        raise RuntimeError(name)

    n_parts = min(16, max(4, size // (64 * CHUNK) + 1))
    step = size // n_parts
    ranges = []
    for i in range(n_parts):
        start = i * step
        end = size - 1 if i == n_parts - 1 else (i + 1) * step - 1
        ranges.append((i, start, end))

    log(f">> {name} ({size / 1e6:.0f} MB, {n_parts} ligações)")
    threads = []
    for i, start, end in ranges:
        part = dest.with_suffix(dest.suffix + f".part{i}")
        t = threading.Thread(target=download_part,
                             args=(url, part, start, end), daemon=True)
        t.start()
        threads.append(t)
    for t in threads:
        t.join()

    tmp = dest.with_suffix(dest.suffix + ".tmp")
    with open(tmp, "wb") as out:
        for i, _, _ in ranges:
            part = dest.with_suffix(dest.suffix + f".part{i}")
            with open(part, "rb") as fh:
                shutil.copyfileobj(fh, out, 1024 * 1024)
    tmp.replace(dest)
    for i, _, _ in ranges:
        dest.with_suffix(dest.suffix + f".part{i}").unlink(missing_ok=True)
    log(f"= {name} completo ({dest.stat().st_size} bytes)")
    return dest


def verify() -> bool:
    """Confirma o sha256 dos ficheiros grandes contra o repositório."""
    url = f"https://huggingface.co/api/models/{REPO}/tree/main"
    with urllib.request.urlopen(url, timeout=60) as r:
        tree = json.load(r)
    ok = True
    for entry in tree:
        lfs = entry.get("lfs") or {}
        name, oid = entry["path"], lfs.get("oid")
        if entry.get("type") != "file" or not oid:
            continue
        path = DEST / name
        if not path.exists():
            continue
        h = hashlib.sha256()
        with open(path, "rb") as fh:
            for block in iter(lambda: fh.read(8 * 1024 * 1024), b""):
                h.update(block)
        got = h.hexdigest()
        if got != oid:
            log(f"ERRO: {name} sha256 {got[:12]} != {oid[:12]}")
            ok = False
    return ok


def main() -> int:
    DEST.mkdir(parents=True, exist_ok=True)
    started = time.time()
    try:
        sizes = _sizes()
    except Exception as exc:  # noqa: BLE001
        log(f"ERRO: não consegui obter a lista de ficheiros: {exc}")
        return 2
    for name in FILES:
        fetch(name, int(sizes.get(name, 0)))
    if not verify():
        return 3
    log(f"OK XTTS-v2 pronto em {DEST} ({time.time() - started:.0f}s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
