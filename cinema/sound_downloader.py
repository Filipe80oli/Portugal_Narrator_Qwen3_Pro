# cinema/sound_downloader.py
# ─── Download de sons em falta (Openverse → WAV local) ───────────────────────
#
# O modo Cinema deteta nomes que podem não existir em `sounds/`. Este módulo
# procura esses nomes na API pública do Openverse (agrega Freesound, Jamendo,
# Wikimedia, etc.), aceita apenas CC0/CC BY e guarda o ficheiro convertido em
# WAV 24 kHz mono na pasta local, com um registo de atribuição.
#
# Notas de licença:
#   * CC0 não exige atribuição; CC BY exige crédito ao autor.
#   * Licenças NC/SA são deliberadamente rejeitadas. Se o audiolivro for
#     comercial, o utilizador continua responsável por verificar a licença
#     de cada som — o registo em ATTRIBUTIONS.jsonl ajuda nessa auditoria.

from __future__ import annotations

import json
import logging
import os
import re
import subprocess
import tempfile
import threading
import time
from datetime import datetime
from pathlib import Path

import requests

from config.settings import SOUNDS_DIR, SOUND_CATEGORIES
from core.subprocess_utils import no_window_kwargs
from cinema.voice_effects import ALL_EFFECT_WORDS

logger = logging.getLogger(__name__)

OPENVERSE_AUDIO_URL = "https://api.openverse.org/v1/audio/"
USER_AGENT = "PortugalNarrator/1.0 (local audiobook app)"
ALLOWED_LICENSES = ("cc0", "by")
MAX_DOWNLOAD_BYTES = 12 * 1024 * 1024
_ATTRIBUTION_NAME = "ATTRIBUTIONS.jsonl"
_ATTRIBUTION_LOCK = threading.Lock()

# Nomes que o Ollama inventa mas que não são efeitos sonoros reproduzíveis.
# Sem este filtro, um "Baixar em falta" tentaria descarregar dezenas de
# descrições de fala/pensamento e encheria a pasta com resultados aleatórios.
_NON_SONIC = {
    "voice", "voices", "speech", "speech_father", "speech_mother",
    "speech_phone", "voice_internal", "voice_frustrated", "voice_jonah",
    "voice_miles", "voice_reading", "voice_soothing", "thought", "question",
    "hesitation", "frustration", "embrace", "movement", "slow_life",
    "work_ending", "vows", "silence", "ambient_noise", "echo",
    "reverb", "reverberation", "reverberacao", "reverberação", "delay",
    "echoing", "eco", "ecoa", "ecoar", "ecoou", "ecos",
    # Todos os nomes/aliases da biblioteca de efeitos de voz ficam fora do
    # download: são transformações da voz, não ficheiros para a pasta de sons.
    *ALL_EFFECT_WORDS,
}
_NON_SONIC_PREFIXES = (
    "voice_", "speech_", "thought_", "echo_", "reverb_", "eco_",
)


class SoundDownloadError(RuntimeError):
    pass


def _normalize(name: str) -> str:
    text = str(name or "").strip().lower()
    text = re.sub(r"[_\-]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def slugify(name: str, fallback: str = "som") -> str:
    text = _normalize(name)
    text = re.sub(r"[^a-z0-9]+", "_", text).strip("_")
    return text[:80] or fallback


def is_downloadable(name: str, kind: str = "sfx") -> bool:
    key = _normalize(name)
    if not key:
        return False
    if kind == "music":
        return True
    if key.replace(" ", "_") in _NON_SONIC:
        return False
    if any(key.startswith(prefix.replace("_", " ")) for prefix in _NON_SONIC_PREFIXES):
        return False
    return True


def _query_for(name: str, kind: str) -> str:
    clean = _normalize(name)
    if kind == "music":
        return f"{clean} instrumental music"
    return f"{clean} sound effect"


# ─── Variantes de voz: outra pesquisa, outro critério ────────────────────────
# A consulta literal ("crying woman sound effect") devolvia um "Possessed
# Laugh" e "shouting man" uma multidão a festejar. Para estas variantes a
# ordem das palavras é invertida (quem + ação, como se procura uma voz) e só
# vale um resultado cujo TÍTULO diga as duas coisas: a ação (chorar, rir,
# gritar) e quem a faz (homem, mulher, criança).
_VOZ_QUEM = {
    "man": ("man", "male", "gentleman", "boy"),
    "woman": ("woman", "female", "lady", "girl"),
    "child": ("child", "kid", "baby", "boy", "girl", "children"),
}
_VOZ_ACAO = {
    "crying": ("cry", "crying", "sob", "sobbing", "weep", "weeping"),
    "laughter": ("laugh", "laughing", "laughter", "giggle", "chuckle"),
    "shouting": ("shout", "shouting", "yelling", "yell", "screaming"),
    "scream": ("scream", "screaming", "shriek"),
}
_VOZ_QUERIES: dict[str, tuple[str, ...]] = {
    "crying_woman": ("woman weeping", "female crying", "woman sobbing"),
    "crying_man": ("man crying", "male crying", "man sobbing"),
    "crying_child": ("child crying", "baby crying", "kid crying"),
    "laughter_woman": ("woman laughing", "female laugh", "woman giggle"),
    # "man laughing" trazia o riso do Joker num dos primeiros resultados;
    # "male laughter" traz gravações de riso masculino de estúdio.
    "laughter_man": ("male laughter", "man laughing", "man chuckle"),
    "laughter_child": ("child laughing", "kid giggling", "children laughing"),
    "shouting_woman": ("female shout", "woman shouting", "woman yelling"),
    # "man shouting" trazia "Crowd of Boys Cheering"; "man yelling" traz
    # gravações de um homem a gritar ("Man Yells Hold Up").
    "shouting_man": ("man yelling", "man shouting", "male shout"),
    "scream_woman": ("woman screaming", "female scream", "woman scream"),
    "scream_man": ("man screaming", "male scream", "man scream"),
    "scream_child": ("child screaming", "kid screaming", "child scream"),
}


def _voice_parts(name: str) -> tuple[str, str] | None:
    """(ação, quem) de uma variante de voz ("crying_woman" → crying, woman)."""
    base = _normalize(name).replace(" ", "_")
    for sufixo in _VOZ_QUEM:
        if base.endswith(f"_{sufixo}"):
            acao = base[: -len(sufixo) - 1]
            if acao in _VOZ_ACAO:
                return acao, sufixo
    return None


def _matches_voice_variant(title: str, name: str, estrito: bool = False) -> bool:
    """O título do resultado descreve a ação E quem a faz?

    ``estrito`` exige a forma exata da ação do nome ("crying" em
    "Crying Man"), o que descarta títulos como "make the bald man cry" —
    pronúncias do Wikidata que passavam só por terem "man" e "cry".
    """
    partes = _voice_parts(name)
    if partes is None:
        return True
    acao, quem = partes
    texto = _normalize(title)
    if not any(palavra in texto for palavra in _VOZ_QUEM[quem]):
        return False
    if estrito:
        return acao in texto.split(" ")
    return any(palavra in texto for palavra in _VOZ_ACAO[acao])


def _queries_for(name: str, kind: str) -> list[str]:
    """Consultas a tentar, pela ordem (a primeira é a de sempre)."""
    alternativas = _VOZ_QUERIES.get(
        _normalize(name).replace(" ", "_"), ()
    ) if kind != "music" else ()
    return [_query_for(name, kind), *alternativas]


def _license_url(license_name: str, version: str) -> str:
    if license_name == "cc0":
        return "https://creativecommons.org/publicdomain/zero/1.0/"
    if license_name == "by":
        return f"https://creativecommons.org/licenses/by/{version or '4.0'}/"
    return ""


def search_openverse(query: str, kind: str = "sfx",
                     page_size: int = 15, timeout: float = 20.0) -> list[dict]:
    """Procura áudio no Openverse e devolve apenas candidatos utilizáveis."""
    params = {
        "q": query,
        "page_size": max(1, min(30, int(page_size))),
        "license": ",".join(ALLOWED_LICENSES),
        "page": 1,
    }
    try:
        response = requests.get(
            OPENVERSE_AUDIO_URL, params=params, timeout=timeout,
            headers={"User-Agent": USER_AGENT, "Accept": "application/json"},
        )
        response.raise_for_status()
        payload = response.json()
    except Exception as exc:
        raise SoundDownloadError(f"Openverse indisponível: {exc}") from exc

    results = []
    for item in payload.get("results", []) or []:
        if not isinstance(item, dict):
            continue
        license_name = str(item.get("license") or "").lower()
        if license_name not in ALLOWED_LICENSES:
            continue
        url = str(item.get("url") or "")
        if not url.startswith(("http://", "https://")):
            continue
        try:
            duration_ms = float(item.get("duration") or 0)
        except (TypeError, ValueError):
            duration_ms = 0.0
        if kind == "music" and 0 < duration_ms < 8000:
            continue
        if kind == "sfx" and duration_ms > 90000:
            continue
        item = dict(item)
        item["_duration_s"] = duration_ms / 1000.0 if duration_ms > 0 else 0.0
        results.append(item)
    return results


def _pick_result(results: list[dict], name: str, kind: str) -> dict | None:
    if not results:
        return None
    wanted = set(_normalize(name).split())
    best_score, best = -1.0, None
    for item in results:
        title = _normalize(item.get("title", ""))
        title_tokens = set(title.split())
        overlap = len(wanted & title_tokens) / max(1, len(wanted))
        score = overlap * 4.0
        duration = float(item.get("_duration_s") or 0)
        if kind == "music":
            # Música de fundo: prefere faixas com pelo menos ~20 s.
            if duration >= 20:
                score += 1.0
            if duration >= 60:
                score += 0.5
            if any(word in title for word in ("loop", "ambient", "instrumental")):
                score += 1.0
        else:
            # Efeitos: prefere curtos e com o nome no título.
            if 0 < duration <= 20:
                score += 1.0
            elif duration > 45:
                score -= 1.5
            if "sound effect" in title or "sfx" in title:
                score += 0.5
        if score > best_score:
            best_score, best = score, item
    return best


def _category_for(name: str) -> str:
    key = _normalize(name)
    for category, keywords in SOUND_CATEGORIES.items():
        if category == "music":
            continue
        for keyword in keywords:
            normalized = _normalize(keyword)
            if normalized in key or key in normalized:
                return category
    return "geral"


def _download_file(url: str, destination: Path, timeout: float) -> None:
    """Descarrega para um temporário com limite de tamanho."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    with requests.get(
        url, stream=True, timeout=timeout,
        headers={"User-Agent": USER_AGENT},
    ) as response:
        response.raise_for_status()
        length = response.headers.get("Content-Length")
        try:
            length_bytes = int(length) if length else 0
        except (TypeError, ValueError):
            length_bytes = 0
        if length_bytes > MAX_DOWNLOAD_BYTES:
            raise SoundDownloadError(
                f"ficheiro demasiado grande ({length_bytes / 1048576:.1f} MB)"
            )
        written = 0
        with open(destination, "wb") as handle:
            for chunk in response.iter_content(chunk_size=64 * 1024):
                if not chunk:
                    continue
                written += len(chunk)
                if written > MAX_DOWNLOAD_BYTES:
                    raise SoundDownloadError("ficheiro excede o limite de 12 MB")
                handle.write(chunk)
    if written < 512:
        raise SoundDownloadError("download vazio")


def _convert_to_wav(source: Path, destination: Path) -> float:
    """Converte para WAV 24 kHz mono e devolve a duração validada."""
    tmp = destination.with_suffix(destination.suffix + ".tmp.wav")
    try:
        result = subprocess.run(
            ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
             "-i", str(source), "-ac", "1", "-ar", "24000",
             "-c:a", "pcm_s16le", str(tmp)],
            capture_output=True, timeout=120,
            **no_window_kwargs(),
        )
        if result.returncode != 0:
            err = result.stderr.decode(errors="replace")[-200:]
            raise SoundDownloadError(f"ffmpeg não converteu: {err}")
        try:
            import soundfile as sf
            info = sf.info(str(tmp))
            duration = info.frames / info.samplerate if info.samplerate else 0.0
        except Exception:
            duration = 0.0
        if duration < 0.2:
            raise SoundDownloadError("áudio convertido demasiado curto")
        os.replace(tmp, destination)
        return duration
    finally:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass


def _write_attribution(root: Path, entry: dict) -> None:
    path = root / _ATTRIBUTION_NAME
    try:
        with _ATTRIBUTION_LOCK:
            path.parent.mkdir(parents=True, exist_ok=True)
            with open(path, "a", encoding="utf-8") as handle:
                handle.write(json.dumps(entry, ensure_ascii=False) + "\n")
    except OSError as exc:
        logger.warning("Atribuição não guardada em %s: %s", path, exc)


def download_sound(name: str, kind: str = "sfx", *,
                   dest_root: str | Path | None = None,
                   timeout: float = 30.0,
                   log_fn=None) -> dict:
    """Procura e descarrega um som em falta.

    Devolve um dict com `status` = downloaded|exists, caminho e metadados.
    Lança `SoundDownloadError` quando não há candidato ou o download falha.
    """
    log = log_fn or logger.info
    key = str(name or "").strip()
    if not key:
        raise SoundDownloadError("nome vazio")
    if not is_downloadable(key, kind):
        raise SoundDownloadError("nome não corresponde a um som reproduzível")

    root = Path(dest_root) if dest_root else SOUNDS_DIR
    subdir = "music" if kind == "music" else _category_for(key)
    directory = root / subdir
    destination = directory / f"{slugify(key)}.wav"

    if destination.is_file() and destination.stat().st_size > 512:
        return {
            "status": "exists",
            "name": key,
            "kind": kind,
            "path": str(destination),
        }

    query = _query_for(key, kind)
    log(f"   ⬇️ À procura de '{key}' ({query})...")
    # Variantes de voz ("crying_woman"): a consulta literal traz resultados
    # errados. Tenta-se cada consulta e só vale um resultado cujo título diga
    # a ação e quem a faz; sem candidato aceitável, o som fica em falta (e a
    # timeline toca o genérico) em vez de gravar um áudio errado.
    picked = None
    for tentativa in _queries_for(key, kind):
        query = tentativa
        results = search_openverse(query, kind, timeout=timeout)
        exatos = [r for r in results
                  if _matches_voice_variant(r.get("title", ""), key,
                                            estrito=True)]
        candidatos = exatos or [r for r in results
                                if _matches_voice_variant(
                                    r.get("title", ""), key)]
        picked = _pick_result(candidatos, key, kind)
        if picked is not None:
            break
    if picked is None:
        raise SoundDownloadError(f"nenhum resultado CC0/CC BY para '{key}'")

    directory.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        prefix=f"download_{slugify(key)}_", suffix=".audio", dir=str(directory)
    )
    os.close(fd)
    tmp_download = Path(tmp_name)
    try:
        _download_file(str(picked["url"]), tmp_download, timeout)
        duration = _convert_to_wav(tmp_download, destination)
    finally:
        try:
            tmp_download.unlink(missing_ok=True)
        except OSError:
            pass

    metadata = {
        "status": "downloaded",
        "name": key,
        "kind": kind,
        "path": str(destination),
        "duration": round(duration, 3),
        "query": query,
        "title": str(picked.get("title") or ""),
        "creator": str(picked.get("creator") or ""),
        "license": str(picked.get("license") or ""),
        "license_version": str(picked.get("license_version") or ""),
        "license_url": _license_url(
            str(picked.get("license") or ""),
            str(picked.get("license_version") or ""),
        ),
        "source_url": str(
            picked.get("foreign_landing_url") or picked.get("url") or ""
        ),
        "download_url": str(picked.get("url") or ""),
        "source": str(picked.get("source") or ""),
        "retrieved_at": datetime.now().isoformat(timespec="seconds"),
    }
    _write_attribution(root, metadata)
    log(
        f"   ✅ '{key}' descarregado: {metadata['title'][:50]} "
        f"({metadata['license'].upper()}, {duration:.1f}s)"
    )
    return metadata


def download_missing(names: list[tuple[str, str]], *,
                     dest_root: str | Path | None = None,
                     limit: int = 12,
                     pause_s: float = 0.5,
                     log_fn=None) -> list[dict]:
    """Tenta descarregar uma lista [(nome, 'sfx'|'music')], sem duplicados."""
    log = log_fn or logger.info
    seen = set()
    results = []
    attempts = 0
    for name, kind in names:
        key = (_normalize(name), str(kind))
        if key in seen or not is_downloadable(name, kind):
            continue
        seen.add(key)
        if limit and attempts >= limit:
            break
        attempts += 1
        try:
            results.append(download_sound(
                name, kind, dest_root=dest_root, log_fn=log
            ))
        except Exception as exc:
            logger.debug("Download de '%s' falhou: %s", name, exc)
            results.append({
                "status": "error",
                "name": str(name),
                "kind": str(kind),
                "error": str(exc),
            })
        if pause_s:
            time.sleep(pause_s)
    return results
