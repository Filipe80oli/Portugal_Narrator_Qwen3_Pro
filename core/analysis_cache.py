# core/analysis_cache.py
# ─── Guardar e carregar análises em JSON ──────────────────────────────────────

import json
import hashlib
import logging
import os
import shutil
from pathlib import Path
from datetime import datetime

from config.settings import ANALYSIS_DIR

logger = logging.getLogger(__name__)


def compute_book_hash(text: str) -> str:
    """
    Hash MD5 do texto completo.

    BUG CORRIGIDO: a versão anterior usava só os primeiros 50k + últimos 10k
    caracteres. Dois livros com o mesmo início (ex.: antologias, edições do
    mesmo autor, ou o mesmo prefácio institucional) produziam o mesmo hash —
    e, como o hash passou a ser também a chave do cache de áudio, um livro
    podia reutilizar as vozes do outro.
    """
    return hashlib.md5(text.encode('utf-8', errors='ignore')).hexdigest()


def get_analysis_path(book_path: str) -> Path:
    """Retorna o caminho do ficheiro .analysis.json correspondente ao livro."""
    return ANALYSIS_DIR / f"{Path(book_path).stem}.analysis.json"


def save_analysis(book_path: str, raw_text: str, characters: dict,
                  segments: list, model_name: str, title: str = "",
                  author: str = "", cover_path: str = "") -> str | None:
    """Guarda a análise em JSON. Retorna o caminho ou None em caso de erro.

    ``title``/``author``/``cover_path`` são os metadados do livro: ficam no
    JSON para que carregar a análise reponha o título sem o autor colado e
    mostre a capa escolhida, em vez de os perder a cada sessão.
    """
    try:
        analysis_path = get_analysis_path(book_path)
        data = {
            "version": "1.0",
            "book_file": str(Path(book_path).resolve()),
            "book_hash": compute_book_hash(raw_text),
            "created_at": datetime.now().isoformat(),
            "ollama_model": model_name,
            "title": str(title or "").strip(),
            "author": str(author or "").strip(),
            "cover_path": str(cover_path or "").strip(),
            "characters": _clean_for_json(characters),
            "segments": _clean_for_json(segments),
        }
        # Escrita atómica + backup: se a app for fechada/rebentar a meio de um
        # save (ou o disco encher), não se perde a análise anterior — antes, o
        # open(..., "w") truncava o ficheiro bom antes de escrever o novo.
        tmp_path = analysis_path.with_suffix(".json.tmp")
        with open(tmp_path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
            f.flush()
            os.fsync(f.fileno())
        if analysis_path.exists():
            try:
                shutil.copy2(analysis_path, analysis_path.with_suffix(".json.bak"))
            except OSError as e:
                logger.warning(f"Não foi possível criar backup da análise: {e}")
        tmp_path.replace(analysis_path)
        logger.info(f"Análise guardada: {analysis_path.name}")
        return str(analysis_path)
    except Exception as e:
        logger.error(f"Erro ao guardar análise: {e}")
        return None


def load_analysis(analysis_path: str) -> dict | None:
    """Carrega análise de um JSON. Retorna o dicionário ou None em erro."""
    try:
        with open(analysis_path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception as e:
        logger.error(f"Erro ao carregar análise: {e}")
        return None


def update_analysis_character_paths(analysis_path: str, replacements: dict) -> int:
    """Atualiza ``ref_audio`` das personagens após mover vozes persistentes.

    Sem isto, o JSON continuaria a apontar para ficheiros que a limpeza de
    ``temp_audio_chunks/`` apagou e, no arranque seguinte, a clonagem/XTTS
    falharia até o utilizador voltar a escolher as vozes.
    """
    if not replacements:
        return 0
    path = Path(analysis_path)
    if not path.is_file():
        return 0
    try:
        with open(path, "r", encoding="utf-8") as handle:
            data = json.load(handle)
        characters = data.get("characters")
        if not isinstance(characters, dict):
            return 0

        changed = 0
        for cdata in characters.values():
            if not isinstance(cdata, dict):
                continue
            ref = cdata.get("ref_audio")
            if not ref:
                continue
            key = str(ref)
            new_path = replacements.get(key)
            if new_path is None:
                try:
                    new_path = replacements.get(str(Path(key).resolve()))
                except OSError:
                    new_path = None
            if new_path and str(new_path) != key:
                cdata["ref_audio"] = str(new_path)
                changed += 1

        if not changed:
            return 0

        tmp_path = path.with_suffix(".json.tmp")
        with open(tmp_path, "w", encoding="utf-8") as handle:
            json.dump(data, handle, ensure_ascii=False, indent=2)
            handle.flush()
            os.fsync(handle.fileno())
        try:
            shutil.copy2(path, path.with_suffix(".json.bak"))
        except OSError as exc:
            logger.warning(f"Não foi possível criar backup da análise: {exc}")
        tmp_path.replace(path)
        logger.info(
            "Análise atualizada com %d referência(s) de voz persistentes: %s",
            changed, path.name,
        )
        return changed
    except Exception as exc:
        logger.warning(
            "Não foi possível atualizar as referências de voz em %s: %s",
            path, exc,
        )
        return 0


def update_analysis_meta(analysis_path: str, title: str | None = None,
                         author: str | None = None,
                         cover_path: str | None = None) -> bool:
    """Atualiza título/autor/capa de uma análise guardada.

    Usado quando o utilizador escolhe a capa (ou muda o título) depois de a
    análise já existir: gravar só estes campos não toca em elenco, segmentos
    nem caminhos de voz. Cria sempre um `.json.bak` antes de substituir.
    """
    path = Path(analysis_path)
    if not path.is_file():
        return False
    updates = {
        key: str(value or "").strip()
        for key, value in (("title", title), ("author", author),
                           ("cover_path", cover_path))
        if value is not None
    }
    if not updates:
        return False
    try:
        with open(path, "r", encoding="utf-8") as handle:
            data = json.load(handle)
        if not isinstance(data, dict):
            return False
        if all(str(data.get(key) or "").strip() == value
               for key, value in updates.items()):
            return True
        data.update(updates)
        tmp_path = path.with_suffix(".json.tmp")
        with open(tmp_path, "w", encoding="utf-8") as handle:
            json.dump(data, handle, ensure_ascii=False, indent=2)
            handle.flush()
            os.fsync(handle.fileno())
        try:
            shutil.copy2(path, path.with_suffix(".json.bak"))
        except OSError as exc:
            logger.warning(f"Não foi possível criar backup da análise: {exc}")
        tmp_path.replace(path)
        return True
    except Exception as exc:
        logger.warning("Não foi possível atualizar os metadados de %s: %s",
                       path, exc)
        return False


def update_analysis_characters(analysis_path: str, characters: dict,
                               note: str = "") -> bool:
    """Grava apenas o elenco (descrições de voz) numa análise já guardada.

    Usado para persistir a normalização PT-PT das vozes ao carregar uma
    análise antiga, sem tocar em segmentos, aliases, eventos sonoros ou
    caminhos de voz. Cria um `.json.bak` antes de substituir. Devolve True
    quando gravou.
    """
    path = Path(analysis_path)
    if not path.is_file() or not isinstance(characters, dict):
        return False
    try:
        with open(path, "r", encoding="utf-8") as handle:
            data = json.load(handle)
        if not isinstance(data, dict):
            return False

        data["characters"] = _clean_for_json(characters)
        data["voices_normalized_at"] = datetime.now().isoformat()
        if note:
            data["voices_note"] = str(note)

        tmp_path = path.with_suffix(".json.tmp")
        with open(tmp_path, "w", encoding="utf-8") as handle:
            json.dump(data, handle, ensure_ascii=False, indent=2)
            handle.flush()
            os.fsync(handle.fileno())
        try:
            shutil.copy2(path, path.with_suffix(".json.bak"))
        except OSError as exc:
            logger.warning(f"Não foi possível criar backup da análise: {exc}")
        tmp_path.replace(path)
        logger.info("Elenco (vozes) atualizado em %s", path.name)
        return True
    except Exception as exc:
        logger.error(f"Erro ao atualizar o elenco da análise: {exc}")
        return False


def update_analysis_f0_calibration(
    analysis_path: str,
    calibracoes: dict,
) -> int:
    """Grava o deslocamento de F0 efetivamente aplicado a cada personagem.

    O registo fica em ``characters[cid]["f0_calibracao"]`` e é lido pelo ▶
    para aplicar à amostra o mesmo desvio do M4B. Só este campo é tocado: o
    resto do elenco, os segmentos e os caminhos de voz ficam intactos. Cria
    um ``.json.bak`` antes de substituir; devolve quantas personagens mudaram
    (0 quando não há nada a gravar).
    """
    path = Path(analysis_path)
    if not path.is_file() or not isinstance(calibracoes, dict) or not calibracoes:
        return 0
    try:
        with open(path, "r", encoding="utf-8") as handle:
            data = json.load(handle)
        if not isinstance(data, dict):
            return 0
        characters = data.get("characters")
        if not isinstance(characters, dict):
            return 0

        changed = 0
        for cid, cal in calibracoes.items():
            if not isinstance(cal, dict):
                continue
            cdata = characters.get(str(cid))
            if not isinstance(cdata, dict):
                continue
            cal = _clean_for_json(cal)
            if cdata.get("f0_calibracao") == cal:
                continue
            cdata["f0_calibracao"] = cal
            changed += 1

        if not changed:
            return 0

        tmp_path = path.with_suffix(".json.tmp")
        with open(tmp_path, "w", encoding="utf-8") as handle:
            json.dump(data, handle, ensure_ascii=False, indent=2)
            handle.flush()
            os.fsync(handle.fileno())
        try:
            shutil.copy2(path, path.with_suffix(".json.bak"))
        except OSError as exc:
            logger.warning(f"Não foi possível criar backup da análise: {exc}")
        tmp_path.replace(path)
        logger.info(
            "Calibração de F0 guardada para %d personagem(ns) em %s",
            changed, path.name,
        )
        return changed
    except Exception as exc:
        logger.warning(
            "Não foi possível guardar a calibração de F0 em %s: %s",
            path, exc,
        )
        return 0


def update_analysis_segments(
    analysis_path: str,
    segments: list,
    characters: dict | None = None,
    note: str = "",
) -> str | None:
    """Substitui os segmentos (e opcionalmente o elenco) numa análise guardada.

    Usado pelas correções assistidas de falas. Ao contrário de
    `save_analysis`, não recalcula o `book_hash` nem toca em `book_file`,
    aliases, eventos sonoros ou caminhos de voz — só os segmentos e o elenco.
    Cria um `.json.bak` antes de substituir o ficheiro.

    Devolve o `book_hash` guardado ("" se não existir) ou None em erro.
    """
    path = Path(analysis_path)
    if not path.is_file():
        return None
    try:
        with open(path, "r", encoding="utf-8") as handle:
            data = json.load(handle)
        if not isinstance(data, dict):
            return None

        data["segments"] = _clean_for_json(segments)
        if characters is not None:
            data["characters"] = _clean_for_json(characters)
        data["corrected_at"] = datetime.now().isoformat()
        if note:
            data["correction_note"] = str(note)

        tmp_path = path.with_suffix(".json.tmp")
        with open(tmp_path, "w", encoding="utf-8") as handle:
            json.dump(data, handle, ensure_ascii=False, indent=2)
            handle.flush()
            os.fsync(handle.fileno())
        try:
            shutil.copy2(path, path.with_suffix(".json.bak"))
        except OSError as exc:
            logger.warning(f"Não foi possível criar backup da análise: {exc}")
        tmp_path.replace(path)
        logger.info("Segmentos corrigidos guardados em %s", path.name)
        return str(data.get("book_hash") or "")
    except Exception as exc:
        logger.error(f"Erro ao atualizar segmentos da análise: {exc}")
        return None


def _clean_for_json(obj):
    """
    Remove objetos não serializáveis (widgets/variáveis Tkinter).

    O import de tkinter/customtkinter passou para dentro da função: este
    módulo é usado também sem GUI (testes/CLI) e importar customtkinter no
    topo obrigava a ter a UI instalada só para guardar um JSON.
    """
    try:
        import tkinter as tk
        # tk.Misc cobre todos os widgets (incluindo os do CustomTkinter) e
        # tk.Variable cobre StringVar/IntVar/BooleanVar.
        tk_types = (tk.Variable, tk.Misc)
    except Exception:  # ambiente headless sem Tk instalado
        tk_types = ()

    if isinstance(obj, dict):
        return {
            k: _clean_for_json(v) for k, v in obj.items()
            if not str(k).startswith('_') and not (tk_types and isinstance(v, tk_types))
        }
    elif isinstance(obj, list):
        return [_clean_for_json(item) for item in obj]
    elif tk_types and isinstance(obj, tk_types):
        return None
    return obj
