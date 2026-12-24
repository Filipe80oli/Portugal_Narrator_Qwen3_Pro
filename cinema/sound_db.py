# cinema/sound_db.py
# ─── Base de dados de sons: indexação e pesquisa por nome ─────────────────────

import logging
import re
from pathlib import Path
from difflib import SequenceMatcher

from config.settings import SOUNDS_DIR, SOUND_CATEGORIES

logger = logging.getLogger(__name__)

# Estilos que o Ollama inventa e que não têm ficheiro próprio. São resolvidos
# para o estilo mais próximo ANTES de tentar fuzzy, para nunca cair em
# "traffic.wav" só porque a similaridade passou o limiar.
MUSIC_ALIASES = {
    "melancholic": "sad",
    "melancholy": "sad",
    "nostalgic": "romantic",
    "nostalgia": "romantic",
    "calm": "peaceful",
    "relaxing": "peaceful",
    "serene": "peaceful",
    "suspense": "tense",
    "suspenseful": "tense",
    "scary": "mystery",
    "fear": "tense",
    "fearful": "tense",
    "joyful": "happy",
    "joy": "happy",
    "love": "romantic",
    "mysterious": "mystery",
    "epic": "epic",
    "action": "action",
}


# Sufixo de quem faz o som ("scream_woman", "crying_child").
_VOICE_SUFFIX = re.compile(
    r"[ _]+(man|woman|child|male|female|homem|mulher|crianca)$",
    re.IGNORECASE,
)


def _normalize(name: str) -> str:
    """Minúsculas, sem underscores/hífenos e com espaços normalizados."""
    text = str(name or "").lower().strip()
    text = re.sub(r"[_\-]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


class SoundDB:
    """
    Indexa todos os ficheiros WAV/MP3 dentro de SOUNDS_DIR e permite
    encontrar o ficheiro mais próximo de um nome/keyword solicitado.

    Estrutura esperada (mas não obrigatória):
        sounds/
          nature/rain_heavy.wav
          nature/thunder.wav
          city/traffic.wav
          music/dramatic.wav
          ...
    """

    def __init__(self):
        self.index: dict[str, Path] = {}        # keyword → caminho
        self.music_index: dict[str, Path] = {}  # só sounds/music
        self.effect_index: dict[str, Path] = {} # tudo o resto
        self._scan()

    def _scan(self):
        """Percorre SOUNDS_DIR e indexa todos os ficheiros de áudio."""
        if not SOUNDS_DIR.exists():
            logger.warning(f"Pasta de sons não encontrada: {SOUNDS_DIR}")
            return

        for ext in ("*.wav", "*.mp3", "*.ogg", "*.flac"):
            for path in SOUNDS_DIR.rglob(ext):
                is_music = (
                    path.parent.name.lower() == "music"
                    or path.stem.lower().startswith("music_")
                )
                # Chave: nome sem extensão, minúsculas, sem underscores
                key = _normalize(path.stem)
                self.index[key] = path
                self.index[path.stem.lower()] = path
                if is_music:
                    self.music_index[key] = path
                    self.music_index[path.stem.lower()] = path
                else:
                    self.effect_index[key] = path
                    self.effect_index[path.stem.lower()] = path

        logger.info(
            "SoundDB: %s entradas (%s música, %s efeitos) de %s",
            len(self.index), len(self.music_index), len(self.effect_index),
            SOUNDS_DIR,
        )

    def reload(self):
        self.index.clear()
        self.music_index.clear()
        self.effect_index.clear()
        self._scan()

    # ─── Resolução de música ──────────────────────────────────────────
    def find_music(self, keyword: str, threshold: float = 0.7) -> Path | None:
        """Procura APENAS em sounds/music (ou ficheiros music_*).

        Nunca devolve um efeito sonoro só porque o fuzzy passou o limiar.
        """
        kw = _normalize(keyword)
        if not kw or not self.music_index:
            return None

        for candidate in self._music_candidates(kw):
            path = self._lookup(self.music_index, candidate, threshold)
            if path is not None:
                return path
        return None

    def _music_candidates(self, kw: str):
        yield kw
        alias = MUSIC_ALIASES.get(kw)
        if alias and alias != kw:
            yield alias
        # "sad piano" / "tense cinematic" → tenta o estilo contido no pedido.
        for style in MUSIC_ALIASES.values():
            if style in kw.split():
                yield style

    # ─── Resolução de efeitos ─────────────────────────────────────────
    def find_effect(self, keyword: str, threshold: float = 0.72) -> Path | None:
        """Procura um efeito sonoro, com fuzzy mais restrito que o antigo.

        O limiar 0.5 fazia "pen_scratch" casar com "fire_crackle" e marcava
        como encontrado um som completamente errado.
        """
        kw = _normalize(keyword)
        if not kw or not self.effect_index:
            return None

        path = self._lookup(self.effect_index, kw, threshold)
        if path is not None:
            return path

        # Sinónimos simples e seguros.
        aliases = {
            "footstep": "footsteps",
            "steps": "footsteps",
            "clock tick": "clock ticking",
            "clock ticking": "clock ticking",
            "ticking": "clock ticking",
            "rain heavy": "rain",
            "heavy rain": "rain",
            "door": "door open",
        }
        alias = aliases.get(kw)
        if alias:
            path = self._lookup(self.effect_index, alias, threshold)
            if path is not None:
                return path

        # "scream_woman" é a variante de quem grita. Enquanto o ficheiro dela
        # não estiver na pasta, toca o grito genérico: é a mesma ação, só não
        # é a mesma voz — infinitamente melhor do que cortar o efeito.
        sem_voz = _VOICE_SUFFIX.sub("", kw).strip()
        if sem_voz and sem_voz != kw:
            path = self._lookup(self.effect_index, sem_voz, threshold)
            if path is not None:
                return path

        return self._category_fallback(kw)

    def find(self, keyword: str, threshold: float = 0.72) -> Path | None:
        """Compatibilidade: efeitos primeiro, música como último recurso."""
        return self.find_effect(keyword, threshold) or self.find_music(
            keyword, threshold
        )

    # ─── Utilitários ──────────────────────────────────────────────────
    @staticmethod
    def _lookup(index: dict[str, Path], keyword: str,
                threshold: float) -> Path | None:
        if keyword in index:
            return index[keyword]

        # Contém a keyword (só a partir de 3 caracteres, para evitar "ar"
        # a casar com "car_crash").
        if len(keyword) >= 3:
            for key, path in index.items():
                if keyword in key or (len(key) >= 3 and key in keyword):
                    return path

        best_score, best_path = 0.0, None
        for key, path in index.items():
            score = SequenceMatcher(None, keyword, key).ratio()
            if score > best_score:
                best_score, best_path = score, path
        return best_path if best_score >= threshold else None

    def _category_fallback(self, kw: str) -> Path | None:
        """Se não encontra o som exato, tenta um da mesma categoria."""
        for category, keywords in SOUND_CATEGORIES.items():
            if category == "music":
                continue
            for cat_kw in keywords:
                normalized = _normalize(cat_kw)
                if normalized in kw or kw in normalized:
                    cat_dir = SOUNDS_DIR / category
                    if cat_dir.exists():
                        files = list(cat_dir.glob("*.wav")) + list(
                            cat_dir.glob("*.mp3")
                        )
                        if files:
                            return files[0]
        return None

    def missing(self, names: list[tuple[str, str]]) -> list[tuple[str, str]]:
        """Dado [(nome, 'music'|'sfx')], devolve só os que não resolvem."""
        result = []
        for name, kind in names:
            path = self.find_music(name) if kind == "music" else self.find_effect(name)
            if path is None:
                result.append((name, kind))
        return result

    def list_all(self) -> list[dict]:
        """Lista todos os sons únicos com caminho e categoria."""
        seen = set()
        result = []
        for key, path in self.index.items():
            if path in seen:
                continue
            seen.add(path)
            category = path.parent.name if path.parent != SOUNDS_DIR else "geral"
            result.append({
                "key": path.stem,
                "category": category,
                "path": str(path),
            })
        return sorted(result, key=lambda x: (x["category"], x["key"]))

    @property
    def total(self) -> int:
        return len(set(self.index.values()))


# Instância global (singleton) — importada por outros módulos
_db: SoundDB | None = None


def get_db() -> SoundDB:
    global _db
    if _db is None:
        _db = SoundDB()
    return _db
