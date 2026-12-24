# tts/engines.py
# ─── Fábrica de motores de síntese ───────────────────────────────────────────
#
# A interpretação (narrador, personagens, emoção, contexto) é produzida pelo
# Ollama e vive no JSON de análise. A síntese é substituível: todos os motores
# implementam a mesma interface (TTSEngine) e escrevem WAVs no mesmo cache,
# pelo que a montagem do M4B (tts/exporter.py) não muda.

from __future__ import annotations

import logging
from pathlib import Path

logger = logging.getLogger(__name__)

ENGINE_QWEN = "qwen3"
ENGINE_KOKORO = "kokoro"
ENGINE_XTTS = "xtts"
ENGINE_VOXCPM = "voxcpm"

# id -> (rótulo na UI, nota)
ENGINE_LABELS: dict[str, tuple[str, str]] = {
    ENGINE_QWEN: ("Qwen3-TTS 1.7B (PT-PT)", "Descrição ou clonagem; 1,7B por VoiceDesign"),
    ENGINE_KOKORO: ("Kokoro 82M (PT do Brasil)", "Rápido; sem voz PT-PT nativa"),
    ENGINE_XTTS: ("XTTS-v2 (PT-PT por clonagem)", "Usa as âncoras PT-PT; requer coqui-tts"),
    ENGINE_VOXCPM: ("VoxCPM2 (PT-PT por clonagem, com emoção)",
                    "Clonagem com instrução de emoção; 48→24 kHz; requer o venv voxcpm"),
}

ENGINE_IDS = list(ENGINE_LABELS)

# Etiqueta curta para o painel de personagens (cabe ao lado do estado da voz).
ENGINE_SHORT: dict[str, str] = {
    ENGINE_QWEN: "Qwen3",
    ENGINE_KOKORO: "Kokoro",
    ENGINE_XTTS: "XTTS",
    ENGINE_VOXCPM: "VoxCPM",
}


def engine_label(engine_id: str) -> str:
    return ENGINE_LABELS.get(engine_id, ENGINE_LABELS[ENGINE_QWEN])[0]


def engine_short(engine_id: str) -> str:
    """Nome curto do motor, para caber no chip de estado da voz."""
    return ENGINE_SHORT.get((engine_id or "").strip().lower(),
                            ENGINE_SHORT[ENGINE_QWEN])


# ─── Estados da voz ──────────────────────────────────────────────────────────
# Vocabulário do que `TTSEngine.voice_status()` pode devolver, por ordem de
# gravidade: o painel de personagens agrupa e ordena o elenco por esta lista,
# para o que precisa de atenção aparecer no topo. Um estado desconhecido (motor
# que não reporta nada) fica à frente das vozes já resolvidas. «design» é um
# estado saudável (a voz sai da descrição), por isso fica no fim.
VOICE_STATE_ORDER: tuple[str, ...] = (
    "obsoleta",     # a âncora foi gerada para outra descrição
    "em_falta",     # o ficheiro apontado pelo ref_audio desapareceu
    "por_criar",    # ainda não existe voz: será gerada da descrição
    "narrador",     # XTTS: sem âncora própria, clona a do narrador
    "desconhecido",  # o motor não reporta o estado da voz
    "escolhida",    # WAV do utilizador: a descrição não altera esta voz
    "catalogo",     # voz fixa do modelo (Kokoro)
    "pronta",       # âncora da descrição atual, no disco
    "design",       # voz gerada da descrição em cada segmento (sem âncora)
)


def voice_state_rank(state: str) -> int:
    """Posição do estado na ordem de gravidade (estados novos vão para o fim)."""
    try:
        return VOICE_STATE_ORDER.index(str(state or "").strip().lower())
    except ValueError:
        return len(VOICE_STATE_ORDER)


def create_engine(engine_id: str | None = None, temp_dir: Path | None = None,
                  log_fn=None, python_exe: str | None = None):
    """Devolve o motor pedido; qualquer id desconhecido cai para Qwen3."""
    from config import settings

    eid = (engine_id or settings.TTS_ENGINE_DEFAULT or ENGINE_QWEN).strip().lower()
    temp_dir = Path(temp_dir or settings.TEMP_DIR)
    # Aceita aliases usados em definições antigas.
    aliases = {
        "qwen": ENGINE_QWEN,
        "qwen3-tts": ENGINE_QWEN,
        "qwen3_tts": ENGINE_QWEN,
        "kokoro-82m": ENGINE_KOKORO,
        "xtts-v2": ENGINE_XTTS,
        "xtts_v2": ENGINE_XTTS,
        "voxcpm2": ENGINE_VOXCPM,
        "voxcpm-2": ENGINE_VOXCPM,
        "voxcpm_2": ENGINE_VOXCPM,
        "vox-cpm2": ENGINE_VOXCPM,
    }
    eid = aliases.get(eid, eid)

    if eid == ENGINE_KOKORO:
        from tts.kokoro_engine import KokoroEngine
        return KokoroEngine(temp_dir=temp_dir, log_fn=log_fn,
                            python_exe=python_exe)
    if eid == ENGINE_XTTS:
        from tts.xtts_engine import XTTSEngine
        return XTTSEngine(temp_dir=temp_dir, log_fn=log_fn,
                          python_exe=python_exe)
    if eid == ENGINE_VOXCPM:
        from tts.voxcpm_engine import VoxCPMEngine
        return VoxCPMEngine(temp_dir=temp_dir, log_fn=log_fn,
                            python_exe=python_exe)
    if eid != ENGINE_QWEN:
        logger.warning("Motor TTS desconhecido (%s); a usar Qwen3-TTS.", eid)
    from tts.engine import TTSEngine
    return TTSEngine(temp_dir=temp_dir, log_fn=log_fn)
