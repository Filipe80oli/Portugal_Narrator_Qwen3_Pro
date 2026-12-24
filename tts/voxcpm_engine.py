# tts/voxcpm_engine.py
# ─── Motor VoxCPM2 (openbmb/VoxCPM2) — 4.º motor, opcional ───────────────────
#
# Clona a voz de uma gravação PT-PT (banco de vozes, âncora ou referência de
# sotaque) e aceita uma instrução de estilo entre parênteses no início do
# texto — é o único motor do projeto que muda a emoção na clonagem. As
# instruções foram afinadas para não mudarem o timbre (ver
# _comparacoes/voxcpm2_qwen3_20261223/resultados_afinado.md).
#
# O modelo corre num processo persistente no venv `voxcpm` (ver
# tts/worker_client.py e tts/voxcpm_worker.py). A saída é 48 kHz e é
# convertida para 24 kHz aqui, para caber no mesmo pipeline e cache dos
# outros motores. O Qwen3 continua a ser o motor padrão.
#
# A escolha de voz, o estado de voz e o worker vêm da base partilhada com o
# XTTS (tts/clone_base.py); aqui fica só o que é do VoxCPM2.
#
# Custo medido na RTX 3090 (sem torch.compile): RTF ~1,9–2,2 por segmento,
# carga a quente 14–35 s (a frio, com download dos pesos, ~254 s).

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import soundfile as sf

from config import settings
from core.subprocess_utils import no_window_kwargs
from tts.clone_base import CloneEngine
from tts.engine import (
    anchor_description_hash, anchor_name_character, anchor_name_hash,
)

WORKER = Path(__file__).resolve().parent / "voxcpm_worker.py"
TARGET_SR = 24000
# Subir quando a tabela de instruções mudar: invalida o cache do VoxCPM2.
VOXCPM_INSTRUCT_VERSION = 1

# Instruções de emoção (inglês; o VoxCPM2 aceita EN/ZH entre parênteses no
# início do texto). Escolhidas por medições de F0 nas duas vozes do banco
# (homem_45 e mulher_46): mantêm o registo perto da referência. Evitar
# "cheerful/happy/smiling", "trembling" e "melancholic": subiam o F0.
VOXCPM_EMOTION_INSTRUCT: dict[str, str] = {
    "neutral": "",
    "joyful": "(gentle warmth, mild amusement, soft voice, same pitch)",
    "sad": "(soft, quiet, sad tone, same pitch and timbre)",
    "angry": "(firm, tense voice, same pitch)",
    "fearful": "(slightly tense, cautious voice, same pitch)",
    "calm": "(calm, relaxed, soft voice, same pitch)",
    # medido no mesmo teste de «fearful»: «tense, alert voice» subia +4,1 st.
    "tense": "(slightly tense, cautious voice, same pitch)",
    "whisper": "(soft whisper, breathy voice, same pitch)",
}


def emotion_instruct(emotion: str) -> str:
    """Instrução de estilo do VoxCPM2 para a emoção canónica do projeto."""
    return VOXCPM_EMOTION_INSTRUCT.get(str(emotion or "neutral").strip().lower(), "")


class VoxCPMEngine(CloneEngine):
    engine_id = "voxcpm"
    cache_tag = "voxcpm"
    supports_voice_design = False
    accepts_legacy_cache = False

    clone_label = "VoxCPM2"
    ready_label = "VoxCPM2"
    worker_script = WORKER
    python_setting = "VOXCPM_PYTHON"
    python_env_var = "VOXCPM_PYTHON"
    python_candidates_setting = "VOXCPM_PYTHON_CANDIDATES"
    package_name = "voxcpm"
    timeout_setting = "VOXCPM_TIMEOUT"
    timeout_default = 420
    missing_hint = (
        "VoxCPM2 não está disponível. Instala o pacote num ambiente "
        "próprio (venv com --system-site-packages) e define VOXCPM_PYTHON:\n"
        "  pip install voxcpm\n"
    )
    # Política do VoxCPM2: o WAV do utilizador manda; a âncora só conta se
    # for da descrição atual; o banco vem antes da voz do narrador.
    _banco_antes_do_narrador = True
    _hashed_anchors = True
    _banco_verifica_ficheiro = True
    _desloca_pitch = False
    _preserva_wav_utilizador = True
    nota_banco = "com instrução de emoção"

    def _worker_env(self) -> dict:
        return {"VOXCPM_MODEL_ID": getattr(settings, "VOXCPM_MODEL_ID", "openbmb/VoxCPM2")}

    # ── política de voz do VoxCPM2 ───────────────────────────────────────────
    def _ancora_obsoleta(self, ref: str, character_id: str = "",
                         descricao: str = "") -> bool:
        """True se `ref` é uma âncora com hash de OUTRA descrição (ou pessoa).

        A âncora legada (`anchor_<cid>.wav`, sem hash) não é obsoleta: não há
        forma de saber a que descrição pertence.
        """
        ref = str(ref or "")
        h = anchor_name_hash(ref)
        if not h:
            return False
        cid = (character_id or "narrator").strip()
        dono = anchor_name_character(ref)
        if dono and cid and dono != cid:
            return True
        return h != anchor_description_hash(descricao or "")

    def _ref_audio_preferido(self, ref_audio: str, character_id: str = "",
                             descricao: str = "") -> str:
        ref = str(ref_audio or "").strip()
        if not ref or not Path(ref).is_file():
            return ""
        if not self._e_ancora(ref):
            return ref                      # WAV do utilizador: nunca é trocado
        if self._ancora_obsoleta(ref, character_id, descricao):
            return ""                       # âncora antiga: usar a voz nova
        return ref                          # âncora da descrição atual (ou legada)

    def _voice_status_especial(self, cid: str, cdata: dict, motor: str) -> dict | None:
        ref = str(cdata.get("ref_audio") or "")
        descricao = str(cdata.get("description") or "")
        if ref and Path(ref).is_file() and not self._e_ancora(ref):
            return {
                "state": "escolhida",
                "label": "🎤 voz escolhida",
                "color": "#3498db",
                "detail": (
                    f"{Path(ref).name} (WAV do utilizador) — clonagem VoxCPM2 "
                    "com a instrução de emoção; a descrição não altera esta voz."
                ),
            }
        if ref and self._ancora_obsoleta(ref, cid, descricao):
            return {
                "state": "obsoleta",
                "label": "🔁 obsoleta",
                "color": "#e67e22",
                "detail": (
                    f"A âncora {Path(ref).name} foi gerada para a descrição "
                    "antiga — o VoxCPM2 passa a usar a voz nova (banco ou "
                    "narrador). Escolhe a voz no painel para fixar."
                ),
            }
        return None

    # ── síntese ──────────────────────────────────────────────────────────────
    def _convert_to_24k(self, src48: Path, out24: Path) -> bool:
        """Converte o WAV de 48 kHz do VoxCPM2 para o WAV mono de 24 kHz do cache."""
        try:
            subprocess.run(
                ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
                 "-i", str(src48), "-ac", "1", "-ar", str(TARGET_SR),
                 "-c:a", "pcm_s16le", str(out24)],
                capture_output=True, check=True, timeout=120,
                **no_window_kwargs(),
            )
            return True
        except Exception as exc:
            self.log(f"   ❌ VoxCPM2: conversão 48→24 kHz falhou: {exc}")
            return False

    def _synth(self, text: str, out_path: str, character_id: str,
               emotion: str, pace: float, description: str = "",
               gender: str = "", bank_voice: str = "",
               bank_voice_manual: bool = False,
               ref_audio: str = "") -> bool:
        clean = self._clean_text(text or "")
        instr = emotion_instruct(emotion)
        full = f"{instr} {clean}".strip() if instr else clean
        speaker, _da_banco = self._voice_plan(
            character_id, description, gender,
            voz_guardada=bank_voice, manual=bank_voice_manual,
            ref_audio=ref_audio,
        )
        if not speaker:
            self.log("   ❌ VoxCPM2: não há voz PT-PT para esta personagem.")
            return False
        tmp48 = Path(str(out_path) + ".48k.wav")
        try:
            client = self._ensure_client()
            client.request({
                "op": "synth",
                "text": full,
                "reference_wav": speaker,
                "out": str(tmp48),
                "cfg_value": float(getattr(settings, "VOXCPM_CFG_VALUE", 2.0)),
                "inference_timesteps": int(
                    getattr(settings, "VOXCPM_INFERENCE_TIMESTEPS", 10)),
            }, timeout=int(getattr(settings, "VOXCPM_TIMEOUT", 420)))
            if not tmp48.exists() or tmp48.stat().st_size < 512:
                self.log("   ❌ VoxCPM2 não criou áudio válido.")
                return False
            if not self._convert_to_24k(tmp48, Path(out_path)):
                return False
        except Exception as exc:
            self.log(f"   ❌ VoxCPM2: {exc}")
            return False
        finally:
            tmp48.unlink(missing_ok=True)
        out = Path(out_path)
        if not out.exists() or out.stat().st_size < 512:
            self.log("   ❌ VoxCPM2 não criou áudio válido (24 kHz).")
            return False
        self._apply_pace(out_path, pace)
        try:
            dur = sf.info(str(out)).duration
        except Exception:
            dur = 0.0
        self.log(f"   ✅ VoxCPM2 [{Path(speaker).name}, {emotion}]: "
                 f"{dur:.1f}s (24 kHz)")
        return True

    def _cache_meta(self, character_id: str, voice_description: str,
                    gender: str, bank_voice: str, bank_voice_manual: bool,
                    ref_audio: str, emotion: str) -> dict:
        speaker = self._voice_plan(
            character_id, voice_description, gender,
            voz_guardada=bank_voice, manual=bank_voice_manual,
            ref_audio=str(ref_audio or ""),
        )[0]
        return {
            "engine": self.cache_tag,
            "emotion": emotion,
            "instrucao": emotion_instruct(emotion),
            "instrucoes_versao": VOXCPM_INSTRUCT_VERSION,
            "reference_wav": speaker,
        }

    def is_segment_cached(self, seg_index: int, text: str = "",
                          voice_key: str = "") -> bool:
        """Cache próprio: além do fingerprint, exige o motor e a versão das
        instruções. Um WAV sem sidecar (ou de outro motor) nunca é adotado."""
        if not super().is_segment_cached(seg_index, text, voice_key):
            return False
        try:
            meta = json.loads(
                self._meta_path(self.segment_cache_path(seg_index))
                .read_text(encoding="utf-8")
            )
        except Exception:
            return False
        return (meta.get("engine") == self.cache_tag
                and meta.get("instrucoes_versao") == VOXCPM_INSTRUCT_VERSION)

    def generate_clone(self, text: str, ref_audio: str, out_path: str,
                       ref_text: str = "", pace: float = 1.0,
                       cache_key: str | None = None) -> bool:
        return self.clone_with_emotion(text, ref_audio, "neutral", pace,
                                       out_path, ref_text, cache_key=cache_key)
