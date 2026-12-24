# tts/xtts_engine.py
# ─── Motor XTTS-v2 (Coqui) com vozes PT-PT das âncoras ───────────────────────
#
# O XTTS não sintetiza por descrição: clona a partir de um WAV. As âncoras
# PT-PT já existentes (temp_audio_chunks/anchor_<personagem>.wav) servem
# exatamente para isso, incluindo anchor_narrator.wav.
#
# Requer `coqui-tts` (pacote `TTS`) num ambiente Python separado e os pesos
# xtts_v2 em cache. Sem isso, o motor falha com uma mensagem explícita.
#
# A escolha de voz, o estado de voz e o worker vêm da base partilhada com o
# VoxCPM2 (tts/clone_base.py); aqui fica só o que é do XTTS.

from __future__ import annotations

import hashlib
import os
from pathlib import Path

from config import settings
from tts.clone_base import CloneEngine

WORKER = Path(__file__).resolve().parent / "xtts_worker.py"


class XTTSEngine(CloneEngine):
    engine_id = "xtts"
    cache_tag = "xtts"
    supports_voice_design = False
    accepts_legacy_cache = False

    clone_label = "XTTS"
    ready_label = "XTTS-v2"
    worker_script = WORKER
    python_setting = "XTTS_PYTHON"
    python_env_var = "XTTS_PYTHON"
    python_candidates_setting = "XTTS_PYTHON_CANDIDATES"
    package_name = "TTS"
    timeout_setting = "XTTS_TIMEOUT"
    missing_hint = (
        "XTTS-v2 não está disponível. Instala coqui-tts num ambiente "
        "próprio e define XTTS_PYTHON:\n  pip install coqui-tts\n"
    )
    # Política do XTTS: sem âncora própria usa a voz do narrador (com pitch
    # deslocado) e só depois o banco; não usa âncoras com hash.
    _banco_antes_do_narrador = False
    _hashed_anchors = False
    _banco_verifica_ficheiro = False
    _desloca_pitch = True
    _preserva_wav_utilizador = False
    nota_banco = "sem deslocamento de pitch"

    def _worker_env(self) -> dict:
        return {"XTTS_MODEL_DIR": str(settings.XTTS_MODEL_DIR)}

    def _fallback_shift(self, cid: str, description: str, gender: str = "") -> float:
        """
        Personagem sem âncora própria: usa a voz do narrador com pitch deslocado.

        Mantém o sotaque PT-PT (que a clonagem preserva) em vez de usar um dos
        locutores nativos do XTTS, que falariam português com sotaque estrangeiro.
        O deslocamento é determinístico (nome + género), por isso a mesma
        personagem soa sempre igual entre execuções e continua a bater no cache.

        O género vem do elenco quando a descrição não o diz: uma descrição
        "Voz neutra" (tom sem expressão) não pode empurrar a voz para baixo.
        """
        seed = int(hashlib.md5(cid.encode("utf-8")).hexdigest()[:6], 16) / 0xFFFFFF
        gender = self._resolve_gender((description or "").lower(), gender)
        if gender == "female":
            return round(4.5 + seed * 1.5, 2)          # +4,5 .. +6,0 semitons
        if gender == "male":
            return round(-1.5 - seed * 1.5, 2)         # -1,5 .. -3,0 semitons
        return round((2.0 + seed) * (1 if seed >= 0.5 else -1), 2)

    # ── síntese ──────────────────────────────────────────────────────────────
    def _synth(self, text: str, out_path: str, character_id: str,
               emotion: str, pace: float, description: str = "",
               gender: str = "", bank_voice: str = "",
               bank_voice_manual: bool = False,
               ref_audio: str = "") -> bool:
        # `ref_audio` não é usado no XTTS: a voz re-deriva-se das âncoras, do
        # banco, do narrador ou da referência PT-PT (`_voice_plan`).
        if getattr(settings, "TTS_PT_PT_TEXT", False):
            from core.pt_pt import to_pt_pt
            text = to_pt_pt(text)
        speaker, da_banco = self._voice_plan(
            character_id, description, gender,
            voz_guardada=bank_voice, manual=bank_voice_manual,
        )
        if not speaker:
            self.log("   ❌ XTTS: não há âncora PT-PT para esta personagem.")
            return False
        try:
            client = self._ensure_client()
            reply = client.request({
                "op": "synth",
                "text": text,
                "speaker_wav": speaker,
                "out": str(out_path),
                "speed": max(0.5, min(2.0, float(pace or 1.0))),
            }, timeout=settings.XTTS_TIMEOUT)
        except Exception as exc:
            self.log(f"   ❌ XTTS: {exc}")
            return False
        if not Path(out_path).exists() or Path(out_path).stat().st_size < 512:
            self.log("   ❌ XTTS não criou áudio válido.")
            return False
        cid = (character_id or "narrator").strip()
        if self._deve_deslocar_pitch(cid, da_banco):
            shift = self._fallback_shift(cid, description, gender)
            tmp = Path(str(out_path) + ".shift.wav")
            if self._pitch_shift(str(out_path), str(tmp), shift):
                os.replace(tmp, out_path)
                self.log(f"   ↕️ {cid} sem âncora: voz do narrador "
                         f"deslocada {shift:+.1f} semitons.")
            else:
                tmp.unlink(missing_ok=True)
        self.log(f"   ✅ XTTS [{Path(speaker).name}, {emotion}]: "
                 f"{reply.get('duration', 0):.1f}s")
        return True

    def _cache_meta(self, character_id: str, voice_description: str,
                    gender: str, bank_voice: str, bank_voice_manual: bool,
                    ref_audio: str, emotion: str) -> dict:
        return {"engine": self.cache_tag,
                "emotion": emotion,
                "speaker_wav": self._anchor_for(
                    character_id, voice_description, gender)}

    def generate_clone(self, text: str, ref_audio: str, out_path: str,
                       ref_text: str = "", pace: float = 1.0,
                       cache_key: str | None = None) -> bool:
        cid = Path(ref_audio).stem.replace("anchor_", "") if ref_audio else "narrator"
        return self.clone_with_emotion(text, ref_audio, "neutral", pace, out_path,
                                       ref_text, cache_key=cache_key,
                                       character_id=cid)
