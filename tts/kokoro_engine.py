# tts/kokoro_engine.py
# ─── Motor Kokoro 82M (hexgrad/Kokoro-82M) ───────────────────────────────────
#
# Reutiliza todo o cache de segmentos do TTSEngine (namespace por livro,
# sidecar de fingerprint, silêncios e metadados). Só a síntese é substituída:
# o Kokoro corre num processo persistente no ambiente Python onde está
# instalado (ver tts/worker_client.py e tts/kokoro_worker.py).
#
# LIMITAÇÃO IMPORTANTE: o Kokoro só tem vozes portuguesas do Brasil
# (pf_dora, pm_alex, pm_santa). Não existe voz PT-PT no modelo; a opção serve
# para comparar motor/qualidade, não para substituir o sotaque europeu.

from __future__ import annotations

import os
import sys
from pathlib import Path

from config import settings
from tts.engine import TTSEngine
from tts.worker_client import WorkerClient, WorkerError

WORKER = Path(__file__).resolve().parent / "kokoro_worker.py"


class KokoroEngine(TTSEngine):
    engine_id = "kokoro"
    cache_tag = "kokoro"
    supports_voice_design = False
    accepts_legacy_cache = False
    # A voz vem do catálogo fixo do Kokoro, não dos itens do lote.
    supports_batch = False

    def __init__(self, temp_dir: Path, log_fn=None, python_exe: str | None = None):
        super().__init__(temp_dir=temp_dir, log_fn=log_fn)
        self._client: WorkerClient | None = None
        self._python_exe = python_exe or settings.KOKORO_PYTHON or ""
        self._failed_pythons: set[str] = set()

    # ── capacidades ──────────────────────────────────────────────────────────
    def is_ready(self) -> bool:
        return True

    @staticmethod
    def needs_base(characters: dict) -> bool:
        return False

    @staticmethod
    def needs_voicedesign(characters: dict) -> bool:
        return False

    async def load_base(self):
        return

    async def load_voicedesign(self):
        return

    def release_base(self):
        return

    def release_voicedesign(self):
        return

    async def ensure_anchor(self, cid: str, cdata: dict):
        # Kokoro não usa âncoras: a voz é escolhida de um catálogo fixo.
        return

    def copy_bank_anchor(self, cid: str, cdata: dict) -> bool:
        # Nem âncoras nem banco: a voz vem do catálogo do modelo.
        return False

    def release(self):
        if self._client is not None:
            self._client.close()
            self._client = None

    # ── escolha de voz ───────────────────────────────────────────────────────
    def _pick_voice(self, character_id: str, description: str,
                    explicit: str = "", gender: str = "") -> str:
        if explicit:
            return explicit
        cid = (character_id or "").lower()
        desc = (description or "").lower()
        if cid in ("narrator", "narrador") or "narrador" in cid:
            return settings.KOKORO_NARRATOR_VOICE
        # O género do elenco entra quando a descrição não o diz ("Voz neutra"
        # é tom, não género) — senão uma personagem feminina ficava com a voz
        # do narrador, que é masculina.
        resolved = self._resolve_gender(desc, gender)
        if resolved == "female":
            return settings.KOKORO_VOICES["female"]
        if resolved == "male":
            return settings.KOKORO_VOICES["male"]
        # Sem indicação de género: usa o narrador por omissão.
        return settings.KOKORO_NARRATOR_VOICE

    def voice_status(self, cid: str, cdata: dict) -> dict:
        """Estado da voz no painel: voz do catálogo Kokoro (sem âncoras)."""
        from tts.engines import engine_label

        cdata = cdata if isinstance(cdata, dict) else {}
        voz = self._pick_voice(
            cid, str(cdata.get("description") or ""),
            str(cdata.get("tts_voice") or ""),
            str(cdata.get("gender") or ""),
        )
        return {
            "state": "catalogo",
            "label": f"🎚️ voz {voz}",
            "color": "#95a5a6",
            "detail": (
                f"Voz fixa do catálogo Kokoro ({engine_label(self.engine_id)}): "
                "sem âncoras e sem sotaque PT-PT nativo. A descrição só decide "
                "o género (as vozes do Kokoro são de português do Brasil)."
            ),
        }

    # ── worker ───────────────────────────────────────────────────────────────
    def _candidate_pythons(self) -> list[str]:
        candidates = []
        if self._python_exe:
            candidates.append(self._python_exe)
        env_override = os.environ.get("KOKORO_PYTHON", "").strip()
        if env_override:
            candidates.append(env_override)
        candidates.append(sys.executable)
        candidates.extend(settings.KOKORO_PYTHON_CANDIDATES)
        seen, ordered = set(), []
        for path in candidates:
            if not path:
                continue
            key = str(Path(path)).lower()
            if key in seen or key in self._failed_pythons:
                continue
            if Path(path).exists():
                seen.add(key)
                ordered.append(str(path))
        return ordered

    def _ensure_client(self) -> WorkerClient:
        if self._client is not None:
            return self._client
        errors = []
        for python in self._candidate_pythons():
            client = WorkerClient(python, WORKER, log_fn=self.log)
            self.temp_dir.mkdir(parents=True, exist_ok=True)
            probe = self.temp_dir / "_kokoro_probe.wav"
            try:
                client.start(timeout=240)
                # O ping só prova que o processo arrancou; a síntese de prova
                # confirma que o pacote kokoro e o modelo estão mesmo neste
                # ambiente (o interpretador atual da app normalmente não tem).
                client.request({
                    "op": "synth",
                    "text": "Teste.",
                    "voice": settings.KOKORO_NARRATOR_VOICE,
                    "out": str(probe),
                    "speed": 1.0,
                }, timeout=settings.KOKORO_TIMEOUT)
                if not probe.exists() or probe.stat().st_size < 512:
                    raise WorkerError("síntese de prova não produziu áudio")
            except Exception as exc:
                errors.append(f"{python}: {exc}")
                try:
                    client.close()
                except Exception:
                    pass
                self._failed_pythons.add(str(Path(python)).lower())
                continue
            finally:
                try:
                    probe.unlink(missing_ok=True)
                except OSError:
                    pass
            self._client = client
            self.log(f"✅ Kokoro pronto ({python}).")
            return client
        detail = "\n".join(errors[-3:]) or "nenhum interpretador candidato encontrado"
        raise WorkerError(
            "Kokoro não está disponível em nenhum ambiente Python conhecido.\n"
            "Define a variável KOKORO_PYTHON ou instala kokoro num ambiente "
            f"com torch:\n{detail}"
        )

    # ── síntese ──────────────────────────────────────────────────────────────
    def _synth(self, text: str, out_path: str, character_id: str,
               description: str, emotion: str, pace: float,
               explicit_voice: str = "", gender: str = "") -> bool:
        # O Kokoro não passa pelo TTSEngine._clean_text, por isso o texto é
        # convertido aqui — as vozes do catálogo são do Brasil, e ao menos a
        # gramática e o léxico ficam de Portugal.
        if getattr(settings, "TTS_PT_PT_TEXT", False):
            from core.pt_pt import to_pt_pt
            text = to_pt_pt(text)
        voice = self._pick_voice(character_id, description, explicit_voice, gender)
        try:
            client = self._ensure_client()
            reply = client.request({
                "op": "synth",
                "text": text,
                "voice": voice,
                "out": str(out_path),
                "speed": max(0.5, min(2.0, float(pace or 1.0))),
            }, timeout=settings.KOKORO_TIMEOUT)
        except Exception as exc:
            self.log(f"   ❌ Kokoro: {exc}")
            return False

        if not Path(out_path).exists() or Path(out_path).stat().st_size < 512:
            self.log("   ❌ Kokoro não criou áudio válido.")
            return False
        self.log(f"   ✅ Kokoro [{voice}, {emotion}]: "
                 f"{reply.get('duration', 0):.1f}s")
        return True

    def clone_with_emotion(self, text: str, ref_audio: str | None,
                           emotion: str, pace: float, out_path: str,
                           ref_text: str = "",
                           voice_description: str = "",
                           cache_key: str | None = None,
                           character_id: str = "",
                           tts_voice: str = "",
                           gender: str = "",
                           **_) -> bool:
        ok = self._synth(text, out_path, character_id, voice_description,
                         emotion, pace, tts_voice, gender)
        if ok:
            self._write_cache_meta(out_path, text, cache_key or "",
                                   {"engine": self.cache_tag,
                                    "emotion": emotion,
                                    "voice": self._pick_voice(character_id,
                                                              voice_description,
                                                              tts_voice,
                                                              gender)})
        return ok

    def generate_clone(self, text: str, ref_audio: str, out_path: str,
                       ref_text: str = "", pace: float = 1.0,
                       cache_key: str | None = None) -> bool:
        return self.clone_with_emotion(text, ref_audio, "neutral", pace, out_path,
                                       ref_text, cache_key=cache_key)

    def generate_design(self, text: str, description: str, emotion: str,
                        out_path: str, pace: float = 1.0,
                        cache_key: str | None = None,
                        gender: str = "") -> bool:
        return self.clone_with_emotion(text, None, emotion, pace, out_path,
                                       voice_description=description,
                                       cache_key=cache_key, gender=gender)
