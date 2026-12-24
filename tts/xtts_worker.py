# tts/xtts_worker.py
# ─── Worker do XTTS-v2 (Coqui) ───────────────────────────────────────────────
#
# Corre no ambiente Python que tenha o pacote `TTS` (coqui-tts) e os pesos
# xtts_v2. Protocolo igual ao do Kokoro:
#   {"op":"ping"} -> {"ok":true}
#   {"op":"synth","text":..., "speaker_wav":..., "out":..., "speed":1.0}
#   {"op":"quit"}
#
# A licença do XTTS-v2 (CPML) é não comercial; verifica antes de publicar.

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

# A Coqui exige o aceite da licença CPML via ambiente, senão o download/uso
# do XTTS-v2 fica bloqueado à espera de confirmação interativa.
os.environ.setdefault("COQUI_TOS_AGREED", "1")
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")

_out = sys.stdout
sys.stdout = sys.stderr

_MODEL = None


def _model():
    global _MODEL
    if _MODEL is None:
        import torch
        from TTS.api import TTS

        device = "cuda" if torch.cuda.is_available() else "cpu"
        local = Path(os.environ.get("XTTS_MODEL_DIR", ""))
        if (local / "config.json").exists() and (local / "model.pth").exists():
            # A API do XTTS trata `model_path` como directoria: por baixo,
            # `Xtts.load_checkpoint` junta-lhe `model.pth`, `vocab.json` e
            # `speakers_xtts.pth`. Passar o ficheiro fazia `model.pth/model.pth`.
            _MODEL = TTS(
                model_path=str(local),
                config_path=str(local / "config.json"),
            ).to(device)
        else:
            _MODEL = TTS("tts_models/multilingual/multi-dataset/xtts_v2").to(device)
    return _MODEL


def _respond(payload: dict) -> None:
    _out.write(json.dumps(payload, ensure_ascii=False) + "\n")
    _out.flush()


def synth(req: dict) -> dict:
    import soundfile as sf

    text = (req.get("text") or "").strip()
    speaker = req.get("speaker_wav") or ""
    out = req.get("out") or ""
    if not text or not out:
        return {"ok": False, "error": "texto ou saída em falta"}
    if not speaker:
        return {"ok": False, "error": "speaker_wav em falta"}

    model = _model()
    model.tts_to_file(
        text=text,
        speaker_wav=speaker,
        language="pt",
        file_path=out,
        speed=float(req.get("speed") or 1.0),
        split_sentences=True,
    )
    info = sf.info(out)
    return {"ok": True, "duration": round(info.frames / info.samplerate, 3)}


def main() -> int:
    # Carrega o modelo antes do ping para o cliente saber se está realmente apto.
    try:
        _model()
    except Exception as exc:
        _respond({"ok": False,
                  "error": f"XTTS indisponível: {type(exc).__name__}: {exc}"})
        return 1
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
        except json.JSONDecodeError as exc:
            _respond({"ok": False, "error": f"JSON inválido: {exc}"})
            continue
        op = req.get("op", "synth")
        if op == "quit":
            break
        if op == "ping":
            _respond({"ok": True})
            continue
        try:
            _respond(synth(req))
        except Exception as exc:
            _respond({"ok": False, "error": f"{type(exc).__name__}: {exc}"})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
