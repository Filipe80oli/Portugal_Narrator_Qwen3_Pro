# tts/voxcpm_worker.py
# ─── Worker do VoxCPM2 (openbmb/VoxCPM2) ─────────────────────────────────────
#
# Corre no ambiente Python que tenha o pacote `voxcpm` (venv `voxcpm`) e os
# pesos do modelo no cache do Hugging Face. Protocolo JSON-lines igual ao do
# Kokoro/XTTS:
#   {"op":"ping"} -> {"ok":true}
#   {"op":"synth","text":...,"reference_wav":...,"out":...,
#    "cfg_value":2.0,"inference_timesteps":10}
#   {"op":"quit"}
#
# Modo controlável: o texto já chega com a instrução de estilo entre
# parênteses (preparada pelo motor na app) e a referência é um WAV PT-PT.
# A saída é 48 kHz; a conversão para 24 kHz é feita pelo motor.
# Sem `optimize=True`: no Windows o torch.compile com triton falha
# (inductor) e o RTF fica ~2,1–2,4 de qualquer forma.

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

_out = sys.stdout
sys.stdout = sys.stderr

_MODEL = None
_SR = 48000


def _model():
    global _MODEL, _SR
    if _MODEL is None:
        import torch
        from voxcpm import VoxCPM

        model_id = os.environ.get("VOXCPM_MODEL_ID", "").strip() or "openbmb/VoxCPM2"
        _MODEL = VoxCPM.from_pretrained(model_id, load_denoiser=False, optimize=False)
        try:
            _SR = int(_MODEL.tts_model.sample_rate)
        except Exception:
            _SR = 48000
        print(f"VoxCPM2 carregado ({model_id}, sr={_SR}).", flush=True)
    return _MODEL


def _respond(payload: dict) -> None:
    _out.write(json.dumps(payload, ensure_ascii=False) + "\n")
    _out.flush()


def synth(req: dict) -> dict:
    import numpy as np
    import soundfile as sf

    text = (req.get("text") or "").strip()
    ref = req.get("reference_wav") or req.get("reference_wav_path") or ""
    out = req.get("out") or ""
    if not text or not out:
        return {"ok": False, "error": "texto ou saída em falta"}
    if not ref:
        return {"ok": False, "error": "reference_wav em falta"}
    if not Path(ref).is_file():
        return {"ok": False, "error": f"referência não encontrada: {ref}"}

    model = _model()
    seed = req.get("seed")
    if seed is not None:
        import torch
        torch.manual_seed(int(seed))
    wav = model.generate(
        text=text,
        reference_wav_path=ref,
        cfg_value=float(req.get("cfg_value") or 2.0),
        inference_timesteps=int(req.get("inference_timesteps") or 10),
    )
    if hasattr(wav, "detach"):
        wav = wav.detach().cpu().numpy()
    elif hasattr(wav, "cpu"):
        wav = wav.cpu().numpy()
    wav = np.asarray(wav, dtype="float32").squeeze()
    if wav.ndim > 1:
        wav = wav.mean(axis=0)
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(out), wav, _SR, subtype="PCM_16")
    return {"ok": True, "duration": round(len(wav) / float(_SR), 3),
            "sample_rate": _SR}


def main() -> int:
    # Carrega o modelo antes do ping: o cliente só fica apto quando o worker
    # consegue mesmo gerar (a 1.ª carga a frio pode incluir o download dos pesos).
    try:
        _model()
    except Exception as exc:
        _respond({"ok": False,
                  "error": f"VoxCPM2 indisponível: {type(exc).__name__}: {exc}"})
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
