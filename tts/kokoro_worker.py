# tts/kokoro_worker.py
# ─── Worker do Kokoro (corre no ambiente que tem o pacote `kokoro`) ────────────
#
# Protocolo (uma linha JSON por pedido, uma por resposta):
#   {"op": "ping"}                                    -> {"ok": true}
#   {"op": "synth", "text": "...", "voice": "pm_alex",
#    "out": "C:/.../seg_00001.wav", "speed": 1.0}     -> {"ok": true, "duration": 3.2}
#   {"op": "quit"}
#
# O modelo é carregado uma única vez; cada pedido reutiliza o pipeline.

from __future__ import annotations

import json
import sys

# A biblioteca escreve avisos/progresso em stdout em algumas versões.
# Guardamos o stdout real para as respostas e desviamos o resto para stderr.
_out = sys.stdout
sys.stdout = sys.stderr

_PIPELINES: dict[str, object] = {}
_SAMPLE_RATE = 24000


def _pipeline(lang_code: str):
    if lang_code in _PIPELINES:
        return _PIPELINES[lang_code]
    from kokoro import KPipeline

    pipe = KPipeline(lang_code=lang_code, repo_id="hexgrad/Kokoro-82M")
    _PIPELINES[lang_code] = pipe
    return pipe


def _respond(payload: dict) -> None:
    _out.write(json.dumps(payload, ensure_ascii=False) + "\n")
    _out.flush()


def synth(req: dict) -> dict:
    import numpy as np
    import soundfile as sf

    text = (req.get("text") or "").strip()
    if not text:
        return {"ok": False, "error": "texto vazio"}
    voice = (req.get("voice") or "pm_alex").strip()
    lang_code = voice[0] if voice and voice[0] in "abefhijpz" else "p"
    speed = float(req.get("speed") or 1.0)
    out = req.get("out")
    if not out:
        return {"ok": False, "error": "caminho de saída em falta"}

    pipe = _pipeline(lang_code)
    chunks = list(pipe(text, voice=voice, speed=speed))
    if not chunks:
        return {"ok": False, "error": "Kokoro não devolveu áudio"}
    audio = np.concatenate([chunk[2] for chunk in chunks])
    sf.write(out, audio, _SAMPLE_RATE)
    return {"ok": True, "duration": round(len(audio) / _SAMPLE_RATE, 3),
            "voice": voice}


def main() -> int:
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
        except Exception as exc:  # nunca deixar o worker morrer por um pedido
            _respond({"ok": False, "error": f"{type(exc).__name__}: {exc}"})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
