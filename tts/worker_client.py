# tts/worker_client.py
# ─── Cliente JSON-lines para motores TTS que correm noutro ambiente ───────────
#
# Kokoro e XTTS-v2 têm dependências (e versões de torch) incompatíveis com o
# ambiente do Qwen3-TTS. Em vez de instalar tudo no mesmo sítio — o que já
# quebrou o `regex` do transformers e o torch do tts_env — cada motor corre
# num processo persistente com o Python do seu ambiente. O protocolo é uma
# linha JSON por pedido e uma por resposta.

from __future__ import annotations

import json
import logging
import os
import queue
import subprocess
import sys
import threading
from pathlib import Path

logger = logging.getLogger(__name__)


class WorkerError(RuntimeError):
    """Falha ao arrancar ou comunicar com o processo do motor."""


class WorkerClient:
    """Mantém um worker vivo e serializa pedidos de síntese."""

    def __init__(self, python_exe: str, script: Path, log_fn=None,
                 env_extra: dict | None = None):
        self.python_exe = str(python_exe)
        self.script = Path(script)
        self.log = log_fn or logger.info
        self.env_extra = dict(env_extra or {})
        self._proc: subprocess.Popen | None = None
        self._lines: queue.Queue[str | None] = queue.Queue()
        self._stderr_thread: threading.Thread | None = None
        self._stdout_thread: threading.Thread | None = None

    # ── ciclo de vida ────────────────────────────────────────────────────────
    def start(self, timeout: float = 180.0) -> None:
        if self._proc is not None and self._proc.poll() is None:
            return
        if not Path(self.python_exe).exists():
            raise WorkerError(f"Interpretador não encontrado: {self.python_exe}")
        if not self.script.exists():
            raise WorkerError(f"Worker não encontrado: {self.script}")

        env = os.environ.copy()
        env.setdefault("PYTHONIOENCODING", "utf-8")
        env.setdefault("PYTHONUNBUFFERED", "1")
        env.update(self.env_extra)

        creationflags = 0
        if sys.platform == "win32":
            creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)

        self.log(f"A arrancar motor TTS: {self.script.name} ({self.python_exe})")
        self._proc = subprocess.Popen(
            [self.python_exe, "-u", str(self.script)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
            env=env,
            cwd=str(self.script.parent.parent),
            creationflags=creationflags,
        )
        self._lines = queue.Queue()
        self._stdout_thread = threading.Thread(
            target=self._pump_stdout, name="tts-worker-out", daemon=True
        )
        self._stdout_thread.start()
        self._stderr_thread = threading.Thread(
            target=self._pump_stderr, name="tts-worker-err", daemon=True
        )
        self._stderr_thread.start()

        hello = self.request({"op": "ping"}, timeout=timeout)
        if not hello.get("ok"):
            self.close()
            raise WorkerError(f"Worker não respondeu ao ping: {hello}")

    def _pump_stdout(self) -> None:
        proc = self._proc
        if proc is None or proc.stdout is None:
            return
        try:
            for line in proc.stdout:
                self._lines.put(line.rstrip("\r\n"))
        finally:
            self._lines.put(None)

    def _pump_stderr(self) -> None:
        proc = self._proc
        if proc is None or proc.stderr is None:
            return
        for line in proc.stderr:
            line = line.rstrip()
            if line:
                logger.debug("[tts-worker] %s", line)

    # ── comunicação ──────────────────────────────────────────────────────────
    def request(self, payload: dict, timeout: float = 180.0) -> dict:
        if self._proc is None or self._proc.poll() is not None:
            self.start(timeout=timeout)
        assert self._proc is not None and self._proc.stdin is not None
        try:
            self._proc.stdin.write(json.dumps(payload, ensure_ascii=False) + "\n")
            self._proc.stdin.flush()
        except (BrokenPipeError, OSError) as exc:
            self.close()
            raise WorkerError(f"Worker morreu ao receber o pedido: {exc}") from exc

        try:
            line = self._lines.get(timeout=timeout)
        except queue.Empty:
            self.close()
            raise WorkerError(
                f"Sem resposta do motor em {timeout:.0f}s "
                f"(pedido: {payload.get('op', 'synth')})"
            )
        if line is None:
            code = self._proc.poll()
            self.close()
            raise WorkerError(f"O motor terminou inesperadamente (código {code}).")
        try:
            reply = json.loads(line)
        except json.JSONDecodeError as exc:
            raise WorkerError(f"Resposta inválida do motor: {line[:200]}") from exc
        if not reply.get("ok"):
            raise WorkerError(str(reply.get("error") or "erro desconhecido no motor"))
        return reply

    def close(self) -> None:
        proc, self._proc = self._proc, None
        if proc is None:
            return
        try:
            if proc.poll() is None and proc.stdin is not None:
                proc.stdin.write('{"op": "quit"}\n')
                proc.stdin.flush()
        except Exception:
            pass
        try:
            proc.wait(timeout=5)
        except Exception:
            proc.kill()
        for stream in (proc.stdin, proc.stdout, proc.stderr):
            try:
                if stream:
                    stream.close()
            except Exception:
                pass
