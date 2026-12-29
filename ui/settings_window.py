# ui/settings_window.py
import json
import subprocess
import sys
import threading
from pathlib import Path
from tkinter import messagebox
import customtkinter as ctk

from config.settings import (
    PROJECT_ROOT, DEFAULT_OLLAMA_MODEL, PAUSE_DEFAULTS, VOICE_BANK_AUTO_INDEX,
    GEMINI_MODEL_DEFAULT, AI_KEY_SETTINGS, AUDITORIA_MOTOR_DEFAULT,
    LLM_BACKEND_DEFAULT, BASALT_BASE_URL, BASALT_INSTALL_DIR,
    BASALT_CONFIG_FILE, BASALT_MODEL_DEFAULT, BASALT_AUTO_START,
)
from core.subprocess_utils import no_window_kwargs
from core.pauses import PAUSE_KEYS, PAUSE_LABELS
from core.model_profiles import (
    PROFILE_KEYS, profile_for, remember_profile,
)

# Caminho absoluto: antes era relativo ao CWD, pelo que abrir a app a partir
# de outro diretório criava/ignorava config/user_settings.json no sítio errado.
SETTINGS_FILE = PROJECT_ROOT / "config" / "user_settings.json"
# Defaults afinados para o Gemma 3 27B (denso): blocos de 8000 caracteres
# cabem em num_ctx=16384 (medido: 17,5 GB, 100% VRAM numa RTX 3090) e os
# timeouts dão folga à geração de JSON longo neste modelo.
DEFAULT_SETTINGS = {
    "max_block_size": 8000,
    # Excerto enviado ao modelo por chamada da Fase 1 (descoberta de
    # personagens). Baixar aumenta o foco por bloco; subir dá mais contexto.
    "phase1_chunk_size": 12000,
    "ollama_timeout_small": 180,
    "ollama_timeout_medium": 480,
    "ollama_timeout_large": 900,
    "ollama_warmup_timeout": 300,
    "ollama_temperature": 0.1,
    "ollama_num_predict": 8192,
    "ollama_num_ctx": 16384,
    "ollama_batch_size": 1,
    # Cache incremental: dias sem uso antes de ser removido (0 = sem limite)
    # e quota total em MB (0 = sem limite).
    "cache_max_age_days": 30,
    "cache_max_size_mb": 2048,
    # Intervalo (segundos) do flush periódico do LRU em background.
    # 0 desativa o flush periódico; o flush final da análise mantém-se.
    "cache_lru_flush_interval": 30,
    "tts_pace_default": 1.0,
    "tts_max_retries": 3,
    # Reindexar o catálogo de vozes no arranque quando o `indice.json` estiver
    # atrasado (o mesmo que `tools/banco_vozes.py --indexar`). Desligado, o
    # arranque só avisa que o índice precisa de ser refeito.
    "voice_bank_auto_index": VOICE_BANK_AUTO_INDEX,
    # Nivelamento de volume das vozes (tts/loudness.py). O alvo é guardado em
    # LUFS; o controlo da GUI usa o dobro do valor (passos de 0,5 LUFS).
    "tts_loudness_enabled": True,
    "tts_loudness_target_lufs": -18.0,
    "ollama_model": DEFAULT_OLLAMA_MODEL,
    # Motor de análise local: "ollama" (por omissão) ou "basalt" (servidor
    # local compatível com a API OpenAI; ver core/llm_backend.py).
    "llm_backend": LLM_BACKEND_DEFAULT,
    "basalt_base_url": BASALT_BASE_URL,
    # Vazio = automático: usa o único `.basalt` da pasta models/ do Basalt.
    "basalt_model": "",
    "basalt_install_dir": BASALT_INSTALL_DIR,
    "basalt_config": BASALT_CONFIG_FILE,
    "basalt_auto_start": BASALT_AUTO_START,
    "basalt_api_key": "",
    "auto_revise": True,
    # ─── Auditoria da análise com a API Gemini (checklist de utilização) ────
    # Ligado, os botões «Auditar análise» e «Corrigir falas» usam o Gemini em
    # vez do método antigo (Ollama local). A chave também pode vir da
    # variável de ambiente GEMINI_API_KEY.
    "usar_gemini_auditoria": False,
    "gemini_auditar_todas": True,
    "gemini_model": GEMINI_MODEL_DEFAULT,
    "gemini_api_key": "",
    # Motor alternativo: o Gemini continua a ser o principal; o Cloudflare
    # Workers AI (GLM-4.7-Flash) e o OpenRouter (GLM-5.3:free) entram como
    # alternativa com o mesmo checklist e janela de cena (core/cloud_audit.py).
    "motor_auditoria": AUDITORIA_MOTOR_DEFAULT,   # auto | gemini | cloudflare | openrouter
    "cloudflare_account_id": "",
    "cloudflare_api_token": "",
    "openrouter_api_key": "",
    # Fase 3 da atribuição de falas: cada fala é decidida com uma janela
    # local do livro (±N parágrafos), em vez do livro todo como contexto.
    "context_attribution": True,
    "context_paragraphs": 50,
    "test_mode": False,         # <-- NOVO
    "tts_engine": "qwen3",      # qwen3 | kokoro | xtts | voxcpm
    # Pausas explícitas (ms) por tipo de fronteira/cena — core/pauses.py
    "pauses": dict(PAUSE_DEFAULTS),
}

# Limites dos sliders de pausa: (mínimo, máximo, passo) em ms.
PAUSE_RANGES = {
    "turn": (0, 1500, 25),
    "tag": (0, 1200, 20),
    "paragraph": (0, 3000, 25),
    "line": (0, 1000, 20),
    "scene": (0, 5000, 50),
    "title": (0, 5000, 50),
    "chapter": (0, 10000, 100),
}


def load_settings(model_name=None):
    """Carrega as definições; com `model_name`, aplica o perfil desse modelo.

    As chaves planas guardam o último modelo usado (compatibilidade). Os
    perfis ficam em `model_profiles`; na primeira execução após esta versão,
    o que está nas chaves planas passa a ser o perfil do modelo configurado
    (migração) — sem alterar valores de quem já tinha a app afinada.
    """
    if SETTINGS_FILE.exists():
        try:
            with open(SETTINGS_FILE, 'r', encoding='utf-8') as f:
                data = json.load(f)
        except Exception:
            data = {}
    else:
        data = {}

    if not isinstance(data, dict):
        data = {}

    for k, v in DEFAULT_SETTINGS.items():
        data.setdefault(k, v)

    profiles = data.setdefault("model_profiles", {})
    if not isinstance(profiles, dict):
        profiles = data["model_profiles"] = {}

    configured = data.get("ollama_model") or DEFAULT_OLLAMA_MODEL
    if configured not in profiles:
        profiles[configured] = {
            k: data[k] for k in PROFILE_KEYS if k in data
        }

    if model_name:
        data.update(profile_for(data, model_name))
        # A janela de definições abre no modelo que está selecionado na app,
        # não no último modelo cujo perfil foi guardado.
        data["ollama_model"] = model_name

    return data


def save_settings(settings):
    SETTINGS_FILE.parent.mkdir(exist_ok=True)
    with open(SETTINGS_FILE, 'w', encoding='utf-8') as f:
        json.dump(settings, f, indent=2, ensure_ascii=False)


class SettingsWindow(ctk.CTkToplevel):
    def __init__(self, parent, current_settings, callback_on_save):
        super().__init__(parent)
        self.title("Definições do Sistema")
        self.geometry("520x720")  # Aumentado para caber mais um checkbox
        self.resizable(False, False)
        self.callback = callback_on_save
        self.settings = current_settings.copy()
        # Fator de escala de cada slider (ver _add_slider/_save): sem isto, um
        # slider com passos de 0,5 (ex.: alvo em LUFS) era guardado a dobrar.
        self._slider_divide = {}
        self._xtts_process = None
        self._xtts_last_output = ""

        # ─── TORNAR JANELA MODAL E À FRENTE ──────────────────────
        self.transient(parent)
        self.grab_set()
        self.focus_force()
        self.attributes('-topmost', True)

        # ─── CONSTRUIR UI ──────────────────────────────────────────
        self._build_ui()

        # ─── QUANDO FECHAR, LIBERTA O GRAB ──────────────────────
        self.protocol("WM_DELETE_WINDOW", self._on_close)

    def _build_ui(self):
        main_frame = ctk.CTkScrollableFrame(self, width=480, height=660)
        main_frame.pack(fill="both", expand=True, padx=15, pady=15)

        ctk.CTkLabel(main_frame, text="Ajustes Fino da Análise",
                     font=("Roboto", 16, "bold")).pack(pady=(0, 15))

        # ─── Motor de análise (Ollama ou Basalt) ────────────────
        self._add_analysis_backend(main_frame)

        # ─── Modelo Ollama ──────────────────────────────────────
        self._add_model_selector(main_frame)

        # ─── Motor TTS (a análise usa o motor local escolhido) ────────
        self._add_engine_selector(main_frame)

        # ─── Bloco ──────────────────────────────────────────────
        self._add_slider(main_frame, "Tamanho máximo do bloco (caracteres):",
                         "max_block_size", 500, 8000, 500)
        self._add_slider(main_frame, "Excerto da Fase 1 (caracteres):",
                         "phase1_chunk_size", 6000, 20000, 1000)

        # ─── Timeouts ───────────────────────────────────────────
        self._add_slider(main_frame, "Timeout pequeno (segundos):",
                         "ollama_timeout_small", 30, 300, 10)
        self._add_slider(main_frame, "Timeout médio (segundos):",
                         "ollama_timeout_medium", 60, 600, 30)
        self._add_slider(main_frame, "Timeout grande (segundos):",
                         "ollama_timeout_large", 120, 1200, 60)
        self._add_slider(main_frame, "Timeout warmup (segundos):",
                         "ollama_warmup_timeout", 30, 300, 10)

        # ─── Ollama ─────────────────────────────────────────────
        self._add_slider(main_frame, "Temperatura (0.01–0.5):",
                         "ollama_temperature", 1, 50, 1, scale_divide=100)
        self._add_slider(main_frame, "Tokens máximos (num_predict):",
                         "ollama_num_predict", 512, 8192, 256)
        self._add_slider(main_frame, "Contexto do modelo (num_ctx):",
                         "ollama_num_ctx", 4096, 16384, 2048)
        self._add_slider(main_frame, "Batch size (pedidos paralelos):",
                         "ollama_batch_size", 1, 10, 1)
        self._add_slider(main_frame, "Retenção do cache incremental (dias; 0 = sem limite):",
                         "cache_max_age_days", 0, 365, 5)
        self._add_slider(main_frame, "Quota do cache incremental (MB; 0 = sem limite):",
                         "cache_max_size_mb", 0, 10240, 256)
        self._add_slider(main_frame, "Flush periódico do LRU (segundos; 0 = desativar o periódico):",
                         "cache_lru_flush_interval", 0, 300, 5)

        # ─── TTS ────────────────────────────────────────────────
        self._add_slider(main_frame, "Pace padrão TTS:",
                         "tts_pace_default", 50, 150, 5, scale_divide=100)
        self._add_slider(main_frame, "Máximo de tentativas TTS:",
                         "tts_max_retries", 1, 5, 1)

        # ─── Nivelamento das vozes ───────────────────────────────
        self._add_checkbox(main_frame, "Nivelar o volume das vozes (EBU R128)",
                           "tts_loudness_enabled")
        self._add_slider(main_frame, "Nivelar vozes — alvo (LUFS):",
                         "tts_loudness_target_lufs", -48, -24, 1,
                         scale_divide=2)
        ctk.CTkLabel(
            main_frame,
            text=("Cada segmento passa a ter a mesma loudness (ganho constante, "
                  "sem compressor): as vozes deixam de sair umas mais baixas do "
                  "que outras. Audiolivros ficam entre -23 e -18 LUFS. O áudio "
                  "já gerado pode ser nivelado sem regenerar "
                  "(tools/nivelar_volume.py)."),
            font=("Roboto", 10), wraplength=430, justify="left",
        ).pack(anchor="w", padx=5, pady=(0, 6))

        # ─── Pausas por tipo de cena ─────────────────────────────
        self._add_pause_section(main_frame)

        # ─── Banco de vozes ──────────────────────────────────────
        self._add_checkbox(main_frame, "Reindexar o banco de vozes no arranque",
                           "voice_bank_auto_index")
        ctk.CTkLabel(
            main_frame,
            text=("Quando o catálogo muda (voz nova, alterada ou apagada), o "
                  "índice é refeito em segundo plano ao abrir a app. Desligado, "
                  "o arranque apenas avisa e mostra o comando "
                  "`python tools/banco_vozes.py --indexar`."),
            font=("Roboto", 10), wraplength=430, justify="left",
        ).pack(anchor="w", padx=5, pady=(0, 6))

        # ─── Opções avançadas ────────────────────────────────────
        self._add_checkbox(main_frame, "Revisão automática de falas (modelo local)",
                           "auto_revise")
        self._add_checkbox(main_frame, "Modo de teste (apenas 3 capítulos ou 30k caracteres)",
                           "test_mode")   # <-- NOVO CHECKBOX

        # ─── Auditoria da análise com Gemini ─────────────────────
        ctk.CTkLabel(main_frame, text="Auditoria da análise (API ou motor local)",
                     font=("Roboto", 13, "bold")).pack(anchor="w", pady=(14, 2))
        self._add_checkbox(
            main_frame,
            "Usar API Gemini para auditar e corrigir vozes (em vez do motor local)",
            "usar_gemini_auditoria",
        )
        self._add_checkbox(
            main_frame,
            "Auditar todas as falas (não só as que estão no narrador)",
            "gemini_auditar_todas",
        )
        self._add_entry(
            main_frame,
            "Chave da API Gemini (ou GEMINI_API_KEY no ambiente):",
            "gemini_api_key", show="*",
        )
        self._add_entry(main_frame, "Modelo Gemini:", "gemini_model")
        ctk.CTkLabel(
            main_frame, text="Motor da auditoria:", font=("Roboto", 11),
        ).pack(anchor="w", padx=5, pady=(4, 0))
        self._motor_ai_by_label = {
            "Automático (Gemini → Cloudflare → OpenRouter)": "auto",
            "Só Gemini": "gemini",
            "Cloudflare Workers AI (GLM-4.7-Flash)": "cloudflare",
            "OpenRouter (GLM-5.3:free)": "openrouter",
        }
        motor_atual = self.settings.get("motor_auditoria", AUDITORIA_MOTOR_DEFAULT)
        motor_label = next(
            (lbl for lbl, key in self._motor_ai_by_label.items() if key == motor_atual),
            "Automático (Gemini → Cloudflare → OpenRouter)",
        )
        self.motor_ai_var = ctk.StringVar(value=motor_label)
        ctk.CTkComboBox(
            main_frame, values=list(self._motor_ai_by_label.keys()),
            variable=self.motor_ai_var, width=430, font=("Roboto", 11),
        ).pack(anchor="w", padx=5, pady=2)
        self._add_entry(
            main_frame,
            "Cloudflare Account ID (ou CLOUDFLARE_ACCOUNT_ID):",
            "cloudflare_account_id",
        )
        self._add_entry(
            main_frame,
            "Cloudflare API token (Workers AI; ou CLOUDFLARE_API_TOKEN):",
            "cloudflare_api_token", show="*",
        )
        self._add_entry(
            main_frame,
            "Chave da API OpenRouter (ou OPENROUTER_API_KEY):",
            "openrouter_api_key", show="*",
        )
        ctk.CTkLabel(
            main_frame,
            text=("Com o checklist ligado, «🔎 Auditar análise» e «🛠️ Corrigir "
                  "falas» usam o motor escolhido: «Automático» tenta o Gemini e, "
                  "se falhar, o Cloudflare Workers AI (GLM-4.7-Flash, grátis até "
                  "10.000 neurons/dia) e depois o OpenRouter (GLM-5.3:free, 50 "
                  "pedidos/dia). O checklist e a janela de cena são os mesmos em "
                  "todos os motores. Com o Gemini desligado, «Auditar análise» e "
                  "«Corrigir falas» usam o motor local escolhido em «Motor de "
                  "análise» (Ollama ou Basalt). Só o texto das falas e dos "
                  "segmentos vizinhos é enviado para a API; as chaves ficam "
                  "apenas neste ficheiro local."),
            font=("Roboto", 10), wraplength=430, justify="left",
        ).pack(anchor="w", padx=5, pady=(0, 6))
        backend = str(
            self.settings.get("llm_backend", LLM_BACKEND_DEFAULT) or ""
        ).strip().lower()
        if backend == "basalt":
            ctk.CTkLabel(
                main_frame,
                text=("⚠️ Basalt ativo: se o modelo não tiver memória para "
                      "carregar (por exemplo, com o Qwen3 TTS carregado), o "
                      "Basalt devolve «RAM ran out loading» e a "
                      "auditoria/correção falha sem correções. Liberta memória "
                      "ou arranca o Basalt com --mmap-experts ou "
                      "--resident-experts."),
                font=("Roboto", 10), wraplength=430, justify="left",
                text_color="#e0a800",
            ).pack(anchor="w", padx=5, pady=(0, 6))

        # ─── Botões ─────────────────────────────────────────────
        btn_frame = ctk.CTkFrame(main_frame)
        btn_frame.pack(pady=20)

        ctk.CTkButton(btn_frame, text="Guardar e Fechar",
                      command=self._save, fg_color="#2980b9").pack(side="left", padx=10)
        ctk.CTkButton(btn_frame, text="Cancelar",
                      command=self._on_close, fg_color="#7f8c8d").pack(side="left", padx=10)

    def _add_engine_selector(self, parent):
        """Escolhe quem sintetiza; a interpretação continua no Ollama."""
        from tts.engines import ENGINE_IDS, ENGINE_LABELS

        frame = ctk.CTkFrame(parent)
        frame.pack(fill="x", pady=8)
        ctk.CTkLabel(frame, text="Motor TTS:", font=("Roboto", 11)).pack(anchor="w")

        self._engine_by_label = {ENGINE_LABELS[e][0]: e for e in ENGINE_IDS}
        self._label_by_engine = {e: ENGINE_LABELS[e][0] for e in ENGINE_IDS}
        current = self.settings.get("tts_engine", "qwen3")
        self.engine_var = ctk.StringVar(
            value=self._label_by_engine.get(current, self._label_by_engine["qwen3"])
        )
        combo = ctk.CTkComboBox(
            frame,
            values=list(self._engine_by_label),
            variable=self.engine_var,
            width=300,
            font=("Roboto", 11),
        )
        combo.pack(anchor="w", padx=5, pady=5)
        ctk.CTkLabel(
            frame,
            text=("A análise (personagens/emoção) usa o motor local escolhido "
                  "(Ollama ou Basalt); o motor TTS só lê o texto. Kokoro não "
                  "tem voz PT-PT nativa; "
                  "o XTTS e o VoxCPM2 clonam as âncoras/vozes do banco "
                  "(ver README_MOTORES_TTS.md)."),
            font=("Roboto", 10), wraplength=430, justify="left",
        ).pack(anchor="w", padx=5)

        self.xtts_status = ctk.CTkLabel(
            frame, text="", font=("Roboto", 10), wraplength=430, justify="left"
        )
        self.xtts_status.pack(anchor="w", padx=5)
        self.xtts_button = ctk.CTkButton(
            frame, text="", command=self._download_xtts_model, width=240
        )
        self.xtts_button.pack(anchor="w", padx=5, pady=(4, 2))
        ctk.CTkLabel(
            frame,
            text=("O modelo XTTS-v2 (~2,1 GB) não vai no instalador; "
                  "descarrega-o aqui quando precisares. O download retoma "
                  "se for interrompido."),
            font=("Roboto", 10), wraplength=430, justify="left",
        ).pack(anchor="w", padx=5)
        self._refresh_xtts_status()

    def _refresh_xtts_status(self):
        from tts.download_xtts import is_complete

        if self._xtts_process is not None:
            self.xtts_status.configure(text="A descarregar o modelo XTTS-v2…")
            self.xtts_button.configure(state="disabled", text="A descarregar...")
            return
        if is_complete():
            self.xtts_status.configure(text="Modelo XTTS-v2 instalado.")
            self.xtts_button.configure(state="disabled", text="Modelo XTTS-v2 já instalado")
        else:
            self.xtts_status.configure(text="Modelo XTTS-v2 em falta (~2,1 GB).")
            self.xtts_button.configure(state="normal", text="Descarregar modelo XTTS-v2")

    def _download_xtts_model(self):
        if self._xtts_process is not None:
            return
        script = PROJECT_ROOT / "tts" / "download_xtts.py"
        if not script.is_file():
            self.xtts_status.configure(text=f"Script não encontrado: {script}")
            return
        exe = Path(sys.executable)
        if exe.name.lower() == "pythonw.exe":
            exe = exe.with_name("python.exe")
        try:
            self._xtts_process = subprocess.Popen(
                [str(exe), "-u", str(script)],
                cwd=str(PROJECT_ROOT),
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
                **no_window_kwargs(),
            )
        except OSError as exc:
            self.xtts_status.configure(text=f"Não foi possível iniciar: {exc}")
            return
        self._xtts_last_output = ""
        self.xtts_status.configure(text="A descarregar o modelo XTTS-v2…")
        self.xtts_button.configure(state="disabled", text="A descarregar...")
        threading.Thread(target=self._watch_xtts_download, daemon=True).start()

    def _watch_xtts_download(self):
        proc = self._xtts_process
        if proc is None or proc.stdout is None:
            return
        for line in proc.stdout:
            text = line.strip()
            if text:
                self._xtts_last_output = text
                self.after(0, lambda t=text: self.xtts_status.configure(text=t[-260:]))
        proc.wait()
        self.after(0, self._xtts_download_finished)

    def _xtts_download_finished(self):
        self._xtts_process = None
        from tts.download_xtts import is_complete

        if not is_complete():
            detail = self._xtts_last_output or "sem detalhes"
            self.xtts_status.configure(text=("Download incompleto. " + detail)[-260:])
        self._refresh_xtts_status()

    def _add_analysis_backend(self, parent):
        """Escolha do motor de análise: Ollama (por omissão) ou Basalt."""
        from core import llm_backend as lb

        frame = ctk.CTkFrame(parent)
        frame.pack(fill="x", pady=8)
        ctk.CTkLabel(frame, text="Motor de análise (LLM local):",
                     font=("Roboto", 11)).pack(anchor="w")
        self._backend_by_label = {"Ollama": "ollama", "Basalt": "basalt"}
        self._label_by_backend = {v: k for k, v in self._backend_by_label.items()}
        current = lb.normalize_backend(
            self.settings.get("llm_backend", LLM_BACKEND_DEFAULT)
        )
        self.backend_var = ctk.StringVar(value=self._label_by_backend[current])
        ctk.CTkComboBox(
            frame, values=list(self._backend_by_label),
            variable=self.backend_var, width=300, font=("Roboto", 11),
        ).pack(anchor="w", padx=5, pady=5)
        ctk.CTkLabel(
            frame,
            text=("O Ollama usa a API local (/api/generate); o Basalt "
                  "(github.com/dunkman/Basalt-Ampere) usa a API OpenAI "
                  "(/v1/chat/completions) do servidor instalado. O motor "
                  "escolhido faz a análise, a revisão de falas, a "
                  "atribuição contextual e a análise de sons. Modelo "
                  "Basalt vazio = automático (o 1.º que o servidor "
                  "listar). Indica a pasta do Basalt (a que contém "
                  "bin/basalt.exe): não há pasta por omissão."),
            font=("Roboto", 10), wraplength=430, justify="left",
        ).pack(anchor="w", padx=5)
        self._add_entry(frame, "Endereço do Basalt:", "basalt_base_url")
        self._add_entry(frame, "Modelo Basalt (alias; vazio = automático):",
                        "basalt_model")
        self._add_entry(frame, "Pasta do Basalt (bin/basalt.exe):",
                        "basalt_install_dir")
        self._add_entry(frame, "Config do Basalt (relativo à pasta):",
                        "basalt_config")
        self._add_entry(frame, "Chave API do Basalt (opcional):",
                        "basalt_api_key", show="*")
        self._add_checkbox(frame, "Arrancar o Basalt se não estiver a correr",
                           "basalt_auto_start")

    def _add_model_selector(self, parent):
        from core import llm_backend as lb
        try:
            models = lb.list_ollama_models("http://localhost:11434")
        except Exception:  # noqa: BLE001 — Ollama em baixo: fica o default
            models = []
        if not models:
            models = [DEFAULT_OLLAMA_MODEL]

        frame = ctk.CTkFrame(parent)
        frame.pack(fill="x", pady=8)

        ctk.CTkLabel(frame, text="Modelo Ollama:", font=("Roboto", 11)).pack(anchor="w")

        current_model = self.settings.get("ollama_model", models[0] if models else DEFAULT_OLLAMA_MODEL)
        if current_model not in models:
            current_model = models[0] if models else DEFAULT_OLLAMA_MODEL

        self._current_model = current_model
        self.model_var = ctk.StringVar(value=current_model)
        self.model_combobox = ctk.CTkComboBox(
            frame,
            values=models,
            variable=self.model_var,
            width=300,
            font=("Roboto", 11),
            command=self._on_model_changed,
        )
        self.model_combobox.pack(anchor="w", padx=5, pady=5)
        ctk.CTkLabel(
            frame,
            text=("Cada modelo guarda o seu próprio bloco, contexto, tokens, "
                  "temperatura e timeouts. Trocar aqui carrega o perfil desse "
                  "modelo; os outros ficam como estão."),
            font=("Roboto", 10), wraplength=430, justify="left",
        ).pack(anchor="w", padx=5)

    # ── perfis por modelo ─────────────────────────────────────────────────
    def _profile_values_from_form(self):
        """Lê os valores atuais dos controlos que pertencem ao perfil."""
        values = {}
        for key in PROFILE_KEYS:
            slider = getattr(self, f"_slider_{key}", None)
            if slider is None:
                continue
            raw = slider.get()
            values[key] = raw / 100.0 if key == "ollama_temperature" else int(raw)
        return values

    def _remember_current_profile(self):
        model = getattr(self, "_current_model", "")
        if model:
            remember_profile(self.settings, model, self._profile_values_from_form())

    def _on_model_changed(self, new_model):
        if not new_model or new_model == getattr(self, "_current_model", None):
            return
        self._remember_current_profile()
        self._current_model = new_model
        if hasattr(self, "model_var") and self.model_var.get() != new_model:
            self.model_var.set(new_model)

        values = profile_for(self.settings, new_model)
        for key in PROFILE_KEYS:
            slider = getattr(self, f"_slider_{key}", None)
            if slider is None:
                continue
            value = values[key]
            if key == "ollama_temperature":
                slider.set(float(value) * 100.0)
                getattr(self, f"_label_{key}").configure(text=f"{float(value):.2f}")
            else:
                slider.set(value)
                getattr(self, f"_label_{key}").configure(text=str(int(value)))
            self.settings[key] = value

    def _add_slider(self, parent, label_text, key, from_, to_, step, scale_divide=1):
        frame = ctk.CTkFrame(parent)
        frame.pack(fill="x", pady=5)

        label = ctk.CTkLabel(frame, text=label_text, font=("Roboto", 11))
        label.pack(anchor="w")

        value = self.settings.get(key, DEFAULT_SETTINGS[key])
        display_value = value * scale_divide if scale_divide != 1 else value

        if "temperature" in key:
            number_of_steps = 49
        else:
            number_of_steps = None

        slider = ctk.CTkSlider(
            frame,
            from_=from_,
            to=to_,
            number_of_steps=number_of_steps,
            command=lambda v, k=key, d=scale_divide: self._update_label(k, v, d)
        )
        slider.set(display_value)
        slider.pack(fill="x", padx=5)

        if "temperature" in key:
            initial_text = f"{display_value / scale_divide:.2f}" if scale_divide != 1 else str(display_value)
        else:
            initial_text = str(display_value) if scale_divide == 1 else f"{display_value / scale_divide:.2f}"

        val_label = ctk.CTkLabel(frame, text=initial_text, width=60)
        val_label.pack(anchor="e")

        setattr(self, f"_slider_{key}", slider)
        setattr(self, f"_label_{key}", val_label)
        self._slider_divide[key] = scale_divide
        self.settings[key] = value

    def _add_pause_section(self, parent):
        """Sliders das pausas explícitas entre segmentos (em ms)."""
        self._pause_sliders = {}
        self._pause_labels = {}
        pauses = self.settings.get("pauses")
        if not isinstance(pauses, dict):
            pauses = dict(PAUSE_DEFAULTS)
            self.settings["pauses"] = pauses

        header = ctk.CTkFrame(parent)
        header.pack(fill="x", pady=(14, 2))
        ctk.CTkLabel(header, text="Pausas por tipo de cena (ms)",
                     font=("Roboto", 13, "bold")).pack(anchor="w")
        ctk.CTkLabel(
            header,
            text=("Cada segmento leva a sua pausa; estes valores substituem "
                  "as pausas antigas. 0 = sem silêncio."),
            font=("Roboto", 10), wraplength=430, justify="left",
        ).pack(anchor="w")

        for key in PAUSE_KEYS:
            lo, hi, step = PAUSE_RANGES[key]
            frame = ctk.CTkFrame(parent)
            frame.pack(fill="x", pady=4)
            ctk.CTkLabel(frame, text=PAUSE_LABELS[key],
                         font=("Roboto", 11)).pack(anchor="w")

            try:
                value = int(pauses.get(key, PAUSE_DEFAULTS[key]))
            except (TypeError, ValueError):
                value = PAUSE_DEFAULTS[key]
            value = max(lo, min(hi, value))

            slider = ctk.CTkSlider(
                frame, from_=lo, to=hi,
                number_of_steps=max(1, (hi - lo) // step),
                command=lambda v, k=key: self._update_pause_label(k, v),
            )
            slider.set(value)
            slider.pack(fill="x", padx=5)

            label = ctk.CTkLabel(frame, text=f"{value} ms", width=80)
            label.pack(anchor="e")
            self._pause_sliders[key] = slider
            self._pause_labels[key] = label

    def _update_pause_label(self, key, raw_value):
        self._pause_labels[key].configure(text=f"{int(raw_value)} ms")

    def _add_checkbox(self, parent, label_text, key):
        frame = ctk.CTkFrame(parent)
        frame.pack(fill="x", pady=5)

        var = ctk.BooleanVar(value=self.settings.get(key, DEFAULT_SETTINGS.get(key, True)))
        cb = ctk.CTkCheckBox(
            frame,
            text=label_text,
            variable=var,
            font=("Roboto", 11),
            command=lambda: self.settings.__setitem__(key, var.get())
        )
        cb.pack(anchor="w", padx=5, pady=2)
        setattr(self, f"_check_{key}", cb)

    def _add_entry(self, parent, label_text, key, show=None):
        """Campo de texto para as opções Gemini (chave e modelo)."""
        frame = ctk.CTkFrame(parent)
        frame.pack(fill="x", pady=5)
        ctk.CTkLabel(frame, text=label_text, font=("Roboto", 11)).pack(anchor="w")
        var = ctk.StringVar(
            value=str(self.settings.get(key, DEFAULT_SETTINGS.get(key, "")) or "")
        )
        kwargs = {"textvariable": var}
        if show:
            kwargs["show"] = show
        entry = ctk.CTkEntry(frame, **kwargs)
        entry.pack(fill="x", padx=5, pady=2)
        setattr(self, f"_entry_var_{key}", var)
        setattr(self, f"_entry_{key}", entry)

    def _update_label(self, key, raw_value, scale_divide):
        if "temperature" in key:
            val = raw_value / scale_divide
            display = f"{val:.2f}"
        else:
            if scale_divide == 1:
                display = str(int(raw_value))
            else:
                val = raw_value / scale_divide
                display = f"{val:.2f}"

        getattr(self, f"_label_{key}").configure(text=display)
        if "temperature" in key:
            self.settings[key] = val
        else:
            self.settings[key] = int(raw_value) if scale_divide == 1 else val

    def _save(self):
        divides = getattr(self, "_slider_divide", {})
        for key in DEFAULT_SETTINGS.keys():
            slider = getattr(self, f"_slider_{key}", None)
            if slider is not None:
                raw = slider.get()
                # O fator vem do próprio slider (temperature/pace usam 100,
                # o alvo em LUFS usa 2) em vez de adivinhar pelo nome da chave.
                divide = divides.get(key, 1)
                self.settings[key] = raw / divide if divide != 1 else int(raw)
            checkbox = getattr(self, f"_check_{key}", None)
            if checkbox is not None:
                self.settings[key] = checkbox.get()

        if hasattr(self, 'model_var'):
            self._current_model = self.model_var.get()
        self._remember_current_profile()
        if hasattr(self, 'model_var'):
            self.settings["ollama_model"] = self.model_var.get()
        if hasattr(self, "backend_var"):
            self.settings["llm_backend"] = self._backend_by_label.get(
                self.backend_var.get(),
                self.settings.get("llm_backend", LLM_BACKEND_DEFAULT),
            )
        for key in ("basalt_base_url", "basalt_model", "basalt_install_dir",
                    "basalt_config", "basalt_api_key"):
            var = getattr(self, f"_entry_var_{key}", None)
            if var is not None:
                self.settings[key] = var.get().strip()
        if hasattr(self, 'engine_var'):
            self.settings["tts_engine"] = self._engine_by_label.get(
                self.engine_var.get(), self.settings.get("tts_engine", "qwen3")
            )

        # ─── PAUSAS ──────────────────────────────────────────────
        if getattr(self, "_pause_sliders", None):
            pauses = dict(self.settings.get("pauses") or {})
            for key, slider in self._pause_sliders.items():
                pauses[key] = int(slider.get())
            self.settings["pauses"] = pauses

        # ─── AUDITORIA COM IA (motor, Gemini, Cloudflare, OpenRouter) ──
        if hasattr(self, "motor_ai_var"):
            self.settings["motor_auditoria"] = self._motor_ai_by_label.get(
                self.motor_ai_var.get(), AUDITORIA_MOTOR_DEFAULT
            )
        had_keys = any(
            str(self.settings.get(key) or "").strip() for key in AI_KEY_SETTINGS
        )
        for key in (
            "gemini_api_key", "gemini_model", "cloudflare_account_id",
            "cloudflare_api_token", "openrouter_api_key",
        ):
            var = getattr(self, f"_entry_var_{key}", None)
            if var is not None:
                self.settings[key] = var.get().strip()
        # Quem acabou de pôr uma chave (Gemini, Cloudflare ou OpenRouter) quer
        # usar a auditoria com IA: liga o checklist se ainda estava desligado
        # (quem quiser o Ollama desliga-o depois).
        if (not had_keys
                and any(str(self.settings.get(key) or "").strip() for key in AI_KEY_SETTINGS)
                and not self.settings.get("usar_gemini_auditoria")):
            self.settings["usar_gemini_auditoria"] = True

        from core import llm_backend as lb
        if lb.basalt_install_dir_missing(self.settings):
            messagebox.showwarning(
                "Basalt sem pasta", lb.basalt_missing_install_message(),
                parent=self,
            )
            return

        save_settings(self.settings)
        if self.callback:
            self.callback(self.settings)
        self._on_close()

    def _on_close(self):
        self.grab_release()
        self.attributes('-topmost', False)
        self.destroy()