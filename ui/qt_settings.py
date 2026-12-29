# ui/qt_settings.py
# ─── Diálogo de definições da GUI Qt ─────────────────────────────────────────
# Mesmas chaves de config/user_settings.json que a janela Tk (settings_window),
# para que as duas GUIs partilhem exatamente as mesmas definições.

from __future__ import annotations

import sys
from pathlib import Path

from PyQt6.QtCore import Qt, QProcess
from PyQt6.QtWidgets import (
    QDialog, QVBoxLayout, QHBoxLayout, QLabel, QComboBox, QSlider, QCheckBox,
    QPushButton, QScrollArea, QWidget, QFrame, QMessageBox, QLineEdit,
)

from config.settings import (
    DEFAULT_OLLAMA_MODEL, PROJECT_ROOT, AI_KEY_SETTINGS, AUDITORIA_MOTOR_DEFAULT,
    LLM_BACKEND_DEFAULT, BASALT_BASE_URL, BASALT_INSTALL_DIR,
    BASALT_CONFIG_FILE, BASALT_MODEL_DEFAULT,
)
from core.pauses import PAUSE_KEYS, PAUSE_LABELS
from tts.engines import ENGINE_IDS, ENGINE_LABELS
from ui.settings_window import (
    DEFAULT_SETTINGS, PAUSE_RANGES, load_settings, save_settings,
)
from core.model_profiles import PROFILE_KEYS, profile_for, remember_profile


class QtSettingsDialog(QDialog):
    """Definições finas da análise, dos motores e das pausas."""

    def __init__(self, parent, settings: dict):
        super().__init__(parent)
        self.setWindowTitle("Definições do Sistema")
        self.setModal(True)
        self.resize(580, 780)

        self.settings = dict(settings)
        self._sliders: dict[str, tuple[QSlider, int, int]] = {}
        self._slider_labels: dict[str, QLabel] = {}
        self._checks: dict[str, QCheckBox] = {}
        self._entries: dict[str, QLineEdit] = {}
        self._pause_sliders: dict[str, QSlider] = {}
        self._pause_labels: dict[str, QLabel] = {}
        self._xtts_process: QProcess | None = None
        self._xtts_last_output = ""

        self._build_ui()

    # ── construção ────────────────────────────────────────────────────────
    def _build_ui(self):
        outer = QVBoxLayout(self)
        outer.setContentsMargins(12, 12, 12, 12)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        outer.addWidget(scroll, 1)

        body = QWidget()
        form = QVBoxLayout(body)
        form.setContentsMargins(4, 4, 4, 4)
        form.setSpacing(4)
        scroll.setWidget(body)

        title = QLabel("Ajustes Fino da Análise")
        title.setStyleSheet("font-size:16px;font-weight:600;color:#e8e8f2;")
        form.addWidget(title)

        self._add_analysis_backend(form)
        self._add_model_selector(form)
        self._add_engine_selector(form)

        self._add_slider(form, "Tamanho máximo do bloco (caracteres):",
                         "max_block_size", 500, 8000, 500)
        self._add_slider(form, "Excerto da Fase 1 (caracteres):",
                         "phase1_chunk_size", 6000, 20000, 1000)
        self._add_slider(form, "Timeout pequeno (segundos):",
                         "ollama_timeout_small", 30, 300, 10)
        self._add_slider(form, "Timeout médio (segundos):",
                         "ollama_timeout_medium", 60, 600, 30)
        self._add_slider(form, "Timeout grande (segundos):",
                         "ollama_timeout_large", 120, 1200, 60)
        self._add_slider(form, "Timeout warmup (segundos):",
                         "ollama_warmup_timeout", 30, 300, 10)

        self._add_slider(form, "Temperatura (0.01–0.50):",
                         "ollama_temperature", 1, 50, 1, divide=100)
        self._add_slider(form, "Tokens máximos (num_predict):",
                         "ollama_num_predict", 512, 8192, 256)
        self._add_slider(form, "Contexto do modelo (num_ctx):",
                         "ollama_num_ctx", 4096, 16384, 2048)
        self._add_slider(form, "Batch size (pedidos paralelos):",
                         "ollama_batch_size", 1, 10, 1)
        self._add_slider(form, "Retenção do cache incremental (dias; 0 = sem limite):",
                         "cache_max_age_days", 0, 365, 5)
        self._add_slider(form, "Quota do cache incremental (MB; 0 = sem limite):",
                         "cache_max_size_mb", 0, 10240, 256)
        self._add_slider(form, "Flush periódico do LRU (segundos; 0 = desativar o periódico):",
                         "cache_lru_flush_interval", 0, 300, 5)

        self._add_slider(form, "Pace padrão TTS:",
                         "tts_pace_default", 50, 150, 5, divide=100)
        self._add_slider(form, "Máximo de tentativas TTS:",
                         "tts_max_retries", 1, 5, 1)

        self._add_checkbox(form, "Nivelar o volume das vozes (EBU R128)",
                           "tts_loudness_enabled")
        self._add_slider(form, "Nivelar vozes — alvo (LUFS):",
                         "tts_loudness_target_lufs", -48, -24, 1, divide=2)
        loudness_note = QLabel(
            "Cada segmento passa a ter a mesma loudness (ganho constante, sem "
            "compressor): as vozes deixam de sair umas mais baixas do que "
            "outras. Audiolivros ficam entre -23 e -18 LUFS. O áudio já gerado "
            "pode ser nivelado sem regenerar (tools/nivelar_volume.py)."
        )
        loudness_note.setWordWrap(True)
        loudness_note.setStyleSheet("color:#9a9ab5;font-size:11px;")
        form.addWidget(loudness_note)

        self._add_pause_section(form)

        self._add_checkbox(form, "Reindexar o banco de vozes no arranque",
                           "voice_bank_auto_index")
        vozes_note = QLabel(
            "Quando o catálogo muda (voz nova, alterada ou apagada), o índice é "
            "refeito em segundo plano ao abrir a app. Desligado, o arranque "
            "apenas avisa e mostra o comando "
            "`python tools/banco_vozes.py --indexar`."
        )
        vozes_note.setWordWrap(True)
        vozes_note.setStyleSheet("color:#9a9ab5;font-size:11px;")
        form.addWidget(vozes_note)

        self._add_checkbox(form, "Revisão automática de falas (modelo local)", "auto_revise")
        self._add_checkbox(form, "Modo de teste (apenas 3 capítulos ou 30k caracteres)", "test_mode")

        gemini_header = QLabel("Auditoria da análise (API ou motor local)")
        gemini_header.setStyleSheet("font-size:13px;font-weight:600;margin-top:10px;")
        form.addWidget(gemini_header)
        self._add_checkbox(
            form,
            "Usar API Gemini para auditar e corrigir vozes (em vez do motor local)",
            "usar_gemini_auditoria",
        )
        self._add_checkbox(
            form, "Auditar todas as falas (não só as do narrador)",
            "gemini_auditar_todas",
        )
        self._add_entry(
            form, "Chave da API Gemini (ou GEMINI_API_KEY no ambiente):",
            "gemini_api_key", password=True,
        )
        self._add_entry(form, "Modelo Gemini:", "gemini_model")
        self._ai_engine_by_label = {
            "Automático (Gemini → Cloudflare → OpenRouter)": "auto",
            "Só Gemini": "gemini",
            "Cloudflare Workers AI (GLM-4.7-Flash)": "cloudflare",
            "OpenRouter (GLM-5.3:free)": "openrouter",
        }
        motor_atual = self.settings.get("motor_auditoria", AUDITORIA_MOTOR_DEFAULT)
        motor_label = next(
            (lbl for lbl, key in self._ai_engine_by_label.items() if key == motor_atual),
            "Automático (Gemini → Cloudflare → OpenRouter)",
        )
        engine_box = QWidget()
        engine_layout = QVBoxLayout(engine_box)
        engine_layout.setContentsMargins(0, 4, 0, 4)
        engine_layout.addWidget(QLabel("Motor da auditoria:"))
        self.ai_engine_combo = QComboBox()
        self.ai_engine_combo.addItems(list(self._ai_engine_by_label.keys()))
        self.ai_engine_combo.setCurrentText(motor_label)
        engine_layout.addWidget(self.ai_engine_combo)
        form.addWidget(engine_box)
        self._add_entry(
            form, "Cloudflare Account ID (ou CLOUDFLARE_ACCOUNT_ID):",
            "cloudflare_account_id",
        )
        self._add_entry(
            form, "Cloudflare API token (Workers AI; ou CLOUDFLARE_API_TOKEN):",
            "cloudflare_api_token", password=True,
        )
        self._add_entry(
            form, "Chave da API OpenRouter (ou OPENROUTER_API_KEY):",
            "openrouter_api_key", password=True,
        )
        gemini_note = QLabel(
            "Com o checklist ligado, «Auditar análise» e «Corrigir falas» usam "
            "o motor escolhido (Automático = Gemini e, se falhar, Cloudflare "
            "Workers AI GLM-4.7-Flash e depois OpenRouter GLM-5.3:free) para "
            "propor vozes mal atribuídas, com a cena à volta e o mesmo "
            "checklist. Com o Gemini desligado, «Auditar análise» e «Corrigir "
            "falas» usam o motor local escolhido em «Motor de análise» "
            "(Ollama ou Basalt). Só o texto das falas e dos segmentos vizinhos "
            "é enviado para a API; as chaves ficam apenas em "
            "config/user_settings.json."
        )
        gemini_note.setWordWrap(True)
        gemini_note.setStyleSheet("color:#9a9ab5;font-size:11px;")
        form.addWidget(gemini_note)
        from core import llm_backend as lb
        if lb.normalize_backend(
            self.settings.get("llm_backend", LLM_BACKEND_DEFAULT)
        ) == lb.BASALT:
            basalt_warning = QLabel(
                "⚠️ Basalt ativo: se o modelo não tiver memória para carregar "
                "(por exemplo, com o Qwen3 TTS carregado), o Basalt devolve "
                "«RAM ran out loading» e a auditoria/correção falha sem "
                "correções. Liberta memória ou arranca o Basalt com "
                "--mmap-experts ou --resident-experts."
            )
            basalt_warning.setWordWrap(True)
            basalt_warning.setStyleSheet("color:#e0a800;font-size:11px;")
            form.addWidget(basalt_warning)

        form.addStretch(1)

        buttons = QHBoxLayout()
        buttons.addStretch(1)
        btn_cancel = QPushButton("Cancelar")
        btn_cancel.clicked.connect(self.reject)
        buttons.addWidget(btn_cancel)

        btn_save = QPushButton("Guardar e Fechar")
        btn_save.setObjectName("btnGenerate")
        btn_save.clicked.connect(self._save)
        buttons.addWidget(btn_save)
        outer.addLayout(buttons)

    def _add_analysis_backend(self, form):
        """Escolha do motor de análise: Ollama (por omissão) ou Basalt."""
        from core import llm_backend as lb

        box = QWidget()
        v = QVBoxLayout(box)
        v.setContentsMargins(0, 6, 0, 6)
        v.addWidget(QLabel("Motor de análise (LLM local):"))
        self.backend_combo = QComboBox()
        self._backend_by_label = {"Ollama": "ollama", "Basalt": "basalt"}
        self._label_by_backend = {k: v_ for v_, k in self._backend_by_label.items()}
        self.backend_combo.addItems(list(self._backend_by_label))
        current = lb.normalize_backend(
            self.settings.get("llm_backend", LLM_BACKEND_DEFAULT)
        )
        self.backend_combo.setCurrentText(self._label_by_backend[current])
        v.addWidget(self.backend_combo)
        note = QLabel(
            "O Ollama usa a API local (/api/generate); o Basalt "
            "(github.com/dunkman/Basalt-Ampere) usa a API OpenAI "
            "(/v1/chat/completions) do servidor instalado. O motor escolhido "
            "faz a análise, a revisão de falas, a atribuição contextual e a "
            "análise de sons. Indica a pasta do Basalt (a que contém "
            "bin/basalt.exe): não há pasta por omissão."
        )
        note.setWordWrap(True)
        note.setStyleSheet("color:#9a9ab5;font-size:11px;")
        v.addWidget(note)
        form.addWidget(box)

        self._add_entry(form, "Endereço do Basalt (API OpenAI):", "basalt_base_url")
        self._add_entry(form, "Pasta do Basalt (bin/basalt.exe):", "basalt_install_dir")
        self._add_entry(form, "Config do Basalt (relativo à pasta):", "basalt_config")
        self._add_entry(form, "Chave API do Basalt (opcional):", "basalt_api_key",
                        password=True)
        self._add_checkbox(form, "Arrancar o Basalt se não estiver a correr",
                           "basalt_auto_start")

        bbox = QWidget()
        bv = QVBoxLayout(bbox)
        bv.setContentsMargins(0, 4, 0, 4)
        bv.addWidget(QLabel("Modelo Basalt (alias; automático = 1.º do servidor):"))
        self.basalt_model_combo = QComboBox()
        self.basalt_model_combo.setEditable(True)
        self._basalt_auto_label = "(automático — 1.º modelo do servidor)"
        saved = str(self.settings.get("basalt_model") or "")
        choices = [self._basalt_auto_label] + ([saved] if saved else [])
        try:
            installed = lb.discover_basalt_model(
                str(self.settings.get("basalt_install_dir") or "").strip() or None
            )
        except Exception:  # noqa: BLE001
            installed = ""
        for name in (installed, BASALT_MODEL_DEFAULT):
            if name and name not in choices:
                choices.append(name)
        try:
            base = (str(self.settings.get("basalt_base_url") or "").strip()
                    or BASALT_BASE_URL)
            key = str(self.settings.get("basalt_api_key") or "")
            for name in lb.basalt_list_models(timeout=2, base_url=base, api_key=key):
                if name not in choices:
                    choices.append(name)
        except Exception:  # noqa: BLE001 — servidor em baixo: fica o guardado
            pass
        self.basalt_model_combo.addItems(choices)
        self.basalt_model_combo.setCurrentText(saved or self._basalt_auto_label)
        bv.addWidget(self.basalt_model_combo)
        note2 = QLabel(
            "O id é o nome que o Basalt lista em /v1/models (o alias do "
            "basalt_config.json ou o nome do modelo). «Automático» usa o 1.º "
            "da lista; o modelo Ollama e os seus perfis ficam guardados para "
            "quando voltares ao Ollama."
        )
        note2.setWordWrap(True)
        note2.setStyleSheet("color:#9a9ab5;font-size:11px;")
        bv.addWidget(note2)
        form.addWidget(bbox)

    def _add_model_selector(self, form):
        from core import llm_backend as lb
        try:
            models = lb.list_ollama_models("http://localhost:11434") or [DEFAULT_OLLAMA_MODEL]
        except Exception:  # noqa: BLE001 — Ollama em baixo: fica o default
            models = [DEFAULT_OLLAMA_MODEL]

        box = QWidget()
        v = QVBoxLayout(box)
        v.setContentsMargins(0, 6, 0, 6)
        v.addWidget(QLabel("Modelo Ollama:"))
        self.model_combo = QComboBox()
        self.model_combo.addItems(models)
        current = self.settings.get("ollama_model", DEFAULT_OLLAMA_MODEL)
        self.model_combo.setCurrentText(current if current in models else models[0])
        self._current_model = self.model_combo.currentText()
        self.model_combo.currentTextChanged.connect(self._on_model_changed)
        v.addWidget(self.model_combo)

        note = QLabel(
            "Cada modelo guarda o seu próprio bloco, contexto, tokens, "
            "temperatura e timeouts. Trocar aqui carrega o perfil desse modelo."
        )
        note.setWordWrap(True)
        note.setStyleSheet("color:#9a9ab5;font-size:11px;")
        v.addWidget(note)
        form.addWidget(box)

    # ── perfis por modelo ────────────────────────────────────────────────
    def _profile_values_from_form(self):
        """Lê os valores atuais dos controlos que pertencem ao perfil."""
        values = {}
        for key in PROFILE_KEYS:
            entry = self._sliders.get(key)
            if entry is None:
                continue
            slider, _step, divide = entry
            raw = self._snapped(key, slider.value())
            values[key] = raw / divide if divide != 1 else raw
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

        values = profile_for(self.settings, new_model)
        for key in PROFILE_KEYS:
            entry = self._sliders.get(key)
            if entry is None:
                continue
            slider, _step, divide = entry
            value = values[key]
            raw = int(round(float(value) * divide)) if divide != 1 else int(value)
            slider.setValue(raw)
            self.settings[key] = value

    def _add_engine_selector(self, form):
        box = QWidget()
        v = QVBoxLayout(box)
        v.setContentsMargins(0, 6, 0, 6)
        v.addWidget(QLabel("Motor TTS:"))

        self.engine_combo = QComboBox()
        self._engine_by_label = {ENGINE_LABELS[e][0]: e for e in ENGINE_IDS}
        self._label_by_engine = {e: ENGINE_LABELS[e][0] for e in ENGINE_IDS}
        self.engine_combo.addItems(list(self._engine_by_label))
        current = self.settings.get("tts_engine", "qwen3")
        self.engine_combo.setCurrentText(
            self._label_by_engine.get(current, self._label_by_engine["qwen3"])
        )
        v.addWidget(self.engine_combo)

        note = QLabel(
            "A análise (personagens/emoção) usa o motor local escolhido "
            "(Ollama ou Basalt); o motor TTS só lê o texto. Kokoro não tem "
            "voz PT-PT nativa; o XTTS e o VoxCPM2 clonam "
            "as âncoras/vozes do banco (ver README_MOTORES_TTS.md)."
        )
        note.setWordWrap(True)
        note.setStyleSheet("color:#9a9ab5;font-size:11px;")
        v.addWidget(note)

        self.xtts_status = QLabel()
        self.xtts_status.setWordWrap(True)
        self.xtts_status.setStyleSheet("color:#9a9ab5;font-size:11px;")
        v.addWidget(self.xtts_status)

        self.xtts_download_btn = QPushButton()
        self.xtts_download_btn.clicked.connect(self._download_xtts_model)
        v.addWidget(self.xtts_download_btn)

        xtts_note = QLabel(
            "O modelo XTTS-v2 (~2,1 GB) não vai dentro do instalador. "
            "Descarrega-o aqui quando for preciso; o download é retomável."
        )
        xtts_note.setWordWrap(True)
        xtts_note.setStyleSheet("color:#9a9ab5;font-size:11px;")
        v.addWidget(xtts_note)
        self._refresh_xtts_status()
        form.addWidget(box)

    def _refresh_xtts_status(self):
        from tts.download_xtts import is_complete

        if self._xtts_process is not None:
            self.xtts_download_btn.setText("A descarregar…")
            self.xtts_download_btn.setEnabled(False)
            return
        if is_complete():
            self.xtts_status.setText("Modelo XTTS-v2 instalado.")
            self.xtts_download_btn.setText("Modelo XTTS-v2 já instalado")
            self.xtts_download_btn.setEnabled(False)
        else:
            self.xtts_status.setText("Modelo XTTS-v2 em falta (~2,1 GB).")
            self.xtts_download_btn.setText("Descarregar modelo XTTS-v2")
            self.xtts_download_btn.setEnabled(True)

    def _download_xtts_model(self):
        if self._xtts_process is not None:
            return
        script = PROJECT_ROOT / "tts" / "download_xtts.py"
        if not script.is_file():
            QMessageBox.warning(self, "XTTS-v2",
                                f"Script de download não encontrado:\n{script}")
            return
        exe = Path(sys.executable)
        if exe.name.lower() == "pythonw.exe":
            exe = exe.with_name("python.exe")

        proc = QProcess(self)
        proc.setProgram(str(exe))
        proc.setArguments(["-u", str(script)])
        proc.setWorkingDirectory(str(PROJECT_ROOT))
        proc.setProcessChannelMode(QProcess.ProcessChannelMode.MergedChannels)
        proc.readyReadStandardOutput.connect(self._read_xtts_output)
        proc.finished.connect(self._xtts_download_finished)
        proc.errorOccurred.connect(self._xtts_download_error)
        self._xtts_process = proc
        self._xtts_last_output = ""
        self.xtts_status.setText("A descarregar o modelo XTTS-v2…")
        self.xtts_download_btn.setText("A descarregar…")
        self.xtts_download_btn.setEnabled(False)
        proc.start()

    def _read_xtts_output(self):
        if self._xtts_process is None:
            return
        raw = bytes(self._xtts_process.readAllStandardOutput()).decode(
            "utf-8", errors="replace"
        )
        lines = [ln.strip() for ln in raw.replace("\r", "\n").splitlines() if ln.strip()]
        if lines:
            self._xtts_last_output = lines[-1]
            self.xtts_status.setText(self._xtts_last_output[-260:])

    def _xtts_download_finished(self, _code, _status):
        self._xtts_process = None
        from tts.download_xtts import is_complete

        self._refresh_xtts_status()
        if is_complete():
            QMessageBox.information(
                self, "XTTS-v2",
                "Modelo XTTS-v2 descarregado e verificado. Já podes usar o motor XTTS.",
            )
        else:
            detail = self._xtts_last_output or "sem detalhes"
            QMessageBox.warning(
                self, "XTTS-v2",
                "O download não ficou completo.\n\n" + detail[-500:]
                + "\n\nTenta novamente; o download retoma onde parou.",
            )

    def _xtts_download_error(self, _error):
        if self._xtts_process is None:
            return
        self._xtts_process = None
        self.xtts_status.setText("Não foi possível iniciar o download do XTTS.")
        self._refresh_xtts_status()
        QMessageBox.warning(self, "XTTS-v2",
                            "Não foi possível iniciar o download do modelo XTTS-v2.")

    def _add_slider(self, form, label_text, key, lo, hi, step, divide=1):
        box = QWidget()
        v = QVBoxLayout(box)
        v.setContentsMargins(0, 4, 0, 4)

        head = QHBoxLayout()
        head.addWidget(QLabel(label_text))
        head.addStretch(1)
        value_label = QLabel()
        value_label.setStyleSheet("color:#3498db;font-weight:600;")
        head.addWidget(value_label)
        v.addLayout(head)

        slider = QSlider(Qt.Orientation.Horizontal)
        slider.setRange(lo, hi)
        slider.setSingleStep(step)
        slider.setPageStep(step)

        current = self.settings.get(key, DEFAULT_SETTINGS[key])
        raw = int(round(float(current) * divide)) if divide != 1 else int(current)
        raw = max(lo, min(hi, raw))
        slider.setValue(raw)

        self._sliders[key] = (slider, step, divide)
        self._slider_labels[key] = value_label
        self._update_slider_label(key)

        slider.valueChanged.connect(lambda _v, k=key: self._update_slider_label(k))
        v.addWidget(slider)
        form.addWidget(box)

    def _snapped(self, key, value):
        _slider, step, _divide = self._sliders[key]
        if step > 0:
            return int(round(value / step) * step)
        return int(value)

    def _update_slider_label(self, key):
        slider, _step, divide = self._sliders[key]
        value = self._snapped(key, slider.value())
        if divide != 1:
            text = f"{value / divide:.2f}"
        else:
            text = str(value)
        self._slider_labels[key].setText(text)

    def _add_pause_section(self, form):
        header = QLabel("Pausas por tipo de cena (ms)")
        header.setStyleSheet("font-size:13px;font-weight:600;margin-top:10px;")
        form.addWidget(header)

        note = QLabel(
            "Cada segmento leva a sua pausa; estes valores substituem as pausas "
            "antigas. 0 = sem silêncio."
        )
        note.setWordWrap(True)
        note.setStyleSheet("color:#9a9ab5;font-size:11px;")
        form.addWidget(note)

        pauses = self.settings.get("pauses")
        if not isinstance(pauses, dict):
            pauses = {}
            self.settings["pauses"] = pauses

        for key in PAUSE_KEYS:
            lo, hi, step = PAUSE_RANGES[key]
            box = QWidget()
            v = QVBoxLayout(box)
            v.setContentsMargins(0, 3, 0, 3)

            head = QHBoxLayout()
            head.addWidget(QLabel(PAUSE_LABELS[key]))
            head.addStretch(1)
            value_label = QLabel()
            value_label.setStyleSheet("color:#3498db;font-weight:600;")
            head.addWidget(value_label)
            v.addLayout(head)

            try:
                value = int(pauses.get(key, DEFAULT_SETTINGS["pauses"].get(key, 0)))
            except (TypeError, ValueError):
                value = 0
            value = max(lo, min(hi, value))

            slider = QSlider(Qt.Orientation.Horizontal)
            slider.setRange(lo, hi)
            slider.setSingleStep(step)
            slider.setPageStep(step)
            slider.setValue(value)

            self._pause_sliders[key] = slider
            self._pause_labels[key] = value_label
            value_label.setText(f"{value} ms")
            slider.valueChanged.connect(lambda v2, k=key: self._pause_labels[k].setText(f"{int(v2)} ms"))

            v.addWidget(slider)
            form.addWidget(box)

    def _add_checkbox(self, form, label_text, key):
        cb = QCheckBox(label_text)
        cb.setChecked(bool(self.settings.get(key, DEFAULT_SETTINGS.get(key, True))))
        self._checks[key] = cb
        form.addWidget(cb)

    def _add_entry(self, form, label_text, key, password=False):
        box = QWidget()
        v = QVBoxLayout(box)
        v.setContentsMargins(0, 4, 0, 4)
        v.addWidget(QLabel(label_text))
        edit = QLineEdit()
        edit.setText(str(self.settings.get(key, DEFAULT_SETTINGS.get(key, "")) or ""))
        if password:
            edit.setEchoMode(QLineEdit.EchoMode.Password)
        self._entries[key] = edit
        v.addWidget(edit)
        form.addWidget(box)

    # ── guardar ───────────────────────────────────────────────────────────
    def _save(self):
        for key, (slider, _step, divide) in self._sliders.items():
            value = self._snapped(key, slider.value())
            self.settings[key] = value / divide if divide != 1 else value

        for key, cb in self._checks.items():
            self.settings[key] = cb.isChecked()

        had_keys = any(
            str(self.settings.get(key) or "").strip() for key in AI_KEY_SETTINGS
        )
        for key, edit in self._entries.items():
            self.settings[key] = edit.text().strip()
        # Motor da auditoria (o combo só existe na janela real; o teste usa
        # __new__ sem combo).
        # `self.__dict__` e não getattr: num QDialog criado com __new__ (testes)
        # o getattr de um atributo inexistente levanta RuntimeError.
        backend_combo = self.__dict__.get("backend_combo")
        if backend_combo is not None:
            backend_labels = self.__dict__.get("_backend_by_label") or {}
            self.settings["llm_backend"] = backend_labels.get(
                backend_combo.currentText(), LLM_BACKEND_DEFAULT
            )
        bmodel = self.__dict__.get("basalt_model_combo")
        if bmodel is not None:
            text = bmodel.currentText().strip()
            auto_label = self.__dict__.get("_basalt_auto_label") or ""
            self.settings["basalt_model"] = (
                "" if text in ("", auto_label) else text
            )
        if not self.settings.get("basalt_base_url"):
            self.settings["basalt_base_url"] = BASALT_BASE_URL
        if not self.settings.get("basalt_install_dir"):
            self.settings["basalt_install_dir"] = BASALT_INSTALL_DIR
        if not self.settings.get("basalt_config"):
            self.settings["basalt_config"] = BASALT_CONFIG_FILE
        from core import llm_backend as lb
        if lb.basalt_install_dir_missing(self.settings):
            QMessageBox.warning(
                self, "Basalt sem pasta", lb.basalt_missing_install_message()
            )
            return
        combo = self.__dict__.get("ai_engine_combo")
        if combo is not None:
            labels = self.__dict__.get("_ai_engine_by_label") or {}
            self.settings["motor_auditoria"] = labels.get(
                combo.currentText(), AUDITORIA_MOTOR_DEFAULT
            )
        # Quem acabou de pôr uma chave (Gemini, Cloudflare ou OpenRouter) quer
        # usar a auditoria com IA: liga o checklist se ainda estava desligado
        # (quem quiser o Ollama desliga-o depois).
        if (not had_keys
                and any(str(self.settings.get(key) or "").strip() for key in AI_KEY_SETTINGS)
                and not self.settings.get("usar_gemini_auditoria")):
            self.settings["usar_gemini_auditoria"] = True

        self._current_model = self.model_combo.currentText()
        self._remember_current_profile()
        self.settings["ollama_model"] = self._current_model
        self.settings["tts_engine"] = self._engine_by_label.get(
            self.engine_combo.currentText(), self.settings.get("tts_engine", "qwen3")
        )

        if self._pause_sliders:
            pauses = dict(self.settings.get("pauses") or {})
            for key, slider in self._pause_sliders.items():
                pauses[key] = int(slider.value())
            self.settings["pauses"] = pauses

        save_settings(self.settings)
        self.accept()


def open_settings(parent, model: str | None = None) -> dict | None:
    """Abre o diálogo; devolve as definições aplicadas ou None se cancelado.

    `model` é o modelo selecionado na janela principal: o diálogo abre já com
    o perfil desse modelo, não com o último guardado por outro modelo.
    """
    dialog = QtSettingsDialog(parent, load_settings(model))
    if dialog.exec() == QDialog.DialogCode.Accepted:
        return dialog.settings
    return None
