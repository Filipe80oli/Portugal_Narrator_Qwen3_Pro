# ui/qt_app.py
# ─── GUI PyQt6 do Portugal Narrator Pro ──────────────────────────────────────
# Toda a lógica (análise, geração, cache, cinema) vive em ui/app.py
# (AudiobookController). Esta janela só constrói widgets e implementa os
# hooks ``ui_*`` — não duplica uma linha de orquestração.

from __future__ import annotations

import logging
import queue
import sys
import threading
import time
from pathlib import Path

from PyQt6.QtCore import Qt, QTimer
from PyQt6.QtGui import QAction, QFont, QKeySequence, QPixmap
from PyQt6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout, QLabel,
    QLineEdit, QPushButton, QComboBox, QButtonGroup, QGroupBox, QScrollArea,
    QFrame, QProgressBar, QPlainTextEdit, QFileDialog, QMessageBox, QSlider,
    QDoubleSpinBox, QSizePolicy, QMenu, QDialog, QTableWidget,
    QTableWidgetItem, QHeaderView,
)

from config.settings import (
    ANALYSIS_DIR, OUTPUT_DIR, PRODUCTION_MODES, PRODUCTION_MODE_IDS,
)
from core.book_chapters import format_hms
from cinema.timeline import (
    SFX_OFFSET_MAX_S, set_sfx_offset, sfx_duration_seconds, sfx_offset_seconds,
)
from cinema.voice_effects import effect_label
from tts.engines import engine_label
from ui.app import AudiobookController
from ui.sound_preview import (
    instant_color, instant_label, instant_tooltip, preview_summary,
)

logger = logging.getLogger(__name__)


DARK_QSS = """
QWidget {
    background: #0e1118;
    color: #e7eaf3;
    font-family: 'Segoe UI';
    font-size: 13px;
}
QMainWindow, QDialog { background: #0b0e14; }

/* ── Barra superior ─────────────────────────────────────────────────── */
QFrame#topbar {
    background: #11151e;
    border-bottom: 1px solid #1e2431;
}
QLabel#logoBadge {
    background: qlineargradient(x1:0, y1:0, x2:1, y2:1,
                                stop:0 #7c6cf5, stop:1 #4cc9f0);
    border-radius: 13px;
    color: #ffffff;
    font-size: 15px;
    font-weight: 800;
}
QLabel#appTitle { font-size: 19px; font-weight: 700; color: #f6f8ff; }
QLabel#appSubtitle { color: #7d87a0; font-size: 11px; }

/* ── Cartões ────────────────────────────────────────────────────────── */
QFrame#card, QGroupBox {
    background: #141923;
    border: 1px solid #212838;
    border-radius: 14px;
}
QFrame#hero {
    background: qlineargradient(x1:0, y1:0, x2:1, y2:1,
                                stop:0 #171d2b, stop:0.6 #141923, stop:1 #191627);
    border: 1px solid #272f44;
    border-radius: 18px;
}
QFrame#card QLabel, QFrame#hero QLabel, QGroupBox QLabel { background: transparent; }
QGroupBox {
    margin-top: 16px;
    padding: 16px 10px 10px 10px;
    font-weight: 600;
}
QGroupBox::title {
    subcontrol-origin: margin;
    left: 16px;
    padding: 0 6px;
    color: #a99cff;
    font-size: 12px;
    font-weight: 700;
}
QLabel#kicker {
    color: #7d87a0;
    font-size: 10px;
    font-weight: 700;
}
QLabel#hint { color: #7d87a0; font-size: 11px; }
QLabel#placeholder { color: #5b6580; font-size: 12px; }
QLabel#fileInfo { color: #6ea8ff; font-size: 11px; }
QLabel#cover {
    background: #0c1018;
    border: 1px dashed #2b344a;
    border-radius: 12px;
    color: #3c4760;
    font-size: 34px;
}
QLabel#cover[hasCover="true"] { border: 1px solid #2f3a52; }

/* ── Campos ─────────────────────────────────────────────────────────── */
QLineEdit, QComboBox, QDoubleSpinBox {
    background: #0c1018;
    border: 1px solid #262f42;
    border-radius: 9px;
    padding: 7px 10px;
    selection-background-color: #6c5ce7;
}
QLineEdit:focus, QComboBox:focus, QDoubleSpinBox:focus {
    border-color: #6c5ce7;
}
QLineEdit:disabled, QComboBox:disabled { color: #5d6680; }
QLineEdit#titleEdit {
    background: transparent;
    border: none;
    border-bottom: 1px solid #2b3448;
    border-radius: 0;
    padding: 2px 0 4px 0;
    font-size: 21px;
    font-weight: 700;
    color: #f6f8ff;
}
QLineEdit#titleEdit:focus { border-bottom: 1px solid #7c6cf5; }
QLineEdit#authorEdit {
    background: transparent;
    border: none;
    border-radius: 0;
    padding: 2px 0;
    font-size: 13px;
    color: #b9c2d8;
}
QLineEdit#authorEdit:focus { color: #ffffff; }
QComboBox QAbstractItemView {
    background: #161b26;
    border: 1px solid #2b3448;
    selection-background-color: #6c5ce7;
    padding: 4px;
}

/* ── Botões ─────────────────────────────────────────────────────────── */
QPushButton {
    background: #1a2030;
    border: 1px solid #293246;
    border-radius: 10px;
    padding: 8px 14px;
    font-weight: 600;
}
QPushButton:hover { background: #222a3d; border-color: #3a4764; }
QPushButton:pressed { background: #161c29; }
QPushButton:disabled {
    color: #59627a;
    background: #141924;
    border-color: #212838;
}
QPushButton#modePill {
    background: #161c28;
    border: 1px solid #293246;
    border-radius: 17px;
    padding: 6px 18px;
    color: #aeb8cf;
}
QPushButton#modePill:hover { border-color: #46557a; color: #ffffff; }
QPushButton#modePill:checked {
    background: #6c5ce7;
    border-color: #8a7df5;
    color: #ffffff;
}
QPushButton#btnAnalyze { background: #2563eb; border-color: #3b82f6; color: #f8fbff; }
QPushButton#btnAnalyze:hover { background: #3b82f6; }
QPushButton#btnLoad { background: #6c5ce7; border-color: #8a7df5; color: #ffffff; }
QPushButton#btnLoad:hover { background: #7c6cf5; }
QPushButton#btnGenerate { background: #12a06b; border-color: #22c78b; color: #f4fffb; }
QPushButton#btnGenerate:hover { background: #19b97d; }
QPushButton#btnStop { background: #b42334; border-color: #dc3d51; color: #fff5f6; }
QPushButton#btnStop:hover { background: #d22b40; }
QPushButton#btnPreview {
    padding: 3px 6px;
    font-size: 13px;
    background: #1d2638;
    border-radius: 8px;
}
QPushButton#btnWav { padding: 4px 8px; border-radius: 8px; font-size: 11px; }
QPushButton#linkBtn {
    background: transparent;
    border: none;
    color: #8a7df5;
    padding: 4px 2px;
    text-align: left;
}
QPushButton#linkBtn:hover { color: #b3aaff; }

/* ── Linhas de personagens e sons ───────────────────────────────────── */
QFrame#charRow {
    background: #11161f;
    border: 1px solid #222a3b;
    border-radius: 10px;
}
QFrame#charRow QLineEdit { background: #0d121a; }
QFrame#soundRow {
    background: #101a24;
    border: 1px solid #1e3448;
    border-radius: 8px;
}
QFrame#soundRow QDoubleSpinBox {
    background: #0c1018;
    border: 1px solid #263348;
    border-radius: 6px;
    padding: 3px 5px;
}
QFrame#soundRow QDoubleSpinBox:disabled { color: #59627a; border-color: #202838; }
QFrame#musicRow { background: #141026; border: 1px solid #2a2350; border-radius: 8px; }
QFrame#soundSegment {
    background: #121722;
    border: 1px solid #222a3b;
    border-radius: 10px;
}

/* ── Progresso, log, sliders ────────────────────────────────────────── */
QProgressBar {
    background: #0c1018;
    border: 1px solid #222a3b;
    border-radius: 5px;
    height: 8px;
}
QProgressBar::chunk {
    background: qlineargradient(x1:0, y1:0, x2:1, y2:0,
                                stop:0 #6c5ce7, stop:1 #4cc9f0);
    border-radius: 5px;
}
QPlainTextEdit#logView {
    background: #090c12;
    border: 1px solid #1c2332;
    border-radius: 12px;
    padding: 8px;
    color: #a9b4ca;
}
QScrollArea { border: none; background: transparent; }
QScrollBar:vertical { background: transparent; width: 9px; margin: 2px; }
QScrollBar::handle:vertical {
    background: #2c3447;
    border-radius: 4px;
    min-height: 28px;
}
QScrollBar::handle:vertical:hover { background: #3b4660; }
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical { height: 0; }
QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical { background: transparent; }
QSlider::groove:horizontal { height: 5px; background: #232b3c; border-radius: 3px; }
QSlider::sub-page:horizontal {
    background: qlineargradient(x1:0, y1:0, x2:1, y2:0,
                                stop:0 #6c5ce7, stop:1 #4cc9f0);
    border-radius: 3px;
}
QSlider::handle:horizontal {
    background: #f0f3ff;
    width: 14px;
    margin: -5px 0;
    border-radius: 7px;
}
QMenuBar { background: #11151e; }
QMenuBar::item { padding: 4px 10px; background: transparent; }
QMenuBar::item:selected { background: #6c5ce7; border-radius: 6px; }
QMenu { background: #161b26; border: 1px solid #2b3448; padding: 4px; }
QMenu::item { padding: 6px 18px; border-radius: 6px; }
QMenu::item:selected { background: #6c5ce7; }
QToolTip {
    background: #1a2030;
    color: #e7eaf3;
    border: 1px solid #33405c;
    padding: 4px 6px;
}
"""


def _clear_layout(layout):
    while layout.count():
        item = layout.takeAt(0)
        widget = item.widget()
        if widget is not None:
            widget.deleteLater()
        elif item.layout() is not None:
            _clear_layout(item.layout())


def _thin_label(text: str, color: str = "#8a8aa5", size: int = 11) -> QLabel:
    label = QLabel(text)
    label.setStyleSheet(f"color:{color};font-size:{size}px;")
    return label


class QtAudiobookWindow(QMainWindow, AudiobookController):
    """Janela principal da GUI Qt (mesma lógica da versão Tk)."""

    _ACTIONS = {
        "analyze": "btn_analyze",
        "load": "btn_load_analysis",
        "generate": "btn_generate",
        "stop": "btn_stop",
        "sounds": "btn_analyze_sounds",
        "audit": "btn_audit",
        "correct": "btn_correct",
        "voices": "btn_voices",
        "models": "btn_load_models",
    }

    def __init__(self):
        QMainWindow.__init__(self)
        AudiobookController.__init__(self)

        self.setWindowTitle("Portugal Narrator Pro")
        self.setMinimumSize(640, 480)

        self._char_rows: dict[str, dict] = {}
        self._char_group_headers: dict = {}
        self._cover_path = ""
        self._sound_ui: dict[int, dict] = {}
        self._scheduled: list[tuple[float, object]] = []
        self._scheduled_lock = threading.Lock()
        self._screen_signal_connected = False
        self._screen_repair_size = None
        self._screen_repair_timer = QTimer(self)
        self._screen_repair_timer.setSingleShot(True)
        self._screen_repair_timer.timeout.connect(self._repair_after_screen_change)

        self._build_ui()
        self._create_menu()
        self._apply_initial_geometry()

        # ── loop de eventos da lógica (logs, progresso, callbacks) ──────────
        self._timer = QTimer(self)
        self._timer.setInterval(50)
        self._timer.timeout.connect(self._drain_ui_queue)
        self._timer.start()

        # Só arranca depois de a janela estar visível (o warmup do Ollama
        # pode demorar alguns segundos e não deve atrasar o primeiro frame).
        QTimer.singleShot(0, self._post_init)

    # ═══════════════════════════════════════════════════════════════════════
    # CONSTRUÇÃO DA JANELA
    # ═══════════════════════════════════════════════════════════════════════
    def _apply_initial_geometry(self):
        """Abre num tamanho que cabe no ecrã atual.

        A janela já teve 1180x1150 fixos; em portáteis de 768 px de altura
        (ou com escala de 175%), isso ficava maior do que a área de trabalho
        e o Qt/Windows podia entrar em geometrias inválidas ao maximizar ou
        mudar de monitor. O conteúdo passou a viver num QScrollArea, por isso
        a janela pode ser mais pequena sem cortar secções.
        """
        screen = QApplication.primaryScreen()
        if screen is None:
            self.resize(1180, 1150)
            return

        available = screen.availableGeometry()
        width = min(1180, max(640, available.width() - 60))
        height = min(1150, max(480, available.height() - 90))
        self.resize(width, height)

        frame = self.frameGeometry()
        frame.moveCenter(available.center())
        self.move(frame.topLeft())

    def showEvent(self, event):
        super().showEvent(event)
        # O Qt 6.10/6.11 no Windows pode duplicar o tamanho lógico ao mover
        # uma janela entre monitores com escalas diferentes (ex.: 175% -> 100%
        # -> 175%). Isso pode acabar num backing store inválido. O sinal
        # screenChanged chega antes da geometria errada ser aplicada, por isso
        # guardamos aqui o tamanho bom e corrigimo-lo no ciclo seguinte.
        handle = self.windowHandle()
        if handle is not None and not self._screen_signal_connected:
            handle.screenChanged.connect(self._on_screen_changed)
            self._screen_signal_connected = True

    def _on_screen_changed(self, _screen):
        if (self.isMaximized() or self.isFullScreen() or self.isMinimized()
                or not self.isVisible()):
            return
        size = self.size()
        if size.width() > 0 and size.height() > 0:
            self._screen_repair_size = size
            self._screen_repair_timer.start(0)

    def _repair_after_screen_change(self):
        size = self._screen_repair_size
        self._screen_repair_size = None
        if (size is None or self.isMaximized() or self.isFullScreen()
                or self.isMinimized()):
            return
        if self.size() != size:
            self.resize(size)

    def _build_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        outer = QVBoxLayout(central)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)

        outer.addWidget(self._build_topbar())

        # Todo o conteúdo fica dentro de um scroll vertical. Assim, abrir o
        # painel de personagens/sons ou usar um ecrã baixo aumenta o conteúdo
        # rolável, em vez de forçar a janela (e o backing store do Qt) a um
        # tamanho maior do que o monitor.
        self.main_scroll = QScrollArea()
        self.main_scroll.setWidgetResizable(True)
        self.main_scroll.setFrameShape(QFrame.Shape.NoFrame)
        self.main_scroll.setHorizontalScrollBarPolicy(
            Qt.ScrollBarPolicy.ScrollBarAsNeeded
        )
        outer.addWidget(self.main_scroll)

        content = QWidget()
        content.setObjectName("mainContent")
        root = QVBoxLayout(content)
        root.setContentsMargins(22, 18, 22, 22)
        root.setSpacing(14)
        self.main_scroll.setWidget(content)

        root.addWidget(self._build_hero())
        root.addWidget(self._build_mode_card())
        root.addWidget(self._build_actions())
        root.addWidget(self._build_characters())
        root.addWidget(self._build_sounds())
        root.addWidget(self._build_speed_card())
        root.addWidget(self._build_progress_card())

        self.log_view = QPlainTextEdit()
        self.log_view.setObjectName("logView")
        self.log_view.setReadOnly(True)
        self.log_view.setMaximumBlockCount(4000)
        self.log_view.setPlaceholderText("O registo da análise e da geração aparece aqui…")
        self.log_view.setFont(QFont("Consolas", 9))
        self.log_view.setSizePolicy(
            QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding
        )
        self.log_view.setMinimumHeight(150)
        root.addWidget(self.log_view, 1)

        self.set_production_mode(self._production_mode)

    @staticmethod
    def _kicker(text: str) -> QLabel:
        label = QLabel(text)
        label.setObjectName("kicker")
        return label

    @staticmethod
    def _hint(text: str) -> QLabel:
        label = QLabel(text)
        label.setObjectName("hint")
        return label

    def _build_topbar(self) -> QFrame:
        bar = QFrame()
        bar.setObjectName("topbar")
        bar.setFixedHeight(66)

        row = QHBoxLayout(bar)
        row.setContentsMargins(18, 10, 18, 10)
        row.setSpacing(12)

        badge = QLabel("PN")
        badge.setObjectName("logoBadge")
        badge.setFixedSize(38, 38)
        badge.setAlignment(Qt.AlignmentFlag.AlignCenter)
        row.addWidget(badge)

        names = QVBoxLayout()
        names.setSpacing(0)
        title = QLabel("Portugal Narrator Pro")
        title.setObjectName("appTitle")
        names.addWidget(title)
        subtitle = QLabel("Ollama / Basalt  •  Qwen3-TTS  •  Alexandria Logic")
        subtitle.setObjectName("appSubtitle")
        names.addWidget(subtitle)
        row.addLayout(names)
        row.addStretch(1)

        row.addWidget(self._hint("Modelo"))
        self.model_combo = QComboBox()
        self.model_combo.setMinimumWidth(250)
        self.model_combo.setMaximumWidth(330)
        self.model_combo.setToolTip("Modelo que interpreta o livro (análise de falas)")
        row.addWidget(self.model_combo)

        self.btn_refresh_models = QPushButton("↻")
        self.btn_refresh_models.setFixedWidth(38)
        self.btn_refresh_models.setToolTip("Atualizar a lista de modelos do motor ativo (Ollama ou Basalt)")
        self.btn_refresh_models.clicked.connect(self.refresh_models)
        row.addWidget(self.btn_refresh_models)

        self.btn_menu = QPushButton("☰")
        self.btn_menu.setFixedWidth(38)
        self.btn_menu.setToolTip("Menu: definições, cache, sair")
        row.addWidget(self.btn_menu)
        return bar

    def _build_hero(self) -> QFrame:
        hero = QFrame()
        hero.setObjectName("hero")
        row = QHBoxLayout(hero)
        row.setContentsMargins(22, 18, 22, 18)
        row.setSpacing(20)

        self.cover_thumb = QLabel("📕")
        self.cover_thumb.setObjectName("cover")
        self.cover_thumb.setFixedSize(112, 158)
        self.cover_thumb.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.cover_thumb.setToolTip(
            "Capa do livro. A imagem é guardada junto da análise e mostrada "
            "aqui ao voltar a abrir o livro."
        )
        row.addWidget(self.cover_thumb, 0, Qt.AlignmentFlag.AlignTop)

        col = QVBoxLayout()
        col.setSpacing(4)
        col.addWidget(self._kicker("LIVRO"))
        col.addSpacing(2)

        self.entry_title = QLineEdit()
        self.entry_title.setObjectName("titleEdit")
        self.entry_title.setPlaceholderText("Título do livro")
        self.entry_title.setToolTip(
            "Preenchido a partir do nome do ficheiro: \"Contando Milagres - "
            "Nicholas Sparks\" dá título e autor separados."
        )
        col.addWidget(self.entry_title)

        self.entry_author = QLineEdit()
        self.entry_author.setObjectName("authorEdit")
        self.entry_author.setPlaceholderText("Autor")
        col.addWidget(self.entry_author)

        self.label_file_info = QLabel("Nenhum ficheiro selecionado")
        self.label_file_info.setObjectName("fileInfo")
        col.addWidget(self.label_file_info)
        col.addSpacing(8)

        buttons = QHBoxLayout()
        buttons.setSpacing(8)
        self.btn_file = QPushButton("📖 Livro")
        self.btn_file.setObjectName("btnLoad")
        self.btn_file.setMinimumHeight(36)
        self.btn_file.clicked.connect(self.select_file)
        buttons.addWidget(self.btn_file)

        self.btn_cover = QPushButton("🖼️ Capa")
        self.btn_cover.setMinimumHeight(36)
        self.btn_cover.clicked.connect(self.select_cover)
        buttons.addWidget(self.btn_cover)

        self.btn_load_analysis = QPushButton("🗂️ Análise")
        self.btn_load_analysis.setMinimumHeight(36)
        self.btn_load_analysis.setToolTip(
            "Abrir um .analysis.json já guardado (título, autor, capa e vozes "
            "são repostos do ficheiro)"
        )
        self.btn_load_analysis.clicked.connect(self.load_analysis_from_file)
        buttons.addWidget(self.btn_load_analysis)
        buttons.addStretch(1)
        col.addLayout(buttons)
        col.addStretch(1)

        row.addLayout(col, 1)
        return hero

    def _build_mode_card(self) -> QFrame:
        card = QFrame()
        card.setObjectName("card")
        layout = QVBoxLayout(card)
        layout.setContentsMargins(18, 14, 18, 16)
        layout.setSpacing(8)

        layout.addWidget(self._kicker("MODO DE PRODUÇÃO"))
        mode_row = QHBoxLayout()
        mode_row.setSpacing(8)
        self.mode_group = QButtonGroup(self)
        self.mode_group.setExclusive(True)
        for idx, label in enumerate(PRODUCTION_MODES):
            btn = QPushButton(label)
            btn.setObjectName("modePill")
            btn.setCheckable(True)
            btn.setMinimumHeight(36)
            btn.setCursor(Qt.CursorShape.PointingHandCursor)
            self.mode_group.addButton(btn, idx)
            mode_row.addWidget(btn)
            if idx == 1:
                btn.setChecked(True)
        self.mode_group.idClicked.connect(self._on_mode_clicked)
        mode_row.addStretch(1)
        layout.addLayout(mode_row)

        self.label_mode_desc = QLabel("")
        self.label_mode_desc.setObjectName("hint")
        self.label_mode_desc.setWordWrap(True)
        layout.addWidget(self.label_mode_desc)
        return card

    def _build_actions(self) -> QWidget:
        holder = QWidget()
        actions = QHBoxLayout(holder)
        actions.setContentsMargins(0, 0, 0, 0)
        actions.setSpacing(10)

        self.btn_analyze = QPushButton("1️⃣  ANALISAR LIVRO")
        self.btn_analyze.setObjectName("btnAnalyze")
        self.btn_analyze.setMinimumHeight(50)
        self.btn_analyze.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_analyze.clicked.connect(self.start_analysis)
        actions.addWidget(self.btn_analyze, 1)

        self.btn_generate = QPushButton("2️⃣  GERAR AUDIOBOOK")
        self.btn_generate.setObjectName("btnGenerate")
        self.btn_generate.setMinimumHeight(50)
        self.btn_generate.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_generate.setEnabled(False)
        self.btn_generate.clicked.connect(self.start_generation)
        actions.addWidget(self.btn_generate, 1)

        self.btn_stop = QPushButton("⏹  PARAR")
        self.btn_stop.setObjectName("btnStop")
        self.btn_stop.setMinimumHeight(50)
        self.btn_stop.setEnabled(False)
        self.btn_stop.clicked.connect(self.stop_generation)
        actions.addWidget(self.btn_stop, 1)

        self.btn_chapters = QPushButton("📖  CAPÍTULOS")
        self.btn_chapters.setToolTip(
            "Vê a divisão em capítulos antes de gerar/exportar: títulos do "
            "índice do livro e tempos exatos (última exportação Cinema) ou "
            "estimados. Os títulos podem ser corrigidos e ficam guardados "
            "ao lado da análise."
        )
        self.btn_chapters.setMinimumHeight(50)
        self.btn_chapters.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_chapters.clicked.connect(self.show_chapters)
        actions.addWidget(self.btn_chapters)
        return holder

    def _build_characters(self) -> QGroupBox:
        self.char_group = QGroupBox("🎭  Elenco & vozes")
        char_group_layout = QVBoxLayout(self.char_group)
        char_group_layout.setContentsMargins(10, 4, 10, 10)
        char_group_layout.setSpacing(8)

        toolbar = QHBoxLayout()
        toolbar.setSpacing(8)
        self.btn_load_models = QPushButton("🎛️ Carregar modelos")
        self.btn_load_models.setToolTip(
            "Carrega o Base (clone) e/ou o VoiceDesign (descrição) que o elenco "
            "vai usar, para o ▶ de cada voz tocar sem gerar o livro primeiro."
        )
        self.btn_load_models.clicked.connect(self.load_voice_models)
        toolbar.addWidget(self.btn_load_models)

        self.btn_all_design = QPushButton("🎨 Tudo design")
        self.btn_all_design.setToolTip(
            "Passa todas as vozes a serem geradas da descrição (a referência "
            "guardada fica intacta e cada voz pode ser mudada depois)"
        )
        self.btn_all_design.clicked.connect(
            lambda: self._apply_all_voice_modes("design")
        )
        toolbar.addWidget(self.btn_all_design)

        self.btn_all_clone = QPushButton("🎙️ Tudo clone")
        self.btn_all_clone.setToolTip(
            "Passa todas as vozes a clonar a referência (WAV escolhido, voz do "
            "banco ou âncora). Cada voz pode ser mudada depois."
        )
        self.btn_all_clone.clicked.connect(
            lambda: self._apply_all_voice_modes("clone")
        )
        toolbar.addWidget(self.btn_all_clone)

        self.btn_reassign_bank = QPushButton("🎲 Vozes automáticas")
        self.btn_reassign_bank.setToolTip(
            "Volta a escolher a voz do banco para as personagens sem escolha "
            "manual nem WAV próprio: o algoritmo usa o género e a idade da "
            "descrição. As escolhas manuais (🎚️) ficam intactas."
        )
        self.btn_reassign_bank.clicked.connect(self._reassign_bank_voices)
        toolbar.addWidget(self.btn_reassign_bank)

        self.btn_cast_sheet = QPushButton("📋 Folha de elenco")
        self.btn_cast_sheet.setToolTip(
            "Exporta a folha de elenco atual (personagem, voz, idade, "
            "sotaque, modo e clonagem ICL/timbre) para CSV, para rever "
            "antes de gerar. Abre diretamente no Excel/LibreOffice."
        )
        self.btn_cast_sheet.clicked.connect(self.export_cast_sheet)
        toolbar.addWidget(self.btn_cast_sheet)

        toolbar.addStretch(1)
        toolbar.addWidget(self._hint("Cada voz continua ajustável."))
        char_group_layout.addLayout(toolbar)

        # Cabeçalho das colunas: sem isto, a linha de uma personagem era uma
        # fila de caixas sem nome. As larguras acompanham as da linha.
        head = QHBoxLayout()
        head.setContentsMargins(6, 0, 6, 0)
        head.setSpacing(6)
        for text, width in (("NOME", 150), ("TIPO", 95)):
            label = self._kicker(text)
            label.setFixedWidth(width)
            head.addWidget(label)
        head.addWidget(self._kicker("DESCRIÇÃO DA VOZ"), 1)
        label = self._kicker("MODO")
        label.setFixedWidth(108)
        head.addWidget(label)
        blank = QLabel()  # coluna do botão de voz do banco
        blank.setFixedWidth(34)
        head.addWidget(blank)
        blank = QLabel()  # coluna do botão .wav
        blank.setFixedWidth(96)
        head.addWidget(blank)
        label = self._kicker("REFERÊNCIA")
        label.setFixedWidth(140)
        head.addWidget(label)
        label = self._kicker("ESTADO")
        label.setFixedWidth(205)
        head.addWidget(label)
        char_group_layout.addLayout(head)

        self.char_scroll = QScrollArea()
        self.char_scroll.setWidgetResizable(True)
        self.char_scroll.setFixedHeight(240)
        char_body = QWidget()
        self.char_layout = QVBoxLayout(char_body)
        self.char_layout.setContentsMargins(2, 2, 2, 2)
        self.char_layout.setSpacing(5)
        self.char_layout.setAlignment(Qt.AlignmentFlag.AlignTop)
        self.char_scroll.setWidget(char_body)
        char_group_layout.addWidget(self.char_scroll)

        self.char_placeholder = QLabel(
            "Clica em 'ANALISAR LIVRO' ou 'CARREGAR ANÁLISE' para começar…"
        )
        self.char_placeholder.setObjectName("placeholder")
        self.char_placeholder.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.char_layout.addWidget(self.char_placeholder)
        return self.char_group

    def _build_sounds(self) -> QGroupBox:
        self.sound_group = QGroupBox("🎬  Eventos sonoros (modo Cinema)")
        sound_group_layout = QVBoxLayout(self.sound_group)
        sound_group_layout.setContentsMargins(10, 4, 10, 10)
        sound_group_layout.setSpacing(6)

        toolbar = QHBoxLayout()
        toolbar.setSpacing(8)
        self.btn_analyze_sounds = QPushButton("🔊 Re-analisar sons")
        self.btn_analyze_sounds.clicked.connect(self.start_sound_analysis)
        toolbar.addWidget(self.btn_analyze_sounds)

        self.btn_sounds_folder = QPushButton("📁 Gerir pasta de sons")
        self.btn_sounds_folder.clicked.connect(self._open_sounds_folder)
        toolbar.addWidget(self.btn_sounds_folder)

        self.btn_download_sounds = QPushButton("⬇️ Baixar sons em falta")
        self.btn_download_sounds.clicked.connect(self.start_missing_sound_download)
        toolbar.addWidget(self.btn_download_sounds)

        self.label_sounds_db = self._hint("")
        toolbar.addWidget(self.label_sounds_db)
        toolbar.addStretch(1)
        sound_group_layout.addLayout(toolbar)

        self.sound_summary = QLabel("")
        self.sound_summary.setStyleSheet("color:#e3a75c;font-size:12px;")
        sound_group_layout.addWidget(self.sound_summary)

        self.sound_scroll = QScrollArea()
        self.sound_scroll.setWidgetResizable(True)
        self.sound_scroll.setFixedHeight(220)
        sound_body = QWidget()
        self.sound_layout = QVBoxLayout(sound_body)
        self.sound_layout.setContentsMargins(2, 2, 2, 2)
        self.sound_layout.setSpacing(4)
        self.sound_layout.setAlignment(Qt.AlignmentFlag.AlignTop)
        self.sound_scroll.setWidget(sound_body)
        sound_group_layout.addWidget(self.sound_scroll)

        self.sound_placeholder = QLabel(
            "Clica em 'Re-analisar sons' após a análise do livro."
        )
        self.sound_placeholder.setObjectName("placeholder")
        self.sound_placeholder.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.sound_layout.addWidget(self.sound_placeholder)

        self.sound_group.setVisible(False)
        return self.sound_group

    def _build_speed_card(self) -> QFrame:
        card = QFrame()
        card.setObjectName("card")
        layout = QHBoxLayout(card)
        layout.setContentsMargins(18, 12, 18, 12)
        layout.setSpacing(12)
        layout.addWidget(self._kicker("VELOCIDADE"))

        self.speed_slider = QSlider(Qt.Orientation.Horizontal)
        self.speed_slider.setRange(70, 130)
        self.speed_slider.setValue(100)
        self.speed_slider.valueChanged.connect(
            lambda v: self.ui_set_speed_label(f"{v / 100:.2f}x")
        )
        layout.addWidget(self.speed_slider, 1)

        self.label_speed_val = QLabel("1.00x")
        self.label_speed_val.setStyleSheet(
            "color:#f2f5ff;font-weight:700;font-size:13px;"
        )
        self.label_speed_val.setFixedWidth(56)
        self.label_speed_val.setAlignment(Qt.AlignmentFlag.AlignRight)
        layout.addWidget(self.label_speed_val)
        return card

    def _build_progress_card(self) -> QFrame:
        card = QFrame()
        card.setObjectName("card")
        layout = QVBoxLayout(card)
        layout.setContentsMargins(18, 14, 18, 14)
        layout.setSpacing(8)

        self.progress = QProgressBar()
        self.progress.setRange(0, 1000)
        self.progress.setTextVisible(False)
        self.progress.setFixedHeight(10)
        layout.addWidget(self.progress)

        self.label_progress = QLabel("")
        self.label_progress.setObjectName("hint")
        layout.addWidget(self.label_progress)

        self.label_cache_metrics = QLabel("")
        self.label_cache_metrics.setStyleSheet("color:#6f7e9a;font-size:10px;")
        self.label_cache_metrics.setWordWrap(True)
        layout.addWidget(self.label_cache_metrics)

        audit_row = QHBoxLayout()
        audit_row.setSpacing(8)
        self.btn_audit = QPushButton("🔎 Auditar análise")
        self.btn_audit.setToolTip(
            "Analisa a análise carregada: falas por personagem, termos "
            "ambíguos, duplicados e referências por descrição no livro. "
            "Com o checklist de auditoria com IA ligado nas definições, propõe "
            "também vozes mal atribuídas (Gemini; ou Cloudflare Workers AI / "
            "OpenRouter como alternativa; sem gravar)."
        )
        self.btn_audit.clicked.connect(self.audit_analysis)
        audit_row.addWidget(self.btn_audit)

        self.btn_correct = QPushButton("🛠️ Corrigir falas")
        self.btn_correct.setToolTip(
            "Revê as falas mal atribuídas: com o checklist de auditoria com "
            "IA ligado usa o motor escolhido (Gemini, Cloudflare Workers AI "
            "ou OpenRouter; todas as falas ou só as do narrador); desligado "
            "usa o Ollama. Mostra as alterações propostas e só grava depois "
            "de confirmares."
        )
        self.btn_correct.clicked.connect(self.correct_speaker_attribution)
        audit_row.addWidget(self.btn_correct)

        # Âncoras de voz: a âncora é gerada a partir da descrição, por isso
        # uma descrição alterada (ex.: vozes normalizadas para PT-PT) obriga a
        # recriar a âncora, senão o áudio mantém a voz antiga.
        self.btn_voices = QPushButton("🔁 Regerar âncoras")
        self.btn_voices.setToolTip(
            "Recria as âncoras das personagens cuja descrição de voz mudou "
            "(a âncora é gerada a partir da descrição)."
        )
        self.btn_voices.clicked.connect(self.regenerate_voice_anchors)
        audit_row.addWidget(self.btn_voices)

        audit_row.addStretch(1)
        layout.addLayout(audit_row)
        return card

    def _apply_all_voice_modes(self, mode: str) -> None:
        """Botões «toda a lista»: lê os campos e aplica o modo ao elenco."""
        self.ui_read_character_values()
        self.set_all_voice_modes(mode)

    def _create_menu(self):
        # A barra de menus clássica sai de cena: o menu vive no botão ☰ da
        # barra superior, ao lado do modelo — a janela fica mais limpa.
        self.menuBar().setVisible(False)
        menu = QMenu(self)

        settings_action = QAction("Definições", self)
        settings_action.setShortcut(QKeySequence("Ctrl+,"))
        settings_action.triggered.connect(self._open_settings)
        menu.addAction(settings_action)

        clear_action = QAction("Limpar cache incremental", self)
        clear_action.triggered.connect(self.clear_incremental_cache)
        menu.addAction(clear_action)

        menu.addSeparator()
        quit_action = QAction("Sair", self)
        quit_action.setShortcut(QKeySequence("Ctrl+Q"))
        quit_action.triggered.connect(self.close)
        menu.addAction(quit_action)

        self.btn_menu.setMenu(menu)

    def _open_settings(self):
        from core import llm_backend
        from ui.qt_settings import open_settings
        model = None
        if llm_backend.active_backend() != llm_backend.BASALT:
            model = self.ui_get_model() or self.model_name
        new_settings = open_settings(self, model)
        if new_settings is not None:
            self._apply_settings(new_settings)

    def _on_mode_clicked(self, idx: int):
        if 0 <= idx < len(PRODUCTION_MODE_IDS):
            self.set_production_mode(PRODUCTION_MODE_IDS[idx])

    def closeEvent(self, event):
        try:
            self._timer.stop()
            self.shutdown()
        finally:
            super().closeEvent(event)

    # ═══════════════════════════════════════════════════════════════════════
    # LOOP DE EVENTOS (fila + callbacks agendados)
    # ═══════════════════════════════════════════════════════════════════════
    def _drain_ui_queue(self):
        while True:
            try:
                kind, payload = self._ui_queue.get_nowait()
            except queue.Empty:
                break
            if kind == "log":
                self.log_view.appendPlainText(f"    > {payload}")
            elif kind == "progress":
                self.ui_set_progress(*payload)
        self._run_scheduled()

    def ui_after(self, ms, fn):
        due = time.monotonic() + max(0, int(ms)) / 1000.0
        with self._scheduled_lock:
            self._scheduled.append((due, fn))

    def _run_scheduled(self):
        now = time.monotonic()
        with self._scheduled_lock:
            due = [(t, fn) for t, fn in self._scheduled if t <= now]
            if due:
                self._scheduled = [(t, fn) for t, fn in self._scheduled if t > now]
        for _t, fn in sorted(due, key=lambda item: item[0]):
            try:
                fn()
            except Exception:
                logger.exception("Erro num callback agendado da GUI Qt")

    # ═══════════════════════════════════════════════════════════════════════
    # HOOKS DE UI
    # ═══════════════════════════════════════════════════════════════════════
    def ui_set_progress(self, value, label):
        self.progress.setValue(int(max(0.0, min(1.0, float(value))) * 1000))
        self.label_progress.setText(label)

    def ui_set_cache_metrics(self, text):
        self.label_cache_metrics.setText(text)

    def ui_set_speed_label(self, text):
        self.label_speed_val.setText(text)

    def ui_set_mode_description(self, text):
        self.label_mode_desc.setText(text)

    def ui_show_character_panel(self, visible):
        self.char_group.setVisible(bool(visible))
        # Voltar de Narrador para Novela tem de mostrar o elenco já analisado.
        if visible and self.characters and not self._char_rows:
            self.ui_render_characters()

    def ui_show_sound_panel(self, visible):
        self.sound_group.setVisible(bool(visible))
        if visible and self.sound_events and not self._sound_ui:
            self.ui_render_sounds()

    def ui_set_models(self, models):
        if not models:
            return
        current = self.model_combo.currentText()
        self.model_combo.blockSignals(True)
        self.model_combo.clear()
        self.model_combo.addItems(models)
        self.model_combo.setCurrentText(current if current in models else models[0])
        self.model_combo.blockSignals(False)

    def ui_set_model(self, model):
        if model:
            self.model_combo.setCurrentText(model)

    def ui_get_model(self):
        return self.model_combo.currentText() or self.model_name

    def ui_get_speed(self):
        return self.speed_slider.value() / 100.0

    def ui_set_title(self, title):
        self.entry_title.setText(title)

    def ui_get_title(self):
        return self.entry_title.text()

    def ui_get_author(self):
        return self.entry_author.text()

    def ui_set_author(self, author):
        self.entry_author.setText(str(author or ""))

    def ui_set_cover(self, path):
        """Mostra a capa (ou o marcador de livro quando não há nenhuma)."""
        self._cover_path = str(path or "")
        pix = self._cover_pixmap(self._cover_path)
        self.cover_thumb.setText("" if pix is not None else "📕")
        self.cover_thumb.setPixmap(pix if pix is not None else QPixmap())
        self.cover_thumb.setProperty(
            "hasCover", "true" if pix is not None else "false"
        )
        self.cover_thumb.style().unpolish(self.cover_thumb)
        self.cover_thumb.style().polish(self.cover_thumb)

    @staticmethod
    def _cover_pixmap(path, width: int = 112, height: int = 158):
        """Capa recortada ao centro para preencher a miniatura sem deformar."""
        if not path or not Path(path).is_file():
            return None
        pix = QPixmap(str(path))
        if pix.isNull():
            return None
        scaled = pix.scaled(
            width, height,
            Qt.AspectRatioMode.KeepAspectRatioByExpanding,
            Qt.TransformationMode.SmoothTransformation,
        )
        x = max(0, (scaled.width() - width) // 2)
        y = max(0, (scaled.height() - height) // 2)
        return scaled.copy(x, y, width, height)

    def ui_apply_voice_modes(self, mode):
        """Reflete «design»/«clone» em todas as linhas antes de redesenhar."""
        for row in self._char_rows.values():
            combo = row.get("mode")
            if combo is None:
                continue
            combo.blockSignals(True)
            combo.setCurrentText(mode)
            combo.blockSignals(False)
            row["wav_btn"].setEnabled(mode == "clone")

    def ui_set_file_info(self, text):
        self.label_file_info.setText(text)

    def ui_set_sounds_db(self, text):
        self.label_sounds_db.setText(text)

    def ui_set_action_enabled(self, action, enabled):
        widget = getattr(self, self._ACTIONS.get(action, ""), None)
        if widget is not None:
            widget.setEnabled(bool(enabled))

    # ── personagens ───────────────────────────────────────────────────────
    def ui_render_characters(self):
        # Antes de destruir os campos, guardar o que lá está: o estado da voz
        # é calculado a partir da descrição, e uma re-renderização não pode
        # perder uma descrição editada (nem mostrar um estado desatualizado).
        self.ui_read_character_values()

        _clear_layout(self.char_layout)
        self._char_rows.clear()
        self._char_group_headers.clear()

        if not self.characters:
            placeholder = QLabel(
                "Clica em 'ANALISAR LIVRO' ou 'CARREGAR ANÁLISE' para começar..."
            )
            placeholder.setObjectName("placeholder")
            placeholder.setAlignment(Qt.AlignmentFlag.AlignCenter)
            self.char_layout.addWidget(placeholder)
            return

        # Só o Qwen3 tem VoiceDesign: com outro motor a caixa de modo fica
        # inativa e diz o que vai mesmo acontecer (clonagem), em vez de fingir
        # uma escolha que o motor ignora.
        supports_design = bool(getattr(self.tts, "supports_voice_design", False))
        self.btn_all_design.setEnabled(supports_design)
        self.btn_all_design.setToolTip(
            "Passa todas as vozes a serem geradas da descrição (a referência "
            "guardada fica intacta e cada voz pode ser mudada depois)"
            if supports_design else
            f"O motor {engine_label(getattr(self.tts, 'engine_id', ''))} não tem "
            "VoiceDesign: as vozes são sempre clonadas."
        )

        # Vozes que precisam de atenção no topo (obsoleta, em falta, por criar…)
        # e agrupadas por estado, com um cabeçalho a dizer quantas são.
        rows = self.characters_by_voice_status()
        counts: dict[str, int] = {}
        for _cid, _cdata, status in rows:
            state = str(status.get("state") or "")
            counts[state] = counts.get(state, 0) + 1

        current_state = None
        for cid, cdata, status in rows:
            state = str(status.get("state") or "")
            if state != current_state:
                current_state = state
                header = QLabel(self.voice_group_header(status, counts.get(state, 0)))
                header.setObjectName("charGroupHeader")
                header.setStyleSheet(
                    f"color:{status.get('color') or '#8888a8'};"
                    "font-weight:bold;font-size:12px;padding-top:6px;"
                )
                self.char_layout.addWidget(header)
                self._char_group_headers[state] = header

            row = QFrame()
            row.setObjectName("charRow")
            row_layout = QHBoxLayout(row)
            row_layout.setContentsMargins(6, 4, 6, 4)
            row_layout.setSpacing(6)

            name_edit = QLineEdit(str(cdata.get("name", cid)))
            name_edit.setFixedWidth(150)
            row_layout.addWidget(name_edit)

            type_label = QLabel(f"[{cdata.get('type', '?')}]")
            type_label.setStyleSheet("color:#f39c12;font-size:11px;")
            type_label.setFixedWidth(95)
            row_layout.addWidget(type_label)

            desc_edit = QLineEdit(str(cdata.get("description", "Voz neutra")))
            row_layout.addWidget(desc_edit, 1)

            mode_combo = QComboBox()
            mode_combo.addItems(["design", "clone"])
            mode_combo.setFixedWidth(108)
            mode_combo.setToolTip(
                "design: a voz é gerada da descrição (VoiceDesign).\n"
                "clone: a voz é copiada da referência (WAV, banco ou âncora)."
            )
            # A escolha gravada manda; só quando não existe (análises antigas)
            # se deriva da presença de uma referência.
            mode_combo.setCurrentText(self.voice_mode_of(cdata))
            mode_combo.setEnabled(supports_design)
            row_layout.addWidget(mode_combo)

            bank_btn = QPushButton("🎚️")
            bank_btn.setFixedWidth(34)
            bank_btn.setToolTip(
                "Escolher uma voz específica do banco PT-PT. A escolha é "
                "usada em modo clone e não é substituída pelo algoritmo; "
                "«Automática» devolve a personagem à descrição."
            )
            row_layout.addWidget(bank_btn)

            wav_btn = QPushButton("🎙️ .wav")
            wav_btn.setObjectName("btnWav")
            wav_btn.setFixedWidth(96)
            row_layout.addWidget(wav_btn)

            from tts import voice_bank

            entrada_banco = voice_bank.entrada_por_id(
                str(cdata.get("bank_voice") or "")
            )
            wav_label = QLabel("")
            wav_label.setFixedWidth(140)
            wav_label.setStyleSheet("color:#7d87a0;font-size:10px;")
            if entrada_banco is not None:
                wav_label.setText(
                    f"🎙️ {entrada_banco.get('nome') or entrada_banco.get('id')}"
                )
                wav_label.setStyleSheet("color:#b3a8ff;font-size:10px;")
                wav_label.setToolTip(voice_bank.descricao_da_voz(entrada_banco))
            elif cdata.get("ref_audio"):
                wav_label.setText(f"✅ {Path(cdata['ref_audio']).name}")
                wav_label.setStyleSheet("color:#2ecc71;font-size:10px;")
                wav_label.setToolTip(
                    "Referência guardada. Em modo design fica no disco mas não "
                    "é usada na síntese."
                )
            row_layout.addWidget(wav_label)

            voice_label = QLabel(str(status.get("text") or ""))
            voice_label.setFixedWidth(205)
            voice_label.setToolTip(str(status.get("detail") or ""))
            voice_label.setStyleSheet(
                f"color:{status.get('color') or '#8888a8'};font-size:11px;"
            )
            row_layout.addWidget(voice_label)

            preview_btn = QPushButton("▶")
            preview_btn.setObjectName("btnPreview")
            preview_btn.setFixedWidth(38)
            row_layout.addWidget(preview_btn)

            wav_btn.setEnabled(mode_combo.currentText() == "clone")

            mode_combo.currentTextChanged.connect(
                lambda mode, c=cid: self._on_char_mode_changed(c, mode)
            )
            # Editar a descrição muda a voz pedida: o chip passa a 🔁 obsoleta
            # sem ser preciso esperar pela geração (que era o único sítio onde
            # o problema aparecia, no registo).
            desc_edit.textEdited.connect(
                lambda text, c=cid: self._on_char_desc_edited(c, text)
            )
            wav_btn.clicked.connect(lambda _checked=False, c=cid: self._select_wav_for_char(c))
            bank_btn.clicked.connect(lambda _checked=False, c=cid: self._pick_bank_voice(c))
            preview_btn.clicked.connect(lambda _checked=False, c=cid: self._preview_character(c))

            self._char_rows[cid] = {
                # Referência ao dados de onde a linha foi desenhada: ler os
                # campos de um elenco antigo não pode escrever no elenco novo.
                "cdata": cdata,
                "name": name_edit,
                "desc": desc_edit,
                "mode": mode_combo,
                "wav_btn": wav_btn,
                "wav_label": wav_label,
                "voice": voice_label,
            }
            self.char_layout.addWidget(row)

    def _sync_char_voice_status(self, char_id: str):
        """Atualiza o chip de estado da voz de uma personagem."""
        row = self._char_rows.get(char_id)
        cdata = self.characters.get(char_id)
        label = row.get("voice") if row else None
        if label is None or not isinstance(cdata, dict):
            return
        status = self.voice_status_for(char_id, cdata)
        label.setText(str(status.get("text") or ""))
        label.setToolTip(str(status.get("detail") or ""))
        label.setStyleSheet(
            f"color:{status.get('color') or '#8888a8'};font-size:11px;"
        )

    def _on_char_desc_edited(self, char_id: str, text: str):
        """Leva a descrição editada para os dados e reavalia o estado da voz."""
        cdata = self.characters.get(char_id)
        if isinstance(cdata, dict) and text.strip():
            cdata["description"] = text.strip()
        self._sync_char_voice_status(char_id)

    def _on_char_mode_changed(self, char_id: str, mode: str):
        row = self._char_rows.get(char_id)
        cdata = self.characters.get(char_id)
        if row is None or not isinstance(cdata, dict):
            return
        cdata["voice_mode"] = mode
        row["wav_btn"].setEnabled(mode == "clone")
        # A referência NÃO é apagada: mudar para design é reversível, e a voz
        # do banco/âncora continua associada para quando se voltar a clonar.
        self._sync_char_voice_status(char_id)
        self.persist_voices(
            f"modo de voz de {cdata.get('name') or char_id} -> {mode}"
        )
        if mode == "clone" and not cdata.get("ref_audio"):
            self.log(
                f"ℹ️ «{cdata.get('name') or char_id}» está em clone sem .wav "
                "próprio: ao pré-visualizar, é usada a voz do banco/âncora."
            )
        elif mode == "design":
            self.log(
                f"🎨 «{cdata.get('name') or char_id}» passa a voz por descrição."
            )

    def _reassign_bank_voices(self):
        """Reatribui as vozes do banco às personagens que não têm escolha manual.

        Uma análise antiga já traz `bank_voice` da versão anterior do banco;
        sem este botão, as personagens ficavam presas às vozes antigas e as 140
        novas só serviam personagens novas. Limpa a atribuição automática (não
        toca em `bank_voice_manual` nem em WAV do utilizador) e volta a correr
        o algoritmo. O áudio é substituído na âncora no próximo ▶/GERAR.
        """
        from tts.engine import is_anchor_filename

        if getattr(self, "_voices_active", False):
            self.log("⏳ Já há uma preparação/regeração de âncoras em curso.")
            return

        limpas = 0
        for cdata in self.characters.values():
            if not isinstance(cdata, dict) or cdata.get("bank_voice_manual"):
                continue
            ref = str(cdata.get("ref_audio") or "")
            if ref:
                if Path(ref).is_file() and not is_anchor_filename(ref):
                    continue                  # WAV do utilizador: não mexer
                if not Path(ref).is_file():
                    # Uma referência em falta não é uma escolha utilizável:
                    # sem a limpar, esta personagem era saltada e ficava
                    # «em falta» mesmo depois de «Vozes automáticas».
                    cdata["ref_audio"] = ""
                    cdata["ref_text"] = ""
            if cdata.get("bank_voice"):
                limpas += 1
            cdata["bank_voice"] = ""
            cdata["bank_stamp"] = ""

        # O banco_voice fica vazio para todas as automáticas antes do
        # sorteio; o que mudar a partir daqui é o que precisa de âncora.
        antes = {
            cid: str(cdata.get("bank_voice") or "")
            for cid, cdata in self.characters.items()
            if isinstance(cdata, dict)
        }
        atribuidas = self._attribute_bank_voices()
        alvos = [
            cid for cid, cdata in self.characters.items()
            if isinstance(cdata, dict) and cdata.get("bank_voice")
            and str(cdata.get("bank_voice")) != antes.get(cid, "")
            and self.voice_mode_of(cdata) != "design"
        ]
        self.persist_voices("vozes do banco reatribuídas")
        self.ui_render_characters()
        self.log(
            f"🎲 Vozes do banco: {atribuidas} personagem(ns) com voz nova "
            f"({limpas} atribuição(ões) automática(s) refeita(s))."
        )
        if alvos:
            self.prepare_bank_anchors(alvos)
        if not atribuidas:
            self.log(
                "ℹ️ Nenhuma personagem precisou de voz nova — o banco não tem "
                "voz para as personagens sem escolha manual, ou o motor ativo "
                "não usa o banco."
            )

    def _pick_bank_voice(self, char_id: str):
        """Abre o banco e fixa a voz escolhida à mão (ou volta à automática).

        A voz automática sai da descrição e pode mudar quando o banco cresce;
        uma escolha manual fica gravada em `bank_voice_manual` e o algoritmo
        respeita-a mesmo que a categoria etária da voz não seja a da
        personagem (é o utilizador a decidir). O áudio só é copiado para a
        âncora no próximo ▶/GERAR — o estado fica «voz do banco» até lá.
        """
        cdata = self.characters.get(char_id)
        if not isinstance(cdata, dict):
            return
        from tts import voice_bank
        from ui.qt_voice_picker import VoiceBankDialog

        dialogo = VoiceBankDialog(
            self, current=str(cdata.get("bank_voice") or ""),
            personagem=str(cdata.get("name") or char_id),
            on_play=self._play_audio_file,
        )
        if dialogo.exec() != QDialog.DialogCode.Accepted:
            return

        entrada = None
        if dialogo.chosen == "":
            cdata["bank_voice"] = ""
            cdata["bank_voice_manual"] = False
            cdata["bank_stamp"] = ""
            self.log(
                f"↺ «{cdata.get('name') or char_id}»: voz do banco volta a "
                "ser escolhida pela descrição."
            )
        else:
            entrada = voice_bank.entrada_por_id(str(dialogo.chosen))
            cdata["bank_voice"] = str(dialogo.chosen)
            cdata["bank_voice_manual"] = True
            cdata["bank_stamp"] = ""
            cdata["voice_mode"] = "clone"
            row = self._char_rows.get(char_id)
            if row:
                row["mode"].setCurrentText("clone")
            self.log(
                f"🎙️ «{cdata.get('name') or char_id}» → "
                f"{voice_bank.descricao_da_voz(entrada)}"
            )
        self.persist_voices(f"voz do banco de {char_id} escolhida no painel")

        row = self._char_rows.get(char_id)
        if row:
            if entrada is not None:
                row["wav_label"].setText(
                    f"🎙️ {entrada.get('nome') or entrada.get('id')}"
                )
                row["wav_label"].setToolTip(
                    voice_bank.descricao_da_voz(entrada)
                )
                row["wav_label"].setStyleSheet(
                    "color:#b3a8ff;font-size:10px;"
                )
            else:
                row["wav_label"].setText("")
                row["wav_label"].setToolTip("")
        self._sync_char_voice_status(char_id)

    def _select_wav_for_char(self, char_id: str):
        path, _ = QFileDialog.getOpenFileName(self, "Selecionar WAV", "", "WAV (*.wav)")
        if not path:
            return
        try:
            out = self.set_character_reference(char_id, path)
        except Exception as exc:
            self.log(f"❌ Erro ao preparar áudio: {exc}")
            return
        row = self._char_rows.get(char_id)
        if row:
            row["wav_label"].setText(f"✅ {Path(out).name}")
            row["wav_label"].setStyleSheet("color:#2ecc71;font-size:10px;")
            row["mode"].setCurrentText("clone")
            self._sync_char_voice_status(char_id)

    def _preview_character(self, char_id: str):
        self.ui_read_character_values()
        threading.Thread(target=self.preview_character, args=(char_id,), daemon=True).start()

    # ── sons ──────────────────────────────────────────────────────────────
    def ui_render_sounds(self):
        _clear_layout(self.sound_layout)
        self._sound_ui.clear()

        total_sounds = sum(len(ev.get("sounds", [])) for ev in self.sound_events)
        total_music = sum(1 for ev in self.sound_events if ev.get("music"))
        total_voice_fx = sum(len(ev.get("voice_effects", []) or [])
                             for ev in self.sound_events)
        summary = (f"🔊 {total_sounds} efeitos sonoros   "
                   f"🎵 {total_music} momentos musicais detetados")
        if total_voice_fx:
            summary += f"   🎙️ {total_voice_fx} efeito(s) de voz"

        # Janelas da narração para mostrar onde cada efeito vai cair. Um erro
        # aqui não pode impedir o painel de desenhar.
        try:
            context = self.sound_cue_preview()
        except Exception as exc:
            logger.debug("Pré-visualização dos instantes indisponível: %s", exc)
            context = None
        preview_text = preview_summary(context)
        if preview_text:
            summary += f"\n⏱ {preview_text}"
        self.sound_summary.setText(summary)

        for idx, (seg, ev) in enumerate(zip(self.segments, self.sound_events)):
            sounds = ev.get("sounds", [])
            music = ev.get("music")
            voice_effects = ev.get("voice_effects", []) or []
            if not sounds and not music and not voice_effects:
                continue

            frame = QFrame()
            frame.setObjectName("soundSegment")
            frame_layout = QVBoxLayout(frame)
            frame_layout.setContentsMargins(6, 4, 6, 6)
            frame_layout.setSpacing(2)

            preview = str(seg.get("text", ""))[:60].replace("\n", " ")
            header = QLabel(f"[{idx + 1}] {preview}…")
            header.setStyleSheet("color:#7f8c8d;font-family:Consolas;font-size:10px;")
            frame_layout.addWidget(header)

            entry = {
                "sounds": [], "music": None,
                "voice_effects": list(voice_effects),
            }

            for sound in sounds:
                row, widgets = self._sound_row(sound, idx, context)
                frame_layout.addWidget(row)
                entry["sounds"].append({"ev": sound, **widgets})

            for effect in voice_effects:
                frame_layout.addWidget(self._voice_effect_row(effect))

            if music:
                row, widgets = self._music_row(music)
                frame_layout.addWidget(row)
                entry["music"] = {"ev": music, **widgets}

            self._sound_ui[idx] = entry
            self.sound_layout.addWidget(frame)

        if not self._sound_ui:
            placeholder = QLabel("Clica em 'Re-analisar Sons' após a análise do livro.")
            placeholder.setObjectName("placeholder")
            placeholder.setAlignment(Qt.AlignmentFlag.AlignCenter)
            self.sound_layout.addWidget(placeholder)

    @staticmethod
    def _sound_found(name: str, music: bool = False) -> bool:
        try:
            from cinema.sound_db import get_db
            db = get_db()
            return (db.find_music(name) if music
                    else db.find_effect(name)) is not None
        except Exception:
            return False

    def _sound_status(self, row_layout, name: str, music: bool = False):
        found = self._sound_found(name, music)
        label = QLabel("✅" if found else "❌ não encontrado")
        label.setStyleSheet("color:#2ecc71;" if found else "color:#e74c3c;")
        label.setFixedWidth(105)
        row_layout.addWidget(label)
        if not found:
            button = QPushButton("⬇️")
            button.setFixedWidth(30)
            button.setToolTip("Descarregar este som do Openverse")
            button.clicked.connect(
                lambda _checked=False, n=name, m=music:
                self.download_sound_by_name(n, "music" if m else "sfx")
            )
            row_layout.addWidget(button)
        return label

    @staticmethod
    def _voice_effect_row(effect) -> QFrame:
        row = QFrame()
        row.setObjectName("voiceEffectRow")
        row_layout = QHBoxLayout(row)
        row_layout.setContentsMargins(6, 3, 6, 3)
        row_layout.setSpacing(6)

        if isinstance(effect, dict):
            name = str(effect.get("effect") or effect.get("name") or "")
            label = str(effect.get("label_pt") or effect_label(name))
            description = str(effect.get("description_pt") or "")
            intensity = effect.get("intensity", "")
        else:
            name = str(effect)
            label, description, intensity = effect_label(name), "", ""

        icon = QLabel("🎙️")
        icon.setFixedWidth(22)
        row_layout.addWidget(icon)

        name_label = _thin_label(f"{label} (na voz)", "#8ecae6", 10)
        name_label.setFixedWidth(170)
        row_layout.addWidget(name_label)

        row_layout.addWidget(_thin_label(description, "#95a5a6", 10), 1)

        if intensity != "":
            try:
                intensity_text = f"intensidade {float(intensity):.0%}"
            except (TypeError, ValueError):
                intensity_text = ""
            if intensity_text:
                row_layout.addWidget(_thin_label(intensity_text, "#3498db", 10))

        row_layout.addWidget(_thin_label("✅ aplicado à voz", "#2ecc71", 10))
        return row

    def _sound_row(self, ev: dict, seg_idx: int = -1, context: dict | None = None):
        row = QFrame()
        row.setObjectName("soundRow")
        row_layout = QHBoxLayout(row)
        row_layout.setContentsMargins(6, 3, 6, 3)
        row_layout.setSpacing(6)

        icon = QLabel("🔊")
        icon.setFixedWidth(22)
        row_layout.addWidget(icon)

        name_edit = QLineEdit(str(ev.get("sound", "")))
        name_edit.setFixedWidth(150)
        row_layout.addWidget(name_edit)

        desc = _thin_label(str(ev.get("description_pt", "")), "#95a5a6", 10)
        row_layout.addWidget(desc, 1)

        duration_text = f"⏱ {sfx_duration_seconds(ev):.1f}s"
        row_layout.addWidget(_thin_label(duration_text, "#3498db", 10))

        position = QComboBox()
        position.addItems(["before", "during", "after"])
        position.setCurrentText(ev.get("position", "during"))
        position.setFixedWidth(95)
        row_layout.addWidget(position)

        # Offset manual: segundos de texto natural até o efeito entrar. A
        # análise não traz este valor (o modelo não sabe cronometrar), pelo que
        # é aqui que o utilizador o prende à palavra certa.
        offset = QDoubleSpinBox()
        offset.setRange(0.0, SFX_OFFSET_MAX_S)
        offset.setDecimals(1)
        offset.setSingleStep(0.1)
        offset.setSuffix(" s")
        offset.setFixedWidth(78)
        offset.setToolTip(
            "Segundos de fala até este efeito entrar (0 = começa com a fala).\n"
            "A velocidade global da narração é aplicada por cima deste valor."
        )
        offset.setValue(float(sfx_offset_seconds(ev)))
        row_layout.addWidget(offset)

        instant = _thin_label(instant_label(None), "#c98b4b", 10)
        instant.setFixedWidth(102)
        row_layout.addWidget(instant)

        volume = QSlider(Qt.Orientation.Horizontal)
        volume.setRange(-30, 0)
        volume.setValue(int(ev.get("volume", -10)))
        volume.setFixedWidth(80)
        row_layout.addWidget(volume)

        self._sound_status(row_layout, str(ev.get("sound", "")))

        def refresh(*_args):
            """Grava o offset no evento e atualiza o instante mostrado."""
            set_sfx_offset(ev, offset.value())
            offset.setEnabled(position.currentText() == "during")
            self._refresh_sound_instant(
                instant, segment_index=seg_idx, name=name_edit.text(),
                duration=sfx_duration_seconds(ev),
                position=position.currentText(),
                offset_s=float(offset.value()), context=context,
            )

        name_edit.textChanged.connect(refresh)
        position.currentTextChanged.connect(refresh)
        offset.valueChanged.connect(refresh)
        refresh()

        return row, {
            "name": name_edit, "pos": position, "vol": volume,
            "offset": offset, "instant": instant,
        }

    def _refresh_sound_instant(self, label: QLabel, *, segment_index: int,
                               name: str, duration: float, position: str,
                               offset_s: float, context: dict | None) -> None:
        """Reescreve o rótulo do instante de um efeito sonoro.

        O cálculo vem do controlador (`sound_cue_instant`), que usa a mesma
        regra do exportador — o painel não cronometra nada por conta própria.
        """
        info = None
        try:
            info = self.sound_cue_instant(
                segment_index, name=name, duration=duration,
                position=position, offset_s=offset_s, context=context,
            )
        except Exception as exc:
            logger.debug("Instante indisponível no painel: %s", exc)
        label.setText(instant_label(info))
        label.setStyleSheet(f"color:{instant_color(info)};font-size:10px;")
        label.setToolTip(instant_tooltip(info))

    def _music_row(self, music: dict):
        row = QFrame()
        row.setObjectName("musicRow")
        row_layout = QHBoxLayout(row)
        row_layout.setContentsMargins(6, 3, 6, 3)
        row_layout.setSpacing(6)

        icon = QLabel("🎵")
        icon.setFixedWidth(22)
        row_layout.addWidget(icon)

        name_edit = QLineEdit(str(music.get("music", "")))
        name_edit.setFixedWidth(170)
        row_layout.addWidget(name_edit)

        row_layout.addWidget(_thin_label("Música de fundo", "#9b59b6", 10), 1)

        duration = music.get("music_duration", 10.0)
        row_layout.addWidget(_thin_label(f"⏱ {float(duration):.0f}s", "#3498db", 10))

        position = QComboBox()
        position.addItems(["during"])
        position.setEnabled(False)
        position.setFixedWidth(95)
        row_layout.addWidget(position)

        volume = QSlider(Qt.Orientation.Horizontal)
        volume.setRange(-40, -5)
        volume.setValue(int(music.get("music_volume", -20)))
        volume.setFixedWidth(90)
        row_layout.addWidget(volume)

        self._sound_status(
            row_layout, str(music.get("music", "")), music=True
        )

        return row, {"name": name_edit, "vol": volume}

    def ui_read_character_values(self):
        for cid, row in self._char_rows.items():
            cdata = self.characters.get(cid)
            if not isinstance(cdata, dict):
                continue
            if row.get("cdata") is not cdata:
                # Linhas desenhadas para outro elenco (ex.: acabou de carregar
                # outro livro): as descrições de lá não podem substituir as
                # deste elenco — mesmo que o id coincida ("narrator").
                continue
            name = row["name"].text().strip()
            if name:
                cdata["name"] = name
            desc = row["desc"].text().strip()
            if desc:
                cdata["description"] = desc
            cdata["voice_mode"] = row["mode"].currentText()

    def ui_read_sound_values(self):
        out = []
        for idx, ev in enumerate(self.sound_events):
            entry = self._sound_ui.get(idx)
            if entry is None:
                out.append({
                    "sounds": list(ev.get("sounds", [])),
                    "voice_effects": list(ev.get("voice_effects", []) or []),
                    "music": ev.get("music"),
                })
                continue

            sounds = []
            for item in entry["sounds"]:
                new_ev = dict(item["ev"])
                new_ev["sound"] = item["name"].text()
                new_ev["position"] = item["pos"].currentText()
                new_ev["volume"] = item["vol"].value()
                if item.get("offset") is not None:
                    # `offset_s` e `offset_ms` têm de ficar iguais: a timeline
                    # prefere os milissegundos da análise.
                    set_sfx_offset(new_ev, item["offset"].value())
                sounds.append(new_ev)

            music = ev.get("music")
            if entry.get("music") and music:
                music = dict(music)
                music["music"] = entry["music"]["name"].text()
                music["music_volume"] = entry["music"]["vol"].value()

            out.append({
                "sounds": sounds,
                "voice_effects": list(ev.get("voice_effects", []) or []),
                "music": music,
            })
        return out

    # ── diálogos (sempre na thread da GUI) ────────────────────────────────
    def _on_ui_thread(self, fn):
        if threading.current_thread() is threading.main_thread():
            fn()
        else:
            self.ui_after(0, fn)

    def ui_ask_yes_no(self, title, message):
        result = {"value": False}

        def ask():
            result["value"] = QMessageBox.question(
                self, title, message,
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.Yes,
            ) == QMessageBox.StandardButton.Yes

        if threading.current_thread() is threading.main_thread():
            ask()
        else:
            done = threading.Event()

            def scheduled():
                try:
                    ask()
                finally:
                    done.set()

            self.ui_after(0, scheduled)
            done.wait(300)
        return result["value"]

    def ui_confirm_export_incomplete(self, title, message):
        """Pergunta de exportação com falhas: "Não" por omissão, sem limite.

        Exportar um livro incompleto tem de ser uma escolha explícita: um
        Enter no diálogo não pode confirmar e a pergunta não expira.
        """
        def ask():
            return QMessageBox.question(
                self, title, message,
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No,
            ) == QMessageBox.StandardButton.Yes

        if threading.current_thread() is threading.main_thread():
            return ask()
        result = {"value": False}
        done = threading.Event()

        def scheduled():
            try:
                result["value"] = ask()
            finally:
                done.set()

        self.ui_after(0, scheduled)
        done.wait()
        return result["value"]

    def ui_show_warning(self, title, message):
        self._on_ui_thread(lambda: QMessageBox.warning(self, title, message))

    def ui_show_error(self, title, message):
        self._on_ui_thread(lambda: QMessageBox.critical(self, title, message))

    def ui_show_info(self, title, message):
        self._on_ui_thread(lambda: QMessageBox.information(self, title, message))

    def ui_show_chapters(self, chapters, exact):
        """Tabela dos capítulos previstos, com os títulos editáveis."""
        self._on_ui_thread(lambda: self._open_chapters_dialog(chapters, exact))

    def _open_chapters_dialog(self, chapters, exact):
        dialog = QDialog(self)
        dialog.setWindowTitle("Capítulos do audiobook")
        # Alto o suficiente para mostrar os capítulos sem scroll, mas com
        # tecto para não passar do ecrã num livro de 60 capítulos.
        dialog.resize(780, max(420, min(660, 260 + 30 * len(chapters))))
        layout = QVBoxLayout(dialog)
        layout.setContentsMargins(14, 12, 14, 12)
        layout.setSpacing(10)

        note = QLabel(
            "Tempos exatos da última exportação Cinema deste livro."
            if exact else
            "Tempos estimados a partir do texto (a timeline real é medida "
            "ao gerar). A divisão e os títulos, esses, são os definitivos."
        )
        note.setWordWrap(True)
        note.setObjectName("hint")
        layout.addWidget(note)

        table = QTableWidget(len(chapters), 3, dialog)
        table.setHorizontalHeaderLabels(["TÍTULO", "INÍCIO", "DURAÇÃO"])
        table.verticalHeader().setVisible(False)
        table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        header = table.horizontalHeader()
        header.setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        header.setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(2, QHeaderView.ResizeMode.ResizeToContents)
        for row, chapter in enumerate(chapters):
            title = QTableWidgetItem(str(chapter.get("title") or ""))
            title.setToolTip("Duplo clique para corrigir o título")
            table.setItem(row, 0, title)
            start = float(chapter.get("start") or 0.0)
            end = float(chapter.get("end") or start)
            for column, text in ((1, format_hms(start)),
                                 (2, format_hms(end - start))):
                cell = QTableWidgetItem(text)
                cell.setFlags(cell.flags() & ~Qt.ItemFlag.ItemIsEditable)
                cell.setTextAlignment(Qt.AlignmentFlag.AlignRight
                                      | Qt.AlignmentFlag.AlignVCenter)
                table.setItem(row, column, cell)
        layout.addWidget(table, 1)

        total_seconds = sum(
            float(chapter.get("end") or 0.0) - float(chapter.get("start") or 0.0)
            for chapter in chapters
        )
        total = QLabel(
            f"{len(chapters)} capítulos · total {format_hms(total_seconds)}"
        )
        total.setObjectName("hint")
        layout.addWidget(total)

        buttons = QHBoxLayout()
        buttons.addStretch(1)
        btn_close = QPushButton("Fechar")
        btn_close.clicked.connect(dialog.reject)
        buttons.addWidget(btn_close)
        btn_save = QPushButton("Guardar títulos")
        btn_save.setObjectName("btnGenerate")
        btn_save.setToolTip(
            "Os títulos ficam ao lado da análise e são aplicados na próxima "
            "exportação; os tempos continuam a ser os medidos no áudio."
        )

        def save_titles():
            titles = []
            for row in range(table.rowCount()):
                item = table.item(row, 0)
                titles.append(item.text() if item is not None else "")
            if self.save_chapter_titles(titles):
                dialog.accept()

        btn_save.clicked.connect(save_titles)
        buttons.addWidget(btn_save)
        layout.addLayout(buttons)
        dialog.exec()

    # ── seleção de ficheiros ──────────────────────────────────────────────
    def ui_choose_book(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Selecionar Livro", self.dialog_dir("book"),
            "Livros (*.txt *.pdf *.epub *.mobi *.azw3 *.docx);;"
            "Texto (*.txt);;PDF (*.pdf);;EPUB (*.epub);;Todos (*)",
        )
        return path

    def ui_choose_cover(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Selecionar Capa", self.dialog_dir("cover"),
            "Imagens (*.jpg *.jpeg *.png *.webp *.bmp);;Todos (*)",
        )
        return path

    def ui_choose_analysis(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Selecionar Análise",
            self.dialog_dir("analysis") or str(ANALYSIS_DIR),
            "Análises JSON (*.analysis.json);;JSON (*.json);;Todos (*)",
        )
        return path

    def ui_choose_cast_sheet_path(self, default_name):
        path, _ = QFileDialog.getSaveFileName(
            self, "Guardar folha de elenco",
            str(Path(self.dialog_dir("cast") or OUTPUT_DIR) / default_name),
            "Folha de elenco (*.csv);;Todos (*)",
        )
        return path


def run() -> int:
    app = QApplication.instance() or QApplication(sys.argv)
    app.setStyle("Fusion")
    app.setStyleSheet(DARK_QSS)
    window = QtAudiobookWindow()
    window.show()
    return app.exec()
