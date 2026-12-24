# ui/qt_voice_picker.py
# ─── Escolher à mão a voz do banco de uma personagem ─────────────────────────
#
# O banco escolhe sozinho pela descrição (género + idade). Este diálogo é a
# válvula de escape: com o catálogo do Gemini Studio importado, o utilizador
# pode querer uma voz específica — uma avó que soe à Dona Deolinda,
# um narrador que seja o António Valente — sem reescrever a descrição da
# personagem. A escolha fica em `bank_voice` e `bank_voice_manual`, pelo que o
# algoritmo não a substitui nas próximas execuções; «Automática» devolve a
# personagem ao algoritmo.

from __future__ import annotations

from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import (
    QAbstractItemView, QComboBox, QDialog, QHBoxLayout, QHeaderView, QLabel,
    QLineEdit, QPushButton, QTableWidget, QTableWidgetItem, QVBoxLayout,
)

from tts import voice_bank


def _idade_texto(entrada: dict) -> str:
    idade = voice_bank.idade_valida(entrada.get("idade"))
    return f"{idade} anos" if idade else "—"


def _duracao_texto(entrada: dict) -> str:
    try:
        return f"{float(entrada.get('duracao_s') or 0):.1f}s"
    except (TypeError, ValueError):
        return "—"


def _pesquisa(entrada: dict) -> str:
    """Texto pesquisável de uma voz (nome, id, sotaque, timbre, papel)."""
    campos = (
        entrada.get("nome"), entrada.get("id"), entrada.get("sotaque"),
        entrada.get("timbre"), entrada.get("papel"),
        entrada.get("categoria"), voice_bank.ROTULOS.get(
            str(entrada.get("categoria") or ""), ""),
    )
    return " ".join(str(c or "") for c in campos).casefold()


class VoiceBankDialog(QDialog):
    """Lista o banco de vozes e devolve a escolhida em `chosen`.

    ``chosen`` fica a ``None`` se o diálogo for cancelado, a ``""`` quando o
    utilizador escolhe «Automática» e ao id da voz quando escolhe uma.
    """

    def __init__(self, parent=None, *, current: str = "",
                 personagem: str = "", on_play=None):
        super().__init__(parent)
        self.setWindowTitle("Escolher voz do banco")
        self.resize(980, 560)
        self.chosen: str | None = None
        self._current = str(current or "")
        self._personagem = str(personagem or "")
        self._on_play = on_play
        self._entradas = sorted(
            (v for v in voice_bank.vozes() if isinstance(v, dict)),
            key=lambda v: (
                voice_bank.CATEGORIAS.index(v["categoria"])
                if v.get("categoria") in voice_bank.CATEGORIAS else 99,
                voice_bank.idade_valida(v.get("idade")) or 999,
                str(v.get("nome") or v.get("id") or "").casefold(),
            ),
        )
        self._linhas: list[dict] = []
        self._build()

    # ── construção ────────────────────────────────────────────────────────
    def _build(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(14, 12, 14, 12)
        layout.setSpacing(8)

        titulo = QLabel(
            "Vozes do banco PT-PT"
            + (f" — para «{self._personagem}»" if self._personagem else "")
        )
        titulo.setStyleSheet("font-size:15px;font-weight:700;color:#f6f8ff;")
        layout.addWidget(titulo)

        contagem = voice_bank.resumo()
        resumo = " · ".join(
            f"{voice_bank.ROTULOS.get(c, c)}: {n}"
            for c, n in contagem.items() if n
        )
        ajuda = QLabel(
            "A escolha é usada em modo «clone» (a gravação é clonada) e não é "
            "substituída pelo algoritmo; em «design», o prompt da voz é usado "
            "como descrição. «Automática» volta a escolher pela descrição da "
            "personagem.\n" + resumo
        )
        ajuda.setWordWrap(True)
        ajuda.setStyleSheet("color:#9aa5bd;font-size:11px;")
        layout.addWidget(ajuda)

        filtros = QHBoxLayout()
        self.search = QLineEdit()
        self.search.setPlaceholderText(
            "Procurar por nome, sotaque, timbre, papel ou id…"
        )
        self.search.textChanged.connect(self._render)
        filtros.addWidget(self.search, 1)

        self.category = QComboBox()
        self.category.addItem("Todas as categorias", "")
        for categoria in voice_bank.CATEGORIAS:
            if any(v.get("categoria") == categoria for v in self._entradas):
                self.category.addItem(
                    f"{voice_bank.ROTULOS.get(categoria, categoria)} "
                    f"({contagem.get(categoria, 0)})",
                    categoria,
                )
        self.category.currentIndexChanged.connect(self._render)
        filtros.addWidget(self.category)
        layout.addLayout(filtros)

        self.table = QTableWidget(0, 6)
        self.table.setHorizontalHeaderLabels(
            ["NOME", "CATEGORIA", "IDADE", "SOTAQUE", "PAPEL", "DURAÇÃO"]
        )
        self.table.setSelectionBehavior(
            QAbstractItemView.SelectionBehavior.SelectRows
        )
        self.table.setSelectionMode(
            QAbstractItemView.SelectionMode.SingleSelection
        )
        self.table.setEditTriggers(
            QAbstractItemView.EditTrigger.NoEditTriggers
        )
        self.table.verticalHeader().setVisible(False)
        self.table.setAlternatingRowColors(True)
        self.table.setShowGrid(False)
        # Larguras fixas à vista (o texto longo é elidido, com tooltip):
        # `ResizeToContents` dava 1300 px de colunas para uma janela de 980 e
        # obrigava a fazer scroll horizontal para chegar ao botão da duração.
        cabecalho = self.table.horizontalHeader()
        for coluna, largura in ((0, 160), (1, 140), (2, 70), (3, 190), (5, 80)):
            cabecalho.setSectionResizeMode(
                coluna, QHeaderView.ResizeMode.Interactive
            )
            self.table.setColumnWidth(coluna, largura)
        cabecalho.setSectionResizeMode(4, QHeaderView.ResizeMode.Stretch)
        self.table.itemSelectionChanged.connect(self._update_buttons)
        self.table.doubleClicked.connect(lambda _index: self._usar())
        self.table.setStyleSheet(
            "QTableWidget{background:#11151e;alternate-background-color:#151a26;"
            "border:1px solid #212838;border-radius:8px;gridline-color:#212838;}"
            "QHeaderView::section{background:#1a2030;color:#9aa5bd;border:0;"
            "padding:6px;font-weight:600;}"
            "QTableWidget::item{padding:4px;}"
            "QTableWidget::item:selected{background:#2a2450;color:#ffffff;}"
        )
        layout.addWidget(self.table, 1)

        self.detail = QLabel("Seleciona uma voz para ver os detalhes.")
        self.detail.setWordWrap(True)
        self.detail.setStyleSheet("color:#9aa5bd;font-size:11px;")
        layout.addWidget(self.detail)

        botoes = QHBoxLayout()
        self.btn_play = QPushButton("▶ Ouvir")
        self.btn_play.clicked.connect(self._ouvir)
        self.btn_play.setEnabled(False)
        botoes.addWidget(self.btn_play)

        self.btn_auto = QPushButton("↺ Automática")
        self.btn_auto.setToolTip(
            "Limpa a escolha manual: o algoritmo volta a decidir pela descrição "
            "da personagem."
        )
        self.btn_auto.clicked.connect(self._automatica)
        botoes.addWidget(self.btn_auto)
        botoes.addStretch(1)

        self.btn_cancel = QPushButton("Cancelar")
        self.btn_cancel.clicked.connect(self.reject)
        botoes.addWidget(self.btn_cancel)

        self.btn_use = QPushButton("Usar esta voz")
        self.btn_use.setDefault(True)
        self.btn_use.setEnabled(False)
        self.btn_use.setStyleSheet(
            "QPushButton{background:#6c5ce7;border:1px solid #8d7cf7;"
            "font-weight:600;}QPushButton:hover{background:#7c6cf5;}"
        )
        self.btn_use.clicked.connect(self._usar)
        botoes.addWidget(self.btn_use)
        layout.addLayout(botoes)

        self._render()

    # ── dados ─────────────────────────────────────────────────────────────
    def _render(self) -> None:
        termo = self.search.text().strip().casefold()
        categoria = str(self.category.currentData() or "")
        self._linhas = [
            v for v in self._entradas
            if (not categoria or v.get("categoria") == categoria)
            and (not termo or termo in _pesquisa(v))
        ]
        self.table.setRowCount(len(self._linhas))
        for linha, entrada in enumerate(self._linhas):
            valores = (
                str(entrada.get("nome") or entrada.get("id") or "?"),
                voice_bank.ROTULOS.get(
                    str(entrada.get("categoria") or ""),
                    str(entrada.get("categoria") or "?"),
                ),
                _idade_texto(entrada),
                str(entrada.get("sotaque") or "—"),
                str(entrada.get("papel") or "—"),
                _duracao_texto(entrada),
            )
            for coluna, valor in enumerate(valores):
                item = QTableWidgetItem(valor)
                if coluna in (2, 5):
                    item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                item.setToolTip(
                    f"{voice_bank.descricao_da_voz(entrada)}\n"
                    f"{entrada.get('timbre') or ''}\n"
                    f"{entrada.get('papel') or ''}"
                )
                self.table.setItem(linha, coluna, item)
            if str(entrada.get("id")) == self._current:
                self.table.selectRow(linha)
        if not self._linhas:
            self.detail.setText("Nenhuma voz corresponde ao filtro.")
        self._update_buttons()

    def _selecionada(self) -> dict | None:
        linha = self.table.currentRow()
        if 0 <= linha < len(self._linhas):
            return self._linhas[linha]
        return None

    def _update_buttons(self) -> None:
        entrada = self._selecionada()
        self.btn_use.setEnabled(entrada is not None)
        self.btn_play.setEnabled(entrada is not None and self._on_play is not None)
        if entrada is None:
            return
        texto = voice_bank.descricao_da_voz(entrada)
        if entrada.get("timbre"):
            texto += f" · {entrada['timbre']}"
        if entrada.get("papel"):
            texto += f" · {entrada['papel']}"
        self.detail.setText(texto)

    # ── acções ────────────────────────────────────────────────────────────
    def _ouvir(self) -> None:
        entrada = self._selecionada()
        caminho = str((entrada or {}).get("caminho") or "")
        if caminho and self._on_play is not None:
            self._on_play(caminho)

    def _usar(self) -> None:
        entrada = self._selecionada()
        if entrada is None:
            return
        self.chosen = str(entrada.get("id"))
        self.accept()

    def _automatica(self) -> None:
        self.chosen = ""
        self.accept()
