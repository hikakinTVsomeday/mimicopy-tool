"""
main_ui.py - 耳コピ支援アプリの PySide6 UI

audio_engine.py と結合し、4 つの Zone で構成された画面を提供する。
Zone 1: 全体制御  Zone 2: プレイヤー＆タイムライン
Zone 3: AI 音源分離ミキサー + 楽器検出 (動的 Mute/Solo)  Zone 4: 10 バンドグラフィック EQ
"""

import sys
from pathlib import Path
from typing import Optional

from PySide6.QtCore import Qt, QTimer, Signal, QObject, Slot
from PySide6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QPushButton, QSlider, QLabel, QFileDialog, QProgressBar,
    QGroupBox, QComboBox, QDoubleSpinBox, QTableWidget,
    QTableWidgetItem, QHeaderView, QMessageBox, QSizePolicy, QFrame,
    QScrollArea,
)
from PySide6.QtGui import QPainter, QColor, QPen, QFont
import numpy as np

from audio_engine import (
    AudioEngine, STEM_NAMES, EQ_BANDS, EQ_BAND_LABELS, NUM_EQ_BANDS,
)


# ---------------------------------------------------------------------------
# スレッド安全ブリッジ
# ---------------------------------------------------------------------------
class EngineBridge(QObject):
    separation_progress = Signal(float)
    separation_done = Signal(bool)
    speed_change_done = Signal()


# ---------------------------------------------------------------------------
# 波形表示ウィジェット
# ---------------------------------------------------------------------------
class WaveformWidget(QWidget):
    seeked = Signal(float)

    def __init__(self, parent=None):
        super().__init__(parent)
        self._waveform: Optional[np.ndarray] = None
        self._position: float = 0.0
        self._loop_a: Optional[float] = None
        self._loop_b: Optional[float] = None
        self.setMinimumHeight(100)
        self.setMaximumHeight(140)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)

    def set_waveform(self, data: np.ndarray):
        self._waveform = data
        self.update()

    def set_position(self, ratio: float):
        self._position = max(0.0, min(1.0, ratio))
        self.update()

    def set_loop_markers(self, a: Optional[float], b: Optional[float]):
        self._loop_a = a
        self._loop_b = b
        self.update()

    def mousePressEvent(self, event):
        if event.button() == Qt.LeftButton and self.width() > 0:
            self.seeked.emit(max(0.0, min(1.0, event.position().x() / self.width())))

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        w, h = self.width(), self.height()
        mid = h // 2
        painter.fillRect(0, 0, w, h, QColor(30, 30, 30))
        if self._loop_a is not None and self._loop_b is not None:
            painter.fillRect(int(self._loop_a * w), 0,
                             int((self._loop_b - self._loop_a) * w), h, QColor(80, 80, 40, 80))
        if self._waveform is not None and len(self._waveform) > 0:
            painter.setPen(QPen(QColor(100, 200, 100), 1))
            n = len(self._waveform)
            for i in range(min(n, w)):
                idx = int(i * n / w)
                bar_h = int(self._waveform[idx] * mid * 0.9)
                painter.drawLine(i, mid - bar_h, i, mid + bar_h)
        painter.setPen(QPen(QColor(255, 80, 80), 2))
        painter.drawLine(int(self._position * w), 0, int(self._position * w), h)
        if self._loop_a is not None:
            painter.setPen(QPen(QColor(255, 200, 0), 2))
            painter.drawLine(int(self._loop_a * w), 0, int(self._loop_a * w), h)
        if self._loop_b is not None:
            painter.setPen(QPen(QColor(0, 200, 255), 2))
            painter.drawLine(int(self._loop_b * w), 0, int(self._loop_b * w), h)
        painter.end()


# ---------------------------------------------------------------------------
# 10 バンド グラフィック EQ ウィジェット
# ---------------------------------------------------------------------------
class GraphicEQWidget(QWidget):
    eq_changed = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self._sliders: list[QSlider] = []
        self._labels_val: list[QLabel] = []
        self._preamp_slider: Optional[QSlider] = None
        self._preamp_label: Optional[QLabel] = None
        self._build()
        self.setEnabled(False)

    def _build(self):
        outer = QHBoxLayout(self)
        outer.setSpacing(4)

        # Preamp
        pa_box = QVBoxLayout()
        pa_box.setSpacing(2)
        self._preamp_label = QLabel("0.0")
        self._preamp_label.setAlignment(Qt.AlignCenter)
        self._preamp_label.setFixedWidth(40)
        pa_box.addWidget(self._preamp_label)
        self._preamp_slider = QSlider(Qt.Vertical)
        self._preamp_slider.setRange(-120, 120)
        self._preamp_slider.setValue(0)
        self._preamp_slider.setFixedWidth(30)
        self._preamp_slider.setMinimumHeight(120)
        self._preamp_slider.valueChanged.connect(self._on_preamp_changed)
        pa_box.addWidget(self._preamp_slider, alignment=Qt.AlignHCenter)
        lbl = QLabel("Preamp")
        lbl.setAlignment(Qt.AlignCenter)
        lbl.setStyleSheet("font-size: 10px;")
        pa_box.addWidget(lbl)
        outer.addLayout(pa_box)

        line = QFrame()
        line.setFrameShape(QFrame.VLine)
        line.setFrameShadow(QFrame.Sunken)
        outer.addWidget(line)

        for i in range(NUM_EQ_BANDS):
            col = QVBoxLayout()
            col.setSpacing(2)
            val_lbl = QLabel("0.0")
            val_lbl.setAlignment(Qt.AlignCenter)
            val_lbl.setFixedWidth(38)
            val_lbl.setStyleSheet("font-size: 10px;")
            self._labels_val.append(val_lbl)
            col.addWidget(val_lbl)
            slider = QSlider(Qt.Vertical)
            slider.setRange(-120, 120)
            slider.setValue(0)
            slider.setFixedWidth(28)
            slider.setMinimumHeight(120)
            slider.valueChanged.connect(lambda v, idx=i: self._on_band_changed(idx, v))
            self._sliders.append(slider)
            col.addWidget(slider, alignment=Qt.AlignHCenter)
            freq_lbl = QLabel(EQ_BAND_LABELS[i])
            freq_lbl.setAlignment(Qt.AlignCenter)
            freq_lbl.setStyleSheet("font-size: 10px;")
            col.addWidget(freq_lbl)
            outer.addLayout(col)

    def _on_preamp_changed(self, v):
        self._preamp_label.setText(f"{v / 10:.1f}")
        self.eq_changed.emit()

    def _on_band_changed(self, idx, v):
        self._labels_val[idx].setText(f"{v / 10:.1f}")
        self.eq_changed.emit()

    def get_gains(self) -> list[float]:
        return [s.value() / 10.0 for s in self._sliders]

    def get_preamp(self) -> float:
        return self._preamp_slider.value() / 10.0

    def set_gains(self, gains: list[float], preamp: float = 0.0):
        self.blockSignals(True)
        self._preamp_slider.setValue(int(preamp * 10))
        self._preamp_label.setText(f"{preamp:.1f}")
        for i, g in enumerate(gains):
            if i < len(self._sliders):
                self._sliders[i].setValue(int(g * 10))
                self._labels_val[i].setText(f"{g:.1f}")
        self.blockSignals(False)

    def reset(self):
        self.set_gains([0.0] * NUM_EQ_BANDS, 0.0)


# ---------------------------------------------------------------------------
# 楽器チャンネルウィジェット (動的 Mute/Solo)
# ---------------------------------------------------------------------------
class InstrumentChannelWidget(QWidget):
    mute_toggled = Signal(str, bool)
    solo_toggled = Signal(str, bool)

    def __init__(self, name: str, confidence: float, parent=None):
        super().__init__(parent)
        self._name = name
        self._confidence = confidence
        self._build()

    def _build(self):
        lay = QVBoxLayout(self)
        lay.setContentsMargins(4, 4, 4, 4)
        lay.setSpacing(3)

        name_lbl = QLabel(self._name)
        name_lbl.setAlignment(Qt.AlignCenter)
        name_lbl.setWordWrap(True)
        name_lbl.setStyleSheet("font-size: 11px; font-weight: bold;")
        name_lbl.setFixedWidth(110)
        lay.addWidget(name_lbl)

        conf_pct = int(self._confidence * 100)
        conf_lbl = QLabel(f"{conf_pct}%")
        conf_lbl.setAlignment(Qt.AlignCenter)
        conf_lbl.setStyleSheet("font-size: 10px; color: #888;")
        lay.addWidget(conf_lbl)

        bar = QProgressBar()
        bar.setRange(0, 100)
        bar.setValue(conf_pct)
        bar.setTextVisible(False)
        bar.setFixedHeight(8)
        bar.setStyleSheet("""
            QProgressBar { background: #333; border: 1px solid #555; border-radius: 3px; }
            QProgressBar::chunk { background: qlineargradient(x1:0,y1:0,x2:1,y2:0,stop:0 #4a9; stop:1 #2d7); border-radius: 3px; }
        """)
        lay.addWidget(bar)

        btn_row = QHBoxLayout()
        self.btn_mute = QPushButton("M")
        self.btn_mute.setCheckable(True)
        self.btn_mute.setFixedSize(40, 28)
        self.btn_mute.setStyleSheet("""
            QPushButton { background: #444; color: #ccc; border: 1px solid #666; border-radius: 4px; font-weight: bold; }
            QPushButton:checked { background: #c33; color: white; }
        """)
        self.btn_mute.toggled.connect(lambda c: self.mute_toggled.emit(self._name, c))
        btn_row.addWidget(self.btn_mute)

        self.btn_solo = QPushButton("S")
        self.btn_solo.setCheckable(True)
        self.btn_solo.setFixedSize(40, 28)
        self.btn_solo.setStyleSheet("""
            QPushButton { background: #444; color: #ccc; border: 1px solid #666; border-radius: 4px; font-weight: bold; }
            QPushButton:checked { background: #da3; color: white; }
        """)
        self.btn_solo.toggled.connect(lambda c: self.solo_toggled.emit(self._name, c))
        btn_row.addWidget(self.btn_solo)
        lay.addLayout(btn_row)

    def set_muted(self, m: bool):
        self.btn_mute.blockSignals(True)
        self.btn_mute.setChecked(m)
        self.btn_mute.blockSignals(False)

    def set_solo(self, s: bool):
        self.btn_solo.blockSignals(True)
        self.btn_solo.setChecked(s)
        self.btn_solo.blockSignals(False)


# ---------------------------------------------------------------------------
# メインウィンドウ
# ---------------------------------------------------------------------------
_STEM_STYLE_NORMAL = "QGroupBox { border: 2px solid #555; border-radius: 4px; margin-top: 6px; } QGroupBox::title { subcontrol-origin: margin; left: 6px; }"
_STEM_STYLE_SELECTED = "QGroupBox { border: 2px solid #4a9; border-radius: 4px; margin-top: 6px; background-color: rgba(70,170,150,30); } QGroupBox::title { subcontrol-origin: margin; left: 6px; color: #4a9; }"


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("耳コピ支援ツール")
        self.setMinimumSize(1020, 820)

        self.engine = AudioEngine()
        self.bridge = EngineBridge()
        self.bridge.separation_progress.connect(self._on_separation_progress)
        self.bridge.separation_done.connect(self._on_separation_done)
        self.bridge.speed_change_done.connect(self._on_speed_change_done)

        self._file_loaded = False
        self._selected_eq_id: Optional[int] = None
        self._selected_stem: str = "vocals"  # 現在選択中のステム (EQ対象)
        self._instrument_widgets: list[InstrumentChannelWidget] = []
        self._build_ui()

        self._timer = QTimer(self)
        self._timer.setInterval(33)
        self._timer.timeout.connect(self._update_position)
        self._timer.start()

    # -----------------------------------------------------------------------
    # UI 構築
    # -----------------------------------------------------------------------
    def _build_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        layout = QVBoxLayout(central)
        layout.setSpacing(6)
        layout.addWidget(self._build_zone1())
        layout.addWidget(self._build_zone2())
        layout.addWidget(self._build_zone3())
        layout.addWidget(self._build_zone4())

    # --- Zone 1 ---
    def _build_zone1(self) -> QGroupBox:
        box = QGroupBox("Zone 1: ファイル / AI 解析 / 保存")
        lay = QHBoxLayout(box)

        self.btn_load = QPushButton("音声ファイルを開く")
        self.btn_load.clicked.connect(self._on_load_file)
        lay.addWidget(self.btn_load)

        self.btn_import = QPushButton("ステム読込")
        self.btn_import.clicked.connect(self._on_import_stems)
        lay.addWidget(self.btn_import)

        self.btn_separate = QPushButton("AI 解析（音源分離）")
        self.btn_separate.setEnabled(False)
        self.btn_separate.clicked.connect(self._on_run_separation)
        lay.addWidget(self.btn_separate)

        self.btn_export = QPushButton("ステム保存")
        self.btn_export.setEnabled(False)
        self.btn_export.clicked.connect(self._on_export_stems)
        lay.addWidget(self.btn_export)

        self.btn_settings_export = QPushButton("設定保存")
        self.btn_settings_export.setEnabled(False)
        self.btn_settings_export.setToolTip("楽器/EQ/ミキサー設定を軽量JSONで保存")
        self.btn_settings_export.clicked.connect(self._on_export_settings)
        lay.addWidget(self.btn_settings_export)

        self.btn_settings_import = QPushButton("設定読込")
        self.btn_settings_import.setToolTip("保存した設定JSONを読み込み (再解析不要)")
        self.btn_settings_import.clicked.connect(self._on_import_settings)
        lay.addWidget(self.btn_settings_import)

        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        lay.addWidget(self.progress_bar)

        self.lbl_file = QLabel("ファイル未選択")
        lay.addWidget(self.lbl_file)
        return box

    # --- Zone 2 ---
    def _build_zone2(self) -> QGroupBox:
        box = QGroupBox("Zone 2: プレイヤー＆タイムライン")
        lay = QVBoxLayout(box)

        self.waveform = WaveformWidget()
        self.waveform.seeked.connect(self._on_waveform_seek)
        lay.addWidget(self.waveform)

        ctrl = QHBoxLayout()

        # ▶/⏸ トグルボタン (1つに統合)
        self.btn_play_pause = QPushButton("▶ 再生")
        self.btn_play_pause.setEnabled(False)
        self.btn_play_pause.setMinimumWidth(100)
        self.btn_play_pause.clicked.connect(self._on_play_pause_toggle)
        ctrl.addWidget(self.btn_play_pause)

        self.btn_stop = QPushButton("⏹ 停止")
        self.btn_stop.setEnabled(False)
        self.btn_stop.clicked.connect(self._on_stop)
        ctrl.addWidget(self.btn_stop)
        ctrl.addSpacing(20)
        ctrl.addWidget(QLabel("速度:"))
        self.slider_speed = QSlider(Qt.Horizontal)
        self.slider_speed.setRange(50, 150)
        self.slider_speed.setValue(100)
        self.slider_speed.setTickInterval(10)
        self.slider_speed.setTickPosition(QSlider.TicksBelow)
        self.slider_speed.setEnabled(False)
        self.slider_speed.sliderReleased.connect(self._on_speed_changed)
        ctrl.addWidget(self.slider_speed)
        self.lbl_speed = QLabel("1.00x")
        self.lbl_speed.setMinimumWidth(45)
        ctrl.addWidget(self.lbl_speed)
        self.slider_speed.valueChanged.connect(lambda v: self.lbl_speed.setText(f"{v / 100:.2f}x"))
        lay.addLayout(ctrl)

        row2 = QHBoxLayout()
        self.lbl_time = QLabel("00:00 / 00:00")
        row2.addWidget(self.lbl_time)
        row2.addStretch()
        self.btn_set_a = QPushButton("A 点セット")
        self.btn_set_a.setEnabled(False)
        self.btn_set_a.clicked.connect(self._on_set_a)
        row2.addWidget(self.btn_set_a)
        self.btn_set_b = QPushButton("B 点セット")
        self.btn_set_b.setEnabled(False)
        self.btn_set_b.clicked.connect(self._on_set_b)
        row2.addWidget(self.btn_set_b)
        self.btn_loop = QPushButton("AB ループ: OFF")
        self.btn_loop.setCheckable(True)
        self.btn_loop.setEnabled(False)
        self.btn_loop.toggled.connect(self._on_loop_toggled)
        row2.addWidget(self.btn_loop)
        self.lbl_loop = QLabel("")
        row2.addWidget(self.lbl_loop)
        lay.addLayout(row2)
        return box

    # --- Zone 3: ミキサー + 楽器検出 ---
    def _build_zone3(self) -> QGroupBox:
        box = QGroupBox("Zone 3: AI 音源分離ミキサー / 検出楽器")
        main_lay = QHBoxLayout(box)

        # 左: Demucs 4ステムミキサー (クリックで選択 → EQ対象)
        mixer_lay = QHBoxLayout()
        self._mixer_widgets: dict[str, dict] = {}
        self._stem_boxes: dict[str, QGroupBox] = {}
        labels_map = {"vocals": "Vocals", "bass": "Bass", "drums": "Drums", "other": "Other"}
        for name in STEM_NAMES:
            track_box = QGroupBox(labels_map[name])
            track_box.setCursor(Qt.PointingHandCursor)
            track_box.setStyleSheet(_STEM_STYLE_SELECTED if name == self._selected_stem else _STEM_STYLE_NORMAL)
            # クリックでステム選択
            track_box.mousePressEvent = lambda ev, n=name: self._on_stem_selected(n)
            track_lay = QVBoxLayout(track_box)

            slider = QSlider(Qt.Vertical)
            slider.setRange(0, 200)
            slider.setValue(100)
            slider.setEnabled(False)
            slider.valueChanged.connect(lambda v, n=name: self._on_track_volume(n, v))
            track_lay.addWidget(slider, alignment=Qt.AlignHCenter)
            lbl = QLabel("100%")
            lbl.setAlignment(Qt.AlignCenter)
            track_lay.addWidget(lbl)
            slider.valueChanged.connect(lambda v, l=lbl: l.setText(f"{v}%"))
            btn_mute = QPushButton("Mute")
            btn_mute.setCheckable(True)
            btn_mute.setEnabled(False)
            btn_mute.toggled.connect(lambda c, n=name: self._on_track_mute(n, c))
            track_lay.addWidget(btn_mute)
            btn_solo = QPushButton("Solo")
            btn_solo.setCheckable(True)
            btn_solo.setEnabled(False)
            btn_solo.toggled.connect(lambda c, n=name: self._on_track_solo(n, c))
            track_lay.addWidget(btn_solo)
            self._mixer_widgets[name] = {"slider": slider, "mute": btn_mute, "solo": btn_solo, "label": lbl}
            self._stem_boxes[name] = track_box
            mixer_lay.addWidget(track_box)
        main_lay.addLayout(mixer_lay, stretch=3)

        sep = QFrame()
        sep.setFrameShape(QFrame.VLine)
        sep.setFrameShadow(QFrame.Sunken)
        main_lay.addWidget(sep)

        # 右: 楽器検出パネル (動的 Mute/Solo)
        inst_group = QGroupBox("検出された楽器")
        inst_outer = QVBoxLayout(inst_group)

        self._inst_scroll = QScrollArea()
        self._inst_scroll.setWidgetResizable(True)
        self._inst_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        self._inst_scroll.setVerticalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self._inst_scroll.setMinimumHeight(160)

        self._inst_container = QWidget()
        self._inst_layout = QHBoxLayout(self._inst_container)
        self._inst_layout.setContentsMargins(4, 4, 4, 4)
        self._inst_layout.setSpacing(6)

        self._inst_placeholder = QLabel("ファイルを読み込むと\n自動検出されます")
        self._inst_placeholder.setAlignment(Qt.AlignCenter)
        self._inst_placeholder.setStyleSheet("color: #888; font-size: 12px;")
        self._inst_layout.addWidget(self._inst_placeholder)
        self._inst_layout.addStretch()

        self._inst_scroll.setWidget(self._inst_container)
        inst_outer.addWidget(self._inst_scroll)

        main_lay.addWidget(inst_group, stretch=4)
        return box

    # --- Zone 4: 10 バンドグラフィック EQ (選択中ステムに適用) ---
    def _build_zone4(self) -> QGroupBox:
        box = QGroupBox("Zone 4: グラフィック EQ")
        lay = QVBoxLayout(box)

        # 選択中ステム表示 + EQ テーブル
        top_row = QHBoxLayout()
        self.lbl_eq_target = QLabel("EQ 対象: Vocals")
        self.lbl_eq_target.setStyleSheet("font-weight: bold; font-size: 13px; color: #4a9;")
        top_row.addWidget(self.lbl_eq_target)
        top_row.addStretch()
        lay.addLayout(top_row)

        self.eq_table = QTableWidget(0, 3)
        self.eq_table.setHorizontalHeaderLabels(["ID", "開始(秒)", "終了(秒)"])
        self.eq_table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.eq_table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.eq_table.setSelectionBehavior(QTableWidget.SelectRows)
        self.eq_table.setMaximumHeight(120)
        self.eq_table.currentCellChanged.connect(self._on_eq_row_selected)
        lay.addWidget(self.eq_table)

        form = QHBoxLayout()
        form.addWidget(QLabel("開始:"))
        self.eq_start = QDoubleSpinBox()
        self.eq_start.setRange(0, 9999)
        self.eq_start.setSuffix(" 秒")
        form.addWidget(self.eq_start)
        form.addWidget(QLabel("終了:"))
        self.eq_end = QDoubleSpinBox()
        self.eq_end.setRange(0, 9999)
        self.eq_end.setValue(10)
        self.eq_end.setSuffix(" 秒")
        form.addWidget(self.eq_end)
        # トラック選択は削除 → 選択中ステムに自動適用
        self.btn_add_eq = QPushButton("追加")
        self.btn_add_eq.setEnabled(False)
        self.btn_add_eq.clicked.connect(self._on_add_eq)
        form.addWidget(self.btn_add_eq)
        self.btn_remove_eq = QPushButton("削除")
        self.btn_remove_eq.setEnabled(False)
        self.btn_remove_eq.clicked.connect(self._on_remove_eq)
        form.addWidget(self.btn_remove_eq)
        lay.addLayout(form)

        self.graphic_eq = GraphicEQWidget()
        self.graphic_eq.eq_changed.connect(self._on_graphic_eq_changed)
        lay.addWidget(self.graphic_eq)
        return box

    # -----------------------------------------------------------------------
    # Zone 1 ハンドラ
    # -----------------------------------------------------------------------
    def _on_load_file(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "音声ファイルを選択", "",
            "Audio Files (*.wav *.mp3 *.m4a *.aac *.mp4 *.flac *.ogg *.wma)")
        if not path:
            return
        try:
            waveform = self.engine.load_file(path)
        except Exception as e:
            QMessageBox.critical(self, "エラー", f"ファイル読み込み失敗:\n{e}")
            return
        self._after_file_loaded(waveform, Path(path).name)

        if self.engine.is_separated:
            self._enable_mixer(True)
            self.btn_separate.setEnabled(False)
            self.btn_export.setEnabled(True)
            self.progress_bar.setValue(100)
            self.lbl_file.setText(f"{Path(path).name}  (キャッシュ)")

    def _on_import_stems(self):
        d = QFileDialog.getExistingDirectory(self, "ステムフォルダを選択")
        if not d:
            return
        try:
            waveform = self.engine.import_stems(d)
        except Exception as e:
            QMessageBox.critical(self, "エラー", f"ステム読み込み失敗:\n{e}")
            return
        self._after_file_loaded(waveform, Path(d).name)
        self._enable_mixer(True)
        self.btn_separate.setEnabled(False)
        self.btn_export.setEnabled(True)
        self.progress_bar.setValue(100)

    def _on_export_stems(self):
        d = QFileDialog.getExistingDirectory(self, "保存先フォルダを選択")
        if not d:
            return
        try:
            self.engine.export_stems(d)
            QMessageBox.information(self, "完了", f"ステムを保存しました:\n{d}")
        except Exception as e:
            QMessageBox.critical(self, "エラー", f"保存失敗:\n{e}")

    def _on_export_settings(self):
        path, _ = QFileDialog.getSaveFileName(
            self, "設定ファイルを保存", "settings.json", "JSON Files (*.json)")
        if not path:
            return
        try:
            self.engine.export_settings(path)
            QMessageBox.information(self, "完了", f"設定を保存しました:\n{path}")
        except Exception as e:
            QMessageBox.critical(self, "エラー", f"設定保存失敗:\n{e}")

    def _on_import_settings(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "設定ファイルを選択", "", "JSON Files (*.json)")
        if not path:
            return
        try:
            self.engine.import_settings(path)
            self._rebuild_instrument_panel()
            for name in STEM_NAMES:
                ts = self.engine.get_track_state(name)
                if ts:
                    w = self._mixer_widgets[name]
                    w["slider"].blockSignals(True)
                    w["slider"].setValue(int(ts.volume * 100))
                    w["slider"].blockSignals(False)
                    w["mute"].blockSignals(True)
                    w["mute"].setChecked(ts.muted)
                    w["mute"].blockSignals(False)
                    w["solo"].blockSignals(True)
                    w["solo"].setChecked(ts.solo)
                    w["solo"].blockSignals(False)
            self._refresh_eq_table()
            self.btn_settings_export.setEnabled(True)
            QMessageBox.information(self, "完了", "設定を読み込みました。")
        except Exception as e:
            QMessageBox.critical(self, "エラー", f"設定読み込み失敗:\n{e}")

    def _after_file_loaded(self, waveform, display_name):
        self._file_loaded = True
        self.lbl_file.setText(display_name)
        self.waveform.set_waveform(waveform)
        self.waveform.set_position(0)
        self.btn_separate.setEnabled(True)
        self.btn_play_pause.setEnabled(True)
        self.btn_stop.setEnabled(True)
        self.slider_speed.setEnabled(True)
        self.btn_set_a.setEnabled(True)
        self.btn_set_b.setEnabled(True)
        self.btn_loop.setEnabled(True)
        self.btn_settings_export.setEnabled(True)
        self.btn_settings_import.setEnabled(True)
        self.progress_bar.setValue(0)
        self._rebuild_instrument_panel()

    def _on_run_separation(self):
        self.btn_separate.setEnabled(False)
        self.progress_bar.setValue(0)
        self.engine.run_separation(
            progress_callback=lambda v: self.bridge.separation_progress.emit(v),
            done_callback=lambda ok: self.bridge.separation_done.emit(ok),
        )

    @Slot(float)
    def _on_separation_progress(self, value: float):
        self.progress_bar.setValue(int(value * 100))

    @Slot(bool)
    def _on_separation_done(self, success: bool):
        if success:
            self.progress_bar.setValue(100)
            self._enable_mixer(True)
            self.btn_export.setEnabled(True)
        else:
            QMessageBox.warning(self, "エラー", "AI 音源分離に失敗しました。")
            self.btn_separate.setEnabled(True)
            self.progress_bar.setValue(0)

    def _enable_mixer(self, enabled: bool):
        for name in STEM_NAMES:
            w = self._mixer_widgets[name]
            w["slider"].setEnabled(enabled)
            w["mute"].setEnabled(enabled)
            w["solo"].setEnabled(enabled)
        self.btn_add_eq.setEnabled(enabled)
        self.btn_remove_eq.setEnabled(enabled)

    # -----------------------------------------------------------------------
    # 楽器検出パネル (動的 Mute/Solo)
    # -----------------------------------------------------------------------
    def _rebuild_instrument_panel(self):
        for w in self._instrument_widgets:
            w.setParent(None)
            w.deleteLater()
        self._instrument_widgets.clear()

        if self._inst_placeholder is not None:
            self._inst_placeholder.setParent(None)
            self._inst_placeholder.deleteLater()
            self._inst_placeholder = None

        while self._inst_layout.count():
            item = self._inst_layout.takeAt(0)
            if item.widget():
                item.widget().setParent(None)
                item.widget().deleteLater()

        instruments = self.engine.instruments
        if not instruments:
            lbl = QLabel("楽器が検出されませんでした")
            lbl.setAlignment(Qt.AlignCenter)
            lbl.setStyleSheet("color: #888; font-size: 12px;")
            self._inst_layout.addWidget(lbl)
            self._inst_layout.addStretch()
            return

        for inst in instruments:
            ch = InstrumentChannelWidget(inst.name, inst.confidence)
            ch.set_muted(inst.muted)
            ch.set_solo(inst.solo)
            ch.mute_toggled.connect(self._on_instrument_mute)
            ch.solo_toggled.connect(self._on_instrument_solo)
            self._inst_layout.addWidget(ch)
            self._instrument_widgets.append(ch)
        self._inst_layout.addStretch()

    def _on_instrument_mute(self, name: str, muted: bool):
        self.engine.set_instrument_mute(name, muted)

    def _on_instrument_solo(self, name: str, solo: bool):
        self.engine.set_instrument_solo(name, solo)
        # 排他処理: エンジンが他を解除済み → UI同期
        if solo:
            for w in self._instrument_widgets:
                if w._name != name:
                    w.set_solo(False)

    # -----------------------------------------------------------------------
    # ステム選択 (EQ対象)
    # -----------------------------------------------------------------------
    def _on_stem_selected(self, stem_name: str):
        self._selected_stem = stem_name
        labels_map = {"vocals": "Vocals", "bass": "Bass", "drums": "Drums", "other": "Other"}
        self.lbl_eq_target.setText(f"EQ 対象: {labels_map[stem_name]}")
        # ハイライト更新
        for n, gb in self._stem_boxes.items():
            gb.setStyleSheet(_STEM_STYLE_SELECTED if n == stem_name else _STEM_STYLE_NORMAL)
        # EQ テーブルをこのステム用に更新
        self._refresh_eq_table()

    def _refresh_eq_table(self):
        """選択中ステムの EQ 設定のみテーブルに表示"""
        self.eq_table.setRowCount(0)
        self._selected_eq_id = None
        self.graphic_eq.reset()
        self.graphic_eq.setEnabled(False)
        for s in self.engine.get_eq_settings():
            if s.track == self._selected_stem:
                self._add_eq_row(s)

    # -----------------------------------------------------------------------
    # Zone 2 ハンドラ
    # -----------------------------------------------------------------------
    def _on_play_pause_toggle(self):
        """再生/一時停止をトグル"""
        if self.engine.is_playing:
            self.engine.pause()
            self.btn_play_pause.setText("▶ 再生")
        else:
            self.engine.play()
            self.btn_play_pause.setText("⏸ 一時停止")

    def _on_stop(self):
        self.engine.stop()
        self.waveform.set_position(0)
        self.btn_play_pause.setText("▶ 再生")

    def _on_waveform_seek(self, ratio: float):
        self.engine.seek(ratio * self.engine.duration)

    def _on_speed_changed(self):
        speed = self.slider_speed.value() / 100.0
        self.slider_speed.setEnabled(False)
        self.engine.set_speed(speed, done_callback=lambda: self.bridge.speed_change_done.emit())

    @Slot()
    def _on_speed_change_done(self):
        self.slider_speed.setEnabled(True)

    def _on_set_a(self):
        self.engine.set_loop_a(self.engine.position_seconds)
        self._update_loop_display()

    def _on_set_b(self):
        self.engine.set_loop_b(self.engine.position_seconds)
        self._update_loop_display()

    def _on_loop_toggled(self, checked: bool):
        self.engine.set_loop_enabled(checked)
        self.btn_loop.setText(f"AB ループ: {'ON' if checked else 'OFF'}")
        self._update_loop_display()

    def _update_loop_display(self):
        a, b = self.engine.loop_a, self.engine.loop_b
        parts = []
        if a is not None:
            parts.append(f"A={self._fmt(a)}")
        if b is not None:
            parts.append(f"B={self._fmt(b)}")
        self.lbl_loop.setText("  ".join(parts))
        dur = self.engine.duration
        wa = a / dur if (a is not None and dur > 0) else None
        wb = b / dur if (b is not None and dur > 0) else None
        self.waveform.set_loop_markers(wa, wb)

    # -----------------------------------------------------------------------
    # Zone 3 ハンドラ
    # -----------------------------------------------------------------------
    def _on_track_volume(self, track: str, value: int):
        self.engine.set_track_volume(track, value / 100.0)

    def _on_track_mute(self, track: str, checked: bool):
        self.engine.set_track_mute(track, checked)

    def _on_track_solo(self, track: str, checked: bool):
        self.engine.set_track_solo(track, checked)
        # 排他処理: エンジンが他を解除済み → UI 同期
        if checked:
            for n in STEM_NAMES:
                if n != track:
                    w = self._mixer_widgets[n]
                    w["solo"].blockSignals(True)
                    w["solo"].setChecked(False)
                    w["solo"].blockSignals(False)

    # -----------------------------------------------------------------------
    # Zone 4 ハンドラ (EQ → 選択中ステムに適用)
    # -----------------------------------------------------------------------
    def _on_add_eq(self):
        start = self.eq_start.value()
        end = self.eq_end.value()
        track = self._selected_stem  # 選択中のステムを自動使用
        if end <= start:
            QMessageBox.warning(self, "入力エラー", "終了時間は開始時間より後にしてください。")
            return
        eq_id = self.engine.add_eq_setting(start, end, track)
        settings = self.engine.get_eq_settings()
        added = next((s for s in settings if s.id == eq_id), None)
        if added:
            self._add_eq_row(added)
            self.eq_table.selectRow(self.eq_table.rowCount() - 1)

    def _add_eq_row(self, s):
        row = self.eq_table.rowCount()
        self.eq_table.insertRow(row)
        self.eq_table.setItem(row, 0, QTableWidgetItem(str(s.id)))
        self.eq_table.setItem(row, 1, QTableWidgetItem(f"{s.start_time:.1f}"))
        self.eq_table.setItem(row, 2, QTableWidgetItem(f"{s.end_time:.1f}"))

    def _on_remove_eq(self):
        row = self.eq_table.currentRow()
        if row < 0:
            return
        id_item = self.eq_table.item(row, 0)
        if id_item:
            self.engine.remove_eq_setting(int(id_item.text()))
        self.eq_table.removeRow(row)
        self._selected_eq_id = None
        self.graphic_eq.reset()
        self.graphic_eq.setEnabled(False)

    def _on_eq_row_selected(self, row, col, prev_row, prev_col):
        if row < 0:
            self._selected_eq_id = None
            self.graphic_eq.setEnabled(False)
            return
        id_item = self.eq_table.item(row, 0)
        if id_item is None:
            return
        eq_id = int(id_item.text())
        self._selected_eq_id = eq_id
        settings = self.engine.get_eq_settings()
        s = next((x for x in settings if x.id == eq_id), None)
        if s:
            self.graphic_eq.setEnabled(True)
            self.graphic_eq.set_gains(s.gains, s.preamp)

    def _on_graphic_eq_changed(self):
        if self._selected_eq_id is None:
            return
        gains = self.graphic_eq.get_gains()
        preamp = self.graphic_eq.get_preamp()
        self.engine.update_eq_setting(
            self._selected_eq_id, gains=gains, preamp=preamp,
        )

    # -----------------------------------------------------------------------
    # タイマー
    # -----------------------------------------------------------------------
    def _update_position(self):
        if not self._file_loaded:
            return
        pos = self.engine.position_seconds
        dur = self.engine.duration
        if dur > 0:
            self.waveform.set_position(pos / dur)
        self.lbl_time.setText(f"{self._fmt(pos)} / {self._fmt(dur)}")
        # 再生状態とボタンテキスト同期
        if not self.engine.is_playing and self.btn_play_pause.text().startswith("⏸"):
            self.btn_play_pause.setText("▶ 再生")

    @staticmethod
    def _fmt(seconds: float) -> str:
        m = int(seconds) // 60
        s = int(seconds) % 60
        return f"{m:02d}:{s:02d}"

    def closeEvent(self, event):
        self.engine.cleanup()
        event.accept()


# ---------------------------------------------------------------------------
# エントリーポイント
# ---------------------------------------------------------------------------
def main():
    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    window = MainWindow()
    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
