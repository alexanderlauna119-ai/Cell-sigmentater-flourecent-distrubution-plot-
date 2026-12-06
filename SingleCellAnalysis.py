"""CZI Group Intensity Analyzer
One window that does what the three old scripts did, plus folder groups:

  1. Pick a parent folder. Every subfolder is one condition (one column).
     Folders named like "CPA (#1)", "CPA (#2)", "CPA (#3)" are biological
     replicates and are pooled into one condition "CPA".
  2. Cellpose segments every CZI in every subfolder (GPU if available).
  3. IntDen (integrated density = sum of pixel values) is measured per cell
     (mean / median / area are also available).
  4. Table with one column per subfolder, histogram overlay with gates
     from the negative control, Low/Medium/High populations and
     IntDen normalized to cell number per folder.
  5. Excel export with all tables and the figures.
  6. 'Make overlay images from one CZI' saves figure panels for a single image.
  7. Auto-calibration: per condition (or once for all), a few sample images
     are used to estimate the cell diameter and pick the flow / cellprob
     thresholds and min cell area that give the cleanest masks.
  8. Table: summary + per-cell measurements; significance with post hoc tests;
     bar comparison of a chosen value (IntDen per cell / per area, area,
     cell count, …) with significance brackets.

Install (once, in the environment you run it in):
    pip install PyQt6 aicspylibczi cellpose pandas matplotlib openpyxl scipy tifffile
"""
# --- OpenMP conflict fix (must run before numpy / torch / cellpose are imported) ---
# On Windows, PyTorch ships Intel OpenMP (libiomp5md.dll) while another library in the
# same environment loads LLVM OpenMP (libomp.dll). The second one aborts the whole
# program with "OMP: Error #15", which kills the window mid-click. Allowing both runtimes
# lets the app keep running; limiting threads keeps the two runtimes from competing.
import os as _os
_os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
_os.environ.setdefault("OMP_NUM_THREADS", str(max(1, (_os.cpu_count() or 2) // 2)))
import hashlib
import inspect
import io
import json
import os
import re
import traceback
from pathlib import Path

import numpy as np
import pandas as pd

from PyQt6.QtCore import Qt, QThread, pyqtSignal, QTimer
from PyQt6.QtGui import QImage, QPixmap, QColor, QIcon, QPalette
from PyQt6.QtWidgets import (
    QApplication, QMainWindow, QPushButton, QFileDialog, QLabel, QProgressBar,
    QVBoxLayout, QHBoxLayout, QGridLayout, QWidget, QSpinBox, QDoubleSpinBox,
    QCheckBox, QMessageBox, QSizePolicy, QGroupBox, QComboBox, QListWidget,
    QListWidgetItem, QAbstractItemView, QTableWidget, QTableWidgetItem,
    QHeaderView, QTabWidget, QSplitter, QPlainTextEdit, QScrollArea, QColorDialog,
    QFrame, QToolButton, QButtonGroup, QAbstractSpinBox
)
from PyQt6.QtGui import QFont

import logging
import matplotlib
matplotlib.use("QtAgg")
logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.ticker import ScalarFormatter

PREVIEW_MAX = 1400
OUT_NAME = "_analysis_output"
SKIP_PREFIXES = ("_", ".", "cellpose_output", "extracted_channels")
# calm, print-friendly condition colours (double-click a condition to change)
DEFAULT_COLORS = ["#4C78A8", "#E45756", "#54A24B", "#F58518", "#B279A2",
                  "#72B7B2", "#9D755D", "#EECA3B", "#FF9DA6", "#79706E"]
METRICS = {
    "IntDen (integrated density)": "Integrated",
    "Raw IntDen (no background subtraction)": "RawIntDen",
    "Mean intensity (MFI)": "Mean",
    "Median intensity": "Median",
    "Cell area (µm²)": "Area_um2",
    "Cell area (px)": "Area_px",
}


# ======================================================================
# Look & feel ("Calm light"): light grey window, white cards, one teal accent
# ======================================================================
ACCENT = "#0f8b8d"
ACCENT_DARK = "#0b6f71"
INK = "#1f2933"
MUTED = "#6b7280"
LINE = "#e3e6ea"
BG = "#f4f5f7"

APP_QSS = f"""
QMainWindow, QWidget#root {{ background: {BG}; }}
QWidget {{ color: {INK}; font-size: 10pt; }}
QToolTip {{ background: {INK}; color: white; border: none; padding: 6px; border-radius: 4px; }}
QFrame#card {{ background: white; border: 1px solid {LINE}; border-radius: 8px; }}
QFrame#sidebar {{ background: white; border-right: 1px solid {LINE}; }}
QFrame#brand {{ background: white; border-bottom: 1px solid {LINE}; }}
QLabel#brandbadge {{ background: {ACCENT}; color: white; border-radius: 6px;
    font-weight: 600; font-size: 10pt; }}
QLabel#brandname {{ color: {INK}; font-size: 11pt; font-weight: 600; }}
QFrame#runblock {{ background: #fafbfc; border-top: 1px solid {LINE}; }}
QLabel#section {{ color: {MUTED}; font-size: 8pt; font-weight: 600; letter-spacing: 1px; }}
QLabel#stepnum {{ background: #eef0f3; color: {MUTED}; border-radius: 10px; font-size: 8pt;
                 font-weight: 700; min-width: 20px; max-width: 20px; min-height: 20px; max-height: 20px; }}
QLabel#stepnum[done="true"] {{ background: {ACCENT}; color: white; }}
QLabel#steptitle {{ font-weight: 600; font-size: 10.5pt; }}
QLabel#muted {{ color: {MUTED}; }}
QLabel#pill {{ background: #eef7f7; color: {ACCENT_DARK}; border: 1px solid #cfe7e7;
              border-radius: 6px; padding: 6px 8px; }}
QLabel#cardtitle {{ font-weight: 600; font-size: 11pt; }}
QLabel#chip {{ background: #eef0f3; color: {MUTED}; border-radius: 10px; padding: 3px 10px; }}

QPushButton {{ background: white; border: 1px solid #d5d9de; border-radius: 6px; padding: 6px 12px; }}
QPushButton:hover {{ background: #f3f5f7; }}
QPushButton:pressed {{ background: #e9ecef; }}
QPushButton:disabled {{ color: #a8adb4; background: #f6f7f8; border-color: {LINE}; }}
QPushButton#primary {{ background: {ACCENT}; color: white; border: 1px solid {ACCENT}; font-weight: 600; }}
QPushButton#primary:hover {{ background: {ACCENT_DARK}; }}
QPushButton#primary:disabled {{ background: #9ccfd0; border-color: #9ccfd0; color: white; }}
QPushButton#big {{ padding: 10px 12px; font-size: 10.5pt; }}
QPushButton#flat {{ border: none; background: transparent; color: {ACCENT_DARK}; padding: 4px 6px; text-align: left; }}
QPushButton#flat:hover {{ text-decoration: underline; }}
QPushButton#icon {{ padding: 4px 8px; }}
QPushButton#seg {{ border-radius: 0; padding: 5px 4px; border-left-width: 0; }}
QPushButton#seg[first="true"] {{ border-top-left-radius: 6px; border-bottom-left-radius: 6px; border-left-width: 1px; }}
QPushButton#seg[last="true"] {{ border-top-right-radius: 6px; border-bottom-right-radius: 6px; }}
QPushButton#seg:checked {{ background: #e6f3f3; color: {ACCENT_DARK}; border-color: #9ccfd0; }}

QToolButton#collapse {{ border: none; background: transparent; color: {MUTED}; padding: 4px 0; font-weight: 600; }}
QToolButton#collapse:hover {{ color: {INK}; }}

QComboBox, QSpinBox, QDoubleSpinBox {{ background: white; border: 1px solid #d5d9de; border-radius: 6px;
    padding: 4px 8px; min-height: 22px; }}
QComboBox:hover, QSpinBox:hover, QDoubleSpinBox:hover {{ border-color: #b7bdc4; }}
QComboBox:focus, QSpinBox:focus, QDoubleSpinBox:focus {{ border-color: {ACCENT}; }}
QComboBox:disabled, QSpinBox:disabled, QDoubleSpinBox:disabled {{ color: #a8adb4; background: #f6f7f8; }}
QComboBox::drop-down {{ border: none; width: 22px; }}
QComboBox::down-arrow {{ image: url("{{ICON_DIR}}/down.svg"); width: 10px; height: 10px; }}
QAbstractSpinBox::up-button, QAbstractSpinBox::down-button {{ subcontrol-origin: border; width: 18px;
    border: none; background: transparent; }}
QAbstractSpinBox::up-button {{ subcontrol-position: top right; }}
QAbstractSpinBox::down-button {{ subcontrol-position: bottom right; }}
QAbstractSpinBox::up-arrow {{ image: url("{{ICON_DIR}}/up.svg"); width: 8px; height: 8px; }}
QAbstractSpinBox::down-arrow {{ image: url("{{ICON_DIR}}/down.svg"); width: 8px; height: 8px; }}
QComboBox QAbstractItemView {{ border: 1px solid {LINE}; selection-background-color: #e6f3f3;
    selection-color: {INK}; outline: 0; }}

QCheckBox {{ spacing: 8px; }}
QCheckBox::indicator {{ width: 16px; height: 16px; border: 1px solid #c3c8ce; border-radius: 4px; background: white; }}
QCheckBox::indicator:checked {{ background: {ACCENT}; border-color: {ACCENT}; image: url("{{ICON_DIR}}/check.svg"); }}
QListWidget::indicator {{ width: 15px; height: 15px; border: 1px solid #c3c8ce; border-radius: 4px; background: white; }}
QListWidget::indicator:checked {{ background: {ACCENT}; border-color: {ACCENT}; image: url("{{ICON_DIR}}/check.svg"); }}
QCheckBox::indicator:disabled {{ background: #f0f1f3; }}

QListWidget {{ border: 1px solid {LINE}; border-radius: 6px; background: white; padding: 2px; outline: 0; }}
QListWidget::item {{ padding: 6px 4px; border-radius: 4px; }}
QListWidget::item:selected {{ background: #e6f3f3; color: {INK}; }}

QProgressBar {{ border: none; background: #e9ecef; border-radius: 3px; height: 6px; max-height: 6px; text-align: center; }}
QProgressBar::chunk {{ background: {ACCENT}; border-radius: 3px; }}
QPlainTextEdit {{ border: 1px solid {LINE}; border-radius: 6px; background: #fbfbfc;
    font-family: Consolas, "Cascadia Mono", monospace; font-size: 9pt; }}

QTabWidget::pane {{ border: none; }}
QTabBar::tab {{ background: transparent; color: {MUTED}; padding: 7px 16px; margin-right: 2px;
    border: 1px solid transparent; border-radius: 6px; }}
QTabBar::tab:hover {{ color: {INK}; background: #eceef1; }}
QTabBar::tab:selected {{ background: white; color: {INK}; border: 1px solid {LINE}; font-weight: 600; }}
QTabWidget#subtabs QTabBar::tab {{ padding: 5px 12px; }}

QTableWidget {{ border: none; gridline-color: #f0f1f3; background: white;
    selection-background-color: #e6f3f3; selection-color: {INK}; }}
QHeaderView::section {{ background: #fafbfc; color: {MUTED}; border: none;
    border-bottom: 1px solid {LINE}; padding: 6px 8px; font-weight: 600; }}
QScrollArea {{ border: none; background: transparent; }}
QScrollArea > QWidget,
QScrollArea > QWidget > QWidget {{ background: transparent; }}
QWidget#inspectorWrap {{ background: {BG}; }}
QSplitter::handle {{ background: transparent; }}
QStatusBar {{ background: white; border-top: 1px solid {LINE}; color: {MUTED}; }}
"""

def build_qss():
    """Writes the few tiny icons the style sheet needs and returns the finished style sheet."""
    import tempfile
    d = Path(tempfile.gettempdir()) / "czi_analyzer_icons"
    d.mkdir(exist_ok=True)
    icons = {
        "check.svg": '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 16 16"><path d="M3.5 8.5l3 3 6-7" '
                     'fill="none" stroke="white" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/></svg>',
        "down.svg": '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 10 10"><path d="M2 3.5l3 3 3-3" '
                    'fill="none" stroke="#6b7280" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"/></svg>',
        "up.svg": '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 10 10"><path d="M2 6.5l3-3 3 3" '
                  'fill="none" stroke="#6b7280" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"/></svg>',
    }
    for name, svg in icons.items():
        (d / name).write_text(svg, encoding="utf-8")
    return APP_QSS.replace("{ICON_DIR}", d.as_posix())


MPL_STYLE = {
    "font.family": ["Segoe UI", "Helvetica Neue", "Arial", "DejaVu Sans"],
    "font.size": 10, "axes.titlesize": 11, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "axes.labelsize": 10, "axes.labelcolor": "#374151", "axes.edgecolor": "#9aa0a6",
    "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 1.0,
    "xtick.color": "#4b5563", "ytick.color": "#4b5563", "xtick.direction": "out", "ytick.direction": "out",
    "axes.grid": False, "grid.color": "#eceef1", "grid.linewidth": 0.8,
    "legend.frameon": False, "figure.facecolor": "white", "axes.facecolor": "white",
    "axes.formatter.use_mathtext": True, "axes.formatter.limits": (-3, 4),
}


def make_app_icon():
    """Teal rounded square with white 'LA', same as the sidebar badge."""
    from PyQt6.QtGui import QPainter
    from PyQt6.QtCore import QRectF
    icon = QIcon()
    for size in (16, 24, 32, 48, 64, 128, 256):
        pm = QPixmap(size, size)
        pm.fill(Qt.GlobalColor.transparent)
        p = QPainter(pm)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.setRenderHint(QPainter.RenderHint.TextAntialiasing)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor(ACCENT))
        r = size * 0.18
        p.drawRoundedRect(QRectF(0, 0, size, size), r, r)
        f = QFont("Segoe UI")
        f.setBold(True)
        f.setPixelSize(max(7, int(size * 0.46)))
        p.setFont(f)
        p.setPen(QColor("white"))
        p.drawText(QRectF(0, 0, size, size), Qt.AlignmentFlag.AlignCenter, "LA")
        p.end()
        icon.addPixmap(pm)
    return icon


def card(*, margins=14, spacing=10):
    """White rounded panel. Returns (frame, its QVBoxLayout)."""
    f = QFrame(); f.setObjectName("card")
    v = QVBoxLayout(f); v.setContentsMargins(margins, margins, margins, margins); v.setSpacing(spacing)
    return f, v


def section_label(text):
    l = QLabel(text.upper()); l.setObjectName("section")
    return l


def muted(text, wrap=True):
    l = QLabel(text); l.setObjectName("muted"); l.setWordWrap(wrap)
    return l


def form_rows(rows, label_w=104):
    """Label | widget rows in a tidy grid."""
    w = QWidget(); g = QGridLayout(w); g.setContentsMargins(0, 0, 0, 0)
    g.setHorizontalSpacing(10); g.setVerticalSpacing(8); g.setColumnMinimumWidth(0, label_w)
    g.setColumnStretch(1, 1)
    for r, (lab, wid) in enumerate(rows):
        if lab is None:
            g.addWidget(wid, r, 0, 1, 2)
        else:
            l = QLabel(lab); l.setObjectName("muted")
            g.addWidget(l, r, 0); g.addWidget(wid, r, 1)
    return w


class Collapsible(QWidget):
    """A header you click to fold content away (for rarely used settings)."""
    def __init__(self, title, content, expanded=False):
        super().__init__()
        self.btn = QToolButton(); self.btn.setObjectName("collapse")
        self.btn.setText(title); self.btn.setCheckable(True); self.btn.setChecked(expanded)
        self.btn.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self.btn.setArrowType(Qt.ArrowType.DownArrow if expanded else Qt.ArrowType.RightArrow)
        self.btn.toggled.connect(self._toggle)
        self.content = content; content.setVisible(expanded)
        v = QVBoxLayout(self); v.setContentsMargins(0, 0, 0, 0); v.setSpacing(6)
        v.addWidget(self.btn); v.addWidget(content)

    def _toggle(self, on):
        self.btn.setArrowType(Qt.ArrowType.DownArrow if on else Qt.ArrowType.RightArrow)
        self.content.setVisible(on)


class StepHeader(QWidget):
    """Numbered workflow step; the number turns teal with a check when the step is done."""
    def __init__(self, n, title):
        super().__init__()
        self.n = n
        self.num = QLabel(str(n)); self.num.setObjectName("stepnum")
        self.num.setAlignment(Qt.AlignmentFlag.AlignCenter)
        t = QLabel(title); t.setObjectName("steptitle")
        h = QHBoxLayout(self); h.setContentsMargins(0, 0, 0, 0); h.setSpacing(8)
        h.addWidget(self.num); h.addWidget(t); h.addStretch()

    def set_done(self, done):
        self.num.setText("✓" if done else str(self.n))
        self.num.setProperty("done", "true" if done else "false")
        self.num.style().unpolish(self.num); self.num.style().polish(self.num)


def _sup(n):
    return str(n).translate(str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹"))


def fmt_num(v):
    """Readable numbers: 2.82 × 10⁷ instead of 2.822e+07, thousands separators for counts."""
    if v is None or (isinstance(v, (float, np.floating)) and not np.isfinite(v)):
        return ""
    if isinstance(v, (bool, np.bool_)):
        return str(v)
    if isinstance(v, (int, np.integer)):
        return f"{int(v):,}"
    if isinstance(v, (float, np.floating)):
        a = abs(float(v))
        if a == 0:
            return "0"
        if a >= 1e5 or a < 1e-3:
            e = int(np.floor(np.log10(a)))
            return f"{v / 10 ** e:.3g} × 10{_sup(e)}"
        if a >= 1000:
            return f"{v:,.0f}"
        return f"{v:.4g}"
    return str(v)


# ======================================================================
# GPU / Cellpose
# ======================================================================
def gpu_status():
    try:
        import torch
        if torch.cuda.is_available():
            return True, f"GPU: {torch.cuda.get_device_name(0)}"
        if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            return True, "GPU: Apple Silicon (MPS)"
        return False, "No GPU found (CPU mode)"
    except ImportError:
        return False, "PyTorch not installed (CPU mode)"


def free_gpu_memory():
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass


def cellpose_major_version():
    try:
        from importlib.metadata import version
        return int(version("cellpose").split(".")[0])
    except Exception:
        return 0


_MODEL_CACHE = {}

def get_model(use_gpu, model_name):
    from cellpose import models
    v4 = cellpose_major_version() >= 4
    key = (use_gpu, "cpsam" if v4 else model_name)
    if key not in _MODEL_CACHE:
        if v4:   # Cellpose-SAM has one general model
            _MODEL_CACHE[key] = models.CellposeModel(gpu=use_gpu)
        else:
            _MODEL_CACHE[key] = models.CellposeModel(gpu=use_gpu, model_type=model_name)
    return _MODEL_CACHE[key]


def _cp_input(image, seg_ch, nuc_ch):
    """Cellpose input array + extra eval kwargs for 1 or 2 channel segmentation."""
    cyto = image[seg_ch]
    if nuc_ch is not None and nuc_ch != seg_ch:
        nuc = image[nuc_ch]
        if cellpose_major_version() >= 4:
            return np.stack([cyto, nuc, np.zeros_like(cyto)], axis=-1), {}
        return np.stack([cyto, nuc], axis=-1), dict(channels=[1, 2], channel_axis=-1)
    return cyto, {}


def _cp_eval(image, seg_ch, nuc_ch, p, diameter, flow, cellprob):
    """Runs Cellpose once. Returns (masks, flows)."""
    model = get_model(p["gpu"], p["model"])
    x, extra = _cp_input(image, seg_ch, nuc_ch)
    out = model.eval(x, diameter=diameter or None, flow_threshold=flow,
                     cellprob_threshold=cellprob, **extra)
    return np.asarray(out[0]).astype(np.int32), out[1]


def segment_cells(image, seg_ch, nuc_ch, p):
    """image: (C, Y, X). nuc_ch = None for single-channel segmentation."""
    masks, _ = _cp_eval(image, seg_ch, nuc_ch, p, p["diameter"], p["flow"], p["cellprob"])
    if p["gpu"]:
        free_gpu_memory()
    return masks


def param_tag(p):
    """Short id of the settings that change a mask, so saved masks are only
    reused when they were made with the same settings."""
    key = (f"{p['model']}|{round(float(p['diameter'] or 0), 1)}|{round(float(p['flow']), 3)}|"
           f"{round(float(p['cellprob']), 3)}|{p['nuc_ch']}|cp{cellpose_major_version()}")
    return hashlib.md5(key.encode()).hexdigest()[:8]


# ======================================================================
# Auto-calibration
# ======================================================================
CALIB_FILE = "auto_calibration.json"
CALIB_CROP = 1536          # px; sample images are cropped to this for speed
CP_GRID_FAST = [-3.0, -2.0, -1.0, 0.0, 1.0, 2.0]
FLOW_GRID_FAST = [0.4, 0.6, 0.8, 1.0, 1.2]


def _otsu(v):
    v = v[np.isfinite(v)]
    hist, edges = np.histogram(v, 256)
    centers = (edges[:-1] + edges[1:]) / 2
    w1 = np.cumsum(hist).astype(float)
    w2 = w1[-1] - w1
    m = np.cumsum(hist * centers)
    mu1 = m / np.maximum(w1, 1)
    mu2 = (m[-1] - m) / np.maximum(w2, 1)
    return centers[np.argmax(w1 * w2 * (mu1 - mu2) ** 2)]


def _norm01(gray):
    g = gray.astype(np.float32)
    lo, hi = np.percentile(g[::4, ::4], (1, 99.8))
    return np.clip((g - lo) / max(hi - lo, 1e-6), 0, 1)


def calib_crop(img, seg_ch, size=CALIB_CROP):
    """Picks the most cell-dense window (3x3 grid) of a large image."""
    _, H, W = img.shape
    if H <= size and W <= size:
        return img
    g = _norm01(img[seg_ch])
    thr = _otsu(g[::8, ::8].ravel())
    best, best_f = (0, 0), -1
    for y in np.linspace(0, max(0, H - size), 3).astype(int):
        for x in np.linspace(0, max(0, W - size), 3).astype(int):
            f = float((g[y:y + size:4, x:x + size:4] > thr).mean())
            if f > best_f:
                best, best_f = (y, x), f
    y, x = best
    return img[:, y:y + size, x:x + size]


def foreground_estimate(gray, diameter):
    """Rough 'where are cells' map (smoothed Otsu), used to score masks."""
    from scipy import ndimage
    g = ndimage.gaussian_filter(_norm01(gray), max(1.0, (diameter or 30) / 15))
    fg = g > _otsu(g[::4, ::4].ravel())
    fg = ndimage.binary_opening(fg, iterations=2)
    return ndimage.binary_fill_holes(fg)


def equiv_diameters(masks):
    areas = np.bincount(masks.ravel())[1:]
    areas = areas[areas > 0]
    if not len(areas):
        return np.array([])
    areas = areas[areas >= 0.2 * np.median(areas)]          # ignore tiny fragments
    return 2 * np.sqrt(areas / np.pi)


def mask_quality(masks, fg, exp_area):
    """Unsupervised score (higher = better): masks should cover the foreground,
    have few fragments (much smaller than a typical cell) and few merges
    (much bigger than a typical cell)."""
    n = int(masks.max())
    if n == 0:
        return -1.0, 0
    areas = np.bincount(masks.ravel())[1:]
    areas = areas[areas > 0].astype(float)
    seg = masks > 0
    dice = 2 * np.logical_and(seg, fg).sum() / max(seg.sum() + fg.sum(), 1)
    frag = float(np.mean(areas < 0.3 * exp_area))
    merge = float(areas[areas > 3.0 * exp_area].sum() / max(areas.sum(), 1))
    cv = float(np.std(areas) / max(np.mean(areas), 1))
    return dice - 0.5 * frag - 0.6 * merge - 0.1 * min(cv, 2.0), len(areas)


def _fast_masks(flows, flow_thr, cp_thr, diameter, p):
    """Recomputes masks from Cellpose's flow output without running the network
    again. Returns None if this Cellpose version doesn't support it."""
    try:
        from cellpose import dynamics
        dP, cellprob = np.asarray(flows[1]), np.asarray(flows[2])
        if dP.ndim != 3 or dP.shape[0] != 2 or dP.shape[1:] != cellprob.shape:
            return None
        fn = dynamics.compute_masks
        sig = inspect.signature(fn).parameters
        kw = dict(niter=int(200 * max(1.0, (diameter or 30) / 30.0)),
                  cellprob_threshold=cp_thr, flow_threshold=flow_thr, min_size=15)
        if "device" in sig:
            import torch
            kw["device"] = torch.device("cuda" if p["gpu"] and torch.cuda.is_available() else "cpu")
        res = fn(dP, cellprob, **{k: v for k, v in kw.items() if k in sig})
        m = np.asarray(res[0] if isinstance(res, tuple) else res)
        return m.astype(np.int32) if m.shape == cellprob.shape else None
    except Exception:
        return None


def pick_samples(files, n):
    files = list(files)
    if len(files) <= n:
        return files
    idx = np.unique(np.linspace(0, len(files) - 1, n).round().astype(int))
    return [files[i] for i in idx]


def calibrate(files, p, n_sample=3, log=print, cancelled=lambda: False, png_path=None):
    """Finds diameter, flow / cellprob threshold and min area for a set of images.
    Returns a dict, or None if no cells were found."""
    seg_ch, nuc_ch = p["seg_ch"], p["nuc_ch"]
    samples = pick_samples(files, n_sample)
    imgs = []
    for f in samples:
        img = read_czi(f)[0]
        if seg_ch >= img.shape[0] or (nuc_ch is not None and nuc_ch >= img.shape[0]):
            log(f"   skip {Path(f).name}: channel missing")
            continue
        imgs.append(calib_crop(img, seg_ch))
    if not imgs:
        return None
    base_flow, base_cp = float(p["flow"]), float(p["cellprob"])

    # 1. cell diameter: segment, measure, re-segment at the measured size
    d = float(p["diameter"] or 30.0)
    runs = None
    for it in range(3):
        if cancelled():
            return None
        runs = [_cp_eval(im, seg_ch, nuc_ch, p, d, base_flow, base_cp) for im in imgs]
        diams = np.concatenate([equiv_diameters(m) for m, _ in runs])
        if len(diams) < 5:
            log(f"   only {len(diams)} cells at diameter {d:.0f} px")
            if len(diams) == 0:
                return None
        d_new = float(np.median(diams))
        log(f"   diameter guess {d:.0f} px → measured {d_new:.0f} px ({len(diams)} cells)")
        if abs(d_new - d) / max(d, 1) < 0.12:
            break
        d = d_new
        runs = None
    if runs is None:      # diameter changed on the last pass: run once more
        runs = [_cp_eval(im, seg_ch, nuc_ch, p, d, base_flow, base_cp) for im in imgs]
    d = round(d, 1)
    exp_area = np.pi * (d / 2) ** 2
    fgs = [foreground_estimate(im[seg_ch], d) for im in imgs]

    # 2. thresholds: try a grid, keep the best-scoring masks
    fast = True
    for (m_eval, flows) in runs[:1]:
        m_fast = _fast_masks(flows, base_flow, base_cp, d, p)
        n_e = int(m_eval.max())
        if m_fast is None or abs(int(m_fast.max()) - n_e) > max(3, 0.25 * n_e):
            fast = False
    if fast:
        cp_grid, flow_grid = CP_GRID_FAST, FLOW_GRID_FAST
    else:
        cp_grid = sorted({float(np.clip(base_cp + k, -6, 6)) for k in (-1.5, 0, 1.5)})
        flow_grid = sorted({round(float(np.clip(base_flow + k, 0.1, 3.0)), 2) for k in (-0.25, 0, 0.25)})
    log(f"   testing {len(cp_grid) * len(flow_grid)} threshold combinations "
        f"({'fast' if fast else 'full re-segmentation'})")
    best = None
    for cp in cp_grid:
        for fl in flow_grid:
            if cancelled():
                return None
            scores, ncells, masks0 = [], 0, None
            for k, (im, (m_eval, flows), fg) in enumerate(zip(imgs, runs, fgs)):
                if fast:
                    m = _fast_masks(flows, fl, cp, d, p)
                else:
                    m = _cp_eval(im, seg_ch, nuc_ch, p, d, fl, cp)[0]
                if m is None:
                    m = m_eval
                s, n = mask_quality(m, fg, exp_area)
                scores.append(s); ncells += n
                if k == 0:
                    masks0 = m
            # small pull toward the manual settings so near-ties don't drift
            score = float(np.mean(scores)) - 0.01 * abs(cp - base_cp) / 3 - 0.01 * abs(fl - base_flow)
            if best is None or score > best[0]:
                best = (score, cp, fl, ncells, masks0)
    if p["gpu"]:
        free_gpu_memory()
    score, cp, fl, ncells, masks0 = best
    base_score = float(np.mean([mask_quality(m, fg, exp_area)[0] for (m, _), fg in zip(runs, fgs)]))
    if png_path is not None and masks0 is not None:
        try:
            from PIL import Image
            Path(png_path).parent.mkdir(parents=True, exist_ok=True)
            rgb = color_mask_overlay(_stretch(imgs[0][seg_ch]), masks0)
            Image.fromarray((np.clip(rgb, 0, 1) * 255).astype(np.uint8)).save(png_path)
        except Exception as e:
            log(f"   could not save calibration preview: {e}")
    return {"diameter": d, "flow": fl, "cellprob": cp,
            "min_area": int(max(10, round(0.15 * exp_area))),
            "score": round(score, 4), "score_manual_thresholds": round(base_score, 4),
            "cells_in_samples": int(ncells), "fast": fast,
            "samples": [Path(f).name for f in samples]}


def load_calibration(out_dir):
    try:
        return json.loads((Path(out_dir) / CALIB_FILE).read_text())
    except Exception:
        return {}


# ======================================================================
# CZI reading (first scene / timepoint, max projection over Z)
# ======================================================================
def czi_to_cyx(img, shp):
    dims = [d for d, _ in shp]
    idx = tuple(slice(None) if d in "CZYX" else 0 for d in dims)
    arr = img[idx]
    kept = [d for d in dims if d in "CZYX"]
    for d in "CZ":
        if d not in kept:
            arr = arr[np.newaxis, ...]
            kept.insert(0, d)
    arr = np.transpose(arr, [kept.index(d) for d in "CZYX"])
    return arr.max(axis=1)


def czi_pixel_size_um(czi):
    try:
        for el in czi.meta.iter("Distance"):
            if el.get("Id") == "X":
                v = el.find("Value")
                if v is not None and v.text:
                    return float(v.text) * 1e6
    except Exception:
        pass
    return None


def parse_color(txt):
    t = (txt or "").strip().lstrip("#")
    if len(t) == 8:
        t = t[2:]
    if len(t) != 6:
        return None
    try:
        return tuple(int(t[i:i + 2], 16) / 255 for i in (0, 2, 4))
    except ValueError:
        return None


def czi_channel_info(czi, n):
    colors, names = [None] * n, [None] * n
    try:
        for path in (".//DisplaySetting/Channels/Channel",
                     ".//Information/Image/Dimensions/Channels/Channel"):
            for i, ch in enumerate(czi.meta.findall(path)[:n]):
                if colors[i] is None:
                    c = ch.find("Color")
                    colors[i] = parse_color(c.text if c is not None else None)
                if names[i] is None:
                    nm = ch.find("ShortName")
                    nm = nm if nm is not None and nm.text else ch.find("DyeName")
                    names[i] = nm.text if nm is not None and nm.text else ch.get("Name")
    except Exception:
        pass
    return [c or (1.0, 1.0, 1.0) for c in colors], [nm or f"Ch{i}" for i, nm in enumerate(names)]


def read_czi(path):
    """Returns (image CYX float32, pixel size µm or None, colours, names)."""
    from aicspylibczi import CziFile
    czi = CziFile(str(path))
    px = czi_pixel_size_um(czi)
    if czi.is_mosaic():
        n_c = czi.get_dims_shape()[0].get("C", (0, 1))[1]
        chans = []
        for c in range(n_c):
            m = np.squeeze(czi.read_mosaic(C=c, scale_factor=1.0))
            while m.ndim > 2:
                m = m.max(axis=0)
            chans.append(m)
        img = np.stack(chans)
    else:
        constraints = {d: 0 for d in czi.dims if d not in "CZYXAM"}
        data, shp = czi.read_image(**constraints)
        img = czi_to_cyx(data, shp)
    colors, names = czi_channel_info(czi, img.shape[0])
    return img.astype(np.float32), px, colors, names


# ======================================================================
# Folders, masks on disk
# ======================================================================
def skip_name(name):
    return name.lower().startswith(SKIP_PREFIXES)


def scan_parent(parent):
    """{condition name: [czi paths]}. Each direct subfolder is one condition
    (CZIs found anywhere inside it). If there are no subfolders with CZIs,
    the parent folder itself becomes the only condition."""
    parent = Path(parent)
    groups = {}
    for sub in sorted(p for p in parent.iterdir() if p.is_dir() and not skip_name(p.name)):
        files = sorted(f for f in sub.rglob("*.czi")
                       if not any(skip_name(x) for x in f.relative_to(sub).parts[:-1]))
        if files:
            groups[sub.name] = files
    if not groups:
        files = sorted(parent.glob("*.czi"))
        if files:
            groups[parent.name] = files
    return groups


REP_RE = re.compile(r"^(.*?)[\s_\-]*[\(\[]\s*#\s*(\d+)\s*[\)\]]\s*$|^(.*?)[\s_\-]*#\s*(\d+)\s*$")

def split_replicate(name):
    """'CPA (#2)' -> ('CPA', '#2'); 'CPA #2' -> ('CPA', '#2'); 'Ctrl' -> ('Ctrl', '')."""
    m = REP_RE.match(name.strip())
    if m:
        base, num = (m.group(1), m.group(2)) if m.group(2) else (m.group(3), m.group(4))
        if base and base.strip():
            return base.strip(), f"#{num}"
    return name, ""


def image_key(path, cond_root):
    try:
        rel = Path(path).relative_to(cond_root)
        return "__".join(rel.with_suffix("").parts)
    except ValueError:
        return Path(path).stem


def mask_path(out_dir, cond, key, seg_ch, tag=""):
    t = f"_{tag}" if tag else ""
    return Path(out_dir) / "masks" / cond / f"{key}_seg{seg_ch}{t}_cp_masks.tif"


def save_mask(path, masks):
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        import tifffile
        tifffile.imwrite(str(path), masks.astype(np.uint16 if masks.max() < 65535 else np.uint32))
    except ImportError:
        np.savez_compressed(path.with_suffix(".npz"), masks=masks)


def load_mask(path):
    if path.exists():
        try:
            import tifffile
            return tifffile.imread(str(path)).astype(np.int32)
        except ImportError:
            pass
    npz = path.with_suffix(".npz")
    if npz.exists():
        return np.load(npz)["masks"].astype(np.int32)
    return None


# ======================================================================
# Measurement
# ======================================================================
def measure_cells(intensity, labels, min_area, exclude_edge, subtract_bg, px_um):
    """Per-cell intensities. Returns (DataFrame, background, kept label ids)."""
    from scipy import ndimage
    labels = labels.astype(np.int32)
    bg = 0.0
    if subtract_bg:
        outside = ~ndimage.binary_dilation(labels > 0, iterations=5)
        bg = float(np.median(intensity[outside])) if outside.any() else 0.0
    lab = labels.copy()
    if exclude_edge:
        edge = np.unique(np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]]))
        lab[np.isin(lab, edge[edge > 0])] = 0
    n = int(lab.max())
    if n == 0:
        return pd.DataFrame(), bg, np.array([], int)
    area = np.bincount(lab.ravel(), minlength=n + 1)
    sums = np.bincount(lab.ravel(), weights=intensity.ravel().astype(np.float64), minlength=n + 1)
    ids = np.nonzero(area >= max(1, min_area))[0]
    ids = ids[ids > 0]
    if len(ids) == 0:
        return pd.DataFrame(), bg, ids
    a = area[ids].astype(float)
    mean = sums[ids] / a
    median = np.asarray(ndimage.median(intensity, lab, ids), float)
    df = pd.DataFrame({
        "Cell_ID": ids,
        "Area_px": a.astype(int),
        "Area_um2": a * px_um ** 2 if px_um else np.nan,
        "Mean": mean - bg,
        "Median": median - bg,
        "Integrated": sums[ids] - bg * a,
        "RawIntDen": sums[ids],
        "Background": bg,
    })
    return df, bg, ids


def make_preview_rgb(gray, labels=None, kept=None, color=(1.0, 1.0, 1.0)):
    step = max(1, int(np.ceil(max(gray.shape) / PREVIEW_MAX)))
    g = gray[::step, ::step].astype(np.float32)
    lo, hi = np.percentile(g, (1, 99.8))
    g = np.clip((g - lo) / max(hi - lo, 1e-6), 0, 1)
    rgb = g[..., None] * np.asarray(color, np.float32)
    if labels is not None:
        m = labels[::step, ::step]
        e = np.zeros(m.shape, bool)
        e[:-1] |= m[:-1] != m[1:]
        e[:, :-1] |= m[:, :-1] != m[:, 1:]
        e &= m > 0
        if kept is not None:
            good = np.isin(m, kept)
            rgb[e & ~good] = (0.6, 0.6, 0.2)   # skipped (edge / too small)
            rgb[e & good] = (1.0, 0.2, 0.2)
        else:
            rgb[e] = (1.0, 0.2, 0.2)
    return np.ascontiguousarray((rgb * 255).astype(np.uint8))


def rgb_to_qimage(rgb):
    h, w, _ = rgb.shape
    return QImage(rgb.data, w, h, 3 * w, QImage.Format.Format_RGB888).copy()


# ======================================================================
# Analysis + statistics
# ======================================================================
def holm(p):
    p = np.asarray(p, float)
    out = np.full(len(p), np.nan)
    ok = np.isfinite(p)
    idx = np.nonzero(ok)[0]
    m = len(idx)
    if m == 0:
        return out
    order = idx[np.argsort(p[idx])]
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * p[i]))
        out[i] = running
    return out


def p_adjust(p, method="holm"):
    """Multiple-comparison correction of a list of p values."""
    p = np.asarray(p, float)
    out = np.full(len(p), np.nan)
    ok = np.isfinite(p)
    m = int(ok.sum())
    if m == 0 or method == "none":
        return p.copy() if method == "none" else out
    if method == "holm":
        return holm(p)
    if method == "bonferroni":
        out[ok] = np.minimum(1.0, p[ok] * m)
    elif method == "sidak":
        out[ok] = 1.0 - (1.0 - p[ok]) ** m
    elif method == "bh":            # Benjamini–Hochberg false discovery rate
        idx = np.nonzero(ok)[0]
        order = idx[np.argsort(p[idx])[::-1]]
        running = 1.0
        for k, i in enumerate(order):
            rank = m - k
            running = min(running, p[i] * m / rank)
            out[i] = min(1.0, running)
    return out


CORRECTIONS = {"Holm": "holm", "Bonferroni": "bonferroni", "Šidák": "sidak",
               "Benjamini–Hochberg (FDR)": "bh", "None": "none"}
POSTHOC = {
    "Pairwise tests (Welch t / Mann–Whitney)": "pairwise",
    "Tukey HSD (after ANOVA)": "tukey",
    "Games–Howell (unequal variances)": "games",
    "Dunnett (each vs negative control)": "dunnett",
    "Dunn (after Kruskal–Wallis)": "dunn",
}
# Tukey, Games–Howell and Dunnett already correct for the whole family of comparisons.
SELF_ADJUSTED = {"tukey", "games", "dunnett"}


def _games_howell(groups, usable, pairs):
    from scipy import stats
    k = len(usable)
    out = {}
    for a, b in pairs:
        x, y = groups[a], groups[b]
        va, vb = np.var(x, ddof=1) / len(x), np.var(y, ddof=1) / len(y)
        se = np.sqrt((va + vb) / 2.0)
        df = (va + vb) ** 2 / (va ** 2 / (len(x) - 1) + vb ** 2 / (len(y) - 1))
        q = abs(np.mean(x) - np.mean(y)) / se if se > 0 else np.inf
        out[(a, b)] = float(stats.studentized_range.sf(q, k, df)) if np.isfinite(q) else 0.0
    return out


def _dunn(groups, usable, pairs):
    from scipy import stats
    allv = np.concatenate([groups[c] for c in usable])
    ranks = stats.rankdata(allv)
    n_tot = len(allv)
    _, t = np.unique(allv, return_counts=True)
    tie = (t ** 3 - t).sum() / (12.0 * (n_tot - 1))
    mean_rank, pos = {}, 0
    for c in usable:
        n = len(groups[c]); mean_rank[c] = ranks[pos:pos + n].mean(); pos += n
    out = {}
    for a, b in pairs:
        na, nb = len(groups[a]), len(groups[b])
        se = np.sqrt((n_tot * (n_tot + 1) / 12.0 - tie) * (1.0 / na + 1.0 / nb))
        z = (mean_rank[a] - mean_rank[b]) / se if se > 0 else 0.0
        out[(a, b)] = float(2 * stats.norm.sf(abs(z)))
    return out


def posthoc_pvalues(groups, usable, pairs, test, posthoc, control):
    """Returns ({(a, b): p}, name of the method actually used)."""
    from scipy import stats
    if posthoc == "tukey":
        res = stats.tukey_hsd(*[groups[c] for c in usable])
        ix = {c: i for i, c in enumerate(usable)}
        return {(a, b): float(res.pvalue[ix[a], ix[b]]) for a, b in pairs}, "Tukey HSD"
    if posthoc == "games":
        return _games_howell(groups, usable, pairs), "Games–Howell"
    if posthoc == "dunnett":
        others = [c for a, c in pairs]
        samples = [groups[c] for c in others]
        try:        # fixed seed so the p values don't change on every refresh
            res = stats.dunnett(*samples, control=groups[control], rng=np.random.default_rng(0))
        except TypeError:
            res = stats.dunnett(*samples, control=groups[control], random_state=0)
        return {(control, c): float(pv) for c, pv in zip(others, res.pvalue)}, "Dunnett"
    if posthoc == "dunn":
        return _dunn(groups, usable, pairs), "Dunn"
    out = {}
    for a, b in pairs:
        x, y = groups[a], groups[b]
        try:
            out[(a, b)] = float(stats.ttest_ind(x, y, equal_var=False).pvalue if test == "welch"
                                else stats.mannwhitneyu(x, y, alternative="two-sided").pvalue)
        except Exception:
            out[(a, b)] = np.nan
    return out, ("Welch t-test" if test == "welch" else "Mann–Whitney")


def stars(p):
    if not np.isfinite(p):
        return ""
    return "****" if p < 1e-4 else "***" if p < 1e-3 else "**" if p < 0.01 else "*" if p < 0.05 else "ns"


def gates_from_control(vals, low_sd, high_sd):
    v = vals[vals > 0]
    if len(v) < 3:
        return None, None
    lg = np.log10(v)
    mu, sd = lg.mean(), lg.std()
    return 10 ** (mu + low_sd * sd), 10 ** (mu + high_sd * sd)


def run_analysis(cells, per_image, conds, metric, control, s):
    """s: settings dict. Returns dict with data, summary, pairwise, overall."""
    from scipy import stats
    data = {c: cells.loc[cells.Condition == c, metric].dropna().to_numpy(float) for c in conds}
    img_means = {c: per_image.loc[per_image.Condition == c, metric].dropna().to_numpy(float)
                 for c in conds}
    rep_series = cells.groupby(["Condition", "Folder"], sort=False)[metric].mean()
    rep_means = {c: (rep_series.loc[c].dropna().to_numpy(float) if c in rep_series.index.get_level_values(0)
                     else np.array([])) for c in conds}
    lo = hi = None
    if control in data and len(data[control]):
        lo, hi = gates_from_control(data[control], s["low_sd"], s["high_sd"])

    rows = []
    for c in conds:
        v = data[c]
        n = len(v)
        r = {"Condition": c,
             "Replicates": int(per_image.loc[per_image.Condition == c, "Folder"].nunique()),
             "Images": int((per_image.Condition == c).sum()),
             "Cells": n,
             "Mean": v.mean() if n else np.nan,
             "SD": v.std(ddof=1) if n > 1 else np.nan,
             "SEM": v.std(ddof=1) / np.sqrt(n) if n > 1 else np.nan,
             "Median": np.median(v) if n else np.nan,
             "Mean of image means": img_means[c].mean() if len(img_means[c]) else np.nan,
             "SEM of image means": (img_means[c].std(ddof=1) / np.sqrt(len(img_means[c]))
                                    if len(img_means[c]) > 1 else np.nan),
             "Mean of replicate means": rep_means[c].mean() if len(rep_means[c]) else np.nan,
             "SEM of replicate means": (rep_means[c].std(ddof=1) / np.sqrt(len(rep_means[c]))
                                        if len(rep_means[c]) > 1 else np.nan)}
        if lo is not None and n:
            nl, nh = int((v < lo).sum()), int((v >= hi).sum())
            nm = n - nl - nh
            r.update({"Low n": nl, "Medium n": nm, "High n": nh,
                      "Low %": 100 * nl / n, "Medium %": 100 * nm / n, "High %": 100 * nh / n})
        rows.append(r)
    summary = pd.DataFrame(rows)

    if s["test"] == "none":
        return {"data": data, "img_means": img_means, "rep_means": rep_means, "summary": summary,
                "pairwise": pd.DataFrame(), "overall": "", "gates": (lo, hi)}

    groups = {"cells": data, "images": img_means, "replicates": rep_means}[s["unit"]]
    usable = [c for c in conds if len(groups[c]) >= 2]
    overall = "Overall test: needs at least 2 conditions with 2+ values each."
    if len(usable) >= 2:
        arrs = [groups[c] for c in usable]
        try:
            if s["test"] == "welch":
                st, p = stats.f_oneway(*arrs)
                overall = f"One-way ANOVA across {len(usable)} conditions: F = {st:.3g}, p = {p:.3g}"
            else:
                st, p = stats.kruskal(*arrs)
                overall = f"Kruskal–Wallis across {len(usable)} conditions: H = {st:.3g}, p = {p:.3g}"
        except Exception as e:
            overall = f"Overall test failed: {e}"

    if s["compare"] == "control" and control in usable:
        pairs = [(control, c) for c in usable if c != control]
    else:
        pairs = [(a, b) for i, a in enumerate(usable) for b in usable[i + 1:]]

    prow = []
    for a, b in pairs:
        x, y = groups[a], groups[b]
        try:
            if s["test"] == "welch":
                p = stats.ttest_ind(x, y, equal_var=False).pvalue
            else:
                p = stats.mannwhitneyu(x, y, alternative="two-sided").pvalue
        except Exception:
            p = np.nan
        pop_p = np.nan
        if lo is not None:
            ta = summary.set_index("Condition").loc[[a, b], ["Low n", "Medium n", "High n"]].to_numpy(float)
            ta = ta[:, ta.sum(axis=0) > 0]
            if ta.shape[1] >= 2:
                try:
                    pop_p = stats.chi2_contingency(ta)[1]
                except Exception:
                    pass
        ma, mb = np.median(x), np.median(y)
        prow.append({"Group A": a, "Group B": b, "n A": len(x), "n B": len(y),
                     "Median A": ma, "Median B": mb,
                     "B / A (median)": mb / ma if ma else np.nan,
                     "p": p, "Populations χ² p": pop_p})
    pairwise = pd.DataFrame(prow)
    if len(pairwise):
        corr = s.get("corr", "holm")
        pairwise["p adj."] = p_adjust(pairwise["p"].to_numpy(float), corr)
        pairwise["Sig."] = [stars(p) for p in pairwise["p adj."]]
        pairwise["Populations p adj."] = p_adjust(pairwise["Populations χ² p"].to_numpy(float), corr)
        pairwise = pairwise[["Group A", "Group B", "n A", "n B", "Median A", "Median B",
                             "B / A (median)", "p", "p adj.", "Sig.",
                             "Populations χ² p", "Populations p adj."]]
    return {"data": data, "img_means": img_means, "rep_means": rep_means, "summary": summary,
            "pairwise": pairwise, "overall": overall, "gates": (lo, hi)}


def intden_per_cell(cells, per_image, conds):
    """Per folder: total IntDen of all measured cells / number of cells.
    Per condition: mean ± SEM over its replicate folders."""
    rows = []
    for folder, sub in per_image[per_image.Condition.isin(conds)].groupby("Folder", sort=False):
        c = cells[cells.Folder == folder]
        n = len(c)
        tot = float(c["Integrated"].sum()) if n else 0.0
        rows.append({"Folder": folder, "Condition": sub.Condition.iloc[0],
                     "Replicate": sub.Replicate.iloc[0], "Images": len(sub), "Cells": n,
                     "Total IntDen": tot, "IntDen / cell": tot / n if n else np.nan})
    fold = pd.DataFrame(rows, columns=["Folder", "Condition", "Replicate", "Images", "Cells",
                                       "Total IntDen", "IntDen / cell"])
    crow = []
    for c in conds:
        v = fold.loc[fold.Condition == c, "IntDen / cell"].dropna().to_numpy(float)
        crow.append({"Condition": c, "Replicates": len(v),
                     "Cells": int(fold.loc[fold.Condition == c, "Cells"].sum()),
                     "Mean IntDen / cell": v.mean() if len(v) else np.nan,
                     "SD": v.std(ddof=1) if len(v) > 1 else np.nan,
                     "SEM": v.std(ddof=1) / np.sqrt(len(v)) if len(v) > 1 else np.nan})
    return fold, pd.DataFrame(crow)


SHORT = {"Integrated": "IntDen", "RawIntDen": "Raw IntDen", "Mean": "Mean intensity",
         "Median": "Median intensity", "Area_um2": "Area µm²", "Area_px": "Area px"}
TESTS = {"Welch t-test (+ ANOVA)": "welch", "Mann–Whitney (+ Kruskal–Wallis)": "mwu", "Off": "none"}
UNITS = {"Replicates (folder means)": "replicates", "Images (image means)": "images",
         "Cells (every cell)": "cells"}


def _metric_cols(cells):
    return [m for m in SHORT if m in cells and not cells[m].isna().all()]


def all_measures_summary(cells, per_image, conds):
    """One row per condition, mean ± SEM of replicate (folder) means for every measurement."""
    rows = []
    for c in conds:
        sub = cells[cells.Condition == c]
        pim = per_image[per_image.Condition == c]
        reps = sub.groupby("Folder", sort=False)
        r = {"Condition": c, "Replicates": int(pim.Folder.nunique()), "Images": len(pim),
             "Cells": len(sub)}
        cpi = pim.groupby("Folder", sort=False)["Cells"].mean().to_numpy(float)
        r["Cells / image"] = cpi.mean() if len(cpi) else np.nan
        r["Cells / image SEM"] = cpi.std(ddof=1) / np.sqrt(len(cpi)) if len(cpi) > 1 else np.nan
        for m in _metric_cols(cells):
            v = reps[m].mean().dropna().to_numpy(float)
            r[f"{SHORT[m]}"] = v.mean() if len(v) else np.nan
            r[f"{SHORT[m]} SEM"] = v.std(ddof=1) / np.sqrt(len(v)) if len(v) > 1 else np.nan
        rows.append(r)
    return pd.DataFrame(rows)


def cell_measures_wide(cells, conds):
    """Every measured cell, grouped by condition: for each condition its IntDen, Raw IntDen,
    Mean intensity and Area columns side by side (replicates pooled). Each row within a
    condition is one cell, so its four values sit on the same row."""
    area = "Area_um2" if ("Area_um2" in cells and not cells["Area_um2"].isna().all()) else "Area_px"
    cols = {}
    mets = [m for m in ("Integrated", "RawIntDen", "Mean", area) if m in cells]
    for c in conds:                     # all measurements of one condition side by side
        sub = cells.loc[cells.Condition == c].reset_index(drop=True)
        for m in mets:
            cols[f"{c} | {SHORT[m]}"] = sub[m]
    return pd.concat(cols, axis=1) if cols else pd.DataFrame()


def unit_values(cells, per_image, cond, m, unit):
    if unit == "cells":
        return cells.loc[cells.Condition == cond, m].dropna().to_numpy(float)
    if unit == "images":
        return per_image.loc[per_image.Condition == cond, m].dropna().to_numpy(float)
    return cells[cells.Condition == cond].groupby("Folder", sort=False)[m].mean().dropna().to_numpy(float)


def compare_groups(groups, conds, test, compare, control, posthoc="pairwise", corr="holm"):
    """groups: {condition: values}. Returns (pairwise DataFrame, overall text, overall p).
    posthoc: pairwise / tukey / games / dunnett / dunn. corr: holm / bonferroni / sidak / bh / none.
    Tukey, Games–Howell and Dunnett are already family-wise adjusted, so no extra correction."""
    from scipy import stats
    usable = [c for c in conds if len(groups.get(c, [])) >= 2]
    overall, op = "needs 2+ conditions with 2+ values each", np.nan
    if len(usable) >= 2:
        arrs = [groups[c] for c in usable]
        try:
            if test == "welch":
                st, op = stats.f_oneway(*arrs); overall = f"ANOVA F = {st:.3g}, p = {op:.3g}"
            else:
                st, op = stats.kruskal(*arrs); overall = f"Kruskal–Wallis H = {st:.3g}, p = {op:.3g}"
        except Exception as e:
            overall = f"failed: {e}"
    if posthoc == "dunnett" and control not in usable:
        overall += " | Dunnett needs the negative control with 2+ values: used pairwise tests"
        posthoc = "pairwise"
    if (compare == "control" or posthoc == "dunnett") and control in usable:
        pairs = [(control, c) for c in usable if c != control]
    else:
        pairs = [(a, b) for i, a in enumerate(usable) for b in usable[i + 1:]]
    cols = ["Group A", "Group B", "n A", "n B", "Mean A", "Mean B", "B / A",
            "Post hoc", "p", "Correction", "p adj.", "Sig."]
    if not pairs:
        return pd.DataFrame(columns=cols), overall, op
    try:
        pmap, method = posthoc_pvalues(groups, usable, pairs, test, posthoc, control)
    except Exception as e:
        overall += f" | {posthoc} failed ({e}): used pairwise tests"
        posthoc = "pairwise"
        pmap, method = posthoc_pvalues(groups, usable, pairs, test, posthoc, control)
    rows = []
    for a, b in pairs:
        x, y = groups[a], groups[b]
        ma, mb = float(np.mean(x)), float(np.mean(y))
        rows.append({"Group A": a, "Group B": b, "n A": len(x), "n B": len(y),
                     "Mean A": ma, "Mean B": mb, "B / A": mb / ma if ma else np.nan,
                     "Post hoc": method, "p": pmap.get((a, b), np.nan)})
    pw = pd.DataFrame(rows)
    if posthoc in SELF_ADJUSTED:
        pw["Correction"] = f"built into {method}"
        pw["p adj."] = pw["p"]
    else:
        name = next(k for k, v in CORRECTIONS.items() if v == corr)
        pw["Correction"] = name
        pw["p adj."] = p_adjust(pw["p"].to_numpy(float), corr)
    pw["Sig."] = [stars(x) for x in pw["p adj."]]
    return pw[cols], overall, op


def significance_table(cells, per_image, conds, test, unit, compare, control, first=None,
                       posthoc="pairwise", corr="holm"):
    """Post hoc tests for every measurement (corrected within each measurement)."""
    if test == "none":
        return pd.DataFrame()
    out = []
    mets = _metric_cols(cells)
    if first in mets:
        mets = [first] + [m for m in mets if m != first]
    for m in mets:
        groups = {c: unit_values(cells, per_image, c, m, unit) for c in conds}
        pw, overall, op = compare_groups(groups, conds, test, compare, control, posthoc, corr)
        if not len(pw):
            continue
        pw.insert(0, "Measure", SHORT[m])
        pw["Overall test"] = overall
        out.append(pw)
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()


# Bar comparison: one value per folder (replicate), bars = mean ± SEM of folders.
def _ratio(a, b):
    return a / b if b else np.nan

BAR_VALUES = {
    "IntDen ÷ cells (IntDen per cell)": ("IntDen per cell (total IntDen ÷ cells)",
                                         lambda c, n_img: _ratio(c["Integrated"].sum(), len(c))),
    "IntDen ÷ cell area µm² (IntDen per µm²)": ("IntDen per µm² (total IntDen ÷ total cell area)",
                                                lambda c, n_img: _ratio(c["Integrated"].sum(), c["Area_um2"].sum())),
    "IntDen ÷ cell area px (IntDen per px)": ("IntDen per px (total IntDen ÷ total cell area)",
                                              lambda c, n_img: _ratio(c["Integrated"].sum(), c["Area_px"].sum())),
    "Raw IntDen ÷ cells": ("Raw IntDen per cell",
                           lambda c, n_img: _ratio(c["RawIntDen"].sum(), len(c))),
    "Mean intensity (MFI)": ("Mean intensity (mean of cells)", lambda c, n_img: c["Mean"].mean()),
    "Median intensity": ("Median intensity (mean of cells)", lambda c, n_img: c["Median"].mean()),
    "Cell area µm² (per cell)": ("Cell area µm² (mean per cell)", lambda c, n_img: c["Area_um2"].mean()),
    "Cell area px (per cell)": ("Cell area px (mean per cell)", lambda c, n_img: c["Area_px"].mean()),
    "Total cell area µm²": ("Total cell area µm²", lambda c, n_img: c["Area_um2"].sum(min_count=1)),
    "Cell count": ("Cells (count)", lambda c, n_img: float(len(c))),
    "Cells per image": ("Cells per image", lambda c, n_img: _ratio(len(c), n_img)),
    "Total IntDen": ("Total IntDen", lambda c, n_img: c["Integrated"].sum()),
}


def bar_comparison(cells, per_image, conds, which):
    ylabel, fn = BAR_VALUES[which]
    rows = []
    for folder, sub in per_image[per_image.Condition.isin(conds)].groupby("Folder", sort=False):
        c = cells[cells.Folder == folder]
        try:
            val = float(fn(c, len(sub))) if len(c) or which in ("Cell count", "Cells per image") else np.nan
        except (KeyError, ZeroDivisionError):
            val = np.nan
        rows.append({"Folder": folder, "Condition": sub.Condition.iloc[0],
                     "Replicate": sub.Replicate.iloc[0], "Images": len(sub), "Cells": len(c),
                     "Total IntDen": float(c["Integrated"].sum()) if len(c) else 0.0,
                     "Total area µm²": float(c["Area_um2"].sum()) if len(c) and "Area_um2" in c else np.nan,
                     "Value": val})
    fold = pd.DataFrame(rows, columns=["Folder", "Condition", "Replicate", "Images", "Cells",
                                       "Total IntDen", "Total area µm²", "Value"])
    crow = []
    for c in conds:
        v = fold.loc[fold.Condition == c, "Value"].dropna().to_numpy(float)
        crow.append({"Condition": c, "Replicates": len(v),
                     "Cells": int(fold.loc[fold.Condition == c, "Cells"].sum()),
                     "Mean": v.mean() if len(v) else np.nan,
                     "SD": v.std(ddof=1) if len(v) > 1 else np.nan,
                     "SEM": v.std(ddof=1) / np.sqrt(len(v)) if len(v) > 1 else np.nan})
    return fold, pd.DataFrame(crow), ylabel


# ======================================================================
# Workers
# ======================================================================
class FuncWorker(QThread):
    done = pyqtSignal(object)
    failed = pyqtSignal(str)

    def __init__(self, fn, *args):
        super().__init__()
        self.fn, self.args = fn, args

    def run(self):
        try:
            self.done.emit(self.fn(*self.args))
        except Exception as e:
            self.failed.emit(f"{type(e).__name__}: {e}")


class BatchWorker(QThread):
    progress = pyqtSignal(int, int, str)
    log = pyqtSignal(str)
    done = pyqtSignal(object)
    failed = pyqtSignal(str)

    def __init__(self, parent_dir, groups, p, cond_of=None, auto="off", n_sample=3,
                 calibrate_only=False):
        super().__init__()
        self.parent_dir, self.groups, self.p = Path(parent_dir), groups, p
        self.cond_of = cond_of or {f: f for f in groups}
        self.auto, self.n_sample, self.calibrate_only = auto, n_sample, calibrate_only
        self.cancel = False

    def _calibrate_all(self, out):
        """Returns ({folder: params}, calibration table)."""
        p = self.p
        units = {}
        if self.auto == "folder":
            for f, files in self.groups.items():
                units[f] = list(files)
        elif self.auto == "per":
            for f, files in self.groups.items():
                units.setdefault(self.cond_of.get(f, f), []).extend(files)
        else:
            units["All conditions"] = [x for files in self.groups.values() for x in files]
        cache = load_calibration(out)
        rows, by_unit = [], {}
        for k, (unit, files) in enumerate(units.items()):
            if self.cancel:
                break
            n = self.n_sample if self.auto in ("per", "folder") else max(self.n_sample, min(8, len(self.groups)))
            sig = (f"{p['seg_ch']}|{p['nuc_ch']}|{p['model']}|{p['diameter']}|{p['flow']}|{p['cellprob']}|"
                   f"cp{cellpose_major_version()}|" + ",".join(Path(f).name for f in pick_samples(files, n)))
            hit = cache.get(unit)
            if p["reuse"] and hit and hit.get("sig") == sig:
                self.log.emit(f"Calibration {unit}: using saved values")
                res = hit
            else:
                self.progress.emit(0, 1, f"Calibrating {unit} ({k + 1}/{len(units)})…")
                self.log.emit(f"Calibrating {unit} on {min(n, len(files))} image(s)…")
                try:
                    res = calibrate(files, p, n, self.log.emit, lambda: self.cancel,
                                    out / "calibration" / f"{_safe_name(unit)}.png")
                except Exception as e:
                    self.log.emit(f"   calibration failed: {type(e).__name__}: {e}")
                    res = None
                if res is None:
                    self.log.emit(f"   ⚠ {unit}: no cells found, using the manual settings")
                    res = {"diameter": p["diameter"], "flow": p["flow"], "cellprob": p["cellprob"],
                           "min_area": p["min_area"], "score": None, "fallback": True}
                res["sig"] = sig
                cache[unit] = res
                try:
                    (out / CALIB_FILE).write_text(json.dumps(cache, indent=1))
                except OSError:
                    pass
            by_unit[unit] = res
            self.log.emit(f"✓ {unit}: diameter {res['diameter']} px, flow {res['flow']}, "
                          f"cellprob {res['cellprob']}, min area {res['min_area']} px"
                          + ("" if res.get("score") is None else
                             f"  (score {res['score']:.3f} vs {res.get('score_manual_thresholds', float('nan')):.3f}"
                             " with your thresholds)"))
            rows.append({"Calibrated group": unit, "Diameter (px)": res["diameter"], "Flow threshold": res["flow"],
                         "Cellprob threshold": res["cellprob"], "Min cell area (px)": res["min_area"],
                         "Score": res.get("score"), "Score with manual thresholds": res.get("score_manual_thresholds"),
                         "Cells in samples": res.get("cells_in_samples"),
                         "Sample images": ", ".join(res.get("samples", [])) or "manual fallback"})
        per_folder = {}
        for f in self.groups:
            unit = (f if self.auto == "folder" else
                    self.cond_of.get(f, f) if self.auto == "per" else "All conditions")
            if unit in by_unit:
                per_folder[f] = {k: by_unit[unit][k] for k in ("diameter", "flow", "cellprob", "min_area")}
        return per_folder, pd.DataFrame(rows)

    def run(self):
        try:
            self.done.emit(self._run())
        except Exception as e:
            self.failed.emit(f"{type(e).__name__}: {e}\n{traceback.format_exc()}")

    def _run(self):
        p = self.p
        out = self.parent_dir / OUT_NAME
        out.mkdir(exist_ok=True)
        calib, calib_tab = {}, pd.DataFrame()
        if self.auto != "off":
            calib, calib_tab = self._calibrate_all(out)
        if self.calibrate_only or self.cancel:
            if self.cancel:
                self.log.emit("Stopped by user.")
            self.progress.emit(1, 1, "Calibration done")
            return {"cells": None, "per_image": None, "out": str(out), "calib": calib_tab}
        jobs = [(c, f) for c, files in self.groups.items() for f in files]
        cell_tabs, img_rows = [], []
        for i, (cond, f) in enumerate(jobs, 1):
            if self.cancel:
                self.log.emit("Stopped by user.")
                break
            self.progress.emit(i - 1, len(jobs), f"{cond} / {f.name}")
            cond_root = f.parent if self.groups.get(cond) is None else self._cond_root(cond, f)
            key = image_key(f, cond_root)
            pp = dict(p, **calib.get(cond, {}))
            try:
                img, px, colors, names = read_czi(f)
                for ch in (p["seg_ch"], p["meas_ch"]) + ((p["nuc_ch"],) if p["nuc_ch"] is not None else ()):
                    if ch >= img.shape[0]:
                        raise ValueError(f"channel {ch} missing (file has {img.shape[0]})")
                mp = mask_path(out, cond, key, p["seg_ch"], param_tag(pp))
                masks = load_mask(mp) if p["reuse"] else None
                if masks is not None and masks.shape != img.shape[1:]:
                    masks = None
                if masks is None:
                    masks = segment_cells(img, p["seg_ch"], p["nuc_ch"], pp)
                    save_mask(mp, masks)
                    how = "segmented"
                else:
                    how = "saved mask"
                df, bg, kept = measure_cells(img[p["meas_ch"]], masks, pp["min_area"],
                                             p["edge"], p["bg"], px)
                if p["overlay"]:
                    from PIL import Image
                    op = out / "overlays" / cond / f"{key}_overlay.png"
                    op.parent.mkdir(parents=True, exist_ok=True)
                    Image.fromarray(make_preview_rgb(img[p["meas_ch"]], masks, kept,
                                                     colors[p["meas_ch"]])).save(op)
                if len(df):
                    df.insert(0, "Image", key)
                    df.insert(0, "Folder", cond)
                    cell_tabs.append(df)
                img_rows.append({"Folder": cond, "Image": key, "Cells": len(df),
                                 "Background": bg, "Pixel size (µm)": px or np.nan,
                                 "Diameter (px)": pp["diameter"], "Flow threshold": pp["flow"],
                                 "Cellprob threshold": pp["cellprob"], "Min cell area (px)": pp["min_area"],
                                 **{m: (df[m].mean() if len(df) else np.nan)
                                    for m in ("Mean", "Median", "Integrated", "RawIntDen", "Area_um2", "Area_px")}})
                self.log.emit(f"✓ {cond} / {key}: {len(df)} cells ({how})")
            except Exception as e:
                self.log.emit(f"✗ {cond} / {f.name}: {type(e).__name__}: {e}")
        self.progress.emit(len(jobs), len(jobs), "Done")
        cells = pd.concat(cell_tabs, ignore_index=True) if cell_tabs else pd.DataFrame(
            columns=["Folder", "Image", "Cell_ID", "Area_px", "Area_um2",
                     "Mean", "Median", "Integrated", "RawIntDen", "Background"])
        per_image = pd.DataFrame(img_rows)
        try:
            cells.to_csv(out / "all_cells.csv", index=False)
            per_image.to_csv(out / "per_image.csv", index=False)
        except OSError as e:
            self.log.emit(f"Could not save CSV backup: {e}")
        return {"cells": cells, "per_image": per_image, "out": str(out), "calib": calib_tab}

    def _cond_root(self, cond, f):
        cand = self.parent_dir / cond
        return cand if cand.is_dir() else f.parent


# ======================================================================
# Overlay images for one CZI (figure panels)
# ======================================================================
def _stretch(gray):
    g = gray.astype(np.float32)
    lo, hi = np.percentile(g, (1, 99.8))
    return np.clip((g - lo) / max(hi - lo, 1e-6), 0, 1)


def _outlines(masks, thickness):
    from scipy import ndimage
    e = np.zeros(masks.shape, bool)
    e[:-1] |= masks[:-1] != masks[1:]
    e[:, :-1] |= masks[:, :-1] != masks[:, 1:]
    e[1:] |= masks[1:] != masks[:-1]
    e[:, 1:] |= masks[:, 1:] != masks[:, :-1]
    e &= masks > 0
    if thickness > 1:
        e = ndimage.binary_dilation(e, iterations=thickness - 1)
    return e


def color_mask_overlay(gray01, masks, alpha=0.8):
    """Cellpose-style picture: grey image, every cell filled with its own see-through
    colour. Colours run like a rainbow from the top of the image (purple) to the bottom (red)."""
    import colorsys
    from scipy import ndimage
    n = int(masks.max())
    base = np.repeat(gray01[..., None], 3, axis=-1).astype(np.float32)
    if n == 0:
        return base
    ids = np.arange(1, n + 1)
    cy = np.asarray(ndimage.center_of_mass(np.ones_like(masks), masks, ids), float)[:, 0]
    cy = np.nan_to_num(cy, nan=0.0)
    rank = np.empty(n); rank[np.argsort(cy)] = np.linspace(0, 1, n)
    rng = np.random.default_rng(1)
    hue = 0.78 * (1 - rank) + rng.uniform(-0.02, 0.02, n)       # purple → blue → green → yellow → red
    lut = np.zeros((n + 1, 3), np.float32)
    for i, h in enumerate(hue, 1):
        lut[i] = colorsys.hsv_to_rgb(h % 1.0, rng.uniform(0.75, 0.95), rng.uniform(0.8, 1.0))
    col = lut[masks]
    inside = masks > 0
    shade = 0.45 + 0.4 * gray01[..., None]                      # keep the cell texture visible
    out = base.copy()
    out[inside] = ((1 - alpha) * 0.35 * base + alpha * col * shade)[inside]
    return out


def _safe_name(txt):
    return re.sub(r"[^\w\-]+", "_", str(txt)).strip("_") or "channel"


def make_overlay_set(path, p, out_root, cached_mask=None):
    """Saves 4 panel images + overview for one CZI. Returns (folder, n cells, how)."""
    from PIL import Image
    path = Path(path)
    img, px, colors, names = read_czi(path)
    for ch in (p["seg_ch"], p["meas_ch"]) + ((p["nuc_ch"],) if p["nuc_ch"] is not None else ()):
        if ch >= img.shape[0]:
            raise ValueError(f"channel {ch} missing (file has {img.shape[0]} channels)")
    out = Path(out_root) / path.stem
    out.mkdir(parents=True, exist_ok=True)
    masks, how = None, "segmented"
    own = out / f"{path.stem}_seg{p['seg_ch']}_{param_tag(p)}_cp_masks.tif"
    for mp in (cached_mask, own):
        if p["reuse"] and mp is not None:
            masks = load_mask(Path(mp))
            if masks is not None and masks.shape != img.shape[1:]:
                masks = None
            if masks is not None:
                how = "saved mask"
                break
    if masks is None:
        masks = segment_cells(img, p["seg_ch"], p["nuc_ch"], p)
    save_mask(own, masks)

    thick = max(1, int(round(max(masks.shape) / 900)))
    edge = _outlines(masks, thick)
    yellow = np.array([1.0, 1.0, 0.0], np.float32)
    s_ch, m_ch = p["seg_ch"], p["meas_ch"]
    seg_rgb = _stretch(img[s_ch])[..., None] * np.asarray(colors[s_ch], np.float32)
    meas_rgb = _stretch(img[m_ch])[..., None] * np.asarray(colors[m_ch], np.float32)
    # mask image: every cell its own grey shade, yellow outlines
    rng = np.random.default_rng(0)
    shades = np.concatenate([[0.0], rng.uniform(0.35, 1.0, int(masks.max()))]).astype(np.float32)
    mask_rgb = np.repeat(shades[masks][..., None], 3, axis=-1)
    mask_rgb[edge] = yellow
    over_rgb = meas_rgb.copy()
    over_rgb[edge] = yellow
    seg_color_rgb = color_mask_overlay(_stretch(img[s_ch]), masks)
    meas_color_rgb = color_mask_overlay(_stretch(img[m_ch]), masks)

    def save(rgb, name):
        Image.fromarray(np.ascontiguousarray((np.clip(rgb, 0, 1) * 255).astype(np.uint8))).save(out / name)

    s_name, m_name = names[s_ch], names[m_ch]
    panels = [(seg_rgb, f"1_{_safe_name(s_name)}_channel.png", f"{s_name} channel"),
              (seg_color_rgb, f"2_{_safe_name(s_name)}_color_masks.png",
               f"Cell masks on {s_name} ({int(masks.max())} cells)"),
              (meas_rgb, f"3_{_safe_name(m_name)}_channel.png", f"{m_name} channel"),
              (over_rgb, f"4_{_safe_name(m_name)}_with_masks.png", f"{m_name} with cell masks")]
    for rgb, fn, _ in panels:
        save(rgb, fn)
    save(meas_color_rgb, f"5_{_safe_name(m_name)}_color_masks.png")
    save(mask_rgb, "6_cell_masks_grey_outlined.png")

    fig = Figure(figsize=(12, 12 * masks.shape[0] / masks.shape[1] + 0.8), dpi=150)
    for k, (rgb, _, title) in enumerate(panels):
        ax = fig.add_subplot(2, 2, k + 1)
        step = max(1, int(np.ceil(max(rgb.shape[:2]) / 2000)))
        ax.imshow(rgb[::step, ::step]); ax.set_title(title, fontsize=11); ax.axis("off")
    fig.tight_layout()
    fig.savefig(out / "overview.png", facecolor="white")
    return str(out), int(masks.max()), how


def first_file_info(path):
    img, px, colors, names = read_czi(path)
    return img, px, colors, names


# ======================================================================
# Small widgets
# ======================================================================
class PlotCanvas(QWidget):
    """Matplotlib figure with two quiet actions (copy / save) instead of the toolbar."""
    def __init__(self, h=5):
        super().__init__()
        self.fig = Figure(figsize=(8, h), facecolor="white")
        self.canvas = FigureCanvasQTAgg(self.fig)
        self.title = QLabel(""); self.title.setObjectName("cardtitle")
        self.subtitle = muted("", wrap=False)
        b_copy = QPushButton("Copy"); b_copy.setObjectName("icon")
        b_copy.setToolTip("Copy the figure to the clipboard (paste into PowerPoint, Word, Prism…)")
        b_save = QPushButton("Save…"); b_save.setObjectName("icon")
        b_save.setToolTip("Save as PNG, TIFF, SVG or PDF")
        b_copy.clicked.connect(self.copy_png); b_save.clicked.connect(self.save_as)
        frame, v = card(margins=12, spacing=6)
        head = QHBoxLayout(); tv = QVBoxLayout(); tv.setSpacing(0)
        tv.addWidget(self.title); tv.addWidget(self.subtitle)
        head.addLayout(tv); head.addStretch(); head.addWidget(b_copy); head.addWidget(b_save)
        v.addLayout(head); v.addWidget(self.canvas, 1)
        lay = QVBoxLayout(self); lay.setContentsMargins(0, 0, 0, 0); lay.addWidget(frame)

    def set_header(self, title, subtitle=""):
        self.title.setText(title); self.subtitle.setText(subtitle)
        self.subtitle.setVisible(bool(subtitle))

    def png_bytes(self, dpi=150):
        buf = io.BytesIO()
        self.fig.savefig(buf, format="png", dpi=dpi, bbox_inches="tight")
        buf.seek(0)
        return buf

    def copy_png(self):
        img = QImage.fromData(self.png_bytes(200).getvalue(), "PNG")
        QApplication.clipboard().setImage(img)

    def save_as(self):
        fn, _ = QFileDialog.getSaveFileName(self, "Save figure", "figure.png",
                                            "PNG (*.png);;TIFF (*.tif);;SVG (*.svg);;PDF (*.pdf)")
        if fn:
            self.fig.savefig(fn, dpi=300, bbox_inches="tight")


def make_table():
    t = QTableWidget(0, 0)
    t.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
    t.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
    t.verticalHeader().setVisible(False)
    t.setWordWrap(False)
    t.setShowGrid(False)
    t.setAlternatingRowColors(False)
    t.verticalHeader().setDefaultSectionSize(30)
    t.horizontalHeader().setHighlightSections(False)
    t.horizontalHeader().setStretchLastSection(True)
    t.horizontalHeader().setDefaultAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
    return t


def fill_table(t, df, max_rows=None, fmt=None):
    """Shows readable numbers; the exact value is kept for Copy (pastes as real numbers)."""
    t.clear()
    if df is None or not len(df.columns):
        t.setRowCount(0); t.setColumnCount(0)
        return
    shown = df if max_rows is None else df.head(max_rows)
    t.setColumnCount(len(df.columns))
    t.setRowCount(len(shown))
    t.setHorizontalHeaderLabels([str(c) for c in df.columns])
    vals = shown.to_numpy(object)
    right = Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
    for r in range(vals.shape[0]):
        for c in range(vals.shape[1]):
            v = vals[r, c]
            it = QTableWidgetItem(fmt_num(v))
            if isinstance(v, (int, float, np.integer, np.floating)) and not isinstance(v, (bool, np.bool_)):
                it.setTextAlignment(right)
                if np.isfinite(float(v)):
                    it.setData(Qt.ItemDataRole.UserRole, repr(float(v)) if isinstance(v, (float, np.floating))
                               else str(int(v)))
            t.setItem(r, c, it)
    t.setTextElideMode(Qt.TextElideMode.ElideNone)
    t.resizeColumnsToContents()
    for c in range(t.columnCount()):
        t.setColumnWidth(c, t.columnWidth(c) + 16)


def copy_table(t):
    rows = sorted({i.row() for i in t.selectedIndexes()}) or range(t.rowCount())
    cols = range(t.columnCount())

    def cell(r, c):
        it = t.item(r, c)
        if it is None:
            return ""
        raw = it.data(Qt.ItemDataRole.UserRole)
        return str(raw) if raw is not None else it.text()
    lines = ["\t".join(t.horizontalHeaderItem(c).text() for c in cols)]
    for r in rows:
        lines.append("\t".join(cell(r, c) for c in cols))
    QApplication.clipboard().setText("\n".join(lines))


def dspin(lo, hi, val, step, dec=2, prefix="", suffix=""):
    s = QDoubleSpinBox()
    s.setRange(lo, hi); s.setDecimals(dec); s.setSingleStep(step); s.setValue(val)
    s.setPrefix(prefix); s.setSuffix(suffix)
    return s


def safe_sheet(name, used):
    n = re.sub(r"[\[\]\:\*\?\/\\]", "_", str(name))[:28] or "Sheet"
    base, k = n, 2
    while n.lower() in used:
        n = f"{base[:25]}_{k}"; k += 1
    used.add(n.lower())
    return n


# ======================================================================
# Main window
# ======================================================================
class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("LAnalysis")
        self.parent_dir = None
        self.groups = {}
        self.colors = {}
        self.ch_colors, self.ch_names = [], []
        self.cells = pd.DataFrame()
        self.per_image = pd.DataFrame()
        self.cells_l, self.per_l = pd.DataFrame(), pd.DataFrame()
        self.ipc_fold, self.ipc_cond = pd.DataFrame(), pd.DataFrame()
        self.all_sum, self.sig, self.bar_pw, self.bar_ylabel = pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), ""
        self.bar_overall = ""
        self.result = None
        self.calib = pd.DataFrame()
        self.workers = set()
        self.batch = None

        # ==============================================================
        # LEFT SIDEBAR: set up and run (steps 1-3 top to bottom, run pinned at the bottom)
        # ==============================================================
        # ---------- 1. Data ----------
        self.btn_folder = QPushButton("Choose parent folder…")
        self.btn_folder.clicked.connect(self.choose_folder)
        self.lbl_folder = muted("Each subfolder is one condition. Folders named CPA (#1), CPA (#2)… "
                                "are replicates.")
        self.cond_list = QListWidget()
        self.cond_list.setDragDropMode(QAbstractItemView.DragDropMode.InternalMove)
        self.cond_list.setMinimumHeight(96); self.cond_list.setMaximumHeight(170)
        self.cond_list.setToolTip("Tick = include. Drag to set the order. Double-click = colour.")
        self.cond_list.itemChanged.connect(lambda _: self.on_conditions_changed())
        self.cond_list.model().rowsMoved.connect(lambda *a: self.on_conditions_changed())
        self.cond_list.itemDoubleClicked.connect(self.pick_color)
        b_up, b_dn, b_col = QPushButton("↑"), QPushButton("↓"), QPushButton("Colour…")
        for b in (b_up, b_dn, b_col):
            b.setObjectName("icon")
        b_up.setToolTip("Move up"); b_dn.setToolTip("Move down")
        b_up.clicked.connect(lambda: self.move_cond(-1))
        b_dn.clicked.connect(lambda: self.move_cond(1))
        b_col.clicked.connect(lambda: self.pick_color(self.cond_list.currentItem()))
        self.chk_pool = QCheckBox("Pool replicates (#1, #2, …)")
        self.chk_pool.setChecked(True)
        self.chk_pool.setToolTip("Folders whose names end in (#1), (#2), #3 … are biological replicates\n"
                                 "of one condition and are plotted together.")
        self.chk_pool.toggled.connect(self.rebuild_condition_list)
        self.step1 = StepHeader(1, "Data")
        s1 = QWidget(); l1 = QVBoxLayout(s1); l1.setContentsMargins(0, 0, 0, 0); l1.setSpacing(8)
        l1.addWidget(self.step1); l1.addWidget(self.btn_folder); l1.addWidget(self.lbl_folder)
        l1.addWidget(self.cond_list)
        hb = QHBoxLayout(); hb.addWidget(muted("Order and colour", wrap=False)); hb.addStretch()
        hb.addWidget(b_up); hb.addWidget(b_dn); hb.addWidget(b_col); l1.addLayout(hb)
        l1.addWidget(self.chk_pool)

        # ---------- 2. Channels ----------
        self.seg_ch, self.nuc_ch, self.meas_ch = QComboBox(), QComboBox(), QComboBox()
        self.seg_ch.setToolTip("Channel Cellpose draws the cell outlines on")
        self.nuc_ch.setToolTip("Optional: nucleus channel helps Cellpose split touching cells")
        self.meas_ch.setToolTip("Channel whose intensity is measured inside each cell")
        self.step2 = StepHeader(2, "Channels")
        s2 = QWidget(); l2 = QVBoxLayout(s2); l2.setContentsMargins(0, 0, 0, 0); l2.setSpacing(8)
        l2.addWidget(self.step2)
        l2.addWidget(form_rows([("Segment on", self.seg_ch), ("Nucleus help", self.nuc_ch),
                                ("Measure", self.meas_ch)], 92))

        # ---------- 3. Segmentation ----------
        self.model = QComboBox(); self.model.addItems(["cyto3", "cyto2", "cyto", "nuclei"])
        if cellpose_major_version() >= 4:
            self.model.setToolTip("Cellpose 4 (SAM) uses one general model; this choice is ignored")
        self.diam = dspin(0, 1000, 60, 5, 0, suffix=" px")
        self.diam.setSpecialValueText("model default")
        self.flow = dspin(0.0, 3.0, 0.7, 0.05)
        self.cellprob = dspin(-6.0, 6.0, -2.0, 0.25)
        self.min_area = QSpinBox(); self.min_area.setRange(0, 100000); self.min_area.setValue(120)
        self.min_area.setSuffix(" px")
        self.chk_gpu = QCheckBox("Use GPU"); self.chk_gpu.setEnabled(False)
        self.chk_edge = QCheckBox("Skip cells touching the edge"); self.chk_edge.setChecked(True)
        self.chk_bg = QCheckBox("Subtract background"); self.chk_bg.setChecked(False)
        self.chk_bg.setToolTip("Median of pixels outside all cells, per image")
        self.chk_reuse = QCheckBox("Reuse saved masks"); self.chk_reuse.setChecked(True)
        self.chk_reuse.setToolTip("Masks (and auto-calibration) are only reused when they were made\n"
                                  "with the same settings, so changing settings re-segments automatically")
        self.chk_overlay = QCheckBox("Save overlay PNGs"); self.chk_overlay.setChecked(True)
        self.auto_mode = QComboBox()          # hidden: the segmented buttons below drive it
        self.auto_mode.addItem("Off (use the values below)", "off")
        self.auto_mode.addItem("Per folder (each replicate)", "folder")
        self.auto_mode.addItem("Per condition (replicates share)", "per")
        self.auto_mode.addItem("Once for all conditions", "all")
        self.auto_mode.setCurrentIndex(1)   # auto-calibration per folder is the default
        self.auto_mode.setVisible(False)
        self.auto_n = QSpinBox(); self.auto_n.setRange(1, 10); self.auto_n.setValue(3)
        self.auto_n.setSuffix(" images"); self.auto_n.setToolTip("Sample images per folder / condition")
        self.auto_mode.currentIndexChanged.connect(self.on_auto_mode)
        seg_tips = {
            "folder": "Every subfolder, e.g. CPA (#1) and CPA (#2), gets its own values (default).",
            "per": "Replicates of one condition share one set of values.",
            "all": "One set of values for the whole experiment (strictest comparison).",
            "off": "No auto-calibration: use the manual Cellpose settings.",
        }
        self.auto_group = QButtonGroup(self); self.auto_group.setExclusive(True)
        segw = QWidget(); sh = QHBoxLayout(segw); sh.setContentsMargins(0, 0, 0, 0); sh.setSpacing(0)
        order = [("Per folder", 1, "folder"), ("Per condition", 2, "per"), ("Once", 3, "all"), ("Off", 0, "off")]
        for k, (txt, idx, key) in enumerate(order):
            b = QPushButton(txt); b.setObjectName("seg"); b.setCheckable(True)
            b.setProperty("first", "true" if k == 0 else "false")
            b.setProperty("last", "true" if k == len(order) - 1 else "false")
            b.setToolTip(seg_tips[key])
            b.setChecked(idx == self.auto_mode.currentIndex())
            b.clicked.connect(lambda _, i=idx: self.auto_mode.setCurrentIndex(i))
            self.auto_group.addButton(b, idx); sh.addWidget(b, 1)
        self.auto_hint = muted("")
        manual = form_rows([("Model", self.model), ("Cell diameter", self.diam),
                            ("Flow threshold", self.flow), ("Cellprob threshold", self.cellprob),
                            ("Min cell area", self.min_area)], 112)
        self.manual_box = Collapsible("Manual Cellpose settings", manual, expanded=False)
        opts = QWidget(); og = QGridLayout(opts); og.setContentsMargins(0, 0, 0, 0); og.setVerticalSpacing(6)
        for k, w in enumerate((self.chk_edge, self.chk_bg, self.chk_reuse, self.chk_overlay, self.chk_gpu)):
            og.addWidget(w, k, 0)
        self.step3 = StepHeader(3, "Segmentation")
        s3 = QWidget(); l3 = QVBoxLayout(s3); l3.setContentsMargins(0, 0, 0, 0); l3.setSpacing(8)
        l3.addWidget(self.step3)
        l3.addWidget(section_label("Auto-calibration")); l3.addWidget(segw); l3.addWidget(self.auto_hint)
        l3.addWidget(form_rows([("Calibrate on", self.auto_n)], 92))
        l3.addWidget(opts); l3.addWidget(self.manual_box)

        # ---------- Run (pinned) ----------
        self.btn_run = QPushButton("▶  Segment + measure"); self.btn_run.setObjectName("primary")
        self.btn_run.setProperty("big", True); self.btn_run.setStyleSheet("padding: 10px; font-size: 10.5pt;")
        self.btn_run.clicked.connect(self.run_batch)
        self.btn_stop = QPushButton("Stop"); self.btn_stop.setEnabled(False)
        self.btn_stop.clicked.connect(self.stop_batch)
        self.btn_calib = QPushButton("Test calibration")
        self.btn_calib.setToolTip("Runs only the calibration and lists the chosen values.\n"
                                  "A preview of the masks is saved in _analysis_output/calibration.")
        self.btn_calib.clicked.connect(lambda: self.run_batch(calibrate_only=True))
        self.btn_overlay = QPushButton("Overlay from one CZI…"); self.btn_overlay.setObjectName("flat")
        self.btn_overlay.setToolTip("Pick one image: saves the segment channel, the cell masks, the measure channel\n"
                                    "and the measure channel with mask outlines as PNGs in a folder.\n"
                                    "Uses the channels and Cellpose settings above.")
        self.btn_overlay.clicked.connect(self.make_overlays)
        self.progress = QProgressBar(); self.progress.setValue(0); self.progress.setTextVisible(False)
        self.run_status = muted("Choose a folder to start", wrap=False)
        self.log = QPlainTextEdit(); self.log.setReadOnly(True); self.log.setMinimumHeight(120)
        self.log_box = Collapsible("Log", self.log, expanded=False)

        steps = QWidget(); sl = QVBoxLayout(steps); sl.setContentsMargins(16, 16, 16, 16); sl.setSpacing(18)
        for w in (s1, s2, s3):
            sl.addWidget(w)
        sl.addStretch()
        scroll = QScrollArea(); scroll.setWidget(steps); scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        runblock = QFrame(); runblock.setObjectName("runblock")
        rl = QVBoxLayout(runblock); rl.setContentsMargins(16, 12, 16, 12); rl.setSpacing(8)
        h = QHBoxLayout(); h.addWidget(self.btn_run, 1); h.addWidget(self.btn_stop); rl.addLayout(h)
        h2 = QHBoxLayout(); h2.addWidget(self.btn_calib, 1); h2.addWidget(self.btn_overlay); rl.addLayout(h2)
        rl.addWidget(self.progress); rl.addWidget(self.run_status); rl.addWidget(self.log_box)
        sidebar = QFrame(); sidebar.setObjectName("sidebar")
        sbl = QVBoxLayout(sidebar); sbl.setContentsMargins(0, 0, 0, 0); sbl.setSpacing(0)
        brand = QFrame(); brand.setObjectName("brand")
        bh = QHBoxLayout(brand); bh.setContentsMargins(16, 12, 16, 12); bh.setSpacing(10)
        badge = QLabel("LA"); badge.setObjectName("brandbadge")
        badge.setFixedSize(32, 32); badge.setAlignment(Qt.AlignmentFlag.AlignCenter)
        name = QLabel("LAnalysis"); name.setObjectName("brandname")
        bh.addWidget(badge); bh.addWidget(name); bh.addStretch()
        sbl.addWidget(brand)
        sbl.addWidget(scroll, 1); sbl.addWidget(runblock)
        sidebar.setMinimumWidth(370); sidebar.setMaximumWidth(480)
        steps.setMinimumWidth(0)

        # ==============================================================
        # ANALYSIS CONTROLS (placed next to what they change)
        # ==============================================================
        self.metric = QComboBox(); self.metric.addItems(list(METRICS))
        self.metric.setToolTip("Per-cell value used for the summary, histogram and populations")
        self.control = QComboBox()
        self.control.setToolTip("Negative control: population gates are set from its distribution")
        self.low_sd = dspin(0, 10, 2.0, 0.25, prefix="+", suffix=" SD")
        self.high_sd = dspin(0, 10, 3.75, 0.25, prefix="+", suffix=" SD")
        self.bins = QSpinBox(); self.bins.setRange(10, 400); self.bins.setValue(120)
        self.hist_pct = QCheckBox("Show as % of cells"); self.hist_pct.setChecked(False)
        self.gate_show = QComboBox(); self.gate_show.addItems(["Low + High", "Low only", "High only", "None"])
        self.test = QComboBox(); self.test.addItems(list(TESTS))
        self.test.setToolTip("Two groups: Welch t-test or Mann–Whitney. All groups: ANOVA or Kruskal–Wallis.\n"
                             "With 3 replicates per group Mann–Whitney can never reach p < 0.05.")
        self.unit = QComboBox(); self.unit.addItems(list(UNITS))
        self.unit.setToolTip("What counts as one value in the test.\n"
                             "Replicates (folder means) is the statistically sound choice.\n"
                             "Cells gives tiny p values because cells of one dish are not independent.")
        self.compare = QComboBox(); self.compare.addItems(["All pairs", "Each vs negative control"])
        self.posthoc = QComboBox(); self.posthoc.addItems(list(POSTHOC))
        self.posthoc.setToolTip("Tukey HSD / Games–Howell / Dunnett go with ANOVA and are already\n"
                                "corrected for multiple comparisons. Dunn goes with Kruskal–Wallis.\n"
                                "Pairwise tests and Dunn use the correction below.")
        self.corr = QComboBox(); self.corr.addItems(list(CORRECTIONS))
        self.corr.setToolTip("Multiple-comparison correction for pairwise tests and Dunn.\n"
                             "Bonferroni: p × number of comparisons (strictest).\n"
                             "Holm: step-down Bonferroni, always at least as powerful.\n"
                             "Benjamini–Hochberg controls the false discovery rate instead.")
        self.corr_note = muted("")
        self.btn_excel = QPushButton("Export Excel"); self.btn_excel.setObjectName("primary")
        self.btn_excel.clicked.connect(self.export_excel)
        self.btn_excel.setEnabled(False)
        self.bar_value = QComboBox(); self.bar_value.addItems(list(BAR_VALUES))
        self.bar_value.setToolTip("One value per folder (replicate). Bar = mean ± SEM of the folders.")
        self.bar_sig = QCheckBox("Significance brackets"); self.bar_sig.setChecked(True)
        self.bar_ns = QCheckBox("Also show ns"); self.bar_ns.setChecked(False)
        self.bar_dots = QCheckBox("Label replicate dots (#1, #2…)"); self.bar_dots.setChecked(True)
        for w in (self.metric, self.control, self.gate_show, self.test, self.unit, self.compare,
                  self.posthoc, self.corr, self.bar_value):
            w.currentIndexChanged.connect(self.refresh_analysis)
        self.posthoc.currentIndexChanged.connect(self.on_posthoc)
        for w in (self.low_sd, self.high_sd, self.bins):
            w.valueChanged.connect(self.refresh_analysis)
        for w in (self.hist_pct, self.bar_sig, self.bar_ns, self.bar_dots):
            w.toggled.connect(self.refresh_analysis)
        self.gate_lbl = muted("")

        # ---------- Top bar: only what affects every view ----------
        topbar, tl = card(margins=10)
        th = QHBoxLayout(); th.setSpacing(10)
        th.addWidget(muted("Measure", wrap=False)); th.addWidget(self.metric, 2)
        th.addSpacing(8)
        th.addWidget(muted("Negative control", wrap=False)); th.addWidget(self.control, 1)
        th.addStretch(1)
        self.result_chip = QLabel("No results yet"); self.result_chip.setObjectName("chip")
        th.addWidget(self.result_chip); th.addSpacing(6); th.addWidget(self.btn_excel)
        tl.addLayout(th)

        # ---------- Views ----------
        self.tabs = QTabWidget(); self.tabs.setDocumentMode(True)
        # Table
        self.sum_table = make_table()
        self.wide_table = make_table()
        self.wide_label = QLabel("Measurements on all cells"); self.wide_label.setObjectName("cardtitle")
        self.wide_sub = muted("", wrap=True)
        self.sum_label = QLabel("Summary per condition"); self.sum_label.setObjectName("cardtitle")
        b1, b2 = QPushButton("Copy"), QPushButton("Copy")
        b1.clicked.connect(lambda: copy_table(self.sum_table))
        b2.clicked.connect(lambda: copy_table(self.wide_table))
        self.all_table, self.sig_table = make_table(), make_table()   # kept for Excel only
        self.sig_label = QLabel("")

        def table_card(title, sub, btn, table):
            f, v = card(margins=12, spacing=8)
            hh = QHBoxLayout(); tv = QVBoxLayout(); tv.setSpacing(0); tv.addWidget(title)
            if sub is not None:
                tv.addWidget(sub)
            hh.addLayout(tv, 1); hh.addWidget(btn, 0, Qt.AlignmentFlag.AlignTop)
            v.addLayout(hh); v.addWidget(table, 1)
            return f
        tsplit = QSplitter(Qt.Orientation.Vertical); tsplit.setHandleWidth(10)
        tsplit.addWidget(table_card(self.sum_label, muted("Per-cell statistics of the chosen measure, "
                                                          "plus Low / Medium / High populations"),
                                    b1, self.sum_table))
        tsplit.addWidget(table_card(self.wide_label, self.wide_sub, b2, self.wide_table))
        tsplit.setSizes([220, 520])
        self.tabs.addTab(tsplit, "Table")

        self.hist_plot = PlotCanvas()
        self.tabs.addTab(self.hist_plot, "Histogram")
        self.pop_plot = PlotCanvas()
        self.tabs.addTab(self.pop_plot, "Populations")

        # Bar comparison: chart on top, tables as sub-tabs below
        self.ipc_plot = PlotCanvas(4)
        self.ipc_table = make_table()
        self.bar_sig_table = make_table()
        self.bar_label = QLabel(""); self.bar_sig_label = muted("")
        b4 = QPushButton("Copy"); b4.clicked.connect(lambda: copy_table(self.ipc_table))
        b7 = QPushButton("Copy"); b7.clicked.connect(lambda: copy_table(self.bar_sig_table))
        sig_page = QWidget(); sp = QVBoxLayout(sig_page); sp.setContentsMargins(0, 6, 0, 0)
        sh2 = QHBoxLayout(); sh2.addWidget(self.bar_sig_label, 1); sh2.addWidget(b7); sp.addLayout(sh2)
        sp.addWidget(self.bar_sig_table, 1)
        fold_page = QWidget(); fp = QVBoxLayout(fold_page); fp.setContentsMargins(0, 6, 0, 0)
        fh = QHBoxLayout(); self.bar_label.setObjectName("muted"); fh.addWidget(self.bar_label, 1)
        fh.addWidget(b4); fp.addLayout(fh); fp.addWidget(self.ipc_table, 1)
        self.bar_sub = QTabWidget(); self.bar_sub.setObjectName("subtabs"); self.bar_sub.setDocumentMode(True)
        self.bar_sub.addTab(sig_page, "Significance"); self.bar_sub.addTab(fold_page, "Per folder")
        subcard, scv = card(margins=12); scv.addWidget(self.bar_sub)
        bsplit = QSplitter(Qt.Orientation.Vertical); bsplit.setHandleWidth(10)
        bsplit.addWidget(self.ipc_plot); bsplit.addWidget(subcard); bsplit.setSizes([560, 260])
        self.tabs.addTab(bsplit, "Bar comparison")

        # ---------- Right inspector: settings for the open view only ----------
        def insp_section(title, *widgets):
            f, v = card(margins=12, spacing=8)
            v.addWidget(section_label(title))
            for w in widgets:
                v.addWidget(w)
            return f
        self.sec_gates = insp_section(
            "Population gates",
            form_rows([("Low gate", self.low_sd), ("High gate", self.high_sd),
                       ("Gate lines", self.gate_show)], 80),
            muted("SD above the log-mean of the negative control."), self.gate_lbl)
        self.sec_hist = insp_section("Histogram", form_rows([("Bins", self.bins)], 80), self.hist_pct)
        self.sec_bar = insp_section("Bar value", self.bar_value,
                                    muted("One value per folder; bar = mean ± SEM of the replicates."))
        self.sec_stats = insp_section(
            "Statistics",
            form_rows([("Test", self.test), ("Unit", self.unit), ("Compare", self.compare),
                       ("Post hoc", self.posthoc), ("Correction", self.corr)], 80),
            self.corr_note)
        self.sec_display = insp_section("Display", self.bar_sig, self.bar_ns, self.bar_dots)
        self.insp_title = QLabel(""); self.insp_title.setObjectName("cardtitle")
        insp = QWidget(); il = QVBoxLayout(insp); il.setContentsMargins(0, 0, 0, 0); il.setSpacing(10)
        il.addWidget(self.insp_title)
        for w in (self.sec_bar, self.sec_stats, self.sec_display, self.sec_hist, self.sec_gates):
            il.addWidget(w)
        il.addStretch()
        il.addWidget(muted("Changes update instantly, no re-segmentation."))
        insp_scroll = QScrollArea(); insp_scroll.setWidget(insp); insp_scroll.setWidgetResizable(True)
        insp_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        insp_scroll.setFixedWidth(330)
        self.tabs.currentChanged.connect(self.on_view_changed)

        # ---------- Assemble ----------
        center = QWidget(); cl = QVBoxLayout(center); cl.setContentsMargins(16, 16, 8, 16); cl.setSpacing(12)
        cl.addWidget(topbar); cl.addWidget(self.tabs, 1)
        insp_wrap = QWidget(); insp_wrap.setObjectName("inspectorWrap"); iw = QVBoxLayout(insp_wrap); iw.setContentsMargins(8, 16, 16, 16)
        iw.addWidget(insp_scroll)
        main = QWidget(); mh = QHBoxLayout(main); mh.setContentsMargins(0, 0, 0, 0); mh.setSpacing(0)
        mh.addWidget(center, 1); mh.addWidget(insp_wrap)
        split = QSplitter(); split.addWidget(sidebar); split.addWidget(main)
        split.setStretchFactor(1, 1); split.setSizes([360, 1240]); split.setHandleWidth(1)
        root = QWidget(); root.setObjectName("root")
        rv = QVBoxLayout(root); rv.setContentsMargins(0, 0, 0, 0); rv.addWidget(split)
        self.setCentralWidget(root)
        self.resize(1600, 960)
        for cb in self.findChildren(QComboBox):     # let dropdowns shrink with their panel
            cb.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
            cb.setMinimumContentsLength(6)
            cb.setMinimumWidth(80)          # overrides the long-item size hint
        self.metric.setMinimumWidth(230); self.control.setMinimumWidth(120)
        for sp in self.findChildren(QAbstractSpinBox):
            sp.setMinimumWidth(90)
        self.on_view_changed(0)
        self.on_posthoc()
        self.set_running(False)
        self.on_auto_mode()
        self.statusBar().showMessage("Checking for GPU…")
        QTimer.singleShot(0, lambda: self.start(gpu_status, (), self.on_gpu,
                                                 lambda m: self.statusBar().showMessage("CPU mode")))

    # ------------------------------------------------------------------
    def start(self, fn, args, on_done, on_fail):
        w = FuncWorker(fn, *args)
        w.done.connect(on_done); w.failed.connect(on_fail)
        w.finished.connect(lambda: (self.workers.discard(w), w.deleteLater()))
        self.workers.add(w)
        w.start()

    def say(self, msg):
        self.log.appendPlainText(msg)

    def on_gpu(self, res):
        ok, text = res
        self.chk_gpu.setEnabled(ok); self.chk_gpu.setChecked(ok)
        self.statusBar().showMessage(text)

    def set_running(self, running):
        has = bool(self.groups)
        self.btn_folder.setEnabled(not running)
        self.btn_run.setEnabled(not running and has)
        self.btn_overlay.setEnabled(not running)
        self.btn_calib.setEnabled(not running and has and self.auto_mode.currentData() != "off")
        self.btn_stop.setEnabled(running and self.batch is not None)
        self.btn_excel.setEnabled(not running and len(self.cells) > 0)
        self.update_steps()

    def on_view_changed(self, i):
        """Right panel shows only the settings that change the open view."""
        name = self.tabs.tabText(i) if i >= 0 else ""
        show = {"Table": (self.sec_gates,),
                "Histogram": (self.sec_hist, self.sec_gates),
                "Populations": (self.sec_gates,),
                "Bar comparison": (self.sec_bar, self.sec_stats, self.sec_display)}.get(name, ())
        for w in (self.sec_gates, self.sec_hist, self.sec_bar, self.sec_stats, self.sec_display):
            w.setVisible(w in show)
        self.insp_title.setText(f"{name} settings")

    def on_posthoc(self, *_):
        ph = POSTHOC[self.posthoc.currentText()]
        built_in = ph in SELF_ADJUSTED
        self.corr.setEnabled(not built_in)
        self.corr_note.setText(f"Correction is built into {self.posthoc.currentText().split(' (')[0]}."
                               if built_in else "")
        self.corr_note.setVisible(built_in)

    def update_steps(self):
        self.step1.set_done(bool(self.groups))
        self.step2.set_done(bool(self.groups) and self.meas_ch.count() > 0)
        self.step3.set_done(len(self.cells) > 0)

    def on_auto_mode(self, *_):
        auto = self.auto_mode.currentData() != "off"
        b = self.auto_group.button(self.auto_mode.currentIndex())
        if b is not None and not b.isChecked():
            b.setChecked(True)
        self.auto_hint.setText({
            "folder": "Each folder, e.g. CPA (#1) and CPA (#2), is calibrated on its own.",
            "per": "Replicates of one condition share one calibration.",
            "all": "One calibration for the whole experiment.",
            "off": "Uses the manual Cellpose settings below."}[self.auto_mode.currentData()])
        if not auto and not self.manual_box.btn.isChecked():
            self.manual_box.btn.setChecked(True)
        for w in (self.flow, self.cellprob, self.min_area):
            w.setEnabled(not auto)
        self.auto_n.setEnabled(auto)
        self.diam.setToolTip("Starting guess; auto-calibration measures the real size" if auto
                             else "Cell diameter in pixels (0 = model default)")
        self.set_running(self.batch is not None)

    def params(self):
        nuc = self.nuc_ch.currentData()
        return {"seg_ch": max(0, self.seg_ch.currentIndex()),
                "meas_ch": max(0, self.meas_ch.currentIndex()),
                "nuc_ch": nuc if nuc is not None and nuc >= 0 else None,
                "model": self.model.currentText(), "diameter": self.diam.value(),
                "flow": self.flow.value(), "cellprob": self.cellprob.value(),
                "min_area": self.min_area.value(), "gpu": self.chk_gpu.isChecked(),
                "edge": self.chk_edge.isChecked(), "bg": self.chk_bg.isChecked(),
                "reuse": self.chk_reuse.isChecked(), "overlay": self.chk_overlay.isChecked()}

    # ---------- folder / conditions ----------
    def choose_folder(self):
        d = QFileDialog.getExistingDirectory(self, "Choose the parent folder (one subfolder per condition)")
        if not d:
            return
        groups = scan_parent(d)
        if not groups:
            QMessageBox.warning(self, "No CZI files", "No .czi files found in this folder or its subfolders.")
            return
        self.parent_dir, self.groups = Path(d), groups
        self.cells, self.per_image, self.result = pd.DataFrame(), pd.DataFrame(), None
        self.calib = pd.DataFrame()
        n = sum(len(v) for v in groups.values())
        self.lbl_folder.setObjectName("pill"); self.lbl_folder.style().unpolish(self.lbl_folder)
        self.lbl_folder.style().polish(self.lbl_folder)
        self.lbl_folder.setText(f"<b>{Path(d).name}</b> · {len(groups)} folders · {n} CZI")
        self.run_status.setText("Ready to segment")
        self.cond_list.clear()
        self.rebuild_condition_list()
        self.set_running(False)
        self.say(f"Folder: {d}")
        fm = self.folder_map()
        for c, files in groups.items():
            cond, r = fm[c]
            self.say(f"  {c}: {len(files)} file(s)" + (f"  → {cond} replicate {r}" if r else ""))
        first = next(iter(groups.values()))[0]
        self.start(first_file_info, (str(first),), self.on_first_file,
                   lambda m: self.say(f"Could not read {first.name}: {m}"))

    def on_first_file(self, res):
        QTimer.singleShot(0, self.update_steps)
        img, px, colors, names = res
        self.ch_colors, self.ch_names = colors, names
        labels = [f"{i}: {n}" for i, n in enumerate(names)]
        for cb, default in ((self.seg_ch, min(1, len(names) - 1)), (self.meas_ch, min(1, len(names) - 1))):
            cb.blockSignals(True); cb.clear(); cb.addItems(labels); cb.setCurrentIndex(default)
            cb.blockSignals(False)
        self.nuc_ch.clear(); self.nuc_ch.addItem("None", -1)
        for i, l in enumerate(labels):
            self.nuc_ch.addItem(l, i)
        self.say(f"Channels: {', '.join(labels)}" + (f" | pixel {px:.4f} µm" if px else " | pixel size unknown"))

    def folder_map(self):
        """{folder name: (condition, replicate)} using the pooling setting."""
        pool = self.chk_pool.isChecked()
        return {f: (split_replicate(f) if pool else (f, "")) for f in self.groups}

    def rebuild_condition_list(self, *_):
        fm = self.folder_map()
        prev = {self.cond_list.item(i).data(Qt.ItemDataRole.UserRole): self.cond_list.item(i).checkState()
                for i in range(self.cond_list.count())}
        conds = {}
        for f, (c, r) in fm.items():
            conds.setdefault(c, []).append(f)
        self.cond_list.blockSignals(True)
        self.cond_list.clear()
        for i, (c, folders) in enumerate(conds.items()):
            self.colors.setdefault(c, DEFAULT_COLORS[i % len(DEFAULT_COLORS)])
            n_img = sum(len(self.groups[f]) for f in folders)
            txt = (f"{c}  ({len(folders)} replicates, {n_img} images)" if len(folders) > 1 or fm[folders[0]][1]
                   else f"{c}  ({n_img} images)")
            it = QListWidgetItem(txt)
            it.setData(Qt.ItemDataRole.UserRole, c)
            it.setToolTip("\n".join(folders))
            it.setFlags(it.flags() | Qt.ItemFlag.ItemIsUserCheckable)
            it.setCheckState(prev.get(c, Qt.CheckState.Checked))
            it.setIcon(self.swatch(self.colors[c]))
            self.cond_list.addItem(it)
        self.cond_list.blockSignals(False)
        self.on_conditions_changed()

    def labeled(self, df):
        """Add Condition + Replicate columns from Folder using the current pooling."""
        df = df.copy()
        if not len(df) or "Folder" not in df:
            for col in ("Condition", "Replicate"):
                df[col] = pd.Series(dtype=object)
            return df
        fm = self.folder_map()
        df.insert(0, "Replicate", df.Folder.map(lambda f: fm.get(f, (f, ""))[1]))
        df.insert(0, "Condition", df.Folder.map(lambda f: fm.get(f, (f, ""))[0]))
        return df

    def swatch(self, hexcol):
        pm = QPixmap(14, 14); pm.fill(QColor(hexcol))
        return QIcon(pm)

    def move_cond(self, d):
        r = self.cond_list.currentRow()
        if r < 0 or not (0 <= r + d < self.cond_list.count()):
            return
        it = self.cond_list.takeItem(r)
        self.cond_list.insertItem(r + d, it)
        self.cond_list.setCurrentRow(r + d)
        self.on_conditions_changed()

    def pick_color(self, it):
        if it is None:
            return
        c = it.data(Qt.ItemDataRole.UserRole)
        col = QColorDialog.getColor(QColor(self.colors.get(c, "#1f77b4")), self, f"Colour for {c}")
        if col.isValid():
            self.colors[c] = col.name()
            it.setIcon(self.swatch(col.name()))
            self.refresh_analysis()

    def ordered_conditions(self, checked_only=True):
        out = []
        for i in range(self.cond_list.count()):
            it = self.cond_list.item(i)
            if not checked_only or it.checkState() == Qt.CheckState.Checked:
                out.append(it.data(Qt.ItemDataRole.UserRole))
        return out

    def on_conditions_changed(self):
        conds = self.ordered_conditions()
        cur = self.control.currentText()
        self.control.blockSignals(True)
        self.control.clear(); self.control.addItems(conds)
        if cur in conds:
            self.control.setCurrentText(cur)
        else:   # guess the negative control from its name
            guess = next((c for c in conds if re.search(r"ctrl|control|neg|untreated|dmso|mock|vehicle",
                                                        c, re.I)), None)
            if guess:
                self.control.setCurrentText(guess)
        self.control.blockSignals(False)
        self.refresh_analysis()

    # ---------- overlay images for one CZI ----------
    def make_overlays(self):
        start = str(self.parent_dir) if self.parent_dir else ""
        fn, _ = QFileDialog.getOpenFileName(self, "Choose one CZI image", start, "CZI images (*.czi)")
        if not fn:
            return
        if self.seg_ch.count() == 0:   # no folder loaded yet: read channel names first
            self.set_running(True)
            self.say(f"Reading channels from {Path(fn).name}…")

            def got(res):
                self.on_first_file(res)
                self.set_running(False)
                QMessageBox.information(self, "Check channels",
                                        "Channels loaded. Check 'Segment on' and 'Measure', "
                                        "then press the overlay button again.")
            self.start(first_file_info, (fn,), got,
                       lambda m: (self.set_running(False), self.say(f"Could not read: {m}")))
            return
        path = Path(fn)
        p = self.params()
        cached = None
        if self.parent_dir and path.is_relative_to(self.parent_dir):
            out_root = self.parent_dir / OUT_NAME / "overlay_images"
            rel = path.relative_to(self.parent_dir)
            if len(rel.parts) > 1:
                cond = rel.parts[0]
                cached = mask_path(self.parent_dir / OUT_NAME, cond,
                                   image_key(path, self.parent_dir / cond), p["seg_ch"])
                if self.auto_mode.currentData() == "off":
                    cached = cached.with_name(cached.name.replace(
                        f"_seg{p['seg_ch']}_cp_masks", f"_seg{p['seg_ch']}_{param_tag(p)}_cp_masks"))
        else:
            out_root = path.parent / "_overlay_images"
        auto = self.auto_mode.currentData()
        if auto != "off":
            cal, unit = {}, "All conditions"
            if self.parent_dir and path.is_relative_to(self.parent_dir):
                cal = load_calibration(self.parent_dir / OUT_NAME)
                if auto in ("per", "folder") and len(path.relative_to(self.parent_dir).parts) > 1:
                    folder = path.relative_to(self.parent_dir).parts[0]
                    unit = folder if auto == "folder" else self.folder_map().get(folder, (folder, ""))[0]
            if unit in cal:
                p.update({k: cal[unit][k] for k in ("diameter", "flow", "cellprob", "min_area")})
                self.say(f"Using auto-calibrated values for {unit}")
            else:
                self.say("No auto-calibration saved for this image yet: using the manual values "
                         "(run 'Test auto-calibration' first)")
            if cached is not None:
                cached = cached.with_name(cached.name.replace(f"_seg{p['seg_ch']}_cp_masks",
                                                              f"_seg{p['seg_ch']}_{param_tag(p)}_cp_masks"))
        self.set_running(True)
        self.say(f"Overlay images: {path.name} ({'GPU' if p['gpu'] else 'CPU'})…")
        self.statusBar().showMessage(f"Making overlay images for {path.name}…")
        self.start(make_overlay_set, (path, p, out_root, cached), self.on_overlays_done,
                   self.on_overlays_failed)

    def on_overlays_done(self, res):
        folder, n, how = res
        self.set_running(False)
        self.say(f"✓ Overlay images saved ({n} cells, {how}): {folder}")
        self.statusBar().showMessage(f"Overlay images saved in {folder}", 10000)
        box = QMessageBox(self)
        box.setWindowTitle("Overlay images saved")
        box.setText(f"{n} cells. Images saved in:\n{folder}")
        open_btn = box.addButton("Open folder", QMessageBox.ButtonRole.AcceptRole)
        box.addButton(QMessageBox.StandardButton.Close)
        box.exec()
        if box.clickedButton() is open_btn:
            from PyQt6.QtGui import QDesktopServices
            from PyQt6.QtCore import QUrl
            QDesktopServices.openUrl(QUrl.fromLocalFile(folder))

    def on_overlays_failed(self, msg):
        self.set_running(False)
        self.say(f"✗ Overlay images failed: {msg}")
        QMessageBox.critical(self, "Overlay images failed", msg)

    # ---------- batch ----------
    def run_batch(self, calibrate_only=False):
        conds = self.ordered_conditions()
        if not conds:
            QMessageBox.warning(self, "Nothing selected", "Tick at least one condition.")
            return
        p = self.params()
        fm = self.folder_map()
        groups = {f: files for f, files in self.groups.items() if fm[f][0] in conds}
        auto = self.auto_mode.currentData()
        cond_of = {f: fm[f][0] for f in groups}
        self.batch = BatchWorker(self.parent_dir, groups, p, cond_of, auto, self.auto_n.value(),
                                 calibrate_only)
        self.batch.progress.connect(self.on_progress)
        self.batch.log.connect(self.say)
        self.batch.done.connect(self.on_batch_done)
        self.batch.failed.connect(self.on_batch_failed)
        self.batch.finished.connect(self._batch_finished)
        n = sum(len(v) for v in groups.values())
        mode = {"off": "manual settings", "folder": "auto-calibrated per folder",
                "per": "auto-calibrated per condition",
                "all": "auto-calibrated once for all"}[auto]
        self.say(f"\n{'Calibrating' if calibrate_only else 'Running'} {n} image(s) | segment ch {p['seg_ch']}, "
                 f"measure ch {p['meas_ch']}, {'GPU' if p['gpu'] else 'CPU'}, {mode}")
        self.set_running(True)
        self.batch.start()

    def stop_batch(self):
        if self.batch:
            self.batch.cancel = True
            self.say("Stopping after the current image…")

    def on_progress(self, i, n, txt):
        self.progress.setMaximum(max(1, n)); self.progress.setValue(i)
        self.statusBar().showMessage(f"[{i}/{n}] {txt}")
        self.run_status.setText(f"{i} / {n} · {txt}")

    def on_batch_done(self, res):
        out = res["out"]
        if len(res["calib"]):
            self.calib = res["calib"]
        if res["cells"] is None:
            self.say(f"Calibration saved in {out} (preview masks in the 'calibration' folder). "
                     "Press 'Segment + measure' to use it.")
            return
        self.cells, self.per_image = res["cells"], res["per_image"]
        if self.auto_mode.currentData() == "off":
            self.calib = pd.DataFrame()
        self.run_status.setText(f"Done · {len(self.cells):,} cells from {len(self.per_image)} images")
        self.say(f"Done: {len(self.cells)} cells from {len(self.per_image)} images. "
                 f"Masks, overlays and CSV backup in {out}")
        self.refresh_analysis()
        self.tabs.setCurrentIndex(0)

    def on_batch_failed(self, msg):
        self.say(msg)
        QMessageBox.critical(self, "Batch failed", msg.splitlines()[0])

    def _batch_finished(self):
        self.batch.deleteLater()
        self.batch = None
        self.set_running(False)

    # ---------- analysis ----------
    def settings(self):
        return {"unit": "cells", "test": "none", "compare": "all",
                "corr": CORRECTIONS[self.corr.currentText()],
                "low_sd": self.low_sd.value(), "high_sd": self.high_sd.value()}

    def refresh_analysis(self, *_):
        if not len(self.cells):
            return
        self.cells_l, self.per_l = self.labeled(self.cells), self.labeled(self.per_image)
        conds = [c for c in self.ordered_conditions() if c in set(self.cells_l.Condition)]
        if not conds:
            return
        metric = METRICS[self.metric.currentText()]
        if metric == "Area_um2" and self.cells["Area_um2"].isna().all():
            self.statusBar().showMessage("Pixel size unknown: area in µm² not available", 6000)
        try:
            self.result = run_analysis(self.cells_l, self.per_l, conds, metric,
                                       self.control.currentText(), self.settings())
            test, unit = TESTS[self.test.currentText()], UNITS[self.unit.currentText()]
            compare = "control" if self.compare.currentIndex() == 1 else "all"
            control = self.control.currentText()
            self.all_sum = all_measures_summary(self.cells_l, self.per_l, conds)
            posthoc, corr = POSTHOC[self.posthoc.currentText()], CORRECTIONS[self.corr.currentText()]
            self.sig = significance_table(self.cells_l, self.per_l, conds, test, unit, compare,
                                          control, first=metric, posthoc=posthoc, corr=corr)
            self.ipc_fold, self.ipc_cond, self.bar_ylabel = bar_comparison(
                self.cells_l, self.per_l, conds, self.bar_value.currentText())
            if test != "none":
                groups = {c: self.ipc_fold.loc[self.ipc_fold.Condition == c, "Value"].dropna().to_numpy(float)
                          for c in conds}
                self.bar_pw, self.bar_overall, _ = compare_groups(groups, conds, test, compare, control,
                                                                  posthoc, corr)
            else:
                self.bar_pw, self.bar_overall = pd.DataFrame(), ""
        except Exception as e:
            self.statusBar().showMessage(f"Analysis error: {e}")
            return
        r = self.result
        fill_table(self.sum_table, r["summary"])
        self.cell_wide = cell_measures_wide(self.cells_l, conds)
        wide = self.cell_wide
        fill_table(self.wide_table, wide, max_rows=5000)
        extra = f" (first 5000 of {len(wide)} rows shown; Excel has all)" if len(wide) > 5000 else ""
        self.wide_sub.setText(f"Measure channel {self.meas_ch.currentText()} · each row is one cell · "
                              f"IntDen, Raw IntDen, mean intensity and area per condition{extra}")
        n_img = int(self.per_l.Condition.isin(conds).sum())
        self.result_chip.setText(f"{len(self.cells_l[self.cells_l.Condition.isin(conds)]):,} cells · "
                                 f"{n_img} images · {len(conds)} conditions")
        lo, hi = r["gates"]
        self.gate_lbl.setText(f"From {self.control.currentText()}:  Low < {fmt_num(float(lo))}  ≤  Medium  <  "
                              f"{fmt_num(float(hi))}  ≤  High"
                              if lo is not None else "Gates: negative control needs 3+ positive values")
        fill_table(self.all_table, self.all_sum)
        fill_table(self.sig_table, self.sig)
        if test == "none":
            self.sig_label.setText("<b>Significance</b>: statistics are off")
        else:
            self.sig_label.setText(f"<b>Significance between groups</b> ({self.test.currentText()}, "
                                   f"unit: {self.unit.currentText()}, post hoc: {self.posthoc.currentText()}, "
                                   f"correction: {self.corr.currentText()} per measurement; "
                                   "* p<0.05 ** p<0.01 *** p<0.001 **** p<0.0001)")
        fill_table(self.ipc_table, self.ipc_fold.rename(columns={"Value": self.bar_ylabel}))
        self.bar_label.setText(f"{self.bar_ylabel}, one value per folder")
        fill_table(self.bar_sig_table, self.compact_sig(self.bar_pw))
        ph = self.posthoc.currentText().split(" (")[0]
        corr_txt = ("" if POSTHOC[self.posthoc.currentText()] in SELF_ADJUSTED
                    else f" · {self.corr.currentText()}")
        self.bar_sig_label.setText(f"{self.bar_overall} · {ph}{corr_txt} · full table in Excel"
                                   if test != "none" else "Statistics are off")
        self.draw_hist(); self.draw_pop(); self.draw_ipc()
        self.btn_excel.setEnabled(True)

    @staticmethod
    def compact_sig(pw):
        """Short significance table for the screen; Excel keeps every column."""
        if pw is None or not len(pw):
            return pd.DataFrame()
        return pd.DataFrame({"Comparison": [f"{a}  vs  {b}" for a, b in zip(pw["Group A"], pw["Group B"])],
                             "n": [f"{x} / {y}" for x, y in zip(pw["n A"], pw["n B"])],
                             "Ratio B / A": pw["B / A"], "p adj.": pw["p adj."], "Sig.": pw["Sig."]})

    def wide_df(self):
        if not self.result:
            return pd.DataFrame()
        return pd.concat({c: pd.Series(v) for c, v in self.result["data"].items()}, axis=1)

    def wide_by_folder(self):
        metric = METRICS[self.metric.currentText()]
        conds = list(self.result["data"])
        sub = self.cells_l[self.cells_l.Condition.isin(conds)]
        return pd.concat({f: g[metric].reset_index(drop=True)
                          for f, g in sub.groupby("Folder", sort=False)}, axis=1)

    def draw_ipc(self):
        fig = self.ipc_plot.fig; fig.clear(); ax = fig.add_subplot(111)
        cond, fold = self.ipc_cond, self.ipc_fold
        x = np.arange(len(cond))
        cols = [self.colors.get(c, "#888888") for c in cond.Condition]
        ax.bar(x, cond["Mean"], 0.55, color=[matplotlib.colors.to_rgba(c, 0.35) for c in cols],
               edgecolor=cols, linewidth=1.6, zorder=2)
        ax.errorbar(x, cond["Mean"], yerr=cond["SEM"].fillna(0), fmt="none",
                    ecolor="#1f2933", capsize=6, lw=1.3, zorder=3)
        for i, c in enumerate(cond.Condition):
            f = fold[fold.Condition == c]
            jit = np.linspace(-0.15, 0.15, len(f)) if len(f) > 1 else np.zeros(len(f))
            ax.scatter(i + jit, f["Value"], color="#1f2933", s=26, zorder=4, edgecolor="white", linewidth=0.8)
            for xx, (_, row) in zip(i + jit, f.iterrows()):
                if self.bar_dots.isChecked() and row.Replicate and np.isfinite(row["Value"]):
                    ax.annotate(row.Replicate, (xx, row["Value"]), xytext=(5, 2),
                                textcoords="offset points", fontsize=7, color="#6b7280")
        # significance brackets
        pw = self.bar_pw
        if self.bar_sig.isChecked() and len(pw):
            pos = {c: i for i, c in enumerate(cond.Condition)}
            show = pw if self.bar_ns.isChecked() else pw[pw["Sig."].isin(["*", "**", "***", "****"])]
            tops = np.nanmax(np.vstack([(cond["Mean"] + cond["SEM"].fillna(0)).to_numpy(float),
                                        [np.nanmax(fold.loc[fold.Condition == c, "Value"].to_numpy(float),
                                                   initial=0) for c in cond.Condition]]), axis=0)
            ymax = float(np.nanmax(tops)) if len(tops) else 1.0
            step = 0.08 * ymax
            level = ymax + step * 0.6
            show = show.assign(_w=[abs(pos[a] - pos[b]) for a, b in zip(show["Group A"], show["Group B"])])
            for _, r in show.sort_values("_w").iterrows():
                x1, x2 = sorted((pos[r["Group A"]], pos[r["Group B"]]))
                ax.plot([x1, x1, x2, x2], [level, level + step * 0.25, level + step * 0.25, level],
                        color="#374151", lw=1)
                ax.text((x1 + x2) / 2, level + step * 0.3, r["Sig."], ha="center", va="bottom",
                        fontsize=10, color="#1f2933")
                level += step
            ax.set_ylim(top=max(ax.get_ylim()[1], level + step * 0.3))
        ax.set_xticks(x)
        ax.set_xticklabels([f"{c}\n(n={n})" for c, n in zip(cond.Condition, cond.Replicates)],
                           rotation=0 if len(cond) < 6 else 30)
        ax.set_ylabel(self.bar_ylabel)
        ax.set_ylim(bottom=0)
        ax.yaxis.set_major_formatter(self._sci())
        ax.grid(axis="y"); ax.set_axisbelow(True)
        ax.tick_params(axis="x", length=0)
        self.ipc_plot.set_header(self.bar_ylabel, "Bar = mean ± SEM of replicates · dot = one folder")
        fig.tight_layout(); self.ipc_plot.canvas.draw_idle()

    @staticmethod
    def _sci():
        f = ScalarFormatter(useMathText=True); f.set_powerlimits((-3, 4))
        return f

    def gate_lines(self, ax):
        lo, hi = self.result["gates"]
        mode = self.gate_show.currentText()
        if lo is None:
            return
        if mode in ("Low only", "Low + High"):
            ax.axvline(lo, color="#6b7280", ls="--", lw=1)
        if mode in ("High only", "Low + High"):
            ax.axvline(hi, color="#374151", ls=":", lw=1.3)

    def draw_hist(self):
        fig = self.hist_plot.fig; fig.clear(); ax = fig.add_subplot(111)
        r = self.result
        pos = [v[v > 0] for v in r["data"].values()]
        allv = np.concatenate([v for v in pos if len(v)]) if any(len(v) for v in pos) else np.array([])
        if len(allv) < 2:
            ax.text(0.5, 0.5, "No positive values to plot", ha="center", transform=ax.transAxes)
            self.hist_plot.canvas.draw_idle(); return
        lo_v, hi_v = allv.min(), allv.max()
        if hi_v <= lo_v:
            hi_v = lo_v * 1.1
        bins = np.logspace(np.log10(lo_v), np.log10(hi_v), self.bins.value() + 1)
        centers = np.sqrt(bins[:-1] * bins[1:])
        handles = []
        summ = r["summary"].set_index("Condition")
        for c, v in r["data"].items():
            v = v[v > 0]
            if not len(v):
                continue
            cnt, _ = np.histogram(v, bins=bins)
            y = 100 * cnt / len(v) if self.hist_pct.isChecked() else cnt
            ax.plot(centers, y, lw=1.8, color=self.colors.get(c))
            handles.append(Line2D([0], [0], lw=3, color=self.colors.get(c),
                                  label=f"{c}  ·  n = {len(r['data'][c]):,}  ·  mean {fmt_num(float(summ.loc[c, 'Mean']))}"))
        self.gate_lines(ax)
        ax.set_xscale("log")
        ax.set_xlabel(self.metric.currentText())
        ax.set_ylabel("% of cells" if self.hist_pct.isChecked() else "Number of cells")
        ax.set_ylim(bottom=0)
        ax.grid(axis="y"); ax.set_axisbelow(True)
        ax.legend(handles=handles, loc="lower left", bbox_to_anchor=(0, 1.01), ncol=1, fontsize=9, frameon=False, borderaxespad=0)
        self.hist_plot.set_header("Distribution per condition",
                                  f"{self.metric.currentText()} · log scale · dashed / dotted = Low / High gate")
        fig.tight_layout(); self.hist_plot.canvas.draw_idle()

    def draw_pop(self):
        fig = self.pop_plot.fig; fig.clear(); ax = fig.add_subplot(111)
        s = self.result["summary"]
        if "Low %" not in s:
            ax.text(0.5, 0.5, "Pick a negative control with 3+ positive values",
                    ha="center", transform=ax.transAxes)
            self.pop_plot.canvas.draw_idle(); return
        x = np.arange(len(s)); w = 0.25
        for off, col, name in ((-w, "#c7ccd3", "Low"), (0, "#f2a541", "Medium"), (w, "#d1495b", "High")):
            ax.bar(x + off, s[f"{name} %"], w * 0.92, color=col, label=name, zorder=2)
        ax.set_xticks(x); ax.set_xticklabels(s["Condition"], rotation=0 if len(s) < 6 else 30,
                                             ha="center" if len(s) < 6 else "right")
        ax.tick_params(axis="x", length=0)
        ax.set_ylabel("Cells (%)"); ax.set_ylim(0, 100)
        ax.grid(axis="y"); ax.set_axisbelow(True); ax.legend(ncol=3, loc="lower right", bbox_to_anchor=(1, 1.01), frameon=False, borderaxespad=0)
        self.pop_plot.set_header("Cell populations",
                                 f"Low / Medium / High, gates from {self.control.currentText()}")
        fig.tight_layout(); self.pop_plot.canvas.draw_idle()

    # ---------- export ----------
    def export_excel(self):
        if not self.result:
            return
        try:
            import openpyxl  # noqa: F401
            from openpyxl.drawing.image import Image as XLImage
        except ImportError:
            QMessageBox.warning(self, "openpyxl missing", "Run:  pip install openpyxl")
            return
        default = str((self.parent_dir / OUT_NAME / f"{self.parent_dir.name}_analysis.xlsx"))
        fn, _ = QFileDialog.getSaveFileName(self, "Save Excel", default, "Excel (*.xlsx)")
        if not fn:
            return
        r, p = self.result, self.params()
        metric_name = self.metric.currentText()
        conds = list(r["data"])
        settings = pd.DataFrame([
            ("Parent folder", str(self.parent_dir)),
            ("Conditions (order)", ", ".join(conds)),
            ("Replicates pooled", self.chk_pool.isChecked()),
            ("Measured", metric_name),
            ("Segment channel", self.seg_ch.currentText()),
            ("Nucleus help channel", self.nuc_ch.currentText()),
            ("Measure channel", self.meas_ch.currentText()),
            ("Auto-calibration", self.auto_mode.currentText()),
            ("Cellpose model / diameter", f"{p['model']} / " + (
                "auto (see Calibration sheet)" if len(self.calib) else f"{p['diameter'] or 'model default'}")),
            ("Flow / cellprob threshold", "auto (see Calibration sheet)" if len(self.calib)
             else f"{p['flow']} / {p['cellprob']}"),
            ("Min cell area (px)", "auto (see Calibration sheet)" if len(self.calib) else p["min_area"]),
            ("Skip edge cells", p["edge"]), ("Background subtracted", p["bg"]),
            ("Negative control", self.control.currentText()),
            ("Gates (SD above control log-mean)", f"{self.low_sd.value()} / {self.high_sd.value()}"),
            ("Statistics", f"{self.test.currentText()}, unit: {self.unit.currentText()}, "
                           f"{self.compare.currentText()}"),
            ("Post hoc", self.posthoc.currentText()),
            ("Correction", self.corr.currentText() + " (not applied on top of Tukey / Games–Howell / "
                                                     "Dunnett, which are already adjusted)"),
            ("Bar comparison value", self.bar_ylabel),
        ], columns=["Setting", "Value"])
        used = set()
        try:
            with pd.ExcelWriter(fn, engine="openpyxl") as xw:
                r["summary"].to_excel(xw, sheet_name=safe_sheet("Summary", used), index=False)
                self.all_sum.to_excel(xw, sheet_name=safe_sheet("All measurements", used), index=False)
                if len(self.sig):
                    self.sig.to_excel(xw, sheet_name=safe_sheet("Significance", used), index=False)
                ipc_sheet = safe_sheet("Bar comparison", used)
                pd.DataFrame({"Bar value": [self.bar_ylabel]}).to_excel(xw, sheet_name=ipc_sheet, index=False)
                self.ipc_cond.to_excel(xw, sheet_name=ipc_sheet, index=False, startrow=3)
                r0 = len(self.ipc_cond) + 6
                self.ipc_fold.rename(columns={"Value": self.bar_ylabel}).to_excel(
                    xw, sheet_name=ipc_sheet, index=False, startrow=r0)
                if len(self.bar_pw):
                    self.bar_pw.to_excel(xw, sheet_name=ipc_sheet, index=False,
                                         startrow=r0 + len(self.ipc_fold) + 3)
                self.cell_wide.to_excel(xw, sheet_name=safe_sheet("Cell measurements", used), index=False)
                self.wide_df().to_excel(xw, sheet_name=safe_sheet("Columns by condition", used), index=False)
                self.wide_by_folder().to_excel(xw, sheet_name=safe_sheet("Columns by folder", used), index=False)
                self.per_l[self.per_l.Condition.isin(conds)].to_excel(
                    xw, sheet_name=safe_sheet("Per image", used), index=False)
                self.cells_l[self.cells_l.Condition.isin(conds)].to_excel(
                    xw, sheet_name=safe_sheet("All cells", used), index=False)
                settings.to_excel(xw, sheet_name=safe_sheet("Settings", used), index=False)
                if len(self.calib):
                    self.calib.to_excel(xw, sheet_name=safe_sheet("Calibration", used), index=False)
                for c in conds:   # one sheet per folder (same layout the old histogram script read)
                    self.cells_l[self.cells_l.Condition == c].drop(columns="Condition").to_excel(
                        xw, sheet_name=safe_sheet(c, used), index=False)
                wb = xw.book
                ws = wb.create_sheet(safe_sheet("Figures", used))
                row = 1
                for canvas in (self.hist_plot, self.pop_plot, self.ipc_plot):
                    img = XLImage(canvas.png_bytes())
                    img.width, img.height = img.width * 0.6, img.height * 0.6
                    ws.add_image(img, f"A{row}")
                    row += int(img.height / 20) + 3
                for sh in wb.worksheets:
                    if sh.title == ws.title:
                        continue
                    for col in sh.columns:
                        width = max(len(str(col[0].value or "")), 8)
                        sh.column_dimensions[col[0].column_letter].width = min(width + 2, 45)
        except PermissionError:
            QMessageBox.warning(self, "File is open", "Close the file in Excel and try again.")
            return
        except Exception as e:
            QMessageBox.critical(self, "Export failed", f"{type(e).__name__}: {e}")
            return
        self.statusBar().showMessage(f"Saved {fn}", 8000)
        self.say(f"Excel saved: {fn}")

    def closeEvent(self, e):
        if self.batch:
            self.batch.cancel = True
            self.batch.wait(10000)
        for w in list(self.workers):
            w.wait(3000)
        super().closeEvent(e)


if __name__ == "__main__":
    # Give Windows its own taskbar identity, otherwise it shows python's icon
    import sys
    if sys.platform == "win32":
        try:
            import ctypes
            ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("LAnalysis.App")
        except Exception:
            pass

    app = QApplication([])
    app.setWindowIcon(make_app_icon())
    app.setStyle("Fusion")
    app.setFont(QFont("Segoe UI", 10))

    # Use an explicit light palette for containers and native Qt controls,
    # independent of the palette provided by the operating system.
    palette = QPalette()
    for role, color in (
        (QPalette.ColorRole.Window, BG),
        (QPalette.ColorRole.WindowText, INK),
        (QPalette.ColorRole.Base, "#ffffff"),
        (QPalette.ColorRole.AlternateBase, BG),
        (QPalette.ColorRole.ToolTipBase, INK),
        (QPalette.ColorRole.ToolTipText, "#ffffff"),
        (QPalette.ColorRole.Text, INK),
        (QPalette.ColorRole.Button, "#ffffff"),
        (QPalette.ColorRole.ButtonText, INK),
        (QPalette.ColorRole.BrightText, "#ffffff"),
        (QPalette.ColorRole.Highlight, ACCENT),
        (QPalette.ColorRole.HighlightedText, "#ffffff"),
        (QPalette.ColorRole.Link, ACCENT_DARK),
        (QPalette.ColorRole.PlaceholderText, MUTED),
    ):
        palette.setColor(role, QColor(color))
    for role in (QPalette.ColorRole.WindowText, QPalette.ColorRole.Text,
                 QPalette.ColorRole.ButtonText):
        palette.setColor(QPalette.ColorGroup.Disabled, role, QColor(MUTED))
    app.setPalette(palette)

    app.setStyleSheet(build_qss())
    matplotlib.rcParams.update(MPL_STYLE)
    win = MainWindow()
    win.show()
    app.exec()
